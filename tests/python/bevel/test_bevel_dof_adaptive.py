# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: Apache-2.0

# BEVEL: BV-DOF-ADAPTIVE
"""End-to-end CPU + GPU test suite for BV-DOF-ADAPTIVE (Phase 8A).

Builds a fast shallow-DoF f/1.4 scene (in-focus foreground textured cube + defocused distant
background plane, Adaptive Sampling `0.02`, 64 spp + OIDN) and verifies across CPU, CUDA, OPTIX:
1. `PASS_DENOISING_DEPTH` auto-pass is added in Bevel mode (`type: denoising_depth` in
   `--debug-cycles --log-level info`) and is NOT added in Stock Cycles mode.
2. Zero NaNs/Infs and healthy PSNR / mean-luma parity vs Stock Cycles (`PSNR > 25 dB`,
   `|rel_luma| < 3.0%`).
3. Stock mode (`bevel_mode='STOCK'`) is bit-identical on CPU (`max_abs == 0.0`) regardless of
   aperture (`f/1.4` and `f/16.0`) and `bevel_perceptual_as` toggle state (and `PSNR > 60 dB`
   or exact on GPU).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_dof_adaptive.py -- \
        [--device CPU|CUDA|OPTIX] [--blender PATH]
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import bpy
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check
import bevel_metrics as M

_ISOLATE_OFF_PROPS: tuple[str, ...] = (
    "bevel_adaptive_budget",
    "bevel_path_pool",
    "bevel_denoise_bump_normal",
    "bevel_animated_seed",
    "bevel_balanced_tiles",
    "bevel_pipe_vram_hygiene",
    "bevel_pipe_auto_evict",
    "bevel_pipe_image_dedupe",
    "bevel_omm",
    "bevel_bounded_vndf",
    "bevel_light_mixer_denoise",
    "bevel_disp_shot_freeze",
    "bevel_glass_shadow",
    "bevel_turbo_transport",
    "bevel_fast_volume_indirect",
    "bevel_optix_upscale2x",
    "bevel_optix_upscale2x_sharpen",
    "bevel_lt03_glass_shadows",
    "bevel_mat08_round_edges",
    "bevel_optix_opaque",
    "bevel_shadow_direct",
    "bevel_packed_mip_streaming",
    "bevel_multi_work_steal",
    "bevel_auto_portals",
    "bevel_smart_clamp",
    "bevel_temporal",
)

_RUNTIME_ERROR_PATTERNS: tuple[str, ...] = (
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_MISALIGNED_ADDRESS",
    "CUDA_ERROR_INVALID_VALUE",
    "Illegal address in CUDA queue",
    "OptiX error",
    "OIDN error",
)

_DENOISING_DEPTH_PASS_MARKER = "type: denoising_depth"


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _isolated_env(work_dir: Path, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key, sub in (
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
    ):
        d = work_dir / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    if not env.get("BEVEL_CUDA_SPEC_CACHE_DIR"):
        d = work_dir / "cuda_spec_cache"
        d.mkdir(parents=True, exist_ok=True)
        env["BEVEL_CUDA_SPEC_CACHE_DIR"] = str(d)
    if not env.get("OPTIX_CACHE_PATH"):
        d = work_dir / "optix_cache"
        d.mkdir(parents=True, exist_ok=True)
        env["OPTIX_CACHE_PATH"] = str(d)
    if extra_env:
        env.update(extra_env)
    return env


def _make_checker_mat(
    name: str,
    color1: tuple[float, float, float, float],
    color2: tuple[float, float, float, float],
    *,
    scale: float = 8.0,
    roughness: float = 0.65,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    tc = nt.nodes.new("ShaderNodeTexCoord")
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = color1
    checker.inputs["Color2"].default_value = color2
    checker.inputs["Scale"].default_value = scale
    nt.links.new(tc.outputs["Object"], checker.inputs["Vector"])
    nt.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_diffuse_mat(name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = 0.75
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_dof_scene(
    *,
    backend: str,
    mode: str,
    perceptual_as: bool,
    fstop: float = 1.4,
    res_x: int = 128,
    res_y: int = 96,
    samples: int = 64,
) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 4
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.use_persistent_data = False

    c = scene.cycles
    c.bevel_mode = mode
    if mode == 'BEVEL':
        for prop_name in _ISOLATE_OFF_PROPS:
            if hasattr(c, prop_name):
                setattr(c, prop_name, False)
        if hasattr(c, "bevel_smart_upscale"):
            c.bevel_smart_upscale = 'OFF'
    if hasattr(c, "bevel_perceptual_as"):
        c.bevel_perceptual_as = perceptual_as

    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.adaptive_min_samples = 8
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(c, "denoising_input_passes"):
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(c, "denoising_use_gpu"):
        c.denoising_use_gpu = (backend != "CPU")
    c.use_guiding = False
    c.use_light_tree = False
    c.seed = 0
    c.use_animated_seed = False
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 4
    c.volume_bounces = 0
    c.shading_system = False

    # Keep denoising_store_passes=False so PASS_DENOISING_DEPTH is added strictly by BV-DOF-ADAPTIVE.
    vl = scene.view_layers[0]
    if hasattr(vl, "cycles") and hasattr(vl.cycles, "denoising_store_passes"):
        vl.cycles.denoising_store_passes = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.12, 0.14, 0.18, 1.0)
        bg.inputs["Strength"].default_value = 0.45
    scene.world = world

    # Matte floor.
    mat_floor = _make_diffuse_mat("FloorMat", (0.52, 0.50, 0.48, 1.0))
    bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0.0, 2.0, 0.0))
    bpy.context.active_object.data.materials.append(mat_floor)

    # In-focus foreground textured cube.
    mat_fg = _make_checker_mat(
        "FgCheckerMat",
        (0.08, 0.12, 0.18, 1.0),
        (0.86, 0.78, 0.64, 1.0),
        scale=8.0,
        roughness=0.55,
    )
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.50), rotation=(0.0, 0.0, 0.45))
    fg_cube = bpy.context.active_object
    fg_cube.name = "FgFocusCube"
    fg_cube.data.materials.append(mat_fg)

    # Defocused distant background plane with bold contrast pattern for strong bokeh.
    mat_bg = _make_checker_mat(
        "BgBokehMat",
        (0.18, 0.36, 0.72, 1.0),
        (0.88, 0.42, 0.18, 1.0),
        scale=1.6,
        roughness=0.75,
    )
    bpy.ops.mesh.primitive_plane_add(
        size=14.0,
        location=(0.0, 7.5, 2.6),
        rotation=(math.radians(90.0), 0.0, 0.0),
    )
    bg_plane = bpy.context.active_object
    bg_plane.name = "BgDefocusPlane"
    bg_plane.data.materials.append(mat_bg)

    # Lighting: Sun + Area key.
    sun_data = bpy.data.lights.new("SunKey", type='SUN')
    sun_data.energy = 3.0
    sun_data.angle = math.radians(2.0)
    sun_obj = bpy.data.objects.new("SunKey", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(48.0), math.radians(-14.0), math.radians(20.0))

    area_data = bpy.data.lights.new("AreaFill", type='AREA')
    area_data.energy = 280.0
    area_data.size = 3.0
    area_obj = bpy.data.objects.new("AreaFill", area_data)
    scene.collection.objects.link(area_obj)
    area_obj.location = (-2.4, -2.2, 3.6)
    area_obj.rotation_euler = (math.radians(42.0), math.radians(-26.0), 0.0)

    # Shallow-DoF camera focused squarely on the foreground cube.
    cam_data = bpy.data.cameras.new("DofCam")
    cam_data.lens = 50.0
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = float(fstop)
    cam_data.dof.focus_object = fg_cube
    cam_obj = bpy.data.objects.new("DofCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -3.2, 0.85)
    cam_obj.rotation_euler = (math.radians(82.0), 0.0, 0.0)
    scene.camera = cam_obj

    bevel_device_check.enable_device(scene, backend)
    return scene


def _run_worker(backend: str, mode: str, perceptual_as: bool, fstop: float, out_path: Path) -> int:
    scene = _build_dof_scene(
        backend=backend,
        mode=mode,
        perceptual_as=perceptual_as,
        fstop=fstop,
        res_x=128,
        res_y=96,
        samples=64,
    )
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return 0


def _spawn_render(
    blender_exe: str,
    work_dir: Path,
    *,
    tag: str,
    backend: str,
    mode: str,
    perceptual_as: bool,
    fstop: float,
) -> tuple[np.ndarray, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"{tag}.exr"
    cmd = [
        blender_exe,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "3",
        "--debug-cycles",
        "--log-level",
        "info",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--device",
        backend,
        "--worker-mode",
        mode,
        "--worker-perceptual-as",
        "1" if perceptual_as else "0",
        "--worker-fstop",
        f"{fstop:.4f}",
        "--worker-out",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        env=_isolated_env(work_dir),
    )
    log = proc.stdout or ""
    for pat in _RUNTIME_ERROR_PATTERNS:
        assert pat not in log, f"[{tag}] Runtime error {pat!r} detected:\n{log[-2500:]}"
    assert proc.returncode == 0, f"[{tag}] Worker failed (rc={proc.returncode}):\n{log[-2500:]}"
    assert out_path.is_file(), f"[{tag}] Expected output EXR missing: {out_path}"
    img = M.read_exr_rgb(out_path)
    M.assert_finite_nonblack(img, tag)
    return img, log


def test_dof_adaptive_pass_and_parity(blender_exe: str, backend: str, work_dir: Path) -> None:
    print(
        f"[{backend}] 1. Shallow-DoF f/1.4 PASS_DENOISING_DEPTH auto-pass & Stock parity",
        flush=True,
    )
    bevel_img, bevel_log = _spawn_render(
        blender_exe,
        work_dir / "bevel_f14",
        tag=f"{backend}_bevel_f14",
        backend=backend,
        mode="BEVEL",
        perceptual_as=True,
        fstop=1.4,
    )
    stock_img, stock_log = _spawn_render(
        blender_exe,
        work_dir / "stock_f14",
        tag=f"{backend}_stock_f14",
        backend=backend,
        mode="STOCK",
        perceptual_as=True,
        fstop=1.4,
    )

    # (a) Verify PASS_DENOISING_DEPTH auto-pass added in Bevel mode and NOT in Stock mode.
    assert _DENOISING_DEPTH_PASS_MARKER in bevel_log, (
        f"[{backend}] Expected auto-added PASS_DENOISING_DEPTH ({_DENOISING_DEPTH_PASS_MARKER!r}) "
        f"in Bevel DoF log; tail:\n{bevel_log[-2500:]}"
    )
    assert _DENOISING_DEPTH_PASS_MARKER not in stock_log, (
        f"[{backend}] Unexpected PASS_DENOISING_DEPTH ({_DENOISING_DEPTH_PASS_MARKER!r}) "
        f"in Stock mode DoF log!"
    )
    print(
        f"  OK [{backend}] PASS_DENOISING_DEPTH auto-pass present in BEVEL and absent in STOCK",
        flush=True,
    )

    # (b) Verify 0 NaNs/Infs (already checked by assert_finite_nonblack) & healthy PSNR / luma parity.
    peak = max(1.0, float(np.max(np.abs(stock_img[..., :3]))))
    p = M.psnr(bevel_img, stock_img, peak=peak)
    luma_pct = _mean_signed_luma_pct(bevel_img, stock_img)
    assert p > 25.0, (
        f"[{backend}] Bevel DoF adaptive vs Stock PSNR={p:.2f} dB <= 25 dB "
        f"(rel_luma={luma_pct:+.4f}%)"
    )
    assert abs(luma_pct) < 3.0, (
        f"[{backend}] Bevel DoF adaptive vs Stock |rel_luma|={abs(luma_pct):.4f}% >= 3.0% "
        f"(PSNR={p:.2f} dB)"
    )
    print(
        f"  OK [{backend}] Bevel DoF f/1.4 vs Stock: PSNR={p:.2f} dB (> 25 dB) "
        f"rel_luma={luma_pct:+.4f}% (< 3.0%)",
        flush=True,
    )


def test_stock_mode_aperture_bit_identity(blender_exe: str, backend: str, work_dir: Path) -> None:
    print(
        f"[{backend}] 2. Stock mode bit-identity regardless of aperture (f/1.4 and f/16.0)",
        flush=True,
    )
    for fstop in (1.4, 16.0):
        tag_f = f"f{str(fstop).replace('.', '_')}"
        stock_on, log_on = _spawn_render(
            blender_exe,
            work_dir / f"stock_{tag_f}_on",
            tag=f"{backend}_stock_{tag_f}_on",
            backend=backend,
            mode="STOCK",
            perceptual_as=True,
            fstop=fstop,
        )
        stock_off, log_off = _spawn_render(
            blender_exe,
            work_dir / f"stock_{tag_f}_off",
            tag=f"{backend}_stock_{tag_f}_off",
            backend=backend,
            mode="STOCK",
            perceptual_as=False,
            fstop=fstop,
        )
        assert _DENOISING_DEPTH_PASS_MARKER not in log_on, (
            f"[{backend}] Unexpected PASS_DENOISING_DEPTH in Stock f/{fstop} (on)"
        )
        assert _DENOISING_DEPTH_PASS_MARKER not in log_off, (
            f"[{backend}] Unexpected PASS_DENOISING_DEPTH in Stock f/{fstop} (off)"
        )
        m_abs = M.max_abs(stock_on, stock_off)
        peak = max(1.0, float(np.max(np.abs(stock_off[..., :3]))))
        p = M.psnr(stock_on, stock_off, peak=peak)
        if backend == "CPU":
            assert m_abs == 0.0, (
                f"[CPU] Stock f/{fstop} not bit-identical across bevel_perceptual_as: "
                f"max_abs={m_abs:.6g}"
            )
            print(f"  OK [CPU] STOCK f/{fstop}: max_abs=0.0 (bit-identical)", flush=True)
        else:
            assert m_abs == 0.0 or p > 60.0, (
                f"[{backend}] Stock f/{fstop} drifted across bevel_perceptual_as: "
                f"PSNR={p:.2f} dB max_abs={m_abs:.6g}"
            )
            print(
                f"  OK [{backend}] STOCK f/{fstop}: PSNR={p:.2f} dB max_abs={m_abs:.6g}",
                flush=True,
            )


def _probe_backends(requested: str | None) -> list[str]:
    candidates = [requested.upper()] if requested else ["CPU", "CUDA", "OPTIX"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    found: list[str] = []
    for dev in candidates:
        try:
            bevel_device_check.enable_device(scene, dev)
            found.append(dev)
        except (RuntimeError, ValueError) as exc:
            print(f"Skipping unavailable backend {dev}: {exc}", flush=True)
    return found


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="E2E test suite for BV-DOF-ADAPTIVE (Phase 8A).")
    parser.add_argument(
        "--device",
        default=None,
        choices=["CPU", "CUDA", "OPTIX"],
        help="Run only on a specific backend (default: CPU + available CUDA/OPTIX).",
    )
    parser.add_argument(
        "--blender",
        default=None,
        help="Path to bevel/blender executable for child renders (default: bpy.app.binary_path).",
    )
    parser.add_argument("--worker-mode", default=None, choices=["BEVEL", "STOCK"])
    parser.add_argument("--worker-perceptual-as", default=None, choices=["0", "1"])
    parser.add_argument("--worker-fstop", default=None, type=float)
    parser.add_argument("--worker-out", default=None)
    args = parser.parse_args(argv)

    if args.worker_mode is not None:
        if (
            not args.device
            or args.worker_perceptual_as is None
            or args.worker_fstop is None
            or not args.worker_out
        ):
            print(
                "Worker mode requires --device, --worker-perceptual-as, --worker-fstop, --worker-out",
                file=sys.stderr,
            )
            return 2
        return _run_worker(
            args.device,
            args.worker_mode,
            args.worker_perceptual_as == "1",
            args.worker_fstop,
            Path(args.worker_out),
        )

    blender_exe = args.blender or bpy.app.binary_path
    backends = _probe_backends(args.device)
    if not backends:
        if args.device in ("CUDA", "OPTIX"):
            print(f"BEVEL_DOF_ADAPTIVE_SKIP: requested GPU backend {args.device} unavailable", flush=True)
            return 0
        print("BEVEL_DOF_ADAPTIVE_ERROR: no render backend available", file=sys.stderr)
        return 1

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="bevel_dof_adaptive_") as tmpdir:
        root = Path(tmpdir)
        for backend in backends:
            for name, fn in (
                ("dof_adaptive_pass_and_parity", test_dof_adaptive_pass_and_parity),
                ("stock_mode_aperture_bit_identity", test_stock_mode_aperture_bit_identity),
            ):
                try:
                    fn(blender_exe, backend, root / backend / name)
                    print(f"BEVEL_DOF_ADAPTIVE_PASS {backend}:{name}", flush=True)
                except Exception as exc:
                    failures.append(f"{backend}:{name}: {exc}")
                    print(f"BEVEL_DOF_ADAPTIVE_FAIL {backend}:{name}: {exc}", flush=True)
                    traceback.print_exc()

    if failures:
        print(f"BEVEL_DOF_ADAPTIVE_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_DOF_ADAPTIVE_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
