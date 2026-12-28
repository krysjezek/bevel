# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: Apache-2.0

# BEVEL: BV-VOL-FAST
"""End-to-end CPU + GPU test suite for BV-VOL-FAST (Phase 7B).

Builds a homogeneous Principled Volume fog cube + Sun lamp + opaque occluder sphere + matte
receiver floor (64 spp) and verifies across CPU, CUDA, and OPTIX:
1. Unbiased analytical Beer-Lambert shadow transmittance parity vs Stock Cycles
   (`|rel_luma| < 2.0%`, `PSNR > 28 dB` at 64 spp, 0 NaNs/Infs) in both isolated BV-VOL-FAST
   mode and default Bevel mode.
2. Stock mode (`bevel_mode='STOCK'`) CPU bit-identity (`max_abs == 0.0`; `PSNR > 60 dB` or exact
   on GPU).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_vol_fast.py -- \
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
    "bevel_perceptual_as",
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


def _build_vol_fast_scene(
    *,
    backend: str,
    mode: str,
    isolate: bool,
    res: int = 96,
    samples: int = 64,
) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res
    scene.render.resolution_y = res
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
    if isolate and mode == 'BEVEL':
        for prop_name in _ISOLATE_OFF_PROPS:
            if hasattr(c, prop_name):
                setattr(c, prop_name, False)
        if hasattr(c, "bevel_smart_upscale"):
            c.bevel_smart_upscale = 'OFF'

    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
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
    c.volume_bounces = 2
    c.volume_step_rate = 1.0
    c.volume_max_steps = 256
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.06, 0.08, 0.12, 1.0)
        bg.inputs["Strength"].default_value = 0.25
    scene.world = world

    # Matte receiver floor.
    mat_floor = bpy.data.materials.new("ReceiverFloor")
    mat_floor.use_nodes = True
    nt_f = mat_floor.node_tree
    nt_f.nodes.clear()
    out_f = nt_f.nodes.new("ShaderNodeOutputMaterial")
    bsdf_f = nt_f.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_f.inputs["Base Color"].default_value = (0.72, 0.70, 0.66, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.90
    bsdf_f.inputs["Specular IOR Level"].default_value = 0.0
    nt_f.links.new(bsdf_f.outputs["BSDF"], out_f.inputs["Surface"])

    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
    bpy.context.active_object.data.materials.append(mat_floor)

    # Opaque occluder sphere casting shadow through the homogeneous fog onto the floor.
    mat_occ = bpy.data.materials.new("OccluderMat")
    mat_occ.use_nodes = True
    nt_o = mat_occ.node_tree
    nt_o.nodes.clear()
    out_o = nt_o.nodes.new("ShaderNodeOutputMaterial")
    bsdf_o = nt_o.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_o.inputs["Base Color"].default_value = (0.78, 0.28, 0.20, 1.0)
    bsdf_o.inputs["Roughness"].default_value = 0.55
    nt_o.links.new(bsdf_o.outputs["BSDF"], out_o.inputs["Surface"])

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.65, location=(0.0, 0.2, 1.35))
    occ = bpy.context.active_object
    occ.name = "OccluderSphere"
    for poly in occ.data.polygons:
        poly.use_smooth = True
    occ.data.materials.append(mat_occ)

    # Homogeneous Principled Volume fog cube (unlinked constant Color/Density/Absorption Color
    # so BV-VOL-FAST packs exact constant sigma_t for analytical Beer-Lambert shadow transmittance).
    mat_vol = bpy.data.materials.new("HomogeneousFogMat")
    mat_vol.use_nodes = True
    nt_v = mat_vol.node_tree
    nt_v.nodes.clear()
    out_v = nt_v.nodes.new("ShaderNodeOutputMaterial")
    pvol = nt_v.nodes.new("ShaderNodeVolumePrincipled")
    pvol.inputs["Color"].default_value = (0.72, 0.80, 0.88, 1.0)
    pvol.inputs["Density"].default_value = 0.35
    if "Absorption Color" in pvol.inputs:
        pvol.inputs["Absorption Color"].default_value = (0.22, 0.36, 0.54, 1.0)
    if "Anisotropy" in pvol.inputs:
        pvol.inputs["Anisotropy"].default_value = 0.25
    nt_v.links.new(pvol.outputs["Volume"], out_v.inputs["Volume"])

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 1.6))
    fog_cube = bpy.context.active_object
    fog_cube.name = "HomogeneousFogCube"
    fog_cube.scale = (4.2, 4.2, 3.0)
    fog_cube.data.materials.append(mat_vol)

    # Strong directional Sun lamp piercing the homogeneous fog cube and occluder sphere.
    sun_data = bpy.data.lights.new("SunKey", type='SUN')
    sun_data.energy = 6.0
    sun_data.angle = math.radians(1.2)
    sun_data.color = (1.0, 0.96, 0.88)
    sun_obj = bpy.data.objects.new("SunKey", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(38.0), math.radians(-22.0), math.radians(24.0))

    cam_data = bpy.data.cameras.new("VolCam")
    cam_data.lens = 36.0
    cam_obj = bpy.data.objects.new("VolCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -5.4, 2.35)
    cam_obj.rotation_euler = (math.radians(69.0), 0.0, 0.0)
    scene.camera = cam_obj

    bevel_device_check.enable_device(scene, backend)
    return scene


def _run_worker(backend: str, mode: str, isolate: bool, out_path: Path) -> int:
    scene = _build_vol_fast_scene(
        backend=backend,
        mode=mode,
        isolate=isolate,
        res=96,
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
    isolate: bool,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"{tag}.exr"
    cmd = [
        blender_exe,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "3",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--device",
        backend,
        "--worker-mode",
        mode,
        "--worker-isolate",
        "1" if isolate else "0",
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
    return img


def test_vol_fast_beer_lambert_parity(blender_exe: str, backend: str, work_dir: Path) -> None:
    print(
        f"[{backend}] 1. Homogeneous Principled Volume Beer-Lambert shadow parity vs Stock (64 spp)",
        flush=True,
    )
    stock = _spawn_render(
        blender_exe,
        work_dir / "stock",
        tag=f"{backend}_stock",
        backend=backend,
        mode="STOCK",
        isolate=False,
    )
    bevel_iso = _spawn_render(
        blender_exe,
        work_dir / "bevel_isolated",
        tag=f"{backend}_bevel_isolated",
        backend=backend,
        mode="BEVEL",
        isolate=True,
    )
    bevel_def = _spawn_render(
        blender_exe,
        work_dir / "bevel_default",
        tag=f"{backend}_bevel_default",
        backend=backend,
        mode="BEVEL",
        isolate=False,
    )

    peak = max(1.0, float(np.max(np.abs(stock[..., :3]))))
    for label, img in (("BV-VOL-FAST isolated", bevel_iso), ("BEVEL default", bevel_def)):
        luma_pct = _mean_signed_luma_pct(img, stock)
        p = M.psnr(img, stock, peak=peak)
        assert abs(luma_pct) < 2.0, (
            f"[{backend}] {label} vs Stock |rel_luma|={abs(luma_pct):.4f}% >= 2.0% "
            f"(signed={luma_pct:+.4f}%, PSNR={p:.2f} dB)"
        )
        assert p > 28.0, (
            f"[{backend}] {label} vs Stock PSNR={p:.2f} dB <= 28 dB (rel_luma={luma_pct:+.4f}%)"
        )
        print(
            f"  OK [{backend}] {label} vs Stock: PSNR={p:.2f} dB (> 28 dB) "
            f"rel_luma={luma_pct:+.4f}% (< 2.0%)",
            flush=True,
        )


def test_stock_mode_bit_identity(blender_exe: str, backend: str, work_dir: Path) -> None:
    print(f"[{backend}] 2. Stock mode deterministic bit-identity on volumetric fog scene", flush=True)
    stock_a = _spawn_render(
        blender_exe,
        work_dir / "stock_a",
        tag=f"{backend}_stock_a",
        backend=backend,
        mode="STOCK",
        isolate=False,
    )
    stock_b = _spawn_render(
        blender_exe,
        work_dir / "stock_b",
        tag=f"{backend}_stock_b",
        backend=backend,
        mode="STOCK",
        isolate=True,
    )
    m_abs = M.max_abs(stock_a, stock_b)
    peak = max(1.0, float(np.max(np.abs(stock_a[..., :3]))))
    p = M.psnr(stock_a, stock_b, peak=peak)
    if backend == "CPU":
        assert m_abs == 0.0, f"[CPU] Stock volume scene not bit-identical: max_abs={m_abs:.6g}"
        print("  OK [CPU] STOCK volume scene bit-identical (max_abs=0.0)", flush=True)
    else:
        assert m_abs == 0.0 or p > 60.0, (
            f"[{backend}] Stock volume scene drifted: PSNR={p:.2f} dB max_abs={m_abs:.6g}"
        )
        print(
            f"  OK [{backend}] STOCK volume scene invariant: PSNR={p:.2f} dB max_abs={m_abs:.6g}",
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
    parser = argparse.ArgumentParser(description="E2E test suite for BV-VOL-FAST (Phase 7B).")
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
    parser.add_argument("--worker-isolate", default=None, choices=["0", "1"])
    parser.add_argument("--worker-out", default=None)
    args = parser.parse_args(argv)

    if args.worker_mode is not None:
        if not args.device or args.worker_isolate is None or not args.worker_out:
            print("Worker mode requires --device, --worker-isolate, and --worker-out", file=sys.stderr)
            return 2
        return _run_worker(
            args.device,
            args.worker_mode,
            args.worker_isolate == "1",
            Path(args.worker_out),
        )

    blender_exe = args.blender or bpy.app.binary_path
    backends = _probe_backends(args.device)
    if not backends:
        if args.device in ("CUDA", "OPTIX"):
            print(f"BEVEL_VOL_FAST_SKIP: requested GPU backend {args.device} unavailable", flush=True)
            return 0
        print("BEVEL_VOL_FAST_ERROR: no render backend available", file=sys.stderr)
        return 1

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="bevel_vol_fast_") as tmpdir:
        root = Path(tmpdir)
        for backend in backends:
            for name, fn in (
                ("vol_fast_beer_lambert_parity", test_vol_fast_beer_lambert_parity),
                ("stock_mode_bit_identity", test_stock_mode_bit_identity),
            ):
                try:
                    fn(blender_exe, backend, root / backend / name)
                    print(f"BEVEL_VOL_FAST_PASS {backend}:{name}", flush=True)
                except Exception as exc:
                    failures.append(f"{backend}:{name}: {exc}")
                    print(f"BEVEL_VOL_FAST_FAIL {backend}:{name}: {exc}", flush=True)
                    traceback.print_exc()

    if failures:
        print(f"BEVEL_VOL_FAST_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_VOL_FAST_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
