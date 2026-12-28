# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: Apache-2.0

# BEVEL: BV-SSS-RR
"""End-to-end CPU + GPU test suite for BV-SSS-RR (Phase 8A).

Builds a high-albedo Random-Walk SSS sphere (`Subsurface Weight = 1.0`, `Subsurface Scale = 0.25`,
bright white albedo `0.95` so random walks run deep past 16 bounces) lit by an Area + Point light,
and verifies across CPU, CUDA, and OPTIX:
1. Unbiased mean-luma parity vs Stock Cycles (`|rel_luma| < 3.0%` at 64 spp, 0 NaNs/Infs) in both
   unclamped (`sample_clamp_indirect = 0.0`) and clamped (`sample_clamp_indirect = 5.0`, exercising
   the Jensen clamp RR floor) configurations.
2. Stock mode (`bevel_mode='STOCK'`) CPU bit-identity (`max_abs == 0.0` across
   `bevel_turbo_transport=True` vs `False`; `PSNR > 60 dB` or exact on GPU).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_sss_rr.py -- \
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


def _build_sss_scene(
    *,
    backend: str,
    mode: str,
    turbo_transport: bool,
    clamp_indirect: float = 0.0,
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
    # Single-threaded CPU ensures deterministic Embree BVH build order for Random-Walk SSS
    # `scene_intersect_local` bit-identity (`max_abs == 0.0`).
    scene.render.threads = 1 if backend == "CPU" else 4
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
    if hasattr(c, "bevel_turbo_transport"):
        c.bevel_turbo_transport = turbo_transport

    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.use_light_tree = False
    c.seed = 0
    c.use_animated_seed = False
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = clamp_indirect
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.transmission_bounces = 4
    c.transparent_max_bounces = 4
    c.volume_bounces = 0
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.04, 0.05, 0.06, 1.0)
        bg.inputs["Strength"].default_value = 0.2
    scene.world = world

    # Matte receiver floor.
    mat_floor = bpy.data.materials.new("FloorMat")
    mat_floor.use_nodes = True
    nt_f = mat_floor.node_tree
    nt_f.nodes.clear()
    out_f = nt_f.nodes.new("ShaderNodeOutputMaterial")
    bsdf_f = nt_f.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_f.inputs["Base Color"].default_value = (0.35, 0.34, 0.32, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.85
    bsdf_f.inputs["Specular IOR Level"].default_value = 0.0
    nt_f.links.new(bsdf_f.outputs["BSDF"], out_f.inputs["Surface"])

    bpy.ops.mesh.primitive_plane_add(size=14.0, location=(0.0, 0.0, 0.0))
    bpy.context.active_object.data.materials.append(mat_floor)

    # High-albedo Random-Walk SSS sphere (albedo 0.95, scale 0.25 -> deep walks past 16 bounces).
    mat_sss = bpy.data.materials.new("HighAlbedoSSS")
    mat_sss.use_nodes = True
    nt_s = mat_sss.node_tree
    nt_s.nodes.clear()
    out_s = nt_s.nodes.new("ShaderNodeOutputMaterial")
    bsdf_s = nt_s.nodes.new("ShaderNodeBsdfPrincipled")
    if hasattr(bsdf_s, "subsurface_method"):
        bsdf_s.subsurface_method = 'RANDOM_WALK'
    bsdf_s.inputs["Base Color"].default_value = (0.95, 0.95, 0.95, 1.0)
    bsdf_s.inputs["Roughness"].default_value = 0.35
    bsdf_s.inputs["Subsurface Weight"].default_value = 1.0
    bsdf_s.inputs["Subsurface Scale"].default_value = 0.25
    if "Subsurface Radius" in bsdf_s.inputs:
        bsdf_s.inputs["Subsurface Radius"].default_value = (1.0, 0.88, 0.76)
    nt_s.links.new(bsdf_s.outputs["BSDF"], out_s.inputs["Surface"])

    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=(0.0, 0.0, 1.0))
    sphere = bpy.context.active_object
    sphere.name = "SssSphere"
    for poly in sphere.data.polygons:
        poly.use_smooth = True
    sphere.data.materials.append(mat_sss)

    # Area key light + Point rim/back-scatter light.
    area_data = bpy.data.lights.new("AreaKey", type='AREA')
    area_data.energy = 320.0
    area_data.size = 2.4
    area_data.color = (1.0, 0.96, 0.90)
    area_obj = bpy.data.objects.new("AreaKey", area_data)
    scene.collection.objects.link(area_obj)
    area_obj.location = (-2.6, -2.4, 3.2)
    area_obj.rotation_euler = (math.radians(42.0), math.radians(-30.0), 0.0)

    point_data = bpy.data.lights.new("PointRim", type='POINT')
    point_data.energy = 420.0
    point_data.shadow_soft_size = 0.25
    point_data.color = (0.88, 0.94, 1.0)
    point_obj = bpy.data.objects.new("PointRim", point_data)
    scene.collection.objects.link(point_obj)
    point_obj.location = (2.1, 2.2, 2.0)

    cam_data = bpy.data.cameras.new("SssCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("SssCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -3.8, 1.45)
    cam_obj.rotation_euler = (math.radians(82.0), 0.0, 0.0)
    scene.camera = cam_obj

    bevel_device_check.enable_device(scene, backend)
    return scene


def _run_worker(
    backend: str,
    mode: str,
    turbo_transport: bool,
    clamp_indirect: float,
    out_path: Path,
) -> int:
    scene = _build_sss_scene(
        backend=backend,
        mode=mode,
        turbo_transport=turbo_transport,
        clamp_indirect=clamp_indirect,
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
    turbo_transport: bool,
    clamp_indirect: float = 0.0,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"{tag}.exr"
    cmd = [
        blender_exe,
        *(("-t", "1") if backend == "CPU" else ()),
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
        "--worker-turbo",
        "1" if turbo_transport else "0",
        "--worker-clamp-indirect",
        f"{clamp_indirect:.4f}",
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


def test_sss_rr_unbiased_parity(blender_exe: str, backend: str, work_dir: Path) -> None:
    print(f"[{backend}] 1. High-albedo Random-Walk SSS unbiased mean-luma parity vs Stock (64 spp)", flush=True)
    for label, clamp_val in (("unclamped", 0.0), ("clamped_5", 5.0)):
        stock = _spawn_render(
            blender_exe,
            work_dir / f"stock_{label}",
            tag=f"{backend}_stock_{label}",
            backend=backend,
            mode="STOCK",
            turbo_transport=True,
            clamp_indirect=clamp_val,
        )
        bevel = _spawn_render(
            blender_exe,
            work_dir / f"bevel_{label}",
            tag=f"{backend}_bevel_{label}",
            backend=backend,
            mode="BEVEL",
            turbo_transport=True,
            clamp_indirect=clamp_val,
        )
        luma_pct = _mean_signed_luma_pct(bevel, stock)
        peak = max(1.0, float(np.max(np.abs(stock[..., :3]))))
        p = M.psnr(bevel, stock, peak=peak)
        assert abs(luma_pct) < 3.0, (
            f"[{backend}] SSS-RR ({label}) |rel_luma|={abs(luma_pct):.4f}% >= 3.0% "
            f"(signed={luma_pct:+.4f}%, PSNR={p:.2f} dB)"
        )
        print(
            f"  OK [{backend}] SSS-RR ({label}) vs Stock: rel_luma={luma_pct:+.4f}% (< 3.0%) "
            f"PSNR={p:.2f} dB",
            flush=True,
        )


def test_stock_mode_bit_identity(blender_exe: str, backend: str, work_dir: Path) -> None:
    print(f"[{backend}] 2. Stock mode bit-identity across bevel_turbo_transport ON/OFF", flush=True)
    stock_on = _spawn_render(
        blender_exe,
        work_dir / "stock_on",
        tag=f"{backend}_stock_on",
        backend=backend,
        mode="STOCK",
        turbo_transport=True,
    )
    stock_off = _spawn_render(
        blender_exe,
        work_dir / "stock_off",
        tag=f"{backend}_stock_off",
        backend=backend,
        mode="STOCK",
        turbo_transport=False,
    )
    m_abs = M.max_abs(stock_on, stock_off)
    peak = max(1.0, float(np.max(np.abs(stock_off[..., :3]))))
    p = M.psnr(stock_on, stock_off, peak=peak)
    if backend == "CPU":
        assert m_abs == 0.0, f"[CPU] Stock mode SSS not bit-identical: max_abs={m_abs:.6g}"
        print("  OK [CPU] STOCK SSS bit-identical (max_abs=0.0)", flush=True)
    else:
        assert m_abs == 0.0 or p > 60.0, (
            f"[{backend}] Stock mode SSS drifted: PSNR={p:.2f} dB max_abs={m_abs:.6g}"
        )
        print(f"  OK [{backend}] STOCK SSS invariant: PSNR={p:.2f} dB max_abs={m_abs:.6g}", flush=True)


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
    parser = argparse.ArgumentParser(description="E2E test suite for BV-SSS-RR (Phase 8A).")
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
    parser.add_argument("--worker-turbo", default=None, choices=["0", "1"])
    parser.add_argument("--worker-clamp-indirect", default=0.0, type=float)
    parser.add_argument("--worker-out", default=None)
    args = parser.parse_args(argv)

    if args.worker_mode is not None:
        if not args.device or args.worker_turbo is None or not args.worker_out:
            print("Worker mode requires --device, --worker-turbo, and --worker-out", file=sys.stderr)
            return 2
        return _run_worker(
            args.device,
            args.worker_mode,
            args.worker_turbo == "1",
            args.worker_clamp_indirect,
            Path(args.worker_out),
        )

    blender_exe = args.blender or bpy.app.binary_path
    backends = _probe_backends(args.device)
    if not backends:
        if args.device in ("CUDA", "OPTIX"):
            print(f"BEVEL_SSS_RR_SKIP: requested GPU backend {args.device} unavailable", flush=True)
            return 0
        print("BEVEL_SSS_RR_ERROR: no render backend available", file=sys.stderr)
        return 1

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="bevel_sss_rr_") as tmpdir:
        root = Path(tmpdir)
        for backend in backends:
            for name, fn in (
                ("sss_rr_unbiased_parity", test_sss_rr_unbiased_parity),
                ("stock_mode_bit_identity", test_stock_mode_bit_identity),
            ):
                try:
                    fn(blender_exe, backend, root / backend / name)
                    print(f"BEVEL_SSS_RR_PASS {backend}:{name}", flush=True)
                except Exception as exc:
                    failures.append(f"{backend}:{name}: {exc}")
                    print(f"BEVEL_SSS_RR_FAIL {backend}:{name}: {exc}", flush=True)
                    traceback.print_exc()

    if failures:
        print(f"BEVEL_SSS_RR_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_SSS_RR_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
