# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end CPU + GPU test suite for BV-PASS-FAST (Phase 7A Eng 3).

Verifies:
1. Zero-copy direct `b_pass.ibuf` write + single-pass L2-tiled multi-pass extraction +
   double-buffered pinned DtoH staging across 10+ passes (Combined, Depth, Mist, Normal,
   Diffuse Direct/Indirect/Color, Glossy Direct/Indirect/Color, Cryptomatte, Denoising passes):
   - CPU: bit-identical EXR pass values vs Stock (`max_abs == 0.0` on every pass).
   - OPTIX / CUDA: parity vs Stock (`PSNR > 100 dB` or `max_abs == 0.0` on every pass) at a
     resolution whose render buffer exceeds 1 MiB (exercising double-buffered 8 MiB pinned DtoH
     chunks and 256-pixel L2 strip tails).
2. Two-frame non-Persistent-Data F12 OIDN GPU render:
   - Verifies persistent OIDN GPU device/filter cache hit log on frame 2
     (`Bevel Pass-Fast: reused persistent OIDN GPU device/filter cache`).
   - Verifies clean process exit (exit code 0, zero Windows DLL-unload crash or GPU errors).
   - Verifies `BEVEL_DISABLE_OIDN_CACHE=1` cleanly disables persistent cache reuse.

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_pass_fast.py -- \
        [--device CPU|OPTIX|CUDA]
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
    "bevel_wavefront_slim",
    "bevel_compact_async",
)

_RUNTIME_ERROR_PATTERNS: tuple[str, ...] = (
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_MISALIGNED_ADDRESS",
    "CUDA_ERROR_INVALID_VALUE",
    "Illegal address in CUDA queue",
    "OptiX error",
    "OIDN error",
)

_OIDN_CACHE_HIT_LOG = "Bevel Pass-Fast: reused persistent OIDN GPU device/filter cache"


def _add_camera(scene: bpy.types.Scene, location, rotation_euler) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = location
    cam_obj.rotation_euler = rotation_euler
    scene.camera = cam_obj
    return cam_obj


def _add_plane(
    scene: bpy.types.Scene, name: str, size: float, location, mat=None
) -> bpy.types.Object:
    half = size * 0.5
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(
        [(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)],
        [],
        [(0, 1, 2, 3)],
    )
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_box(
    scene: bpy.types.Scene, name: str, sx: float, sy: float, sz: float, location, mat=None
) -> bpy.types.Object:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    faces = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (0, 4, 7, 3), (1, 2, 6, 5),
    ]
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _make_principled_mat(
    name: str,
    color=(0.7, 0.7, 0.7, 1.0),
    *,
    roughness: float = 0.45,
    metallic: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _build_multipass_scene(
    *,
    res_x: int = 320,
    res_y: int = 192,
    samples: int = 8,
    use_denoising: bool = False,
    persistent_data: bool = False,
) -> bpy.types.Scene:
    """Build a deterministic multi-pass scene with 12+ active ViewLayer passes."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
    scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.use_persistent_data = persistent_data

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = use_denoising
    scene.cycles.use_guiding = False
    scene.cycles.use_light_tree = False
    scene.cycles.seed = 0
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.volume_bounces = 0
    scene.cycles.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.08, 0.10, 0.14, 1.0)
        bg.inputs[1].default_value = 0.4
    scene.world = world

    # Enable 10+ passes covering 1-, 3-, and 4-channel outputs + Cryptomatte + Denoising data.
    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_mist = True
    vl.use_pass_normal = True
    vl.use_pass_diffuse_direct = True
    vl.use_pass_diffuse_indirect = True
    vl.use_pass_diffuse_color = True
    vl.use_pass_glossy_direct = True
    vl.use_pass_glossy_indirect = True
    vl.use_pass_glossy_color = True
    vl.use_pass_cryptomatte_object = True
    if hasattr(vl, "cycles") and hasattr(vl.cycles, "denoising_store_passes"):
        vl.cycles.denoising_store_passes = True

    _add_camera(scene, (0.0, -7.2, 3.6), (math.radians(65.0), 0.0, 0.0))

    mat_floor = _make_principled_mat("Floor", (0.68, 0.66, 0.62, 1.0), roughness=0.55)
    mat_red = _make_principled_mat("DiffuseRed", (0.82, 0.24, 0.20, 1.0), roughness=0.65)
    mat_metal = _make_principled_mat("GlossyBlue", (0.22, 0.48, 0.85, 1.0), roughness=0.12, metallic=0.85)
    mat_gold = _make_principled_mat("GlossyGold", (0.88, 0.72, 0.22, 1.0), roughness=0.18, metallic=0.90)

    _add_plane(scene, "Floor", 24.0, (0.0, 0.0, 0.0), mat_floor)
    _add_box(scene, "BoxRed", 1.1, 1.1, 1.3, (-1.6, 0.2, 0.65), mat_red)
    _add_box(scene, "BoxMetal", 1.0, 1.0, 1.6, (0.0, 0.6, 0.80), mat_metal)
    _add_box(scene, "BoxGold", 1.1, 1.1, 1.1, (1.6, -0.2, 0.55), mat_gold)

    sun_data = bpy.data.lights.new("Sun", type='SUN')
    sun_data.energy = 4.0
    sun_data.angle = math.radians(1.5)
    sun_obj = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(40.0), math.radians(-20.0), math.radians(24.0))

    area_data = bpy.data.lights.new("AreaFill", type='AREA')
    area_data.energy = 240.0
    area_data.size = 2.0
    area_obj = bpy.data.objects.new("AreaFill", area_data)
    scene.collection.objects.link(area_obj)
    area_obj.location = (-2.5, -2.6, 4.2)
    area_obj.rotation_euler = (math.radians(28.0), math.radians(-24.0), 0.0)

    return scene


def _configure_mode(scene: bpy.types.Scene, mode: str, *, use_denoising: bool = False) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = use_denoising
    if mode == 'BEVEL':
        for prop_name in _ISOLATE_OFF_PROPS:
            if hasattr(c, prop_name):
                setattr(c, prop_name, False)


def _render_multipass_exr(scene: bpy.types.Scene, backend: str) -> dict[str, np.ndarray]:
    bevel_device_check.enable_device(scene, backend)
    with tempfile.TemporaryDirectory(prefix="bevel_pass_fast_") as tmpdir:
        out_path = Path(tmpdir) / "multipass.exr"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        return M.read_exr_passes(out_path)


def test_multipass_parity(backend: str) -> None:
    print(f"[{backend}] 1. Multi-pass parity (10+ passes, L2-tiled + zero-copy + pinned DtoH)", flush=True)
    # 320x192 with 12+ passes spans the 256-pixel L2 strip width AND exceeds 1 MiB on GPU
    # (~15+ MiB render buffer -> exercises multiple 8 MiB double-buffered pinned DtoH chunks).
    res_x = 289 if backend == "CPU" else 320
    res_y = 65 if backend == "CPU" else 192
    samples = 4 if backend == "CPU" else 8

    scene = _build_multipass_scene(res_x=res_x, res_y=res_y, samples=samples, use_denoising=False)
    _configure_mode(scene, 'STOCK', use_denoising=False)
    ref_passes = _render_multipass_exr(scene, backend)

    _configure_mode(scene, 'BEVEL', use_denoising=False)
    test_passes = _render_multipass_exr(scene, backend)

    assert len(ref_passes) >= 10, (
        f"Expected at least 10 rendered passes, got {len(ref_passes)}: {sorted(ref_passes.keys())}"
    )
    assert set(test_passes.keys()) == set(ref_passes.keys()), (
        f"Pass key mismatch: ref={sorted(ref_passes.keys())}, test={sorted(test_passes.keys())}"
    )

    for pass_name in sorted(ref_passes.keys()):
        ref = ref_passes[pass_name]
        test = test_passes[pass_name]
        assert ref.shape == test.shape, (
            f"[{backend}] pass {pass_name!r} shape mismatch: {test.shape} != {ref.shape}"
        )
        assert np.all(np.isfinite(ref)), f"[{backend}] non-finite ref values in pass {pass_name!r}"
        assert np.all(np.isfinite(test)), f"[{backend}] non-finite test values in pass {pass_name!r}"

        m_abs = float(np.max(np.abs(test - ref)))
        if backend == "CPU":
            assert m_abs == 0.0, (
                f"[CPU] pass {pass_name!r} not bit-identical vs Stock: max_abs={m_abs:.6g}"
            )
            print(f"  OK [CPU] {pass_name:<22s} shape={test.shape} max_abs=0.0", flush=True)
        elif pass_name.startswith("Crypto") and test.ndim == 3 and test.shape[2] == 4:
            # Cryptomatte packs two (id_hash_as_float32, coverage) pairs per rank image.
            # On GPU, atomic sample-batch ordering can swap equal-weight ties (e.g. 0.5 vs 0.5),
            # where subtracting raw uint32 hash bits reinterpreted as float32 looks huge even though
            # the per-pixel {id: coverage} multiset is bit-identical. Canonicalize equal-weight
            # pairs by uint32 id bits and verify exact bit-identity.
            def _canon_crypto(arr: np.ndarray) -> np.ndarray:
                out = arr.copy()
                id0 = out[..., 0].view(np.uint32)
                w0 = out[..., 1]
                id1 = out[..., 2].view(np.uint32)
                w1 = out[..., 3]
                swap = (w0 == w1) & (id0 > id1)
                if np.any(swap):
                    tmp_id = out[swap, 0].copy()
                    tmp_w = out[swap, 1].copy()
                    out[swap, 0] = out[swap, 2]
                    out[swap, 1] = out[swap, 3]
                    out[swap, 2] = tmp_id
                    out[swap, 3] = tmp_w
                return out

            ref_c = _canon_crypto(ref)
            test_c = _canon_crypto(test)
            assert np.array_equal(ref_c.view(np.uint32), test_c.view(np.uint32)), (
                f"[{backend}] pass {pass_name!r} Cryptomatte mismatch after equal-weight "
                f"tie canonicalization (raw max_abs={m_abs:.6g})"
            )
            print(
                f"  OK [{backend}] {pass_name:<22s} shape={test.shape} "
                f"canonicalized bit-identical (raw max_abs={m_abs:.6g})",
                flush=True,
            )
        else:
            if m_abs == 0.0:
                print(f"  OK [{backend}] {pass_name:<22s} shape={test.shape} max_abs=0.0 (PSNR=inf)", flush=True)
            else:
                peak = max(1.0, float(np.max(np.abs(ref))))
                mse = float(np.mean((test.astype(np.float64) - ref.astype(np.float64)) ** 2))
                psnr_db = float("inf") if mse == 0.0 else 10.0 * math.log10((peak * peak) / mse)
                assert psnr_db > 100.0, (
                    f"[{backend}] pass {pass_name!r} PSNR={psnr_db:.2f} dB <= 100 dB "
                    f"(max_abs={m_abs:.6g})"
                )
                print(
                    f"  OK [{backend}] {pass_name:<22s} shape={test.shape} "
                    f"PSNR={psnr_db:.2f} dB max_abs={m_abs:.6g}",
                    flush=True,
                )


def _run_oidn_cache_worker(backend: str, *, mode: str = "BEVEL") -> int:
    """Render two non-Persistent-Data F12 frames with GPU OIDN and exit cleanly."""
    scene = _build_multipass_scene(
        res_x=128,
        res_y=96,
        samples=8,
        use_denoising=True,
        persistent_data=False,
    )
    _configure_mode(scene, mode, use_denoising=True)
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = 'IMAGE'
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'

    bevel_device_check.enable_device(scene, backend)

    with tempfile.TemporaryDirectory(prefix="bevel_oidn_cache_") as tmpdir:
        for frame_idx in (1, 2):
            scene.frame_set(frame_idx)
            scene.camera.location.x = 0.25 * (frame_idx - 1)
            out_path = Path(tmpdir) / f"frame_{frame_idx}.exr"
            scene.render.filepath = str(out_path)
            bpy.ops.render.render(write_still=True)
            img = M.read_exr_rgb(out_path)
            M.assert_finite_nonblack(img, f"{backend}:{mode}:oidn_frame_{frame_idx}")
    return 0


def _spawn_oidn_worker(
    backend: str,
    *,
    mode: str,
    extra_env: dict[str, str] | None = None,
) -> str:
    cmd = [
        bpy.app.binary_path,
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
        "--worker-oidn-mode",
        mode,
    ]
    env = os.environ.copy()
    env.pop("BEVEL_DISABLE_OIDN_CACHE", None)
    if extra_env:
        env.update(extra_env)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for pat in _RUNTIME_ERROR_PATTERNS:
        assert pat not in combined, (
            f"Runtime error {pat!r} detected in {backend}/{mode} OIDN worker:\n{combined[-2000:]}"
        )
    assert proc.returncode == 0, (
        f"OIDN worker {backend}/{mode} exited with code {proc.returncode} "
        f"(expected clean 0 exit):\n{combined[-2000:]}"
    )
    return combined


def test_oidn_persistent_cache_two_frame_f12(backend: str) -> None:
    print(
        f"[{backend}] 2. Two-frame non-Persistent-Data F12 OIDN GPU cache hit & clean exit",
        flush=True,
    )
    bevel_log = _spawn_oidn_worker(backend, mode="BEVEL")
    assert _OIDN_CACHE_HIT_LOG in bevel_log, (
        f"Expected persistent OIDN cache hit log {_OIDN_CACHE_HIT_LOG!r} on frame 2 "
        f"({backend}/BEVEL); log tail:\n{bevel_log[-2500:]}"
    )
    print(f"  OK [{backend}] BEVEL 2-frame F12 hit persistent OIDN cache & exited cleanly (code 0)", flush=True)

    # Verify env kill-switch cleanly disables cache reuse.
    disabled_log = _spawn_oidn_worker(
        backend, mode="BEVEL", extra_env={"BEVEL_DISABLE_OIDN_CACHE": "1"}
    )
    assert _OIDN_CACHE_HIT_LOG not in disabled_log, (
        f"Unexpected persistent OIDN cache hit with BEVEL_DISABLE_OIDN_CACHE=1 ({backend})"
    )
    print(f"  OK [{backend}] BEVEL_DISABLE_OIDN_CACHE=1 bypassed cache & exited cleanly", flush=True)

    # Verify Stock mode strictly disables persistent OIDN cache.
    stock_log = _spawn_oidn_worker(backend, mode="STOCK")
    assert _OIDN_CACHE_HIT_LOG not in stock_log, (
        f"Unexpected persistent OIDN cache hit in STOCK mode ({backend})"
    )
    print(f"  OK [{backend}] STOCK mode bypassed cache & exited cleanly", flush=True)


def _available_backends(requested: str | None) -> list[str]:
    candidates = [requested.upper()] if requested else ["CPU", "OPTIX", "CUDA"]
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
    parser = argparse.ArgumentParser(description="E2E test suite for BV-PASS-FAST.")
    parser.add_argument(
        "--device",
        default=None,
        choices=["CPU", "OPTIX", "CUDA"],
        help="Run only on a specific backend (default: CPU + available OPTIX/CUDA).",
    )
    parser.add_argument(
        "--worker-oidn-mode",
        default=None,
        choices=["BEVEL", "STOCK"],
        help="Internal child-process mode for two-frame F12 OIDN cache verification.",
    )
    args = parser.parse_args(argv)

    if args.worker_oidn_mode is not None:
        if args.device is None:
            print("--worker-oidn-mode requires --device", file=sys.stderr)
            return 2
        return _run_oidn_cache_worker(args.device, mode=args.worker_oidn_mode)

    backends = _available_backends(args.device)
    if not backends:
        print("BEVEL_PASS_FAST_ERROR: no requested render backend available", file=sys.stderr)
        return 1

    failures: list[str] = []
    for backend in backends:
        tests = [("multipass_parity", test_multipass_parity)]
        if backend in ("OPTIX", "CUDA"):
            tests.append(("oidn_persistent_cache_two_frame_f12", test_oidn_persistent_cache_two_frame_f12))

        for name, fn in tests:
            try:
                fn(backend)
                print(f"BEVEL_PASS_FAST_PASS {backend}:{name}", flush=True)
            except Exception as exc:
                failures.append(f"{backend}:{name}: {exc}")
                print(f"BEVEL_PASS_FAST_FAIL {backend}:{name}: {exc}", flush=True)
                traceback.print_exc()

    if failures:
        print(f"BEVEL_PASS_FAST_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_PASS_FAST_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
