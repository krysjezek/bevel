# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end GPU test suite for BV-WAVEFRONT-SLIM (Phase 5B, feature bit 41).

Verifies zero-stall GPU path compaction (`integrator_compact{_shadow}_states`), warp-shuffle
`__match_any_sync` shader sorting, feature-gated `shadow_isect` SoA compaction, persistent pinned
adaptive-sampling counters, and dirty-flagged `integrator_state` constant-memory uploads across
both OPTIX and CUDA:

1. Opaque multi-shader scene:
   - Verifies `shadow_isect` SoA compaction log (`96 -> 8 B/state`, `saved 88 B/state`) and zero
     CUDA/OptiX illegal-address errors.
   - Verifies Stock parity (both fixed-sample and adaptive-sampling renders, plus persistent-data
     second render exercising dirty-flagged `integrator_state` upload skip).
   - Verifies dynamic reallocation when toggling from opaque (`transparent_shadows=False`) to
     transparent (`transparent_shadows=True`) within the same persistent-data session.
2. Transparent & glass scene:
   - Verifies full 96 B/state `shadow_isect` allocation (no compaction log), zero illegal-address
     errors, and Stock parity.
3. Shadow-linking scene (opaque):
   - Verifies `shadow_isect` SoA compaction log (`96 -> 32 B/state`, `saved 64 B/state`), zero
     illegal-address errors, functional shadow-linking behavior, and Stock parity.

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_wavefront_slim.py -- \
        [--device OPTIX|CUDA]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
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

_GPU_ERROR_PATTERNS: tuple[str, ...] = (
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_MISALIGNED_ADDRESS",
    "CUDA_ERROR_INVALID_VALUE",
    "Illegal address in CUDA queue",
    "OptiX error",
)


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _assert_parity(
    test: np.ndarray,
    ref: np.ndarray,
    label: str,
    *,
    min_psnr: float = 90.0,
    max_signed_luma_pct: float = 0.05,
) -> None:
    M.assert_finite_nonblack(ref, f"{label} (ref)")
    M.assert_finite_nonblack(test, f"{label} (test)")
    peak = max(1.0, float(np.max(np.abs(ref[..., :3]))))
    p = M.psnr(test, ref, peak=peak)
    m_abs = M.max_abs(test, ref)
    luma_pct = _mean_signed_luma_pct(test, ref)
    msg = (
        f"{label}: PSNR={p:.2f} dB (min {min_psnr:.1f}), max_abs={m_abs:.6g}, "
        f"mean_signed_luma={luma_pct:+.5f}% (max {max_signed_luma_pct:.4f}%)"
    )
    assert abs(luma_pct) < max_signed_luma_pct, f"FAIL {msg}"
    assert p >= min_psnr, f"FAIL {msg}"
    print(f"  OK {msg}", flush=True)


def _reset_scene(
    *,
    res_x: int = 96,
    res_y: int = 96,
    samples: int = 24,
    adaptive: bool = False,
    persistent_data: bool = False,
) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.use_persistent_data = persistent_data

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = adaptive
    if adaptive:
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.adaptive_min_samples = 8
    scene.cycles.use_denoising = False
    scene.cycles.use_guiding = False
    # Disable Light Tree so Stock and Bevel use the same light distribution on <= 2-emitter scenes
    # (isolates BV-WAVEFRONT-SLIM from Phase 5A BV-LIGHT-RAY-FAST Light Tree auto-bypass).
    scene.cycles.use_light_tree = False
    scene.cycles.seed = 0
    scene.cycles.sample_clamp_direct = 10.0
    scene.cycles.sample_clamp_indirect = 5.0
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True
    scene.cycles.blur_glossy = 0.0
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.volume_bounces = 0
    scene.cycles.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.05, 0.06, 0.08, 1.0)
        bg.inputs[1].default_value = 0.3
    scene.world = world
    return scene


def _configure_mode(scene: bpy.types.Scene, mode: str) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = False
    if mode == 'BEVEL':
        for prop_name in _ISOLATE_OFF_PROPS:
            if hasattr(c, prop_name):
                setattr(c, prop_name, False)
        for slim_prop in ("bevel_wavefront_slim", "bevel_compact_async"):
            if hasattr(c, slim_prop):
                setattr(c, slim_prop, True)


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


def _make_transparent_shadow_mat(
    name: str,
    tint=(0.65, 0.85, 0.55, 1.0),
    fac: float = 0.55,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    mix.inputs['Fac'].default_value = fac
    diff = nt.nodes.new('ShaderNodeBsdfDiffuse')
    diff.inputs['Color'].default_value = (0.3, 0.5, 0.25, 1.0)
    transp = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp.inputs['Color'].default_value = tint
    nt.links.new(diff.outputs['BSDF'], mix.inputs[1])
    nt.links.new(transp.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _make_glass_mat(
    name: str,
    color=(0.88, 0.95, 1.0, 1.0),
    roughness: float = 0.04,
    ior: float = 1.45,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    glass = nt.nodes.new('ShaderNodeBsdfGlass')
    glass.inputs['Color'].default_value = color
    glass.inputs['Roughness'].default_value = roughness
    glass.inputs['IOR'].default_value = ior
    nt.links.new(glass.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _add_sun_light(
    scene: bpy.types.Scene,
    name: str,
    *,
    energy: float = 4.0,
    rotation_euler=(math.radians(40.0), math.radians(-18.0), math.radians(24.0)),
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type='SUN')
    ld.energy = energy
    ld.angle = math.radians(1.5)
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.rotation_euler = rotation_euler
    return lo


def _add_area_light(
    scene: bpy.types.Scene,
    name: str,
    location,
    rotation_euler,
    *,
    energy: float = 200.0,
    size: float = 2.0,
    color=(0.95, 0.96, 1.0),
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = energy
    ld.size = size
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = location
    lo.rotation_euler = rotation_euler
    return lo


def _build_opaque_scene(
    *,
    res: int = 96,
    samples: int = 24,
    adaptive: bool = False,
    persistent_data: bool = False,
) -> bpy.types.Scene:
    """Opaque multi-shader scene exercising warp-shuffle shader sort, async path compaction,
    and 96 -> 8 B/state shadow_isect SoA compaction."""
    scene = _reset_scene(
        res_x=res,
        res_y=res,
        samples=samples,
        adaptive=adaptive,
        persistent_data=persistent_data,
    )
    _add_camera(scene, (0.0, -7.8, 3.8), (math.radians(65.0), 0.0, 0.0))

    mat_floor = _make_principled_mat("Floor", (0.70, 0.68, 0.64, 1.0), roughness=0.6)
    _add_plane(scene, "Floor", 22.0, (0.0, 0.0, 0.0), mat_floor)

    palette = [
        ((0.82, 0.25, 0.20, 1.0), 0.55, 0.0),
        ((0.22, 0.65, 0.30, 1.0), 0.35, 0.1),
        ((0.20, 0.42, 0.80, 1.0), 0.20, 0.5),
        ((0.85, 0.72, 0.22, 1.0), 0.15, 0.85),
        ((0.68, 0.32, 0.75, 1.0), 0.40, 0.2),
        ((0.88, 0.88, 0.90, 1.0), 0.08, 0.95),
        ((0.35, 0.75, 0.78, 1.0), 0.50, 0.0),
        ((0.78, 0.48, 0.26, 1.0), 0.30, 0.4),
    ]
    for idx, (col, rough, metal) in enumerate(palette):
        mat = _make_principled_mat(f"OpaqueMat_{idx}", col, roughness=rough, metallic=metal)
        gx = (idx % 4) - 1.5
        gy = (idx // 4) - 0.5
        _add_box(scene, f"OpaqueBox_{idx}", 0.75, 0.75, 0.8 + 0.12 * idx, (gx * 1.35, gy * 1.5, 0.4 + 0.06 * idx), mat)

    _add_sun_light(scene, "Sun", energy=4.5)
    _add_area_light(
        scene,
        "AreaFill",
        (-2.6, -2.8, 4.4),
        (math.radians(30.0), math.radians(-24.0), 0.0),
        energy=220.0,
        size=2.0,
    )
    return scene


def _build_transparent_glass_scene(*, res: int = 80, samples: int = 24) -> bpy.types.Scene:
    """Scene with transparent shadow blocker + refractive glass slab requiring all 96 B/state
    of `shadow_isect`."""
    scene = _reset_scene(res_x=res, res_y=res, samples=samples, adaptive=False)
    _add_camera(scene, (0.0, -7.2, 3.6), (math.radians(65.0), 0.0, 0.0))

    mat_floor = _make_principled_mat("Floor", (0.72, 0.70, 0.66, 1.0), roughness=0.55)
    mat_opaque = _make_principled_mat("OpaqueTarget", (0.80, 0.35, 0.25, 1.0), roughness=0.35)
    mat_transp = _make_transparent_shadow_mat("TranspPane", tint=(0.55, 0.90, 0.60, 1.0), fac=0.6)
    mat_glass = _make_glass_mat("GlassSlab", color=(0.86, 0.94, 1.0, 1.0), roughness=0.05)

    _add_plane(scene, "Floor", 20.0, (0.0, 0.0, 0.0), mat_floor)
    _add_box(scene, "TranspPane", 1.3, 0.12, 1.5, (-1.2, -0.5, 0.85), mat_transp)
    _add_box(scene, "GlassSlab", 1.2, 0.18, 1.4, (0.9, -0.4, 0.80), mat_glass)
    _add_box(scene, "OpaqueTarget", 1.0, 1.0, 0.9, (0.0, 1.4, 0.45), mat_opaque)

    _add_sun_light(scene, "Sun", energy=4.2)
    _add_area_light(
        scene,
        "AreaKey",
        (2.2, -2.5, 4.2),
        (math.radians(28.0), math.radians(22.0), 0.0),
        energy=220.0,
        size=1.8,
    )
    return scene


def _build_shadow_linking_scene(*, res: int = 80, samples: int = 24) -> bpy.types.Scene:
    """Opaque scene with shadow linking (`KERNEL_FEATURE_SHADOW_LINKING`), requiring slot 0 +
    slot 3 `.object`/`.prim` (32 B/state, saving 64 B/state)."""
    scene = _reset_scene(res_x=res, res_y=res, samples=samples, adaptive=False)
    _add_camera(scene, (0.0, -7.2, 3.6), (math.radians(65.0), 0.0, 0.0))

    mat_floor = _make_principled_mat("Floor", (0.74, 0.72, 0.68, 1.0), roughness=0.6)
    mat_left = _make_principled_mat("ShadowCaster", (0.78, 0.28, 0.24, 1.0), roughness=0.45)
    mat_right = _make_principled_mat("ShadowExcluded", (0.24, 0.46, 0.82, 1.0), roughness=0.45)

    _add_plane(scene, "Floor", 20.0, (0.0, 0.0, 0.0), mat_floor)
    caster = _add_box(scene, "ShadowCaster", 1.1, 1.1, 1.4, (-1.6, 0.0, 0.7), mat_left)
    excluded = _add_box(scene, "ShadowExcluded", 1.1, 1.1, 1.4, (1.6, 0.0, 0.7), mat_right)

    key = _add_area_light(
        scene,
        "ShadowLinkedKey",
        (0.0, -2.0, 4.6),
        (math.radians(24.0), 0.0, 0.0),
        energy=360.0,
        size=0.8,
    )
    assert hasattr(key, "light_linking"), "Expected Object.light_linking on light"
    blocker_col = bpy.data.collections.new("ShadowBlockers")
    scene.collection.children.link(blocker_col)
    blocker_col.objects.link(caster)
    # Only `caster` is included in `blocker_collection`; `excluded` does not cast shadows for `key`.
    key.light_linking.blocker_collection = blocker_col
    _ = excluded
    return scene


def _render_rgb(scene: bpy.types.Scene, backend: str) -> np.ndarray:
    bevel_device_check.enable_device(scene, backend)
    with tempfile.TemporaryDirectory(prefix="bevel_wf_") as tmpdir:
        out_path = Path(tmpdir) / "render.exr"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        return M.read_exr_rgb(out_path)


def _run_logged_worker(backend: str, worker_scene: str) -> str:
    """Spawn a child Blender process with `--debug-cycles --log-level info` to inspect exact
    `LOG_INFO` output and verify zero CUDA/OptiX runtime errors."""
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
        "--worker-scene",
        worker_scene,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for pat in _GPU_ERROR_PATTERNS:
        assert pat not in combined, (
            f"GPU runtime error {pat!r} detected in {backend}/{worker_scene}:\n{combined[-2000:]}"
        )
    assert proc.returncode == 0, (
        f"Worker {backend}/{worker_scene} failed with exit code {proc.returncode}:\n"
        f"{combined[-2000:]}"
    )
    return combined


def test_opaque_compaction_and_parity(backend: str) -> None:
    print(
        f"[{backend}] 1. Opaque scene: shadow_isect 96->8 B/state compaction, "
        f"adaptive counter, persistent upload skip & Stock parity",
        flush=True,
    )

    # 1a. Verify shadow_isect compaction log (96 -> 8 B/state) & zero GPU errors.
    log_text = _run_logged_worker(backend, "opaque")
    m = re.search(
        r"Bevel Wavefront Slim: shadow_isect compacted 96 -> 8 B/state \(saved 88 B/state",
        log_text,
    )
    assert m is not None, (
        f"Expected opaque shadow_isect compaction log (96 -> 8 B/state) on {backend}; "
        f"log tail:\n{log_text[-2000:]}"
    )
    print(f"  OK log verified: {m.group(0)}", flush=True)

    # 1b. Fixed-sample Stock vs Bevel parity + persistent-data 2nd render (dirty-flag skip).
    scene = _build_opaque_scene(res=96, samples=24, adaptive=False, persistent_data=True)
    _configure_mode(scene, 'STOCK')
    ref_fixed = _render_rgb(scene, backend)

    _configure_mode(scene, 'BEVEL')
    test_fixed_1 = _render_rgb(scene, backend)
    test_fixed_2 = _render_rgb(scene, backend)

    _assert_parity(test_fixed_1, ref_fixed, f"{backend}/opaque_fixed_render1")
    _assert_parity(test_fixed_2, ref_fixed, f"{backend}/opaque_fixed_render2_persistent")

    # 1c. Dynamic opaque -> transparent toggle in the same persistent session:
    #     must reallocate shadow_isect cleanly without illegal address!
    mat_transp = _make_transparent_shadow_mat("DynamicTranspToggle")
    _add_box(scene, "DynamicTranspBox", 1.1, 0.14, 1.3, (0.0, -1.6, 0.75), mat_transp)
    test_after_toggle = _render_rgb(scene, backend)
    _configure_mode(scene, 'STOCK')
    ref_after_toggle = _render_rgb(scene, backend)
    _assert_parity(test_after_toggle, ref_after_toggle, f"{backend}/opaque_to_transp_dynamic_realloc")

    # 1d. Adaptive sampling (exercises persistent pinned adaptive_sampling_num_active_pixels_).
    scene_as = _build_opaque_scene(res=96, samples=32, adaptive=True, persistent_data=False)
    _configure_mode(scene_as, 'STOCK')
    ref_as = _render_rgb(scene_as, backend)
    _configure_mode(scene_as, 'BEVEL')
    test_as = _render_rgb(scene_as, backend)
    _assert_parity(test_as, ref_as, f"{backend}/opaque_adaptive_sampling", min_psnr=85.0)


def test_transparent_and_glass_parity(backend: str) -> None:
    print(
        f"[{backend}] 2. Transparent & glass scene: full 96 B/state shadow_isect & Stock parity",
        flush=True,
    )

    log_text = _run_logged_worker(backend, "transparent")
    assert "Bevel Wavefront Slim: shadow_isect compacted" not in log_text, (
        f"Unexpected shadow_isect compaction on transparent/glass scene ({backend})"
    )
    print("  OK log verified: full 96 B/state retained on transparent/glass scene", flush=True)

    scene = _build_transparent_glass_scene(res=80, samples=24)
    _configure_mode(scene, 'STOCK')
    ref = _render_rgb(scene, backend)

    _configure_mode(scene, 'BEVEL')
    test = _render_rgb(scene, backend)

    _assert_parity(test, ref, f"{backend}/transparent_glass")


def test_shadow_linking_compaction_and_parity(backend: str) -> None:
    print(
        f"[{backend}] 3. Shadow-linking scene: shadow_isect 96->32 B/state compaction & Stock parity",
        flush=True,
    )

    log_text = _run_logged_worker(backend, "shadow_linking")
    m = re.search(
        r"Bevel Wavefront Slim: shadow_isect compacted 96 -> 32 B/state \(saved 64 B/state",
        log_text,
    )
    assert m is not None, (
        f"Expected shadow-linking shadow_isect compaction log (96 -> 32 B/state) on {backend}; "
        f"log tail:\n{log_text[-2000:]}"
    )
    print(f"  OK log verified: {m.group(0)}", flush=True)

    scene = _build_shadow_linking_scene(res=80, samples=24)
    _configure_mode(scene, 'STOCK')
    ref = _render_rgb(scene, backend)

    _configure_mode(scene, 'BEVEL')
    test = _render_rgb(scene, backend)

    _assert_parity(test, ref, f"{backend}/shadow_linking")


def _run_worker_scene(backend: str, worker_scene: str) -> int:
    if worker_scene == "opaque":
        scene = _build_opaque_scene(res=64, samples=16, adaptive=True, persistent_data=False)
    elif worker_scene == "transparent":
        scene = _build_transparent_glass_scene(res=64, samples=16)
    elif worker_scene == "shadow_linking":
        scene = _build_shadow_linking_scene(res=64, samples=16)
    else:
        raise ValueError(f"Unknown --worker-scene {worker_scene!r}")

    _configure_mode(scene, 'BEVEL')
    img = _render_rgb(scene, backend)
    M.assert_finite_nonblack(img, f"worker:{backend}/{worker_scene}")
    return 0


def _available_gpu_backends(requested: str | None) -> list[str]:
    candidates = [requested.upper()] if requested else ["OPTIX", "CUDA"]
    scene = _reset_scene(res_x=16, res_y=16, samples=1)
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
    parser = argparse.ArgumentParser(description="E2E GPU test for BV-WAVEFRONT-SLIM.")
    parser.add_argument(
        "--device",
        default=None,
        choices=["OPTIX", "CUDA"],
        help="Run only on a specific GPU backend (default: both OPTIX and CUDA).",
    )
    parser.add_argument(
        "--worker-scene",
        default=None,
        choices=["opaque", "transparent", "shadow_linking"],
        help="Internal child-process mode for capturing Cycles LOG_INFO.",
    )
    args = parser.parse_args(argv)

    if args.worker_scene is not None:
        if args.device is None:
            print("--worker-scene requires --device", file=sys.stderr)
            return 2
        return _run_worker_scene(args.device, args.worker_scene)

    backends = _available_gpu_backends(args.device)
    if not backends:
        print(
            "BEVEL_WAVEFRONT_SLIM_ERROR: no OPTIX or CUDA GPU backend available",
            file=sys.stderr,
        )
        return 1

    tests = [
        ("opaque_compaction_and_parity", test_opaque_compaction_and_parity),
        ("transparent_and_glass_parity", test_transparent_and_glass_parity),
        ("shadow_linking_compaction_and_parity", test_shadow_linking_compaction_and_parity),
    ]

    failures: list[str] = []
    for backend in backends:
        for name, fn in tests:
            try:
                fn(backend)
                print(f"BEVEL_WAVEFRONT_SLIM_PASS {backend}:{name}", flush=True)
            except Exception as exc:
                failures.append(f"{backend}:{name}: {exc}")
                print(f"BEVEL_WAVEFRONT_SLIM_FAIL {backend}:{name}: {exc}", flush=True)
                traceback.print_exc()

    if failures:
        print(f"BEVEL_WAVEFRONT_SLIM_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_WAVEFRONT_SLIM_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
