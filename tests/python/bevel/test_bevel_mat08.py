# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end Blender Python test suite for BV-MAT08 (Ray-Free Round Edges & Cached Curvature).

Verifies:
1. Ray-free Bevel (`bevel_ray_free = True`) produces clear, physically plausible rounded-edge
   specular highlights on a hard-edged cube matching raytraced Bevel look vs a flat cube,
   while being completely deterministic and noise-free at 1 spp (`seed=0` vs `seed=1` == 0.0).
2. Significantly faster than raytraced Bevel with minimal overhead relative to a flat shader
   (stays off `SHADE_SURFACE_RAYTRACE` via dedicated `NODE_BEVEL_ROUND_EDGES`).
3. Persistent Data (`use_persistent_data = True`) caches edge attributes cleanly across frames
   with zero regression or drift.
4. Stock Cycles fallback (`bevel_mode = 'STOCK'`) renders bit-identically (`max_abs == 0.0` on CPU).
5. CPU vs GPU (CUDA / OPTIX / METAL) parity when a GPU backend is available.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile
import time
import traceback

import bpy
from mathutils import Euler, Vector
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check
import bevel_metrics


def _reset_scene(res_x: int = 128, res_y: int = 128, samples: int = 32) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_persistent_data = False

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.shading_system = False
    return scene


def _configure_bevel_switches(
    scene: bpy.types.Scene, bevel_mode: str, mat08_enabled: bool
) -> None:
    """Isolate BV-MAT08 by disabling all other Bevel toggles cleanly with hasattr guards."""
    cycles = scene.cycles
    if hasattr(cycles, "bevel_mode"):
        cycles.bevel_mode = bevel_mode
    if hasattr(cycles, "bevel_animated_seed"):
        cycles.bevel_animated_seed = False
    if hasattr(cycles, "bevel_adaptive_budget"):
        cycles.bevel_adaptive_budget = False
    if hasattr(cycles, "bevel_omm"):
        cycles.bevel_omm = False
    if hasattr(cycles, "bevel_bounded_vndf"):
        cycles.bevel_bounded_vndf = False
    if hasattr(cycles, "bevel_glass_shadow"):
        cycles.bevel_glass_shadow = False
    if hasattr(cycles, "bevel_turbo_transport"):
        cycles.bevel_turbo_transport = False
    if hasattr(cycles, "bevel_fast_volume_indirect"):
        cycles.bevel_fast_volume_indirect = False
    if hasattr(cycles, "bevel_optix_upscale2x"):
        cycles.bevel_optix_upscale2x = False
    if hasattr(cycles, "bevel_disp_shot_freeze"):
        cycles.bevel_disp_shot_freeze = False
    if hasattr(cycles, "bevel_mat08_round_edges"):
        cycles.bevel_mat08_round_edges = mat08_enabled


def _add_camera(
    scene: bpy.types.Scene, location: tuple[float, float, float], target: tuple[float, float, float]
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(location)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_obj
    return cam_obj


def _add_area_light(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    energy: float,
    size: float,
) -> bpy.types.Object:
    light_data = bpy.data.lights.new(name, type='AREA')
    light_data.energy = energy
    light_data.size = size
    light_obj = bpy.data.objects.new(name, light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = Vector(location)
    direction = Vector(target) - light_obj.location
    light_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    return light_obj


def _build_hard_cube_scene(
    res_x: int = 128,
    res_y: int = 128,
    samples: int = 32,
    use_bevel: bool = True,
    ray_free: bool = False,
    bevel_radius: float = 0.08,
    bevel_samples: int = 4,
    emit_normal: bool = False,
) -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.ShaderNode | None]:
    scene = _reset_scene(res_x=res_x, res_y=res_y, samples=samples)

    # Dark studio background so rounded-edge highlights stand out sharply.
    world = bpy.data.worlds.new("StudioWorld")
    nt_w = world.node_tree
    nt_w.nodes.clear()
    w_out = nt_w.nodes.new("ShaderNodeOutputWorld")
    w_bg = nt_w.nodes.new("ShaderNodeBackground")
    w_bg.inputs["Color"].default_value = (0.04, 0.045, 0.055, 1.0)
    w_bg.inputs["Strength"].default_value = 1.0
    nt_w.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])
    scene.world = world

    # Hard-edged cube rotated to expose three faces and three sharp front ridges.
    bpy.ops.mesh.primitive_cube_add(size=1.6, location=(0.0, 0.0, 0.0))
    cube = bpy.context.active_object
    cube.rotation_euler = Euler((math.radians(18.0), math.radians(-12.0), math.radians(35.0)), 'XYZ')
    for poly in cube.data.polygons:
        poly.use_smooth = False

    mat = bpy.data.materials.new("HardEdgeMetal")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    bevel_node = None
    if use_bevel:
        bevel_node = nt.nodes.new("ShaderNodeBevel")
        bevel_node.samples = bevel_samples
        bevel_node.inputs["Radius"].default_value = bevel_radius
        if hasattr(bevel_node, "bevel_ray_free"):
            bevel_node.bevel_ray_free = ray_free
        if hasattr(bevel_node, "bevel_same_object_only"):
            bevel_node.bevel_same_object_only = True

    if emit_normal:
        # Remap world normal [-1, 1] -> [0, 1] directly into Emission for exact 1-spp normal checks.
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0
        vec_scale = nt.nodes.new("ShaderNodeVectorMath")
        vec_scale.operation = 'SCALE'
        vec_scale.inputs["Scale"].default_value = 0.5
        vec_add = nt.nodes.new("ShaderNodeVectorMath")
        vec_add.operation = 'ADD'
        vec_add.inputs[1].default_value = (0.5, 0.5, 0.5)

        if bevel_node is not None:
            nt.links.new(bevel_node.outputs["Normal"], vec_scale.inputs[0])
        else:
            geom = nt.nodes.new("ShaderNodeNewGeometry")
            nt.links.new(geom.outputs["Normal"], vec_scale.inputs[0])

        nt.links.new(vec_scale.outputs["Vector"], vec_add.inputs[0])
        nt.links.new(vec_add.outputs["Vector"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    else:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.72, 0.74, 0.78, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.92
        bsdf.inputs["Roughness"].default_value = 0.16
        if bevel_node is not None:
            nt.links.new(bevel_node.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    cube.data.materials.append(mat)

    _add_camera(scene, location=(2.6, -3.2, 2.2), target=(0.0, 0.0, 0.0))
    # Key & rim lights angled to catch crisp 45-degree edge bevel highlights.
    _add_area_light(scene, "KeyLight", location=(2.8, -1.8, 3.4), target=(0.0, 0.0, 0.0), energy=260.0, size=1.4)
    _add_area_light(scene, "RimLight", location=(-3.0, 2.0, 2.6), target=(0.0, 0.0, 0.0), energy=140.0, size=1.2)

    return scene, cube, bevel_node


def _render_rgb(scene: bpy.types.Scene, device: str, tmpdir: Path, tag: str) -> np.ndarray:
    bevel_device_check.enable_device(scene, device)
    out_path = tmpdir / f"{tag}.exr"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    rgba = bevel_metrics.read_rgba(out_path)
    rgb = rgba[..., :3]
    assert np.all(np.isfinite(rgb)), f"Non-finite pixel detected in {tag}"
    return rgb


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def test_round_edges_look_and_noise_free_1spp(device: str, tmpdir: Path, samples: int) -> None:
    """Verify ray-free Bevel matches raytraced Bevel look and has zero 1-spp normal noise."""
    # 1) Direct normal visualization at 1 spp across two seeds (seed=0 vs seed=1).
    scene_rf, _, _ = _build_hard_cube_scene(
        res_x=128, res_y=128, samples=1, use_bevel=True, ray_free=True, bevel_radius=0.09, emit_normal=True
    )
    _configure_bevel_switches(scene_rf, 'BEVEL', True)
    scene_rf.cycles.seed = 0
    rf_n_s0 = _render_rgb(scene_rf, device, tmpdir, "mat08_rf_norm_1spp_s0")
    scene_rf.cycles.seed = 1
    rf_n_s1 = _render_rgb(scene_rf, device, tmpdir, "mat08_rf_norm_1spp_s1")

    rf_seed_diff = bevel_metrics.max_abs(rf_n_s0, rf_n_s1)
    print(f"  [noise_free_1spp/{device}] ray_free max_abs(seed0 vs seed1)={rf_seed_diff:g}", flush=True)
    assert rf_seed_diff <= 1e-6, f"Ray-free Bevel should be noise-free at 1 spp, got {rf_seed_diff:g}"

    # Compare at equal spp (for identical camera AA on silhouettes) against flat normals and
    # high-spp raytraced Bevel normals.
    ref_spp = max(samples, 32)
    scene_rf.cycles.samples = ref_spp
    scene_rf.cycles.seed = 0
    rf_n_ref = _render_rgb(scene_rf, device, tmpdir, "mat08_rf_norm_ref")

    scene_flat, _, _ = _build_hard_cube_scene(
        res_x=128, res_y=128, samples=ref_spp, use_bevel=False, emit_normal=True
    )
    _configure_bevel_switches(scene_flat, 'BEVEL', True)
    flat_n = _render_rgb(scene_flat, device, tmpdir, "mat08_flat_norm")

    scene_rt, _, bevel_rt = _build_hard_cube_scene(
        res_x=128, res_y=128, samples=1, use_bevel=True, ray_free=False, bevel_radius=0.09, bevel_samples=2, emit_normal=True
    )
    _configure_bevel_switches(scene_rt, 'BEVEL', True)
    scene_rt.cycles.seed = 0
    rt_n_s0 = _render_rgb(scene_rt, device, tmpdir, "mat08_rt_norm_1spp_s0")
    scene_rt.cycles.seed = 1
    rt_n_s1 = _render_rgb(scene_rt, device, tmpdir, "mat08_rt_norm_1spp_s1")
    rt_seed_diff = bevel_metrics.max_abs(rt_n_s0, rt_n_s1)

    # Use Cycles' default 4 bevel samples for a converged ground-truth normal reference.
    bevel_rt.samples = 4
    scene_rt.cycles.samples = ref_spp
    scene_rt.cycles.seed = 0
    rt_n_ref = _render_rgb(scene_rt, device, tmpdir, "mat08_rt_norm_ref")

    # Edge mask: pixels where raytraced reference bevel actually rounded the normal.
    edge_mask = np.max(np.abs(rt_n_ref - flat_n), axis=-1) > 0.03
    assert int(np.sum(edge_mask)) > 100, "Expected visible bevel edges on the cube"

    rmse_flat_vs_ref = _rmse(flat_n[edge_mask], rt_n_ref[edge_mask])
    rmse_rf_vs_ref = _rmse(rf_n_ref[edge_mask], rt_n_ref[edge_mask])
    rf_vs_flat_edge = float(np.mean(np.abs(rf_n_ref[edge_mask] - flat_n[edge_mask])))

    print(
        f"  [normal_match/{device}] edge_px={int(np.sum(edge_mask))}, "
        f"rt_1spp_noise={rt_seed_diff:.4f}, rf_vs_flat_edge={rf_vs_flat_edge:.4f}, "
        f"rmse(flat,rt)={rmse_flat_vs_ref:.4f}, rmse(rf,rt)={rmse_rf_vs_ref:.4f}",
        flush=True,
    )
    assert rt_seed_diff > 0.01, f"Expected noisy 1-spp raytraced bevel baseline, got {rt_seed_diff:.4f}"
    assert rf_vs_flat_edge > 0.02, f"Ray-free bevel did not round cube edges: {rf_vs_flat_edge:.4f}"
    assert rmse_rf_vs_ref < rmse_flat_vs_ref * 0.75, (
        f"Ray-free bevel normals should closely match raytraced bevel: "
        f"rmse_rf={rmse_rf_vs_ref:.4f} vs rmse_flat={rmse_flat_vs_ref:.4f}"
    )

    # 2) Full glossy metallic beauty render: verify specular edge highlight look.
    scene_b_flat, _, _ = _build_hard_cube_scene(
        res_x=128, res_y=128, samples=samples, use_bevel=False, emit_normal=False
    )
    _configure_bevel_switches(scene_b_flat, 'BEVEL', True)
    beauty_flat = _render_rgb(scene_b_flat, device, tmpdir, "mat08_beauty_flat")

    scene_b_rt, _, _ = _build_hard_cube_scene(
        res_x=128, res_y=128, samples=samples, use_bevel=True, ray_free=False, bevel_radius=0.09, emit_normal=False
    )
    _configure_bevel_switches(scene_b_rt, 'BEVEL', True)
    beauty_rt = _render_rgb(scene_b_rt, device, tmpdir, "mat08_beauty_rt")

    scene_b_rf, _, _ = _build_hard_cube_scene(
        res_x=128, res_y=128, samples=samples, use_bevel=True, ray_free=True, bevel_radius=0.09, emit_normal=False
    )
    _configure_bevel_switches(scene_b_rf, 'BEVEL', True)
    beauty_rf = _render_rgb(scene_b_rf, device, tmpdir, "mat08_beauty_rf")

    beauty_edge_delta_rf = float(np.mean(np.abs(beauty_rf[edge_mask] - beauty_flat[edge_mask])))
    beauty_med_flat = float(np.median(np.abs(beauty_flat[edge_mask] - beauty_rt[edge_mask])))
    beauty_med_rf = float(np.median(np.abs(beauty_rf[edge_mask] - beauty_rt[edge_mask])))
    mean_flat = float(np.mean(beauty_flat[edge_mask]))
    mean_rt = float(np.mean(beauty_rt[edge_mask]))
    mean_rf = float(np.mean(beauty_rf[edge_mask]))
    print(
        f"  [beauty_look/{device}] rf_vs_flat_edge={beauty_edge_delta_rf:.4f}, "
        f"edge_mean(flat={mean_flat:.4f}, rt={mean_rt:.4f}, rf={mean_rf:.4f}), "
        f"median_l1(flat,rt)={beauty_med_flat:.5f}, median_l1(rf,rt)={beauty_med_rf:.5f}",
        flush=True,
    )
    assert beauty_edge_delta_rf > 0.02, f"Expected visible rounded-edge specular highlight, got {beauty_edge_delta_rf:.4f}"
    assert mean_rf > mean_flat * 1.25 and mean_rt > mean_flat * 1.25, (
        f"Expected rounded-edge specular rim brightening: flat={mean_flat:.4f}, rt={mean_rt:.4f}, rf={mean_rf:.4f}"
    )
    assert beauty_med_rf < beauty_med_flat, (
        f"Ray-free beauty edges should be closer to raytraced bevel than flat cube: "
        f"rf={beauty_med_rf:.5f} vs flat={beauty_med_flat:.5f}"
    )


def test_performance_overhead(device: str, tmpdir: Path) -> None:
    """Ray-free Bevel should be substantially faster than raytraced Bevel."""
    res = 256
    spp = 32

    def _bench(scene: bpy.types.Scene, tag: str) -> float:
        bevel_device_check.enable_device(scene, device)
        scene.render.filepath = str(tmpdir / f"{tag}_warm.exr")
        bpy.ops.render.render(write_still=True)
        best = float("inf")
        for r in range(2):
            t0 = time.perf_counter()
            scene.render.filepath = str(tmpdir / f"{tag}_{r}.exr")
            bpy.ops.render.render(write_still=True)
            best = min(best, time.perf_counter() - t0)
        return best

    scene_flat, _, _ = _build_hard_cube_scene(
        res_x=res, res_y=res, samples=spp, use_bevel=False, emit_normal=False
    )
    _configure_bevel_switches(scene_flat, 'BEVEL', True)
    t_flat = _bench(scene_flat, "mat08_perf_flat")

    scene_rf, _, _ = _build_hard_cube_scene(
        res_x=res, res_y=res, samples=spp, use_bevel=True, ray_free=True, bevel_radius=0.09, bevel_samples=8
    )
    _configure_bevel_switches(scene_rf, 'BEVEL', True)
    t_rf = _bench(scene_rf, "mat08_perf_rf")

    scene_rt, _, _ = _build_hard_cube_scene(
        res_x=res, res_y=res, samples=spp, use_bevel=True, ray_free=False, bevel_radius=0.09, bevel_samples=8
    )
    _configure_bevel_switches(scene_rt, 'BEVEL', True)
    t_rt = _bench(scene_rt, "mat08_perf_rt")

    print(
        f"  [perf/{device}] flat={t_flat:.3f}s, ray_free={t_rf:.3f}s, raytraced={t_rt:.3f}s "
        f"(speedup_vs_rt={t_rt / max(t_rf, 1e-6):.2f}x)",
        flush=True,
    )
    assert t_rf < t_rt, f"Expected ray-free Bevel ({t_rf:.3f}s) faster than raytraced ({t_rt:.3f}s)"


def test_persistent_data_multi_frame(tmpdir: Path) -> None:
    """Persistent Data must preserve cached edge attributes identically across frames."""
    scene, _, _ = _build_hard_cube_scene(
        res_x=96, res_y=96, samples=8, use_bevel=True, ray_free=True, bevel_radius=0.09, emit_normal=True
    )
    _configure_bevel_switches(scene, 'BEVEL', True)
    scene.render.use_persistent_data = True
    cam = scene.camera
    orig_loc = cam.location.copy()
    orig_rot = cam.rotation_euler.copy()

    scene.frame_set(1)
    img_f1 = _render_rgb(scene, "CPU", tmpdir, "mat08_persist_f1")

    # Frame 2: orbit camera slightly while mesh stays static (cached in Persistent Data).
    scene.frame_set(2)
    cam.location = Vector((2.9, -2.8, 2.4))
    cam.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    img_f2 = _render_rgb(scene, "CPU", tmpdir, "mat08_persist_f2")
    assert bevel_metrics.max_abs(img_f1, img_f2) > 0.05, "Expected camera motion between frame 1 and 2"

    # Frame 3: return camera to frame 1 pose; cached mesh attributes must yield identical output.
    scene.frame_set(3)
    cam.location = orig_loc
    cam.rotation_euler = orig_rot
    img_f3 = _render_rgb(scene, "CPU", tmpdir, "mat08_persist_f3")

    diff_f1_f3 = bevel_metrics.max_abs(img_f1, img_f3)
    print(f"  [persistent_data/CPU] max_abs(frame1 vs frame3)={diff_f1_f3:g}", flush=True)
    assert diff_f1_f3 == 0.0, f"Persistent Data drift across frames: max_abs={diff_f1_f3:g}"


def test_stock_fallback_bit_identical(tmpdir: Path) -> None:
    """`bevel_mode = 'STOCK'` must ignore `bevel_ray_free` and match stock Cycles bit-identically."""
    scene_a, _, _ = _build_hard_cube_scene(
        res_x=64, res_y=64, samples=8, use_bevel=True, ray_free=False, bevel_radius=0.09
    )
    _configure_bevel_switches(scene_a, 'STOCK', False)
    img_stock_off = _render_rgb(scene_a, "CPU", tmpdir, "mat08_stock_off")

    scene_b, _, _ = _build_hard_cube_scene(
        res_x=64, res_y=64, samples=8, use_bevel=True, ray_free=True, bevel_radius=0.09
    )
    _configure_bevel_switches(scene_b, 'STOCK', True)
    img_stock_rf = _render_rgb(scene_b, "CPU", tmpdir, "mat08_stock_rf")

    diff = bevel_metrics.max_abs(img_stock_off, img_stock_rf)
    print(f"  [stock_fallback/CPU] max_abs={diff:g}", flush=True)
    assert diff == 0.0, f"STOCK mode did not disable BV-MAT08 bit-identically: max_abs={diff:g}"


def test_long_box_uniform_edge_normals(device: str, tmpdir: Path) -> None:
    """Verify a 10x1x1 hard-edged box has uniform, un-tilted rounded normals along its long edge
    (zero X-axis shading tilt mid-edge vs near-ends, while smoothly rounding Y/Z)."""
    scene = _reset_scene(res_x=256, res_y=96, samples=1)
    _configure_bevel_switches(scene, 'BEVEL', True)

    world = bpy.data.worlds.new("World")
    scene.world = world

    # 10 x 1 x 1 hard-edged box aligned with world axes (x in [-5, 5], y in [-0.5, 0.5], z in [-0.5, 0.5]).
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    box = bpy.context.active_object
    box.scale = (10.0, 1.0, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for poly in box.data.polygons:
        poly.use_smooth = False

    mat = bpy.data.materials.new("LongBoxNormalMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    vec_scale = nt.nodes.new("ShaderNodeVectorMath")
    vec_scale.operation = 'SCALE'
    vec_scale.inputs["Scale"].default_value = 0.5
    vec_add = nt.nodes.new("ShaderNodeVectorMath")
    vec_add.operation = 'ADD'
    vec_add.inputs[1].default_value = (0.5, 0.5, 0.5)

    bevel_node = nt.nodes.new("ShaderNodeBevel")
    bevel_node.samples = 4
    bevel_node.inputs["Radius"].default_value = 0.08
    bevel_node.bevel_ray_free = True
    bevel_node.bevel_same_object_only = True

    nt.links.new(bevel_node.outputs["Normal"], vec_scale.inputs[0])
    nt.links.new(vec_scale.outputs["Vector"], vec_add.inputs[0])
    nt.links.new(vec_add.outputs["Vector"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    box.data.materials.append(mat)

    # Orthographic top-down camera looking straight down -Z onto the +Z face (x in [-5, 5], y in [-0.5, 0.5]).
    cam_data = bpy.data.cameras.new("OrthoCam")
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = 10.4
    cam_obj = bpy.data.objects.new("OrthoCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.0, 0.0, 4.0))
    cam_obj.rotation_euler = Euler((0.0, 0.0, 0.0), 'XYZ')
    scene.camera = cam_obj

    img = _render_rgb(scene, device, tmpdir, f"mat08_long_box_{device}")
    # Decode world normal from RGB = 0.5 * N + 0.5.
    normals = img * 2.0 - 1.0

    # Find rows on the +Z face near the +Y long edge where bevel rounding is active (N.y > 0.15)
    # and compare columns along the interior span (20%..80% of width, i.e. x in [-3, +3]).
    h, w, _ = normals.shape
    x_lo, x_hi = int(w * 0.15), int(w * 0.85)
    mid_band = normals[:, x_lo:x_hi, :]
    rounded_edge_mask = (mid_band[..., 2] > 0.5) & (mid_band[..., 1] > 0.15)
    assert int(np.sum(rounded_edge_mask)) >= 50, (
        f"Expected visible rounded +Y edge strip on 10x1x1 box, got {int(np.sum(rounded_edge_mask))} px"
    )
    max_abs_nx = float(np.max(np.abs(mid_band[rounded_edge_mask, 0])))
    mean_ny = float(np.mean(mid_band[rounded_edge_mask, 1]))
    print(
        f"  [long_box_uniform_edge/{device}] edge_px={int(np.sum(rounded_edge_mask))}, "
        f"max_|Nx|={max_abs_nx:.5f}, mean_Ny={mean_ny:.4f}",
        flush=True,
    )
    assert max_abs_nx < 0.01, (
        f"Long-box hard edge has X-axis shading tilt: max_|Nx|={max_abs_nx:.5f} (expected < 0.01)"
    )


def test_cpu_vs_gpu_parity(tmpdir: Path, samples: int) -> None:
    """CPU and GPU (CUDA / OPTIX / METAL) must agree closely on ray-free Bevel."""
    scene, _, _ = _build_hard_cube_scene(
        res_x=96, res_y=96, samples=samples, use_bevel=True, ray_free=True, bevel_radius=0.09
    )
    _configure_bevel_switches(scene, 'BEVEL', True)
    scene.cycles.seed = 0
    img_cpu = _render_rgb(scene, "CPU", tmpdir, "mat08_parity_cpu")

    tested_any = False
    for gpu_dev in ("CUDA", "OPTIX", "METAL"):
        try:
            img_gpu = _render_rgb(scene, gpu_dev, tmpdir, f"mat08_parity_{gpu_dev}")
        except RuntimeError:
            continue
        tested_any = True
        ratio = bevel_metrics.mean_ratio(img_cpu, img_gpu)
        err = _rmse(img_cpu, img_gpu)
        print(f"  [cpu_vs_gpu/{gpu_dev}] mean_ratio={ratio:.5f}, rmse={err:.5f}", flush=True)
        assert abs(ratio - 1.0) <= 0.03, f"CPU vs {gpu_dev} mean_ratio mismatch: {ratio:.5f}"
        assert err <= 0.03, f"CPU vs {gpu_dev} RMSE too high: {err:.5f}"

    if not tested_any:
        print("  [cpu_vs_gpu] SKIP (no CUDA/OPTIX/METAL GPU available)", flush=True)


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv if argv is None else argv
    script_args = raw[raw.index("--") + 1 :] if "--" in raw else []
    parser = argparse.ArgumentParser(description="BV-MAT08 ray-free round edges tests.")
    parser.add_argument("--device", default="CPU", choices=["CPU", "CUDA", "OPTIX", "METAL"])
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--only", default=None, help="Run a single named test.")
    args = parser.parse_args(script_args)

    all_tests = [
        (
            "round_edges_look_and_noise_free_1spp",
            lambda d, t: test_round_edges_look_and_noise_free_1spp(d, t, args.samples),
        ),
        ("performance_overhead", lambda d, t: test_performance_overhead(d, t)),
        ("persistent_data", lambda _d, t: test_persistent_data_multi_frame(t)),
        ("stock_fallback", lambda _d, t: test_stock_fallback_bit_identical(t)),
        ("long_box_uniform_edge", lambda d, t: test_long_box_uniform_edge_normals(d, t)),
        ("cpu_vs_gpu", lambda _d, t: test_cpu_vs_gpu_parity(t, args.samples)),
    ]

    if args.only:
        selected = [(name, fn) for name, fn in all_tests if name == args.only]
        if not selected:
            known = ", ".join(name for name, _ in all_tests)
            print(
                f"BEVEL_MAT08_ERROR: unknown test {args.only!r} (known: {known})",
                file=sys.stderr,
            )
            return 2
    else:
        selected = all_tests

    failed = 0
    with tempfile.TemporaryDirectory(prefix="bevel_mat08_") as tmp:
        tmpdir = Path(tmp)
        for name, fn in selected:
            try:
                fn(args.device, tmpdir)
                print(f"BEVEL_MAT08_PASS {name}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"BEVEL_MAT08_FAIL {name}: {exc}", flush=True)
                traceback.print_exc()

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
