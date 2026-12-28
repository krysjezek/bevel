# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end Blender Python test suite for BV-LT04 (Per-Light Multipliers & Linear Shadow Opacity).

Verifies:
1. MIS invariance: mixed Diffuse + Glossy surface under a large area light with
   `bevel_diffuse_mult = 0.0, bevel_glossy_mult = 2.0` matches exact pure-glossy
   2x-energy reference across 4x4 regional means within 1.5% (zero MIS bias).
2. Shadow opacity linearity: `bevel_shadow_opacity` at `0.0, 0.5, 1.0` produces exact
   linear shadow attenuation on BOTH an opaque blocker AND a semi-transparent architectural
   glass slab (including compatibility with Phase 2B `bevel_glass_shadow`).
3. World (Slot 1) multipliers: uniform World with `bevel_camera_mult = 0.0` and
   `bevel_diffuse_mult = 2.0` scales diffuse illumination 2x while zeroing camera rays.
4. Exact Stock Cycles bit-identical fallback (`bevel_mode = 'STOCK'`, CPU `max_abs == 0.0`)
   and CPU vs GPU (CUDA / OPTIX / METAL) parity.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile
import traceback

import bpy
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check


def _reset_scene(
    res_x: int = 64,
    res_y: int = 64,
    samples: int = 32,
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

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.use_guiding = False
    scene.cycles.seed = 0
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True
    scene.cycles.blur_glossy = 0.0
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.shading_system = False
    scene.render.use_compositing = False

    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs[1].default_value = 0.0
    scene.world = world
    return scene


def _configure_bevel_isolated(
    scene: bpy.types.Scene,
    mode: str,
    *,
    glass_shadow: bool = False,
) -> None:
    """Isolate BV-LT04 by turning off unrelated Phase 1 / 2A / 2B / 2C Bevel switches."""
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = False
    if mode == 'BEVEL':
        for prop_name in (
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
            "bevel_turbo_transport",
            "bevel_fast_volume_indirect",
            "bevel_optix_upscale2x",
            "bevel_mat08_round_edges",
        ):
            if hasattr(c, prop_name):
                setattr(c, prop_name, False)
        if hasattr(c, "bevel_glass_shadow"):
            c.bevel_glass_shadow = glass_shadow


def _add_camera(scene: bpy.types.Scene, location, rotation_euler) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = location
    cam_obj.rotation_euler = rotation_euler
    scene.camera = cam_obj
    return cam_obj


def _add_plane(scene: bpy.types.Scene, name: str, size: float, location, mat=None) -> bpy.types.Object:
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


def _add_box(scene: bpy.types.Scene, name: str, sx: float, sy: float, sz: float, location, mat=None) -> bpy.types.Object:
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


def _make_diffuse_mat(name: str, color=(0.8, 0.8, 0.8, 1.0)) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    diff = nt.nodes.new('ShaderNodeBsdfDiffuse')
    diff.inputs['Color'].default_value = color
    nt.links.new(diff.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _make_mixed_diffuse_glossy_mat(
    name: str,
    *,
    include_diffuse: bool = True,
    roughness: float = 0.25,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    mix.inputs['Fac'].default_value = 0.5

    glossy = nt.nodes.new('ShaderNodeBsdfGlossy')
    glossy.inputs['Color'].default_value = (0.85, 0.75, 0.65, 1.0)
    glossy.inputs['Roughness'].default_value = roughness

    diff = nt.nodes.new('ShaderNodeBsdfDiffuse')
    if include_diffuse:
        diff.inputs['Color'].default_value = (0.7, 0.4, 0.3, 1.0)
    else:
        diff.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)

    nt.links.new(diff.outputs['BSDF'], mix.inputs[1])
    nt.links.new(glossy.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _make_arch_glass_mat(
    name: str,
    shadow_tint=(0.82, 0.78, 0.72, 1.0),
) -> bpy.types.Material:
    """Architectural glass material using Light Path Is Shadow Ray -> Transparent BSDF.
    Exercises both stock transparent shadows and Phase 2B `bevel_glass_shadow`."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    lp = nt.nodes.new('ShaderNodeLightPath')
    glass = nt.nodes.new('ShaderNodeBsdfGlass')
    glass.inputs['Color'].default_value = (0.95, 0.95, 0.95, 1.0)
    glass.inputs['Roughness'].default_value = 0.01
    glass.inputs['IOR'].default_value = 1.5
    transp = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp.inputs['Color'].default_value = shadow_tint

    nt.links.new(lp.outputs['Is Shadow Ray'], mix.inputs['Fac'])
    nt.links.new(glass.outputs['BSDF'], mix.inputs[1])
    nt.links.new(transp.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _render_to_array(scene: bpy.types.Scene, backend: str = 'CPU') -> np.ndarray:
    bevel_device_check.enable_device(scene, backend)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = str(Path(tmpdir) / "render.exr")
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(out_path, check_existing=False)
        try:
            w, h = img.size
            arr = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(arr)
            return arr.reshape((h, w, 4))[:, :, :3].copy()
        finally:
            bpy.data.images.remove(img)


def test_mis_invariance(samples: int = 256) -> None:
    """Verify BV-LT04 diffuse=0 / glossy=2 on mixed diffuse+glossy matches pure-glossy 2x ref
    within 1.5% across 4x4 regional tiles (proving zero MIS bias between NEE and BSDF hits)."""
    print(f"[BV-LT04] Testing MIS invariance at {samples} spp...")

    def build_and_render(*, is_reference: bool) -> np.ndarray:
        scene = _reset_scene(res_x=64, res_y=64, samples=samples)
        _configure_bevel_isolated(scene, 'BEVEL')
        # Direct light only (bounce 1) so pure-glossy 2x energy is exact analytical ground truth.
        scene.cycles.max_bounces = 1
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 1

        _add_camera(scene, (0.0, -4.5, 2.2), (math.radians(65.0), 0.0, 0.0))

        mat = _make_mixed_diffuse_glossy_mat(
            "MixedMat",
            include_diffuse=not is_reference,
            roughness=0.25,
        )
        _add_plane(scene, "Floor", 10.0, (0.0, 0.0, 0.0), mat)

        light_data = bpy.data.lights.new("KeyArea", type='AREA')
        light_data.shape = 'RECTANGLE'
        light_data.size = 4.0
        light_data.size_y = 3.0
        light_data.energy = 400.0 if is_reference else 200.0
        light_data.color = (1.0, 0.95, 0.9)
        light_data.cycles.use_multiple_importance_sampling = True
        if not is_reference:
            light_data.cycles.bevel_diffuse_mult = 0.0
            light_data.cycles.bevel_glossy_mult = 2.0
            light_data.cycles.bevel_camera_mult = 0.0
        light_obj = bpy.data.objects.new("KeyArea", light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = (0.0, 2.0, 2.6)
        light_obj.rotation_euler = (math.radians(-45.0), 0.0, 0.0)
        if is_reference:
            # Hide light from camera rays in reference to match bevel_camera_mult = 0.0.
            light_obj.visible_camera = False

        return _render_to_array(scene, 'CPU')

    ref = build_and_render(is_reference=True)
    test = build_and_render(is_reference=False)

    assert np.all(np.isfinite(test)), "Non-finite pixels in BV-LT04 MIS invariance render"

    h, w, _ = ref.shape
    tile_h, tile_w = h // 4, w // 4
    max_rel_err = 0.0
    checked_tiles = 0
    for ty in range(4):
        for tx in range(4):
            r_tile = ref[ty * tile_h:(ty + 1) * tile_h, tx * tile_w:(tx + 1) * tile_w]
            t_tile = test[ty * tile_h:(ty + 1) * tile_h, tx * tile_w:(tx + 1) * tile_w]
            r_mean = float(np.mean(r_tile))
            t_mean = float(np.mean(t_tile))
            if r_mean > 0.02:
                rel_err = abs(t_mean - r_mean) / r_mean
                max_rel_err = max(max_rel_err, rel_err)
                checked_tiles += 1

    print(
        f"  MIS invariance checked {checked_tiles} tiles: "
        f"max 4x4 regional rel_err = {max_rel_err * 100.0:.3f}%"
    )
    assert checked_tiles >= 4, f"Expected at least 4 illuminated tiles, got {checked_tiles}"
    assert max_rel_err <= 0.015, f"MIS invariance regional error {max_rel_err:.4f} exceeded 1.5%"


def test_shadow_opacity_linearity() -> None:
    """Verify exact linear shadow opacity at 0.0, 0.5, 1.0 on BOTH opaque and glass blockers."""
    print("[BV-LT04] Testing shadow opacity linearity (opaque + architectural glass)...")

    def render_blocker(blocker_kind: str, shadow_opacity: float) -> np.ndarray:
        scene = _reset_scene(res_x=48, res_y=48, samples=16)
        _configure_bevel_isolated(
            scene,
            'BEVEL',
            glass_shadow=(blocker_kind == 'GLASS'),
        )
        scene.cycles.max_bounces = 1
        scene.cycles.diffuse_bounces = 1

        _add_camera(scene, (0.0, 0.0, 5.0), (0.0, 0.0, 0.0))

        floor_mat = _make_diffuse_mat("FloorMat", (0.8, 0.8, 0.8, 1.0))
        _add_plane(scene, "Floor", 8.0, (0.0, 0.0, 0.0), floor_mat)

        if blocker_kind == 'OPAQUE':
            blocker_mat = _make_diffuse_mat("OpaqueBlocker", (0.2, 0.2, 0.2, 1.0))
            blocker = _add_plane(scene, "Blocker", 1.2, (0.0, 0.0, 1.5), blocker_mat)
        else:
            blocker_mat = _make_arch_glass_mat("GlassBlocker", shadow_tint=(0.82, 0.78, 0.72, 1.0))
            blocker = _add_box(scene, "GlassSlab", 1.2, 1.2, 0.08, (0.0, 0.0, 1.5), blocker_mat)
        blocker.visible_camera = False

        light_data = bpy.data.lights.new("PointKey", type='POINT')
        light_data.energy = 300.0
        light_data.shadow_soft_size = 0.0
        light_data.cycles.bevel_shadow_opacity = shadow_opacity
        light_obj = bpy.data.objects.new("PointKey", light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = (0.0, 0.0, 3.5)

        return _render_to_array(scene, 'CPU')

    # 1. Opaque blocker linearity
    op_0 = render_blocker('OPAQUE', 0.0)
    op_half = render_blocker('OPAQUE', 0.5)
    op_1 = render_blocker('OPAQUE', 1.0)

    # Center 12x12 patch is strictly inside the blocker shadow; corner 6x6 is unoccluded.
    c0 = float(np.mean(op_0[18:30, 18:30]))
    ch = float(np.mean(op_half[18:30, 18:30]))
    c1 = float(np.mean(op_1[18:30, 18:30]))
    u0 = float(np.mean(op_0[0:6, 0:6]))
    uh = float(np.mean(op_half[0:6, 0:6]))
    u1 = float(np.mean(op_1[0:6, 0:6]))

    expected_ch = 0.5 * (c0 + c1)
    op_rel_err = abs(ch - expected_ch) / max(c0, 1e-6)
    print(
        f"  Opaque shadow: o=0:{c0:.4f}, o=0.5:{ch:.4f} (exp {expected_ch:.4f}), "
        f"o=1:{c1:.4f}, rel_err={op_rel_err:.5f}"
    )
    assert c0 > 0.1, f"Expected lit floor at o=0, got {c0}"
    assert c1 < 1e-4, f"Expected full opaque shadow at o=1, got {c1}"
    assert op_rel_err <= 0.01, f"Opaque shadow opacity nonlinearity: {op_rel_err:.5f}"
    assert abs(uh - u0) / max(u0, 1e-6) < 0.01 and abs(u1 - u0) / max(u0, 1e-6) < 0.01, (
        "Unoccluded pixels changed with shadow_opacity"
    )

    # 2. Architectural glass slab linearity (2-sided box: T_glass^2 ~ 0.60)
    gl_0 = render_blocker('GLASS', 0.0)
    gl_half = render_blocker('GLASS', 0.5)
    gl_1 = render_blocker('GLASS', 1.0)

    g0 = float(np.mean(gl_0[18:30, 18:30]))
    gh = float(np.mean(gl_half[18:30, 18:30]))
    g1 = float(np.mean(gl_1[18:30, 18:30]))
    expected_gh = 0.5 * (g0 + g1)
    gl_rel_err = abs(gh - expected_gh) / max(g0, 1e-6)
    glass_ratio = g1 / max(g0, 1e-6)
    print(
        f"  Arch glass shadow: o=0:{g0:.4f}, o=0.5:{gh:.4f} (exp {expected_gh:.4f}), "
        f"o=1:{g1:.4f} (T_glass={glass_ratio:.4f}), rel_err={gl_rel_err:.5f}"
    )
    assert 0.4 < glass_ratio < 0.90, f"Expected glass transmittance in (0.4, 0.90), got {glass_ratio}"
    assert gl_rel_err <= 0.015, f"Glass shadow opacity nonlinearity: {gl_rel_err:.5f}"


def test_world_slot1_multipliers() -> None:
    """Verify Slot 1 (BEVEL_LT04_WORLD_SLOT) scales uniform World camera and diffuse independently."""
    print("[BV-LT04] Testing World (Slot 1) camera=0 / diffuse=2 multipliers...")

    def build_world_scene(*, camera_mult: float, diffuse_mult: float) -> bpy.types.Scene:
        scene = _reset_scene(res_x=48, res_y=48, samples=32)
        _configure_bevel_isolated(scene, 'BEVEL')
        scene.cycles.max_bounces = 1
        scene.cycles.diffuse_bounces = 1

        bg = scene.world.node_tree.nodes.get("Background")
        bg.inputs[0].default_value = (0.6, 0.7, 0.8, 1.0)
        bg.inputs[1].default_value = 1.0
        scene.world.cycles.bevel_camera_mult = camera_mult
        scene.world.cycles.bevel_diffuse_mult = diffuse_mult

        # Camera looks slightly down: upper rows see sky (camera rays), lower rows see diffuse floor.
        _add_camera(scene, (0.0, -3.5, 1.2), (math.radians(80.0), 0.0, 0.0))
        floor_mat = _make_diffuse_mat("FloorMat", (0.8, 0.8, 0.8, 1.0))
        _add_plane(scene, "Floor", 8.0, (0.0, 1.0, 0.0), floor_mat)
        return scene

    base = _render_to_array(build_world_scene(camera_mult=1.0, diffuse_mult=1.0), 'CPU')
    mod = _render_to_array(build_world_scene(camera_mult=0.0, diffuse_mult=2.0), 'CPU')

    # Top strip = background camera rays; bottom center = diffuse floor.
    sky_base = float(np.mean(base[-8:, :]))
    sky_mod = float(np.mean(mod[-8:, :]))
    floor_base = float(np.mean(base[4:16, 16:32]))
    floor_mod = float(np.mean(mod[4:16, 16:32]))
    floor_ratio = floor_mod / max(floor_base, 1e-6)

    print(
        f"  World Slot 1: sky {sky_base:.4f} -> {sky_mod:.4f}, "
        f"floor {floor_base:.4f} -> {floor_mod:.4f} (ratio={floor_ratio:.4f})"
    )
    assert sky_base > 0.3, f"Expected bright baseline sky, got {sky_base}"
    assert sky_mod < 1e-5, f"Expected black sky at camera_mult=0, got {sky_mod}"
    assert abs(floor_ratio - 2.0) <= 0.03, f"Expected 2.0x diffuse floor from World, got {floor_ratio:.4f}"


def test_shadow_linking_dedicated_light_multipliers(samples: int = 128) -> None:
    """Verify BV-LT04 diffuse/glossy multipliers apply on shadow-linked dedicated light paths
    (`integrator_shade_dedicated_light`), matching pure-glossy 2x reference with zero MIS bias
    and preserving bit-identical Stock fallback."""
    print(f"[BV-LT04] Testing shadow-linking dedicated light multipliers at {samples} spp...")

    def build_and_render(*, mode: str, is_reference: bool, set_multipliers: bool = True) -> np.ndarray:
        scene = _reset_scene(res_x=48, res_y=48, samples=samples)
        _configure_bevel_isolated(scene, mode)
        scene.cycles.max_bounces = 1
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 1

        _add_camera(scene, (0.0, -4.5, 2.2), (math.radians(65.0), 0.0, 0.0))

        mat = _make_mixed_diffuse_glossy_mat(
            "MixedMatSL",
            include_diffuse=not is_reference,
            roughness=0.25,
        )
        _add_plane(scene, "Floor", 10.0, (0.0, 0.0, 0.0), mat)

        # Shadow-linking blocker excluded from the light's shadow-linking collection so Cycles
        # activates `__SHADOW_LINKING__` and routes forward BSDF hits on this area light through
        # `integrator_intersect_dedicated_light` -> `integrator_shade_dedicated_light`.
        # Hide blocker from camera rays so only the mixed diffuse+glossy floor contributes to the
        # image (same pure-glossy 2x analytical reference as `test_mis_invariance`).
        blocker = _add_plane(scene, "SLBlocker", 2.0, (0.0, 0.5, 1.3), _make_diffuse_mat("BMat", (0.0, 0.0, 0.0, 1.0)))
        blocker.visible_camera = False
        sl_col = bpy.data.collections.new("ShadowLinkExclude")
        sl_col.objects.link(blocker)

        light_data = bpy.data.lights.new("SLKeyArea", type='AREA')
        light_data.shape = 'RECTANGLE'
        light_data.size = 4.0
        light_data.size_y = 3.0
        light_data.energy = 400.0 if is_reference else 200.0
        light_data.color = (1.0, 0.95, 0.9)
        light_data.cycles.use_multiple_importance_sampling = True
        if not is_reference and set_multipliers:
            light_data.cycles.bevel_diffuse_mult = 0.0
            light_data.cycles.bevel_glossy_mult = 2.0
            light_data.cycles.bevel_camera_mult = 0.0
        light_obj = bpy.data.objects.new("SLKeyArea", light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = (0.0, 2.0, 2.6)
        light_obj.rotation_euler = (math.radians(-45.0), 0.0, 0.0)
        light_obj.light_linking.blocker_collection = sl_col
        for state in sl_col.collection_objects:
            state.light_linking.link_state = 'EXCLUDE'
        if is_reference:
            light_obj.visible_camera = False

        return _render_to_array(scene, 'CPU')

    ref = build_and_render(mode='BEVEL', is_reference=True)
    test = build_and_render(mode='BEVEL', is_reference=False)
    assert np.all(np.isfinite(test)), "Non-finite pixels in shadow-linking BV-LT04 render"

    ref_mean = float(np.mean(ref))
    test_mean = float(np.mean(test))
    rel_err = abs(test_mean - ref_mean) / max(ref_mean, 1e-6)
    print(
        f"  Shadow-linking dedicated light MIS: ref_mean={ref_mean:.4f}, "
        f"test_mean={test_mean:.4f}, rel_err={rel_err * 100.0:.2f}%"
    )
    assert ref_mean > 0.01, f"Reference image unexpectedly dark: {ref_mean}"
    assert rel_err <= 0.02, (
        f"Shadow-linked dedicated light multipliers diverged from 2x pure-glossy ref by "
        f"{rel_err * 100.0:.2f}%"
    )

    # Stock mode must ignore multipliers bit-identically on shadow-linked lights too.
    stock_a = build_and_render(mode='STOCK', is_reference=False, set_multipliers=True)
    stock_b = build_and_render(mode='STOCK', is_reference=False, set_multipliers=False)
    max_abs = float(np.max(np.abs(stock_a - stock_b)))
    print(f"  Shadow-linking Stock fallback CPU max_abs = {max_abs:.9f}")
    assert max_abs == 0.0, f"Shadow-linking Stock fallback drifted: max_abs={max_abs}"


def test_stock_fallback_and_gpu_parity() -> None:
    """Verify Stock mode is bit-identical (`max_abs == 0.0`) on CPU and check CPU vs GPU parity."""
    print("[BV-LT04] Testing Stock fallback bit-identity and CPU vs GPU parity...")

    def build_scene(mode: str, *, set_non_neutral: bool) -> bpy.types.Scene:
        scene = _reset_scene(res_x=48, res_y=48, samples=16)
        _configure_bevel_isolated(scene, mode)
        _add_camera(scene, (0.0, -4.0, 2.5), (math.radians(58.0), 0.0, 0.0))

        floor_mat = _make_mixed_diffuse_glossy_mat("FloorMat", include_diffuse=True, roughness=0.3)
        _add_plane(scene, "Floor", 8.0, (0.0, 0.0, 0.0), floor_mat)
        blocker_mat = _make_diffuse_mat("BlockerMat", (0.2, 0.2, 0.2, 1.0))
        _add_plane(scene, "Blocker", 1.0, (0.0, 0.0, 1.2), blocker_mat)

        if set_non_neutral:
            scene.world.cycles.bevel_diffuse_mult = 1.5

        light_data = bpy.data.lights.new("KeyLight", type='POINT')
        light_data.energy = 250.0
        light_data.shadow_soft_size = 0.0
        if set_non_neutral:
            light_data.cycles.bevel_diffuse_mult = 0.25
            light_data.cycles.bevel_glossy_mult = 2.0
            light_data.cycles.bevel_shadow_opacity = 0.5
        light_obj = bpy.data.objects.new("KeyLight", light_data)
        scene.collection.objects.link(light_obj)
        light_obj.location = (0.0, -0.5, 3.0)
        return scene

    stock_neutral = _render_to_array(build_scene('STOCK', set_non_neutral=False), 'CPU')
    stock_with_props = _render_to_array(build_scene('STOCK', set_non_neutral=True), 'CPU')
    max_abs = float(np.max(np.abs(stock_neutral - stock_with_props)))
    print(f"  Stock mode fallback CPU max_abs = {max_abs:.9f}")
    assert max_abs == 0.0, f"Stock mode was not bit-identical: max_abs={max_abs}"

    # CPU vs GPU parity when a GPU backend is available
    bevel_cpu = _render_to_array(build_scene('BEVEL', set_non_neutral=True), 'CPU')
    cpu_mean = float(np.mean(bevel_cpu))
    assert cpu_mean > 0.01

    for backend in ("CUDA", "OPTIX", "METAL"):
        gpu_scene = build_scene('BEVEL', set_non_neutral=True)
        try:
            bevel_device_check.enable_device(gpu_scene, backend)
        except RuntimeError:
            continue
        bevel_gpu = _render_to_array(gpu_scene, backend)
        assert np.all(np.isfinite(bevel_gpu)), f"Non-finite pixels on {backend}"
        gpu_mean = float(np.mean(bevel_gpu))
        rel_diff = abs(gpu_mean - cpu_mean) / max(cpu_mean, 1e-6)
        print(
            f"  CPU vs {backend} parity: cpu_mean={cpu_mean:.4f}, "
            f"gpu_mean={gpu_mean:.4f}, rel_diff={rel_diff * 100.0:.2f}%"
        )
        assert rel_diff <= 0.03, f"CPU vs {backend} mean diverged by {rel_diff * 100.0:.2f}%"


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Bevel BV-LT04 test suite")
    parser.add_argument("--mis-samples", type=int, default=256, help="SPP for MIS invariance test")
    args = parser.parse_args(argv)

    tests = [
        ("mis_invariance", lambda: test_mis_invariance(samples=args.mis_samples)),
        ("shadow_linking_dedicated_light", lambda: test_shadow_linking_dedicated_light_multipliers(samples=min(args.mis_samples, 128))),
        ("shadow_opacity_linearity", test_shadow_opacity_linearity),
        ("world_slot1_multipliers", test_world_slot1_multipliers),
        ("stock_fallback_and_gpu_parity", test_stock_fallback_and_gpu_parity),
    ]
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:
            print(f"FAIL [{name}]: {exc}")
            traceback.print_exc()
            failed.append(name)

    if failed:
        print(f"BV-LT04 FAILED: {failed}")
        return 1
    print("BV-LT04 ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
