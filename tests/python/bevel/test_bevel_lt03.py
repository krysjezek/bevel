# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end Blender Python test suite for BV-LT03 (Clean Glass Shadows & Emission Through Glass).

Verifies:
1. Sunlit diffuse floor behind solid 1-pane and 2-pane glass slabs:
   exact Fresnel slab transmittance `(1-R)/(1+R)` and `((1-R)/(1+R))^2` vs pitch-black Stock Cycles.
2. Flat-slab vs curved-glass curvature gate:
   flat architectural glazing receives clean BV-LT03 shadows (~12/13) while curved smooth glass
   (e.g. spheres/lenses sharing the exact same glass material) stays on physical refraction without
   flat-slab over-transmission.
3. Strictly monotonic roughness sweep across `r = (0.002, 0.0052, 0.01, 0.1, 0.5)` on both solid
   glass and Thin Wall Principled BSDF (zero discontinuity cliff at `r = 0.0052`).
4. Colored glass tint transmission preserves RGB tint ratios cleanly.
5. Behind-glass `Emission` pass visibility (`ior = 1.0` ratio ~= 1.000, `ior = 1.5` Fresnel-attenuated)
   while keeping the `Combined` pass bit-identical (`max_abs == 0.0`) vs Stock Cycles.
6. Exact Stock Cycles bit-identical fallback (`bevel_mode = 'STOCK'` vs `BEVEL` + `LT03=False`, `max_abs == 0.0`).
7. SVM vs OSL parity on CPU (`shading_system = True`).
8. CPU vs GPU (CUDA / OPTIX / METAL) parity when a GPU backend is available.
"""

from __future__ import annotations

import argparse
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
import bevel_metrics


def _reset_scene(
    res_x: int = 48,
    res_y: int = 48,
    samples: int = 16,
    *,
    multilayer: bool = False,
) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    if multilayer and hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
        scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    else:
        scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER' if multilayer else 'OPEN_EXR'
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
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.shading_system = False

    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
            bg.inputs[1].default_value = 0.0
    scene.world = world
    return scene


def _configure_lt03(
    scene: bpy.types.Scene,
    mode: str,
    glass_shadows: bool,
) -> None:
    """Isolate BV-LT03 by disabling unrelated Bevel modes while toggling glass shadows."""
    c = scene.cycles
    c.bevel_mode = mode
    if mode == 'BEVEL':
        for prop in (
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
            "bevel_mat08_round_edges",
        ):
            if hasattr(c, prop):
                setattr(c, prop, False)
    assert hasattr(c, "bevel_lt03_glass_shadows"), (
        "Expected CyclesRenderSettings.bevel_lt03_glass_shadows property"
    )
    c.bevel_lt03_glass_shadows = glass_shadows


def _add_camera(
    scene: bpy.types.Scene,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    ortho_scale: float | None = None,
    lens: float = 35.0,
) -> bpy.types.Object:
    from mathutils import Vector

    cam_data = bpy.data.cameras.new("Camera")
    if ortho_scale is not None:
        cam_data.type = 'ORTHO'
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.lens = lens
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = location
    direction = Vector(target) - Vector(location)
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_obj
    return cam_obj


def _make_diffuse_mat(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_glass_mat(
    name: str,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ior: float = 1.5,
    roughness: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfGlass")
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_thin_wall_principled_mat(
    name: str,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ior: float = 1.5,
    roughness: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    if "Thin Film Thickness" in bsdf.inputs:
        bsdf.inputs["Thin Film Thickness"].default_value = 0.0
    assert "Thin Wall" in bsdf.inputs, "Expected Blender 5.3 Principled BSDF 'Thin Wall' socket"
    bsdf.inputs["Thin Wall"].default_value = True
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_emission_mat(
    name: str, color: tuple[float, float, float], strength: float
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _add_plane(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    size: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def _add_solid_pane(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    width: float,
    thickness: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (width, width, thickness)
    obj.data.materials.append(mat)
    return obj


def _build_sunlit_glass_scene(
    *,
    num_panes: int = 1,
    ior: float = 1.5,
    roughness: float = 0.0,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    thin_wall: bool = False,
    samples: int = 16,
    res: int = 48,
    direct_only: bool = True,
) -> tuple[bpy.types.Scene, list[bpy.types.Object], bpy.types.Material]:
    """Build a diffuse floor lit vertically by a sharp sun through horizontal glass pane(s).

    The orthographic camera sits below the glass pane looking straight down at the floor,
    so the camera measures direct transmitted shadow irradiance without refracting camera rays.
    """
    scene = _reset_scene(res_x=res, res_y=res, samples=samples)
    if direct_only:
        scene.cycles.max_bounces = 0
        scene.cycles.diffuse_bounces = 0
        scene.cycles.glossy_bounces = 0
        scene.cycles.transmission_bounces = 0

    mat_floor = _make_diffuse_mat("Floor", (0.8, 0.8, 0.8))
    _add_plane(scene, "Floor", (0.0, 0.0, 0.0), 10.0, mat_floor)

    if thin_wall:
        mat_glass = _make_thin_wall_principled_mat("ThinGlass", color=color, ior=ior, roughness=roughness)
    else:
        mat_glass = _make_glass_mat("SolidGlass", color=color, ior=ior, roughness=roughness)

    panes: list[bpy.types.Object] = []
    for idx in range(num_panes):
        z_pos = 3.0 + idx * 0.25
        if thin_wall:
            pane = _add_plane(scene, f"GlassPane_{idx}", (0.0, 0.0, z_pos), 8.0, mat_glass)
        else:
            pane = _add_solid_pane(scene, f"GlassPane_{idx}", (0.0, 0.0, z_pos), 8.0, 0.04, mat_glass)
        panes.append(pane)

    # Sharp overhead Sun light pointing straight down (-Z).
    sun_data = bpy.data.lights.new("Sun", type='SUN')
    sun_data.energy = 4.0
    sun_data.angle = 0.002
    sun_obj = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.location = (0.0, 0.0, 10.0)
    sun_obj.rotation_euler = (0.0, 0.0, 0.0)

    # Camera sits at z = 1.5 (below the glass pane at z = 3.0) looking straight down at z = 0.
    _add_camera(scene, location=(0.0, 0.0, 1.5), target=(0.0, 0.0, 0.0), ortho_scale=1.5)
    return scene, panes, mat_glass


def _render_rgb(scene: bpy.types.Scene, device: str, tmpdir: Path, tag: str) -> np.ndarray:
    bevel_device_check.enable_device(scene, device)
    out_path = tmpdir / f"{tag}.exr"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return bevel_metrics.read_exr_rgb(out_path)


def _render_passes(
    scene: bpy.types.Scene, device: str, tmpdir: Path, tag: str
) -> dict[str, np.ndarray]:
    bevel_device_check.enable_device(scene, device)
    out_path = tmpdir / f"{tag}.exr"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return bevel_metrics.read_exr_passes(out_path)


def _get_emit_pass(passes: dict[str, np.ndarray]) -> np.ndarray:
    for key in ("Emit", "Emission"):
        if key in passes:
            return passes[key][..., :3]
    raise KeyError(f"Emission pass not found in EXR; available passes: {sorted(passes.keys())}")


def _get_combined_pass(passes: dict[str, np.ndarray]) -> np.ndarray:
    for key in ("Combined", "rgba"):
        if key in passes:
            return passes[key][..., :3]
    raise KeyError(f"Combined pass not found in EXR; available passes: {sorted(passes.keys())}")


def test_sunlit_glass_shadows_and_fresnel_accuracy(device: str, tmpdir: Path) -> None:
    expected_1pane = 12.0 / 13.0  # (1 - 0.04) / (1 + 0.04) for ior = 1.5 at 0 deg
    expected_2pane = expected_1pane * expected_1pane

    scene, panes, _ = _build_sunlit_glass_scene(num_panes=1, ior=1.5, roughness=0.0, samples=16, res=48)

    # Unobstructed floor baseline (glass hidden).
    for p in panes:
        p.hide_render = True
    _configure_lt03(scene, 'STOCK', False)
    img_open = _render_rgb(scene, device, tmpdir, f"lt03_open_{device}")
    bevel_metrics.assert_finite_nonblack(img_open, "open_floor")
    luma_open = float(np.mean(bevel_metrics.luma709(img_open), dtype=np.float64))

    for p in panes:
        p.hide_render = False

    # Stock Cycles: solid 2-sided glass blocks direct sun shadow rays.
    _configure_lt03(scene, 'STOCK', False)
    img_stock = _render_rgb(scene, device, tmpdir, f"lt03_stock_1pane_{device}")
    luma_stock = float(np.mean(bevel_metrics.luma709(img_stock), dtype=np.float64))
    ratio_stock = luma_stock / luma_open

    # Bevel BV-LT03 (isolated).
    _configure_lt03(scene, 'BEVEL', True)
    img_bevel = _render_rgb(scene, device, tmpdir, f"lt03_bevel_1pane_{device}")
    bevel_metrics.assert_finite_nonblack(img_bevel, "bevel_1pane")
    luma_bevel = float(np.mean(bevel_metrics.luma709(img_bevel), dtype=np.float64))
    ratio_bevel = luma_bevel / luma_open

    # 2-pane double glazing.
    scene2, _, _ = _build_sunlit_glass_scene(num_panes=2, ior=1.5, roughness=0.0, samples=16, res=48)
    _configure_lt03(scene2, 'BEVEL', True)
    img_2pane = _render_rgb(scene2, device, tmpdir, f"lt03_bevel_2pane_{device}")
    bevel_metrics.assert_finite_nonblack(img_2pane, "bevel_2pane")
    ratio_2pane = float(np.mean(bevel_metrics.luma709(img_2pane), dtype=np.float64)) / luma_open

    print(
        f"  [sunlit_fresnel/{device}] stock={ratio_stock:.5f}, "
        f"1pane={ratio_bevel:.5f} (analytic={expected_1pane:.5f}), "
        f"2pane={ratio_2pane:.5f} (analytic={expected_2pane:.5f})",
        flush=True,
    )

    assert ratio_stock < 0.02, f"Expected Stock solid glass shadow to be dark, got ratio={ratio_stock:.5f}"
    assert abs(ratio_bevel - expected_1pane) <= 0.01, (
        f"1-pane glass shadow transmittance {ratio_bevel:.5f} != analytic {expected_1pane:.5f}"
    )
    assert abs(ratio_2pane - expected_2pane) <= 0.01, (
        f"2-pane glass shadow transmittance {ratio_2pane:.5f} != analytic {expected_2pane:.5f}"
    )


def test_roughness_sweep_monotonic_no_cliff(device: str, tmpdir: Path) -> None:
    roughnesses = (0.002, 0.0052, 0.01, 0.1, 0.5)
    scene, _, mat_glass = _build_sunlit_glass_scene(
        num_panes=1, ior=1.5, roughness=0.0, samples=8, res=32, direct_only=True
    )
    _configure_lt03(scene, 'BEVEL', True)
    glass_node = next(n for n in mat_glass.node_tree.nodes if n.type == 'BSDF_GLASS')

    lumas: list[float] = []
    for r in roughnesses:
        glass_node.inputs["Roughness"].default_value = r
        img = _render_rgb(scene, device, tmpdir, f"lt03_rough_{r:.4f}_{device}")
        bevel_metrics.assert_finite_nonblack(img, f"rough_{r}")
        lumas.append(float(np.mean(bevel_metrics.luma709(img), dtype=np.float64)))

    print(
        f"  [roughness_sweep_solid/{device}] "
        + ", ".join(f"r={r}:{v:.6f}" for r, v in zip(roughnesses, lumas)),
        flush=True,
    )

    for i in range(1, len(lumas)):
        assert lumas[i] < lumas[i - 1], (
            f"Solid glass shadow not strictly monotonic at r={roughnesses[i]}: "
            f"{lumas[i]:.6f} >= {lumas[i - 1]:.6f}"
        )

    # Zero discontinuity cliff across r = 0.0052.
    assert lumas[1] / lumas[0] > 0.99, f"Unexpected cliff at r=0.0052: ratio={lumas[1] / lumas[0]:.5f}"
    assert lumas[2] / lumas[0] > 0.99, f"Unexpected cliff at r=0.01: ratio={lumas[2] / lumas[0]:.5f}"
    assert lumas[-1] / lumas[0] > 0.60, f"Frosted glass (r=0.5) darkened too aggressively: {lumas[-1] / lumas[0]:.4f}"

    # Verify Thin Wall Principled BSDF also has zero cliff across r = 0.0052 -> 0.01 -> 0.1.
    scene_tw, _, mat_tw = _build_sunlit_glass_scene(
        num_panes=1, ior=1.5, roughness=0.002, thin_wall=True, samples=8, res=32, direct_only=True
    )
    _configure_lt03(scene_tw, 'BEVEL', True)
    principled_node = next(n for n in mat_tw.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    tw_lumas: list[float] = []
    for r in (0.002, 0.0052, 0.01, 0.1):
        principled_node.inputs["Roughness"].default_value = r
        img = _render_rgb(scene_tw, device, tmpdir, f"lt03_thinwall_{r:.4f}_{device}")
        bevel_metrics.assert_finite_nonblack(img, f"thinwall_{r}")
        tw_lumas.append(float(np.mean(bevel_metrics.luma709(img), dtype=np.float64)))

    print(
        f"  [roughness_sweep_thinwall/{device}] "
        + ", ".join(f"r={r}:{v:.6f}" for r, v in zip((0.002, 0.0052, 0.01, 0.1), tw_lumas)),
        flush=True,
    )
    for i in range(1, len(tw_lumas)):
        assert tw_lumas[i] < tw_lumas[i - 1], (
            f"Thin Wall glass shadow not monotonic at r={(0.002, 0.0052, 0.01, 0.1)[i]}"
        )
    assert tw_lumas[2] / tw_lumas[0] > 0.99, "Thin Wall cliff detected at r=0.01"


def test_colored_glass_tint_transmission(device: str, tmpdir: Path) -> None:
    tint = (0.15, 0.85, 0.25)
    expected_fresnel = 12.0 / 13.0

    scene, panes, _ = _build_sunlit_glass_scene(
        num_panes=1, ior=1.5, roughness=0.0, color=tint, samples=16, res=48, direct_only=True
    )

    for p in panes:
        p.hide_render = True
    _configure_lt03(scene, 'STOCK', False)
    img_open = _render_rgb(scene, device, tmpdir, f"lt03_tint_open_{device}")
    mean_open = np.mean(img_open.astype(np.float64), axis=(0, 1))

    for p in panes:
        p.hide_render = False
    _configure_lt03(scene, 'BEVEL', True)
    img_tint = _render_rgb(scene, device, tmpdir, f"lt03_tint_green_{device}")
    bevel_metrics.assert_finite_nonblack(img_tint, "green_glass_shadow")
    mean_tint = np.mean(img_tint.astype(np.float64), axis=(0, 1))
    ratios = mean_tint / mean_open
    expected = np.array(tint, dtype=np.float64) * expected_fresnel

    print(
        f"  [colored_tint/{device}] ratios=({ratios[0]:.4f}, {ratios[1]:.4f}, {ratios[2]:.4f}) "
        f"expected=({expected[0]:.4f}, {expected[1]:.4f}, {expected[2]:.4f})",
        flush=True,
    )

    for c_idx, ch in enumerate(("R", "G", "B")):
        assert abs(ratios[c_idx] - expected[c_idx]) <= 0.015, (
            f"Channel {ch} tint shadow mismatch: {ratios[c_idx]:.5f} vs expected {expected[c_idx]:.5f}"
        )


def test_behind_glass_emission_pass_and_combined_identity(device: str, tmpdir: Path) -> None:
    """Emissive card behind clear solid glass pane:
    - Stock Emit pass is 0.0.
    - Bevel Emit pass captures emitter (ior=1.0 ratio ~= 1.000, ior=1.5 Fresnel-attenuated).
    - Combined pass is bit-identical (`max_abs == 0.0`) vs Stock Cycles!
    """
    for ior, expected_ratio, tol in ((1.0, 1.0, 0.005), (1.5, 0.96 * 0.96, 0.04)):
        scene = _reset_scene(res_x=48, res_y=48, samples=16, multilayer=True)
        scene.view_layers[0].use_pass_emit = True

        mat_emit = _make_emission_mat("CardEmit", (1.0, 0.6, 0.2), strength=5.0)
        _add_plane(scene, "EmitCard", (0.0, 0.0, 0.0), 6.0, mat_emit)

        mat_glass = _make_glass_mat("ClearGlass", color=(1.0, 1.0, 1.0), ior=ior, roughness=0.0)
        glass_obj = _add_solid_pane(scene, "ClearGlassPane", (0.0, 0.0, 1.5), 6.0, 0.04, mat_glass)

        _add_camera(scene, location=(0.0, 0.0, 3.5), target=(0.0, 0.0, 0.0), ortho_scale=1.5)

        # Direct unobstructed Emit pass reference.
        glass_obj.hide_render = True
        _configure_lt03(scene, 'STOCK', False)
        passes_direct = _render_passes(scene, device, tmpdir, f"lt03_emit_direct_ior{ior}_{device}")
        emit_direct = _get_emit_pass(passes_direct)
        mean_direct = float(np.mean(bevel_metrics.luma709(emit_direct), dtype=np.float64))
        assert mean_direct > 1.0, f"Direct emission pass unexpectedly dark: {mean_direct}"

        glass_obj.hide_render = False

        # Stock Cycles behind glass.
        _configure_lt03(scene, 'STOCK', False)
        passes_stock = _render_passes(scene, device, tmpdir, f"lt03_emit_stock_ior{ior}_{device}")
        emit_stock = _get_emit_pass(passes_stock)
        comb_stock = _get_combined_pass(passes_stock)

        # Bevel BV-LT03 behind glass.
        _configure_lt03(scene, 'BEVEL', True)
        passes_bevel = _render_passes(scene, device, tmpdir, f"lt03_emit_bevel_ior{ior}_{device}")
        emit_bevel = _get_emit_pass(passes_bevel)
        comb_bevel = _get_combined_pass(passes_bevel)

        stock_emit_max = float(np.max(np.abs(emit_stock)))
        mean_bevel_emit = float(np.mean(bevel_metrics.luma709(emit_bevel), dtype=np.float64))
        emit_ratio = mean_bevel_emit / mean_direct
        comb_diff = bevel_metrics.max_abs(comb_stock, comb_bevel)

        print(
            f"  [behind_glass_emit/{device}/ior={ior}] stock_emit_max={stock_emit_max:g}, "
            f"bevel_emit_ratio={emit_ratio:.5f} (expected={expected_ratio:.5f}), "
            f"combined_max_abs={comb_diff:g}",
            flush=True,
        )

        assert stock_emit_max == 0.0, f"Expected Stock Emit pass behind glass to be 0.0, got {stock_emit_max}"
        assert abs(emit_ratio - expected_ratio) <= tol, (
            f"Bevel Emit pass ratio {emit_ratio:.5f} != expected {expected_ratio:.5f} (tol={tol})"
        )
        assert comb_diff == 0.0, (
            f"Behind-glass Emission pass altered Combined pass! max_abs={comb_diff:g}"
        )


def test_sms_coexistence(device: str, tmpdir: Path) -> None:
    """Verify flat-slab vs curved-glass classification:
    - A flat architectural glass pane (flat-shaded) receives clean BV-LT03 shadows (~12/13),
      not pitch-black.
    - A smooth-shaded curved glass sphere sharing the exact same glass material does NOT receive
      the flat-slab shadow shortcut (matching Stock reference without over-transmission).
    """
    scene = _reset_scene(res_x=96, res_y=48, samples=32)
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6

    mat_floor = _make_diffuse_mat("CoexFloor", (0.8, 0.8, 0.8))
    _add_plane(scene, "CoexFloor", (0.0, 0.0, 0.0), 12.0, mat_floor)

    # Shared glass material used on BOTH the flat architectural pane and the curved sphere.
    mat_glass = _make_glass_mat("SharedGlass", color=(1.0, 1.0, 1.0), ior=1.5, roughness=0.0)

    pane = _add_solid_pane(scene, "FlatArchPane", (-2.0, 0.0, 3.0), 2.0, 0.04, mat_glass)
    for poly in pane.data.polygons:
        poly.use_smooth = False

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48, ring_count=24, radius=0.45, location=(2.0, 0.0, 1.0)
    )
    sphere = bpy.context.active_object
    sphere.name = "CurvedGlassSphere"
    sphere.data.materials.append(mat_glass)
    for poly in sphere.data.polygons:
        poly.use_smooth = True

    sun_data = bpy.data.lights.new("CoexSun", type='SUN')
    sun_data.energy = 4.0
    sun_data.angle = 0.01
    sun_obj = bpy.data.objects.new("CoexSun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.location = (0.0, 0.0, 10.0)
    sun_obj.rotation_euler = (0.0, 0.0, 0.0)

    # Ortho camera below both glass objects looking straight down at z = 0:
    # X spans [-2.8, +2.8] (96 px), Y spans [-1.4, +1.4] (48 px).
    # Flat pane shadow crop: x in [-2.45, -1.52] -> cols 6:22, rows 16:32.
    # Smooth sphere shadow/caustic crop: x in [+1.63, +2.33] -> cols 76:88, rows 18:30.
    _add_camera(scene, location=(0.0, 0.0, 0.4), target=(0.0, 0.0, 0.0), ortho_scale=5.6)

    # 1. Unobstructed floor baseline.
    pane.hide_render = True
    sphere.hide_render = True
    _configure_lt03(scene, 'STOCK', False)
    img_open = _render_rgb(scene, device, tmpdir, f"lt03_sms_coex_open_{device}")
    bevel_metrics.assert_finite_nonblack(img_open, "sms_coex_open")

    pane.hide_render = False
    sphere.hide_render = False

    # Verify the flat-slab vs curved-glass gate: flat pane gets clean LT03 shadow while curved
    # smooth sphere stays on physical refraction (matching Stock Cycles under the sphere).
    _configure_lt03(scene, 'STOCK', False)
    img_stock = _render_rgb(scene, device, tmpdir, f"lt03_curved_gate_stock_{device}")
    bevel_metrics.assert_finite_nonblack(img_stock, "curved_gate_stock")

    _configure_lt03(scene, 'BEVEL', True)
    img_bevel = _render_rgb(scene, device, tmpdir, f"lt03_curved_gate_bevel_{device}")
    bevel_metrics.assert_finite_nonblack(img_bevel, "curved_gate_bevel")

    luma_open = bevel_metrics.luma709(img_open)
    luma_stock = bevel_metrics.luma709(img_stock)
    luma_bevel = bevel_metrics.luma709(img_bevel)

    pane_open = float(np.mean(luma_open[16:32, 6:22], dtype=np.float64))
    pane_stock = float(np.mean(luma_stock[16:32, 6:22], dtype=np.float64))
    pane_bevel = float(np.mean(luma_bevel[16:32, 6:22], dtype=np.float64))

    sphere_open = float(np.mean(luma_open[18:30, 76:88], dtype=np.float64))
    sphere_stock = float(np.mean(luma_stock[18:30, 76:88], dtype=np.float64))
    sphere_bevel = float(np.mean(luma_bevel[18:30, 76:88], dtype=np.float64))

    pane_ratio_stock = pane_stock / max(pane_open, 1e-6)
    pane_ratio_bevel = pane_bevel / max(pane_open, 1e-6)
    sphere_ratio_stock = sphere_stock / max(sphere_open, 1e-6)
    sphere_ratio_bevel = sphere_bevel / max(sphere_open, 1e-6)

    print(
        f"  [curved_vs_flat/{device}] pane_stock={pane_ratio_stock:.4f}, "
        f"pane_bevel={pane_ratio_bevel:.4f}, "
        f"sphere_stock={sphere_ratio_stock:.4f}, sphere_bevel={sphere_ratio_bevel:.4f}",
        flush=True,
    )

    assert pane_ratio_stock < 0.15, (
        f"Expected Stock flat glass pane to block direct sun, got ratio={pane_ratio_stock:.4f}"
    )
    assert pane_ratio_bevel > 0.80, (
        f"Expected flat arch glass pane to receive clean BV-LT03 shadow, got ratio={pane_ratio_bevel:.4f}"
    )
    assert abs(sphere_ratio_bevel - sphere_ratio_stock) <= 0.08, (
        f"Curved glass sphere over-transmitted under BV-LT03! "
        f"sphere_bevel={sphere_ratio_bevel:.4f} vs sphere_stock={sphere_ratio_stock:.4f}"
    )

    # Also verify rough curved glass (roughness=0.15) does NOT over-transmit under BV-LT03.
    mat_glass.node_tree.nodes["Glass BSDF"].inputs["Roughness"].default_value = 0.15
    _configure_lt03(scene, 'STOCK', False)
    img_rough_stock = _render_rgb(scene, device, tmpdir, f"lt03_curved_rough_stock_{device}")
    _configure_lt03(scene, 'BEVEL', True)
    img_rough_bevel = _render_rgb(scene, device, tmpdir, f"lt03_curved_rough_bevel_{device}")
    rough_sphere_stock = (
        float(np.mean(bevel_metrics.luma709(img_rough_stock)[18:30, 76:88], dtype=np.float64))
        / max(sphere_open, 1e-6)
    )
    rough_sphere_bevel = (
        float(np.mean(bevel_metrics.luma709(img_rough_bevel)[18:30, 76:88], dtype=np.float64))
        / max(sphere_open, 1e-6)
    )
    print(
        f"  [curved_rough/{device}] rough_sphere_stock={rough_sphere_stock:.4f}, "
        f"rough_sphere_bevel={rough_sphere_bevel:.4f}",
        flush=True,
    )
    assert abs(rough_sphere_bevel - rough_sphere_stock) <= 0.08, (
        f"Rough curved glass sphere over-transmitted under BV-LT03! "
        f"rough_sphere_bevel={rough_sphere_bevel:.4f} vs "
        f"rough_sphere_stock={rough_sphere_stock:.4f}"
    )


def test_stock_fallback_bit_identical(tmpdir: Path) -> None:
    scene, _, _ = _build_sunlit_glass_scene(
        num_panes=1, ior=1.5, roughness=0.05, samples=16, res=32, direct_only=False
    )
    # Isolate BV-LT03 from BV-LIGHT-RAY-FAST's <=2-emitter Light-Tree bypass so STOCK vs
    # BEVEL+LT03_OFF compare identical light-sampling paths on CPU.
    scene.cycles.use_light_tree = False

    _configure_lt03(scene, 'STOCK', True)
    img_stock = _render_rgb(scene, "CPU", tmpdir, "lt03_fallback_stock")

    _configure_lt03(scene, 'BEVEL', False)
    img_off = _render_rgb(scene, "CPU", tmpdir, "lt03_fallback_off")

    diff = bevel_metrics.max_abs(img_stock, img_off)
    print(f"  [stock_fallback/CPU] max_abs(STOCK vs BEVEL+LT03_OFF)={diff:g}", flush=True)
    assert diff == 0.0, f"STOCK fallback not bit-identical on CPU: max_abs={diff:g}"


def test_osl_parity(tmpdir: Path) -> None:
    scene, _, _ = _build_sunlit_glass_scene(
        num_panes=1,
        ior=1.5,
        roughness=0.05,
        color=(0.25, 0.85, 0.35),
        samples=16,
        res=32,
        direct_only=True,
    )
    _configure_lt03(scene, 'BEVEL', True)

    scene.cycles.shading_system = False
    img_svm = _render_rgb(scene, "CPU", tmpdir, "lt03_parity_svm")
    bevel_metrics.assert_finite_nonblack(img_svm, "lt03_svm")

    scene.cycles.shading_system = True
    img_osl = _render_rgb(scene, "CPU", tmpdir, "lt03_parity_osl")
    bevel_metrics.assert_finite_nonblack(img_osl, "lt03_osl")

    ratio = bevel_metrics.mean_ratio(img_svm, img_osl)
    diff = bevel_metrics.max_abs(img_svm, img_osl)
    print(f"  [svm_vs_osl/CPU] mean_ratio={ratio:.5f}, max_abs={diff:.6f}", flush=True)
    assert abs(ratio - 1.0) <= 0.02, f"SVM vs OSL parity mismatch: mean_ratio={ratio:.5f}"


def test_cpu_vs_gpu_parity(tmpdir: Path) -> None:
    scene, _, _ = _build_sunlit_glass_scene(
        num_panes=1,
        ior=1.5,
        roughness=0.05,
        color=(0.25, 0.85, 0.35),
        samples=16,
        res=32,
        direct_only=True,
    )
    _configure_lt03(scene, 'BEVEL', True)
    img_cpu = _render_rgb(scene, "CPU", tmpdir, "lt03_parity_cpu")
    bevel_metrics.assert_finite_nonblack(img_cpu, "lt03_cpu")

    tested_any = False
    for gpu_dev in ("CUDA", "OPTIX", "METAL"):
        try:
            img_gpu = _render_rgb(scene, gpu_dev, tmpdir, f"lt03_parity_{gpu_dev}")
        except RuntimeError:
            continue
        tested_any = True
        bevel_metrics.assert_finite_nonblack(img_gpu, f"lt03_{gpu_dev}")
        ratio = bevel_metrics.mean_ratio(img_cpu, img_gpu)
        print(f"  [cpu_vs_gpu/{gpu_dev}] mean_ratio={ratio:.5f}", flush=True)
        assert abs(ratio - 1.0) <= 0.02, f"CPU vs {gpu_dev} parity mismatch: mean_ratio={ratio:.5f}"

    if not tested_any:
        print("  [cpu_vs_gpu] SKIP (no CUDA/OPTIX/METAL GPU available)", flush=True)


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv if argv is None else argv
    script_args = raw[raw.index("--") + 1 :] if "--" in raw else []
    parser = argparse.ArgumentParser(description="BV-LT03 glass shadows and emission pass tests.")
    parser.add_argument("--device", default="CPU", choices=["CPU", "CUDA", "OPTIX", "METAL"])
    parser.add_argument("--only", default=None, help="Run a single named test.")
    args = parser.parse_args(script_args)

    all_tests = [
        ("sunlit_fresnel", lambda d, t: test_sunlit_glass_shadows_and_fresnel_accuracy(d, t)),
        ("sms_coexistence", lambda d, t: test_sms_coexistence(d, t)),
        ("roughness_sweep", lambda d, t: test_roughness_sweep_monotonic_no_cliff(d, t)),
        ("colored_tint", lambda d, t: test_colored_glass_tint_transmission(d, t)),
        ("behind_glass_emit", lambda d, t: test_behind_glass_emission_pass_and_combined_identity(d, t)),
        ("stock_fallback", lambda _d, t: test_stock_fallback_bit_identical(t)),
        ("osl_parity", lambda _d, t: test_osl_parity(t)),
        ("cpu_vs_gpu", lambda _d, t: test_cpu_vs_gpu_parity(t)),
    ]

    if args.only:
        selected = [(name, fn) for name, fn in all_tests if name == args.only]
        if not selected:
            known = ", ".join(name for name, _ in all_tests)
            print(f"BEVEL_LT03_ERROR: unknown test {args.only!r} (known: {known})", file=sys.stderr)
            return 2
    else:
        selected = all_tests

    failed = 0
    with tempfile.TemporaryDirectory(prefix="bevel_lt03_") as tmp:
        tmpdir = Path(tmp)
        for name, fn in selected:
            try:
                fn(args.device, tmpdir)
                print(f"BEVEL_LT03_PASS {name}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"BEVEL_LT03_FAIL {name}: {exc}", flush=True)
                traceback.print_exc()

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
