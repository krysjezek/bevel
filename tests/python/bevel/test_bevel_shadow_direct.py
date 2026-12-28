# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end GPU test suite for BV-SHADOW-DIRECT (Phase 4A, feature bit 49).

Verifies unoccluded shadow ray direct-write & shadow-queue bypass on both OPTIX and CUDA:
1. Open sunlit + area-lit scene (high unoccluded shadow ratio):
   - Combined-only (`bevel_shadow_direct=True` vs `False`): `PSNR >= 95 dB` and
     `|mean_signed_luma| < 0.001%`.
   - Also validates CUDA 2-arg padding guard when `bevel_variant_module_` is active
     (e.g. `bevel_bounded_vndf=True`) while `bevel_shadow_direct=False`.
   - Combined + Lightgroups (`BV-LT02`): `PSNR >= 95 dB` and `|mean_signed_luma| < 0.001%`
     across `Combined`, `Combined_LG_Sun`, and `Combined_LG_Area`.
   - Combined + Adaptive Sampling: `PSNR >= 90 dB` and `|mean_signed_luma| < 0.05%`.
2. Complex edge-case scene:
   - Full fallback coverage: transparent shadows (`num_hits > 0`) + `BV-GLASS-SHADOW`
     + `BV-LT03` + `BV-LT04` shadow opacity (`0.5`) + shadow catcher + world/object volume
     + light linking + AO pass + Diffuse/Glossy direct passes:
     `bevel_shadow_direct=True` vs `False` -> `PSNR >= 90 dB` across `Combined`, `DiffDir`,
     `GlossDir`, `ShadowCatcher`, and `AO`.
   - Mixed direct-write + per-ray fallback (Combined-only with transparent shadows,
     `BV-GLASS-SHADOW`, `BV-LT03`, object volume, and light linking):
     `bevel_shadow_direct=True` vs `False` -> `PSNR >= 95 dB` and
     `|mean_signed_luma| < 0.001%`.
3. Stock mode (`bevel_mode='STOCK'`):
   - Stays 100% stock & unaffected regardless of the `bevel_shadow_direct` toggle.

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_shadow_direct.py -- [--device OPTIX|CUDA]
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
import bevel_metrics as M


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _get_pass(passes: dict[str, np.ndarray], aliases: tuple[str, ...]) -> tuple[str, np.ndarray]:
    for name in aliases:
        if name in passes:
            return name, passes[name]
    raise KeyError(f"Missing pass {aliases!r}; available: {sorted(passes.keys())}")


def _assert_pass_parity(
    test: np.ndarray,
    ref: np.ndarray,
    label: str,
    *,
    min_psnr: float,
    max_signed_luma_pct: float | None = None,
    allow_zero: bool = False,
) -> None:
    if not allow_zero:
        M.assert_finite_nonblack(ref, f"{label} (ref)")
        M.assert_finite_nonblack(test, f"{label} (test)")
    else:
        assert np.all(np.isfinite(ref)), f"{label} (ref) has non-finite values"
        assert np.all(np.isfinite(test)), f"{label} (test) has non-finite values"

    peak = max(1.0, float(np.max(np.abs(ref[..., :3]))))
    p = M.psnr(test, ref, peak=peak)
    m_abs = M.max_abs(test, ref)
    msg = f"{label}: PSNR={p:.2f} dB (min {min_psnr:.1f}), max_abs={m_abs:.6g}"
    if max_signed_luma_pct is not None:
        luma_pct = _mean_signed_luma_pct(test, ref)
        msg += f", mean_signed_luma={luma_pct:+.6f}% (max {max_signed_luma_pct:.4f}%)"
        assert abs(luma_pct) < max_signed_luma_pct, f"FAIL {msg}"
    assert p >= min_psnr, f"FAIL {msg}"
    print(f"  OK {msg}", flush=True)


def _reset_scene(
    res_x: int = 64,
    res_y: int = 64,
    samples: int = 24,
    *,
    multilayer: bool = False,
    adaptive: bool = False,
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
        scene.render.image_settings.file_format = (
            'OPEN_EXR_MULTILAYER' if multilayer else 'OPEN_EXR'
        )
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = adaptive
    if adaptive:
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.adaptive_min_samples = 8
    scene.cycles.use_denoising = False
    scene.cycles.use_guiding = False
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
    scene.cycles.volume_bounces = 2
    scene.cycles.shading_system = False
    scene.render.use_compositing = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.04, 0.05, 0.07, 1.0)
        bg.inputs[1].default_value = 0.25
    scene.world = world
    return scene


def _configure_bevel(
    scene: bpy.types.Scene,
    mode: str,
    *,
    shadow_direct: bool,
    glass_shadow: bool = False,
    lt03_glass_shadows: bool = False,
    keep_variant_active: bool = False,
) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = False
    assert hasattr(c, "bevel_shadow_direct"), (
        "Expected CyclesRenderSettings.bevel_shadow_direct property"
    )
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
            "bevel_light_mixer_denoise",
            "bevel_disp_shot_freeze",
            "bevel_turbo_transport",
            "bevel_fast_volume_indirect",
            "bevel_optix_upscale2x",
            "bevel_mat08_round_edges",
            "bevel_optix_opaque",
            "bevel_perceptual_as",
        ):
            if hasattr(c, prop_name):
                setattr(c, prop_name, False)
        if hasattr(c, "bevel_bounded_vndf"):
            c.bevel_bounded_vndf = keep_variant_active
        if hasattr(c, "bevel_glass_shadow"):
            c.bevel_glass_shadow = glass_shadow
        if hasattr(c, "bevel_lt03_glass_shadows"):
            c.bevel_lt03_glass_shadows = lt03_glass_shadows
        c.bevel_shadow_direct = shadow_direct
    else:
        # Stock mode must ignore bevel_shadow_direct even if flipped on RNA.
        c.bevel_shadow_direct = shadow_direct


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
    """Standard semi-transparent material (leaves num_hits > 0 for SHADE_SHADOW)."""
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


def _make_arch_glass_mat(
    name: str,
    shadow_tint=(0.82, 0.78, 0.72, 1.0),
) -> bpy.types.Material:
    """Architectural glass (`Is Shadow Ray -> Transparent BSDF`) for BV-GLASS-SHADOW."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    lp = nt.nodes.new('ShaderNodeLightPath')
    glass = nt.nodes.new('ShaderNodeBsdfGlass')
    glass.inputs['Color'].default_value = (0.95, 0.95, 0.95, 1.0)
    glass.inputs['Roughness'].default_value = 0.02
    glass.inputs['IOR'].default_value = 1.5
    transp = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp.inputs['Color'].default_value = shadow_tint
    nt.links.new(lp.outputs['Is Shadow Ray'], mix.inputs['Fac'])
    nt.links.new(glass.outputs['BSDF'], mix.inputs[1])
    nt.links.new(transp.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _make_solid_glass_mat(name: str, color=(0.9, 0.96, 1.0, 1.0)) -> bpy.types.Material:
    """Solid glass slab for BV-LT03 clean glass shadows."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    glass = nt.nodes.new('ShaderNodeBsdfGlass')
    glass.inputs['Color'].default_value = color
    glass.inputs['Roughness'].default_value = 0.02
    glass.inputs['IOR'].default_value = 1.5
    nt.links.new(glass.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _make_volume_box_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    vol = nt.nodes.new('ShaderNodeVolumeAbsorption')
    vol.inputs['Color'].default_value = (0.7, 0.85, 0.95, 1.0)
    vol.inputs['Density'].default_value = 0.35
    nt.links.new(vol.outputs['Volume'], out.inputs['Volume'])
    return mat


def _add_sun_light(
    scene: bpy.types.Scene,
    name: str,
    *,
    energy: float = 4.0,
    color=(1.0, 0.96, 0.88),
    rotation_euler=(math.radians(32.0), math.radians(18.0), math.radians(-25.0)),
    lightgroup: str | None = None,
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type='SUN')
    ld.energy = energy
    ld.color = color
    ld.angle = math.radians(1.5)
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.rotation_euler = rotation_euler
    if lightgroup:
        lo.lightgroup = lightgroup
    return lo


def _add_area_light(
    scene: bpy.types.Scene,
    name: str,
    location,
    rotation_euler,
    *,
    energy: float = 180.0,
    size: float = 2.0,
    color=(0.92, 0.96, 1.0),
    shadow_opacity: float = 1.0,
    lightgroup: str | None = None,
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = energy
    ld.size = size
    ld.color = color
    if hasattr(ld.cycles, "bevel_shadow_opacity"):
        ld.cycles.bevel_shadow_opacity = shadow_opacity
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = location
    lo.rotation_euler = rotation_euler
    if lightgroup:
        lo.lightgroup = lightgroup
    return lo


def _render_exr_passes(scene: bpy.types.Scene, backend: str) -> dict[str, np.ndarray]:
    bevel_device_check.enable_device(scene, backend)
    with tempfile.TemporaryDirectory(prefix="bevel_sd_") as tmpdir:
        out_path = Path(tmpdir) / "render.exr"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        return M.read_exr_passes(out_path)


def _render_rgb(scene: bpy.types.Scene, backend: str) -> np.ndarray:
    bevel_device_check.enable_device(scene, backend)
    with tempfile.TemporaryDirectory(prefix="bevel_sd_") as tmpdir:
        out_path = Path(tmpdir) / "render.exr"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        return M.read_exr_rgb(out_path)


def _build_open_sunlit_scene(
    *,
    res: int = 64,
    samples: int = 24,
    with_lightgroups: bool = False,
    adaptive: bool = False,
) -> bpy.types.Scene:
    """Open sunlit + area-lit scene with high unoccluded shadow ratio."""
    scene = _reset_scene(
        res_x=res,
        res_y=res,
        samples=samples,
        multilayer=with_lightgroups,
        adaptive=adaptive,
    )
    _add_camera(scene, (0.0, -7.0, 3.6), (math.radians(66.0), 0.0, 0.0))

    mat_floor = _make_principled_mat("Floor", (0.72, 0.68, 0.62, 1.0), roughness=0.65)
    mat_matte = _make_principled_mat("MatteBox", (0.78, 0.32, 0.24, 1.0), roughness=0.5)
    mat_gloss = _make_principled_mat(
        "GlossBox", (0.28, 0.52, 0.78, 1.0), roughness=0.18, metallic=0.4
    )

    _add_plane(scene, "Floor", 20.0, (0.0, 0.0, 0.0), mat_floor)
    _add_box(scene, "BoxLeft", 1.1, 1.1, 1.2, (-1.6, 0.2, 0.6), mat_matte)
    _add_box(scene, "BoxRight", 1.0, 1.0, 1.5, (1.5, -0.3, 0.75), mat_gloss)

    lg_sun = None
    lg_area = None
    if with_lightgroups:
        vl = scene.view_layers[0]
        vl.lightgroups.add(name="LG_Sun")
        vl.lightgroups.add(name="LG_Area")
        lg_sun = "LG_Sun"
        lg_area = "LG_Area"

    _add_sun_light(scene, "Sun", energy=4.5, lightgroup=lg_sun)
    _add_area_light(
        scene,
        "AreaFill",
        (-2.5, -2.5, 4.5),
        (math.radians(28.0), math.radians(-22.0), 0.0),
        energy=220.0,
        size=2.2,
        lightgroup=lg_area,
    )
    return scene


def _build_complex_edge_scene(
    *,
    res: int = 64,
    samples: int = 20,
    enable_fallback_features: bool = True,
) -> bpy.types.Scene:
    """Complex scene exercising transparent shadows, BV-GLASS-SHADOW, BV-LT03, BV-LT04,
    shadow catcher, world + object volumes, light linking, AO pass, and light passes."""
    scene = _reset_scene(
        res_x=res,
        res_y=res,
        samples=samples,
        multilayer=enable_fallback_features,
    )
    _add_camera(scene, (0.0, -7.5, 3.8), (math.radians(65.0), 0.0, 0.0))

    mat_floor = _make_principled_mat("Floor", (0.68, 0.66, 0.62, 1.0), roughness=0.55)
    mat_gloss = _make_principled_mat(
        "GlossReceiver", (0.85, 0.72, 0.58, 1.0), roughness=0.12, metallic=0.6
    )
    mat_transp = _make_transparent_shadow_mat("TranspBlocker")
    mat_arch_glass = _make_arch_glass_mat("ArchGlass")
    mat_solid_glass = _make_solid_glass_mat("SolidGlass")
    mat_vol_box = _make_volume_box_mat("VolumeBox")

    floor = _add_plane(scene, "Floor", 18.0, (0.0, 0.0, 0.0), mat_floor)
    gloss_box = _add_box(scene, "GlossReceiver", 1.2, 1.2, 0.9, (1.6, 0.2, 0.45), mat_gloss)
    _add_box(scene, "TranspBlocker", 1.1, 0.15, 1.4, (-1.8, -0.8, 0.9), mat_transp)
    _add_box(scene, "ArchGlassPane", 1.1, 0.08, 1.4, (-0.3, -0.6, 0.9), mat_arch_glass)
    _add_box(scene, "SolidGlassSlab", 1.0, 0.12, 1.3, (1.0, -1.0, 0.85), mat_solid_glass)
    _add_box(scene, "ObjectVolume", 1.6, 1.6, 1.4, (-1.4, 1.2, 0.7), mat_vol_box)

    if enable_fallback_features:
        catcher = _add_plane(scene, "ShadowCatcher", 4.0, (0.0, -2.6, 0.02), mat_floor)
        catcher.is_shadow_catcher = True

        # Add world volume scatter so world-volume shadow stack marching is exercised.
        w_nt = scene.world.node_tree
        w_out = next(n for n in w_nt.nodes if n.type == 'OUTPUT_WORLD')
        w_vol = w_nt.nodes.new('ShaderNodeVolumeScatter')
        w_vol.inputs['Color'].default_value = (0.8, 0.85, 0.9, 1.0)
        w_vol.inputs['Density'].default_value = 0.02
        w_nt.links.new(w_vol.outputs['Volume'], w_out.inputs['Volume'])

        vl = scene.view_layers[0]
        vl.use_pass_ambient_occlusion = True
        vl.use_pass_diffuse_direct = True
        vl.use_pass_glossy_direct = True
        vl.cycles.use_pass_shadow_catcher = True

    _add_sun_light(scene, "Sun", energy=4.0)
    area = _add_area_light(
        scene,
        "AreaSoft",
        (2.4, -2.8, 4.2),
        (math.radians(30.0), math.radians(24.0), 0.0),
        energy=240.0,
        size=1.8,
        shadow_opacity=0.5 if enable_fallback_features else 1.0,
    )

    # Light linking: link a dedicated accent light only to the floor + glossy receiver.
    linked_light = _add_area_light(
        scene,
        "LinkedAccent",
        (-2.8, -2.0, 3.5),
        (math.radians(35.0), math.radians(-30.0), 0.0),
        energy=160.0,
        size=1.2,
        color=(1.0, 0.82, 0.65),
    )
    if hasattr(linked_light, "light_linking"):
        link_col = bpy.data.collections.new("LinkedTargets")
        scene.collection.children.link(link_col)
        link_col.objects.link(floor)
        link_col.objects.link(gloss_box)
        linked_light.light_linking.receiver_collection = link_col
    _ = area
    return scene


def test_open_sunlit_parity(backend: str) -> None:
    print(f"[{backend}] 1. Open sunlit + area-lit Combined parity (incl. 2-arg CUDA guard)", flush=True)
    scene = _build_open_sunlit_scene(res=64, samples=24)

    # Reference: Bevel variant active (`keep_variant_active=True`) with `bevel_shadow_direct=False`
    # — exercises the CUDA 2-arg padding guard in `CUDADeviceQueue::enqueue`.
    _configure_bevel(scene, 'BEVEL', shadow_direct=False, keep_variant_active=True)
    ref = _render_rgb(scene, backend)

    _configure_bevel(scene, 'BEVEL', shadow_direct=True, keep_variant_active=True)
    test = _render_rgb(scene, backend)

    _assert_pass_parity(
        test, ref, f"{backend}/open_sunlit/Combined", min_psnr=95.0, max_signed_luma_pct=0.001
    )


def test_lightgroups_and_adaptive_parity(backend: str) -> None:
    print(f"[{backend}] 2. Lightgroups (BV-LT02) + Adaptive Sampling parity", flush=True)
    # 2a. Lightgroups pass parity
    scene_lg = _build_open_sunlit_scene(res=64, samples=24, with_lightgroups=True)
    _configure_bevel(scene_lg, 'BEVEL', shadow_direct=False)
    passes_ref = _render_exr_passes(scene_lg, backend)

    _configure_bevel(scene_lg, 'BEVEL', shadow_direct=True)
    passes_test = _render_exr_passes(scene_lg, backend)

    for pass_name in ("Combined", "Combined_LG_Sun", "Combined_LG_Area"):
        assert pass_name in passes_ref and pass_name in passes_test, (
            f"Missing pass {pass_name!r}; got {sorted(passes_test.keys())}"
        )
        _assert_pass_parity(
            passes_test[pass_name],
            passes_ref[pass_name],
            f"{backend}/lightgroups/{pass_name}",
            min_psnr=95.0,
            max_signed_luma_pct=0.001,
        )

    # 2b. Adaptive sampling buffer parity
    scene_as = _build_open_sunlit_scene(res=64, samples=32, adaptive=True)
    _configure_bevel(scene_as, 'BEVEL', shadow_direct=False)
    ref_as = _render_rgb(scene_as, backend)

    _configure_bevel(scene_as, 'BEVEL', shadow_direct=True)
    test_as = _render_rgb(scene_as, backend)

    _assert_pass_parity(
        test_as, ref_as, f"{backend}/adaptive/Combined", min_psnr=90.0, max_signed_luma_pct=0.05
    )


def test_complex_edge_cases(backend: str) -> None:
    print(f"[{backend}] 3. Complex edge-case scene (all fallback + in-filter paths)", flush=True)
    # 3a. Full multi-pass + LT04 + ShadowCatcher + World/Object Volume + AO + Light Passes
    scene_full = _build_complex_edge_scene(res=64, samples=20, enable_fallback_features=True)
    _configure_bevel(
        scene_full,
        'BEVEL',
        shadow_direct=False,
        glass_shadow=True,
        lt03_glass_shadows=True,
    )
    passes_ref = _render_exr_passes(scene_full, backend)

    _configure_bevel(
        scene_full,
        'BEVEL',
        shadow_direct=True,
        glass_shadow=True,
        lt03_glass_shadows=True,
    )
    passes_test = _render_exr_passes(scene_full, backend)

    pass_specs = (
        ("Combined", ("Combined",)),
        ("DiffDir", ("DiffDir", "Diffuse Direct")),
        ("GlossDir", ("GlossDir", "Glossy Direct")),
        ("ShadowCatcher", ("Shadow Catcher", "ShadowCatcher")),
        ("AO", ("AO", "Ambient Occlusion")),
    )
    for label, aliases in pass_specs:
        _, ref_arr = _get_pass(passes_ref, aliases)
        _, test_arr = _get_pass(passes_test, aliases)
        _assert_pass_parity(
            test_arr,
            ref_arr,
            f"{backend}/complex_full/{label}",
            min_psnr=90.0,
        )

    # 3b. Combined-only with transparent shadows + BV-GLASS-SHADOW + BV-LT03 + object volume
    #     + light linking: exercises BOTH direct-write fast-path AND per-ray fallback together!
    scene_mixed = _build_complex_edge_scene(res=64, samples=24, enable_fallback_features=False)
    _configure_bevel(
        scene_mixed,
        'BEVEL',
        shadow_direct=False,
        glass_shadow=True,
        lt03_glass_shadows=True,
    )
    ref_mixed = _render_rgb(scene_mixed, backend)

    _configure_bevel(
        scene_mixed,
        'BEVEL',
        shadow_direct=True,
        glass_shadow=True,
        lt03_glass_shadows=True,
    )
    test_mixed = _render_rgb(scene_mixed, backend)

    _assert_pass_parity(
        test_mixed,
        ref_mixed,
        f"{backend}/complex_mixed/Combined",
        min_psnr=95.0,
        max_signed_luma_pct=0.001,
    )


def test_stock_mode_invariance(backend: str) -> None:
    print(f"[{backend}] 4. Stock mode invariance (bevel_mode='STOCK')", flush=True)
    scene = _build_open_sunlit_scene(res=64, samples=16)

    _configure_bevel(scene, 'STOCK', shadow_direct=False)
    ref_stock = _render_rgb(scene, backend)

    _configure_bevel(scene, 'STOCK', shadow_direct=True)
    test_stock = _render_rgb(scene, backend)

    _assert_pass_parity(
        test_stock,
        ref_stock,
        f"{backend}/stock_invariance/Combined",
        min_psnr=95.0,
        max_signed_luma_pct=0.001,
    )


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
    parser = argparse.ArgumentParser(description="E2E GPU test for BV-SHADOW-DIRECT.")
    parser.add_argument(
        "--device",
        default=None,
        choices=["OPTIX", "CUDA"],
        help="Run only on a specific GPU backend (default: both OPTIX and CUDA).",
    )
    args = parser.parse_args(argv)

    backends = _available_gpu_backends(args.device)
    if not backends:
        print("BEVEL_SHADOW_DIRECT_ERROR: no OPTIX or CUDA GPU backend available", file=sys.stderr)
        return 1

    tests = [
        ("open_sunlit_parity", test_open_sunlit_parity),
        ("lightgroups_and_adaptive_parity", test_lightgroups_and_adaptive_parity),
        ("complex_edge_cases", test_complex_edge_cases),
        ("stock_mode_invariance", test_stock_mode_invariance),
    ]

    failures: list[str] = []
    for backend in backends:
        for name, fn in tests:
            try:
                fn(backend)
                print(f"BEVEL_SHADOW_DIRECT_PASS {backend}:{name}", flush=True)
            except Exception as exc:
                failures.append(f"{backend}:{name}: {exc}")
                print(f"BEVEL_SHADOW_DIRECT_FAIL {backend}:{name}: {exc}", flush=True)
                traceback.print_exc()

    if failures:
        print(f"BEVEL_SHADOW_DIRECT_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_SHADOW_DIRECT_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
