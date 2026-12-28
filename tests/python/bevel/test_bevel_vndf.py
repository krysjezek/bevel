# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-P1-4
"""BV-P1-4: Bounded VNDF GGX Sampling furnace, variance-reduction, and clamping tests.

Validates Bounded VNDF GGX sampling (active in Bevel Engine mode, off in Stock Cycles mode)
across CPU, CUDA, and OptiX:

1. `test_white_furnace_unbiased_isotropic_and_anisotropic`:
   Constant white environment (`Background(1, 1, 1)`), zero clamping, 1024 spp on 32x32 frames.
   Verifies zero energy bias (`|mean(bevel) / mean(stock) - 1.0| < 0.005`) across:
   - Isotropic metallic Principled BSDF (`Metallic=1.0`, `Base Color=(1,1,1)`) at roughness
     0.15, 0.45, and 0.85.
   - Single-scatter isotropic Glossy BSDF (`GGX`, roughness 0.85).
   - Anisotropic metallic plate (`Roughness=0.6`, `Anisotropic=0.85`) at oblique incidence.
   - Transmissive/refractive GGX glass (`bsdf_microfacet_ggx_glass`: Principled BSDF with
     `IOR=1.45, Roughness=0.45, Transmission Weight=1.0`, plus pure `Glass BSDF` GGX).

2. `test_grazing_glossy_variance_reduction`:
   Grazing-angle camera (~75-82 deg incidence) viewing rough metallic (`Roughness=0.75,
   Metallic=1.0`) and rough glossy dielectric (`Roughness=0.75, Specular IOR Level=1.0,
   Metallic=0.0`) planes lit by a smooth directional environment gradient + grazing soft area
   light. Renders a 1024 spp 48x48 reference and 8 independent 16 spp seeds in STOCK vs BEVEL.
   Asserts unbiased mean (`|mean_bevel - mean_ref| / mean_ref < 0.01`) and strictly lower
   variance / MSE in BEVEL (>= 10% MSE and variance reduction at grazing high roughness).

3. `test_stock_mode_unchanged_and_clamped_shift_check`:
   Verifies Stock mode determinism/invariance and checks a multi-bounce indirect glossy scene
   with `sample_clamp_indirect=10.0` (128 spp, 48x48): finite, non-black, and reports exact
   mean luminance delta between BEVEL and STOCK (`< 2.0%`).

Usage:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_vndf.py -- [--device CPU|CUDA|OPTIX] [-v]
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402
import numpy as np  # noqa: E402

import bevel_device_check as D  # noqa: E402
import bevel_metrics as M  # noqa: E402

DEVICE: str = "CPU"

# Independent seeds for multi-seed variance estimation (distinct from reference seed).
VARIANCE_SEEDS: tuple[int, ...] = (11, 23, 37, 53, 71, 89, 107, 131)
REFERENCE_SEED: int = 1001

# Unrelated Bevel switches disabled during VNDF isolation tests so only Bounded VNDF differs
# between STOCK and BEVEL modes.
_ISOLATE_OFF_PROPS: tuple[str, ...] = (
    "bevel_omm",
    "bevel_animated_seed",
    "bevel_adaptive_budget",
    "bevel_path_pool",
    "bevel_balanced_tiles",
    "bevel_denoise_bump_normal",
    "bevel_temporal",
    "bevel_pipe_image_dedupe",
    "bevel_pipe_vram_hygiene",
    "bevel_pipe_auto_evict",
)


# --------------------------------------------------------------------------------------------
# Scene & render helpers.


def _reset_scene() -> bpy.types.Scene:
    """Reset to a clean empty factory scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def _configure_device_and_render(
    scene: bpy.types.Scene,
    device: str,
    res_x: int,
    res_y: int,
    samples: int,
    *,
    max_bounces: int = 12,
    diffuse_bounces: int = 4,
    glossy_bounces: int = 8,
    transmission_bounces: int = 12,
    sample_clamp_direct: float = 0.0,
    sample_clamp_indirect: float = 0.0,
) -> str:
    """Configure deterministic Cycles settings and enable the requested device."""
    device_key = D.enable_device(scene, device)

    r = scene.render
    r.engine = 'CYCLES'
    r.resolution_x = res_x
    r.resolution_y = res_y
    r.resolution_percentage = 100
    r.threads_mode = 'AUTO'
    r.use_persistent_data = False
    r.use_compositing = False
    r.use_sequencer = False
    r.dither_intensity = 0.0

    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_animated_seed = False
    if hasattr(c, "use_guiding"):
        c.use_guiding = False
    if hasattr(c, "use_light_tree"):
        c.use_light_tree = False
    c.max_bounces = max_bounces
    c.diffuse_bounces = diffuse_bounces
    c.glossy_bounces = glossy_bounces
    c.transmission_bounces = transmission_bounces
    c.transparent_max_bounces = 8
    c.min_light_bounces = min(8, max_bounces)
    c.min_transparent_bounces = 8
    c.blur_glossy = 0.0
    c.caustics_reflective = True
    c.caustics_refractive = True
    c.sample_clamp_direct = sample_clamp_direct
    c.sample_clamp_indirect = sample_clamp_indirect

    return device_key


def _set_bevel_mode(
    scene: bpy.types.Scene,
    mode: str,
    seed: int,
    *,
    bounded_vndf: bool | None = None,
    overrides: dict[str, object] | None = None,
) -> None:
    """Switch between STOCK (Heitz 2018) and BEVEL (Bounded VNDF GGX) cleanly."""
    c = scene.cycles
    c.bevel_mode = mode
    c.seed = seed
    c.use_animated_seed = False
    c.bevel_omm = False
    c.bevel_animated_seed = False
    for prop in _ISOLATE_OFF_PROPS:
        if hasattr(c, prop):
            setattr(c, prop, False)
    if hasattr(c, "bevel_bounded_vndf"):
        c.bevel_bounded_vndf = (mode == 'BEVEL') if bounded_vndf is None else bool(bounded_vndf)
    if overrides:
        for prop, value in overrides.items():
            if hasattr(c, prop):
                setattr(c, prop, value)
    scene.update_tag()


def _render_exr(scene: bpy.types.Scene, out_dir: Path, tag: str) -> np.ndarray:
    """Render `scene` to a 32-bit float linear EXR and return HxWx4 float32 RGBA."""
    path = out_dir / f"{tag}.exr"
    img = scene.render.image_settings
    if hasattr(img, "media_type"):
        img.media_type = 'IMAGE'
    img.file_format = 'OPEN_EXR'
    img.color_mode = 'RGBA'
    img.color_depth = '32'
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True, scene=scene.name)
    return M.read_rgba(path)


def _rmse_rgb(a: np.ndarray, b: np.ndarray) -> float:
    """Root mean squared error across RGB channels in float64."""
    diff = a[..., :3].astype(np.float64) - b[..., :3].astype(np.float64)
    return float(math.sqrt(float(np.mean(diff * diff))))


def _add_camera(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    cam_type: str = 'PERSP',
    lens: float = 50.0,
    ortho_scale: float = 2.0,
) -> bpy.types.Object:
    cam = bpy.data.cameras.new(name)
    cam.type = cam_type
    if cam_type == 'ORTHO':
        cam.ortho_scale = ortho_scale
    else:
        cam.lens = lens
    cam.clip_start = 0.05
    cam.clip_end = 200.0
    obj = bpy.data.objects.new(name, cam)
    obj.location = location
    direction = Vector(target) - Vector(location)
    obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(obj)
    scene.camera = obj
    return obj


def _add_area_light(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    energy: float,
    size: float,
    size_y: float | None = None,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name, type='AREA')
    ldata.energy = energy
    ldata.color = color
    ldata.size = size
    if size_y is not None:
        ldata.shape = 'RECTANGLE'
        ldata.size_y = size_y
    else:
        ldata.shape = 'SQUARE'
    obj = bpy.data.objects.new(name, ldata)
    obj.location = location
    direction = Vector(target) - Vector(location)
    obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(obj)
    return obj


def _shade_smooth(obj: bpy.types.Object) -> None:
    for poly in obj.data.polygons:
        poly.use_smooth = True


def _add_uv_sphere(
    scene: bpy.types.Scene,
    name: str,
    mat: bpy.types.Material,
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 1.0,
    segments: int = 64,
    ring_count: int = 32,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments,
        ring_count=ring_count,
        radius=radius,
        location=location,
    )
    obj = bpy.context.active_object
    obj.name = name
    _shade_smooth(obj)
    obj.data.materials.append(mat)
    return obj


def _add_uv_quad(
    scene: bpy.types.Scene,
    name: str,
    verts: list[tuple[float, float, float]],
    mat: bpy.types.Material,
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """Create a single quad mesh with an explicit [0, 1] UV map (required for tangent/anisotropy)."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for i, co in enumerate(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        uv.data[i].uv = co
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    scene.collection.objects.link(obj)
    return obj


def _set_constant_world(
    scene: bpy.types.Scene,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    strength: float = 1.0,
    sampling_method: str = 'NONE',
) -> None:
    world = bpy.data.worlds.new("FurnaceWorld")
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    world.cycles.sampling_method = sampling_method
    scene.world = world


def _set_directional_gradient_world(scene: bpy.types.Scene) -> None:
    """Smooth directional environment gradient oriented toward the grazing reflection lobe."""
    world = bpy.data.worlds.new("GrazingGradientWorld")
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    dot_node = nt.nodes.new("ShaderNodeVectorMath")
    dot_node.operation = 'DOT_PRODUCT'
    # Aligns with the grazing reflection hemisphere (+Y forward, slight +Z elevation).
    dot_node.inputs[1].default_value = (0.0, 0.96, 0.28)

    clamp_node = nt.nodes.new("ShaderNodeClamp")
    clamp_node.inputs["Min"].default_value = 0.0
    clamp_node.inputs["Max"].default_value = 1.0

    pow_node = nt.nodes.new("ShaderNodeMath")
    pow_node.operation = 'POWER'
    pow_node.inputs[1].default_value = 2.0

    mul_add = nt.nodes.new("ShaderNodeMath")
    mul_add.operation = 'MULTIPLY_ADD'
    mul_add.inputs[1].default_value = 2.4
    mul_add.inputs[2].default_value = 0.4

    bg.inputs["Color"].default_value = (1.0, 0.96, 0.90, 1.0)
    nt.links.new(tex_coord.outputs["Generated"], dot_node.inputs[0])
    nt.links.new(dot_node.outputs["Value"], clamp_node.inputs["Value"])
    nt.links.new(clamp_node.outputs["Result"], pow_node.inputs[0])
    nt.links.new(pow_node.outputs["Value"], mul_add.inputs[0])
    nt.links.new(mul_add.outputs["Value"], bg.inputs["Strength"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    world.cycles.sampling_method = 'AUTOMATIC'
    scene.world = world


# --------------------------------------------------------------------------------------------
# Material builders.


def _make_principled_mat(
    name: str,
    *,
    base_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    ior: float = 1.5,
    specular_ior_level: float = 0.5,
    anisotropic: float = 0.0,
    anisotropic_rotation: float = 0.0,
    transmission_weight: float = 0.0,
    distribution: str = 'MULTI_GGX',
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.distribution = distribution
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Specular IOR Level"].default_value = specular_ior_level
    bsdf.inputs["Specular Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Anisotropic"].default_value = anisotropic
    bsdf.inputs["Anisotropic Rotation"].default_value = anisotropic_rotation
    bsdf.inputs["Transmission Weight"].default_value = transmission_weight
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_glossy_mat(
    name: str,
    *,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    roughness: float = 0.5,
    distribution: str = 'GGX',
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfGlossy")
    bsdf.distribution = distribution
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_glass_mat(
    name: str,
    *,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    roughness: float = 0.45,
    ior: float = 1.45,
    distribution: str = 'GGX',
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfGlass")
    bsdf.distribution = distribution
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _sphere_mask(res: int, ortho_scale: float, radius: float = 1.0) -> np.ndarray:
    """Boolean mask of pixels strictly inside a centered orthographic sphere silhouette."""
    coords = ((np.arange(res, dtype=np.float64) + 0.5) / float(res) - 0.5) * ortho_scale
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    return (xx * xx + yy * yy) < (0.98 * radius) ** 2


# --------------------------------------------------------------------------------------------
# Scene builders.


def _build_furnace_scene(
    device: str,
    geometry: str,
    mat_builder,
    *,
    res: int = 32,
    samples: int = 1024,
) -> tuple[bpy.types.Scene, np.ndarray]:
    """Build a white-furnace scene for one material and return `(scene, object_mask)`."""
    scene = _reset_scene()
    _configure_device_and_render(
        scene,
        device,
        res,
        res,
        samples,
        max_bounces=16,
        diffuse_bounces=4,
        glossy_bounces=8,
        transmission_bounces=12,
        sample_clamp_direct=0.0,
        sample_clamp_indirect=0.0,
    )
    # sampling_method='NONE' forces 100% of illumination through BSDF VNDF sampling so any PDF
    # or normalization bias is exposed directly without background MIS dilution.
    _set_constant_world(scene, (1.0, 1.0, 1.0), strength=1.0, sampling_method='NONE')

    mat = mat_builder()
    if geometry == "sphere":
        ortho_scale = 2.02
        _add_uv_sphere(scene, "FurnaceSphere", mat, location=(0.0, 0.0, 0.0), radius=1.0)
        _add_camera(
            scene,
            "FurnaceCam",
            location=(0.0, -4.0, 0.0),
            target=(0.0, 0.0, 0.0),
            cam_type='ORTHO',
            ortho_scale=ortho_scale,
        )
        mask = _sphere_mask(res, ortho_scale, radius=1.0)
    elif geometry == "oblique_plate":
        # Tilted ~67.8 deg from normal with ~111 deg tangent azimuth so anisotropic stretch
        # (alpha_x != alpha_y) and bounded spherical-cap truncation are heavily exercised.
        s = 6.0
        _add_uv_quad(
            scene,
            "FurnaceAnisoPlate",
            [(-s, -s, 0.0), (s, -s, 0.0), (s, s, 0.0), (-s, s, 0.0)],
            mat,
            location=(0.0, 0.0, 0.0),
            rotation_euler=(math.radians(28.0), math.radians(12.0), math.radians(20.0)),
        )
        _add_camera(
            scene,
            "FurnaceCam",
            location=(0.0, -6.0, 0.0),
            target=(0.0, 0.0, 0.0),
            cam_type='ORTHO',
            ortho_scale=2.0,
        )
        mask = np.ones((res, res), dtype=bool)
    else:
        raise ValueError(f"Unknown furnace geometry: {geometry!r}")

    return scene, mask


def _build_grazing_variance_scene(
    device: str,
    *,
    res: int = 48,
    samples: int = 16,
) -> bpy.types.Scene:
    """Grazing-angle (~75-82 deg) rough metallic + glossy dielectric split plane scene."""
    scene = _reset_scene()
    _configure_device_and_render(
        scene,
        device,
        res,
        res,
        samples,
        max_bounces=4,
        diffuse_bounces=2,
        glossy_bounces=4,
        transmission_bounces=2,
        sample_clamp_direct=0.0,
        sample_clamp_indirect=0.0,
    )
    _set_directional_gradient_world(scene)

    mat_metal = _make_principled_mat(
        "GrazingRoughMetal",
        base_color=(0.92, 0.92, 0.92),
        metallic=1.0,
        roughness=0.75,
    )
    mat_dielectric = _make_principled_mat(
        "GrazingRoughDielectric",
        base_color=(0.02, 0.02, 0.02),
        metallic=0.0,
        roughness=0.75,
        ior=1.5,
        specular_ior_level=1.0,
    )

    # Left half (x in [-10, 0]): rough metallic; right half (x in [0, 10]): rough glossy dielectric.
    _add_uv_quad(
        scene,
        "GrazingMetalPlane",
        [(-10.0, -4.0, 0.0), (0.0, -4.0, 0.0), (0.0, 25.0, 0.0), (-10.0, 25.0, 0.0)],
        mat_metal,
    )
    _add_uv_quad(
        scene,
        "GrazingDielectricPlane",
        [(0.0, -4.0, 0.0), (10.0, -4.0, 0.0), (10.0, 25.0, 0.0), (0.0, 25.0, 0.0)],
        mat_dielectric,
    )

    # Camera at (0, -4.0, 0.82) looking at (0, 0, 0) with 260 mm telephoto lens:
    # center incidence = 78.4 deg, full frame spans 74.5 deg (bottom) to 82.4 deg (top),
    # 100% surface coverage with zero sky leakage.
    _add_camera(
        scene,
        "GrazingCam",
        location=(0.0, -4.0, 0.82),
        target=(0.0, 0.0, 0.0),
        cam_type='PERSP',
        lens=260.0,
    )

    # Broad soft grazing area light (~76.9 deg incidence) in the specular reflection direction.
    _add_area_light(
        scene,
        "GrazingSoftbox",
        location=(0.0, 6.0, 1.4),
        target=(0.0, 0.0, 0.0),
        energy=100.0,
        size=6.0,
        size_y=2.0,
        color=(1.0, 0.97, 0.92),
    )
    return scene


def _build_clamped_indirect_glossy_scene(
    device: str,
    *,
    res: int = 48,
    samples: int = 128,
) -> bpy.types.Scene:
    """Multi-bounce rough glossy studio nook with `sample_clamp_indirect=10.0`."""
    scene = _reset_scene()
    _configure_device_and_render(
        scene,
        device,
        res,
        res,
        samples,
        max_bounces=8,
        diffuse_bounces=4,
        glossy_bounces=6,
        transmission_bounces=4,
        sample_clamp_direct=0.0,
        sample_clamp_indirect=10.0,
    )
    _set_constant_world(scene, (0.12, 0.14, 0.18), strength=0.25, sampling_method='NONE')

    mat_floor = _make_principled_mat(
        "ClampedRoughFloor",
        base_color=(0.82, 0.80, 0.76),
        metallic=1.0,
        roughness=0.60,
    )
    mat_back = _make_principled_mat(
        "ClampedGlossyBack",
        base_color=(0.74, 0.78, 0.84),
        metallic=0.85,
        roughness=0.70,
    )
    mat_side = _make_principled_mat(
        "ClampedDielectricSide",
        base_color=(0.30, 0.24, 0.22),
        metallic=0.0,
        roughness=0.55,
        specular_ior_level=1.0,
    )
    mat_sphere_metal = _make_principled_mat(
        "ClampedMetalSphere",
        base_color=(0.90, 0.84, 0.76),
        metallic=1.0,
        roughness=0.45,
    )
    mat_sphere_diel = _make_principled_mat(
        "ClampedDielectricSphere",
        base_color=(0.18, 0.28, 0.44),
        metallic=0.0,
        roughness=0.65,
        specular_ior_level=1.0,
    )

    # Studio floor + back wall + right reflector wall to drive rich multi-bounce glossy transport.
    _add_uv_quad(
        scene,
        "Floor",
        [(-4.0, -4.0, 0.0), (4.0, -4.0, 0.0), (4.0, 4.0, 0.0), (-4.0, 4.0, 0.0)],
        mat_floor,
    )
    _add_uv_quad(
        scene,
        "BackWall",
        [(-4.0, 2.2, 0.0), (4.0, 2.2, 0.0), (4.0, 2.2, 4.5), (-4.0, 2.2, 4.5)],
        mat_back,
    )
    _add_uv_quad(
        scene,
        "SideWall",
        [(2.6, 2.5, 0.0), (2.6, -3.0, 0.0), (2.6, -3.0, 4.5), (2.6, 2.5, 4.5)],
        mat_side,
    )

    _add_uv_sphere(
        scene, "MetalSphere", mat_sphere_metal, location=(-0.55, 0.2, 0.65), radius=0.65
    )
    _add_uv_sphere(
        scene, "DielSphere", mat_sphere_diel, location=(0.75, 0.6, 0.55), radius=0.55
    )

    _add_camera(
        scene,
        "ClampedCam",
        location=(-0.3, -3.4, 1.35),
        target=(0.1, 0.4, 0.55),
        cam_type='PERSP',
        lens=42.0,
    )
    _add_area_light(
        scene,
        "KeySoftbox",
        location=(-2.2, -1.2, 2.8),
        target=(0.2, 0.5, 0.4),
        energy=220.0,
        size=1.4,
        size_y=1.0,
        color=(1.0, 0.96, 0.90),
    )
    return scene


# --------------------------------------------------------------------------------------------
# Tests.


class BoundedVndfTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="bevel_vndf_")
        self.out = Path(self._td.name)
        scene = _reset_scene()
        try:
            self.device_key = D.enable_device(scene, DEVICE)
        except (RuntimeError, ValueError) as exc:
            self._td.cleanup()
            self.skipTest(f"Device {DEVICE} unavailable: {exc}")

    def tearDown(self):
        self._td.cleanup()

    def test_white_furnace_unbiased_isotropic_and_anisotropic(self):
        """White furnace test: zero energy bias (< 0.5%) across iso/aniso GGX & GGX glass."""
        cases = (
            (
                "metallic_iso_r015",
                "sphere",
                lambda: _make_principled_mat(
                    "FurnaceMetalR015", base_color=(1.0, 1.0, 1.0), metallic=1.0, roughness=0.15
                ),
            ),
            (
                "metallic_iso_r045",
                "sphere",
                lambda: _make_principled_mat(
                    "FurnaceMetalR045", base_color=(1.0, 1.0, 1.0), metallic=1.0, roughness=0.45
                ),
            ),
            (
                "metallic_iso_r085",
                "sphere",
                lambda: _make_principled_mat(
                    "FurnaceMetalR085", base_color=(1.0, 1.0, 1.0), metallic=1.0, roughness=0.85
                ),
            ),
            (
                "glossy_ggx_r085",
                "sphere",
                lambda: _make_glossy_mat(
                    "FurnaceGlossyGGXR085",
                    color=(1.0, 1.0, 1.0),
                    roughness=0.85,
                    distribution='GGX',
                ),
            ),
            (
                "metallic_aniso_r060",
                "oblique_plate",
                lambda: _make_principled_mat(
                    "FurnaceMetalAnisoR060",
                    base_color=(1.0, 1.0, 1.0),
                    metallic=1.0,
                    roughness=0.60,
                    anisotropic=0.85,
                    anisotropic_rotation=0.25,
                ),
            ),
            (
                "glass_principled_r045",
                "sphere",
                lambda: _make_principled_mat(
                    "FurnaceGlassPrincipledR045",
                    base_color=(1.0, 1.0, 1.0),
                    metallic=0.0,
                    ior=1.45,
                    roughness=0.45,
                    transmission_weight=1.0,
                ),
            ),
            (
                "glass_bsdf_ggx_r045",
                "sphere",
                lambda: _make_glass_mat(
                    "FurnaceGlassBSDFR045",
                    color=(1.0, 1.0, 1.0),
                    ior=1.45,
                    roughness=0.45,
                    distribution='GGX',
                ),
            ),
        )

        for name, geometry, mat_builder in cases:
            with self.subTest(material=name, device=DEVICE):
                scene, obj_mask = _build_furnace_scene(
                    DEVICE, geometry, mat_builder, res=32, samples=1024
                )

                _set_bevel_mode(scene, 'STOCK', seed=17)
                stock = _render_exr(scene, self.out, f"furnace_{name}_stock")
                M.assert_finite_nonblack(stock, f"furnace_{name}_stock")

                _set_bevel_mode(scene, 'BEVEL', seed=17)
                bevel = _render_exr(scene, self.out, f"furnace_{name}_bevel")
                M.assert_finite_nonblack(bevel, f"furnace_{name}_bevel")

                full_ratio = M.mean_ratio(stock, bevel)
                stock_luma = M.luma709(stock)
                bevel_luma = M.luma709(bevel)
                obj_mean_stock = float(np.mean(stock_luma[obj_mask], dtype=np.float64))
                obj_mean_bevel = float(np.mean(bevel_luma[obj_mask], dtype=np.float64))
                self.assertGreater(obj_mean_stock, 0.25, f"{name}: unexpectedly dark stock furnace")
                obj_ratio = obj_mean_bevel / obj_mean_stock

                psnr_val = M.psnr(stock, bevel)
                rmse_val = _rmse_rgb(stock, bevel)
                print(
                    f"[BV-P1-4] Furnace {name:22s} ({self.device_key}): "
                    f"stock={obj_mean_stock:.5f} bevel={obj_mean_bevel:.5f} "
                    f"obj_bias={(obj_ratio - 1.0) * 100.0:+.3f}% "
                    f"full_bias={(full_ratio - 1.0) * 100.0:+.3f}% "
                    f"psnr={psnr_val:.2f}dB rmse={rmse_val:.5f}",
                    flush=True,
                )

                self.assertLess(
                    abs(full_ratio - 1.0),
                    0.005,
                    f"{name}: full-frame furnace bias {(full_ratio - 1.0) * 100.0:+.3f}% >= 0.5%",
                )
                self.assertLess(
                    abs(obj_ratio - 1.0),
                    0.005,
                    f"{name}: object-region furnace bias {(obj_ratio - 1.0) * 100.0:+.3f}% >= 0.5%",
                )

    def test_grazing_glossy_variance_reduction(self):
        """Grazing rough metal/glossy plane: unbiased mean & >=10% lower MSE/variance in BEVEL."""
        res = 48
        scene = _build_grazing_variance_scene(DEVICE, res=res, samples=1024)

        _set_bevel_mode(scene, 'STOCK', seed=REFERENCE_SEED)
        ref = _render_exr(scene, self.out, "grazing_ref_1024")
        M.assert_finite_nonblack(ref, "grazing_ref_1024")

        scene.cycles.samples = 16
        stock_runs: list[np.ndarray] = []
        bevel_runs: list[np.ndarray] = []
        for seed in VARIANCE_SEEDS:
            _set_bevel_mode(scene, 'STOCK', seed=seed)
            s_img = _render_exr(scene, self.out, f"grazing_stock_s{seed}")
            M.assert_finite_nonblack(s_img, f"grazing_stock_s{seed}")
            stock_runs.append(s_img)

            _set_bevel_mode(scene, 'BEVEL', seed=seed)
            b_img = _render_exr(scene, self.out, f"grazing_bevel_s{seed}")
            M.assert_finite_nonblack(b_img, f"grazing_bevel_s{seed}")
            bevel_runs.append(b_img)

        ref_rgb = ref[..., :3].astype(np.float64)
        stock_stack = np.stack([im[..., :3].astype(np.float64) for im in stock_runs], axis=0)
        bevel_stack = np.stack([im[..., :3].astype(np.float64) for im in bevel_runs], axis=0)

        def _region_metrics(col_slice: slice) -> dict[str, float]:
            r_sub = ref_rgb[:, col_slice, :]
            s_sub = stock_stack[:, :, col_slice, :]
            b_sub = bevel_stack[:, :, col_slice, :]

            mean_ref = float(np.mean(M.luma709(r_sub), dtype=np.float64))
            mean_stock = float(np.mean(M.luma709(s_sub.mean(axis=0)), dtype=np.float64))
            mean_bevel = float(np.mean(M.luma709(b_sub.mean(axis=0)), dtype=np.float64))

            mse_stock = float(np.mean((s_sub - r_sub[None, ...]) ** 2))
            mse_bevel = float(np.mean((b_sub - r_sub[None, ...]) ** 2))
            var_stock = float(np.mean(np.var(s_sub, axis=0, ddof=1)))
            var_bevel = float(np.mean(np.var(b_sub, axis=0, ddof=1)))

            return {
                "mean_ref": mean_ref,
                "mean_stock": mean_stock,
                "mean_bevel": mean_bevel,
                "rel_err_stock": abs(mean_stock - mean_ref) / mean_ref,
                "rel_err_bevel": abs(mean_bevel - mean_ref) / mean_ref,
                "mse_stock": mse_stock,
                "mse_bevel": mse_bevel,
                "rmse_stock": math.sqrt(mse_stock),
                "rmse_bevel": math.sqrt(mse_bevel),
                "mse_reduction_pct": 100.0 * (1.0 - mse_bevel / mse_stock),
                "var_stock": var_stock,
                "var_bevel": var_bevel,
                "var_reduction_pct": 100.0 * (1.0 - var_bevel / var_stock),
            }

        # Exclude 4-px seam strip around x=0 (cols 22..25) when measuring individual material halves.
        overall = _region_metrics(slice(0, res))
        metal = _region_metrics(slice(0, res // 2 - 2))
        diel = _region_metrics(slice(res // 2 + 2, res))

        psnr_stock = float(np.mean([M.psnr(ref, im) for im in stock_runs]))
        psnr_bevel = float(np.mean([M.psnr(ref, im) for im in bevel_runs]))

        for label, m in (("overall", overall), ("metallic", metal), ("dielectric", diel)):
            print(
                f"[BV-P1-4] Grazing {label:10s} ({self.device_key}, 8x16spp): "
                f"mean ref={m['mean_ref']:.5f} stock={m['mean_stock']:.5f} "
                f"bevel={m['mean_bevel']:.5f} (rel_err={m['rel_err_bevel'] * 100.0:.3f}%) | "
                f"MSE stock={m['mse_stock']:.6f} bevel={m['mse_bevel']:.6f} "
                f"(-{m['mse_reduction_pct']:.2f}%) | "
                f"Var stock={m['var_stock']:.6f} bevel={m['var_bevel']:.6f} "
                f"(-{m['var_reduction_pct']:.2f}%)",
                flush=True,
            )
        print(
            f"[BV-P1-4] Grazing mean PSNR vs 1024spp ref ({self.device_key}): "
            f"stock={psnr_stock:.2f}dB bevel={psnr_bevel:.2f}dB "
            f"(delta={psnr_bevel - psnr_stock:+.2f}dB)",
            flush=True,
        )

        # Unbiasedness against 1024 spp reference.
        self.assertLess(
            overall["rel_err_bevel"],
            0.01,
            f"BEVEL grazing mean deviates from reference by {overall['rel_err_bevel'] * 100.0:.3f}%",
        )
        self.assertLess(
            overall["rel_err_stock"],
            0.01,
            f"STOCK grazing mean deviates from reference by {overall['rel_err_stock'] * 100.0:.3f}%",
        )
        self.assertLess(metal["rel_err_bevel"], 0.01, f"Metallic half mean error: {metal}")
        self.assertLess(diel["rel_err_bevel"], 0.01, f"Dielectric half mean error: {diel}")

        # Bounded VNDF must achieve strictly lower MSE and variance (>= 10% reduction).
        self.assertLess(overall["mse_bevel"], overall["mse_stock"])
        self.assertGreaterEqual(
            overall["mse_reduction_pct"],
            10.0,
            f"Expected >= 10% MSE reduction at grazing roughness, got {overall['mse_reduction_pct']:.2f}%",
        )
        self.assertLess(overall["var_bevel"], overall["var_stock"])
        self.assertGreaterEqual(
            overall["var_reduction_pct"],
            10.0,
            f"Expected >= 10% empirical variance reduction, got {overall['var_reduction_pct']:.2f}%",
        )
        self.assertGreaterEqual(
            metal["mse_reduction_pct"],
            10.0,
            f"Metallic half MSE reduction {metal['mse_reduction_pct']:.2f}% < 10%",
        )
        self.assertLessEqual(
            diel["mse_bevel"],
            diel["mse_stock"] * 1.05,
            f"Dielectric half MSE regressed ({diel['mse_bevel']} vs {diel['mse_stock']})",
        )
        self.assertGreater(psnr_bevel, psnr_stock, "BEVEL PSNR vs ref must beat STOCK")

    def test_stock_mode_unchanged_and_clamped_shift_check(self):
        """Stock mode invariance + clamped indirect glossy (clamp=10.0) luminance shift < 2.0%."""
        scene = _build_clamped_indirect_glossy_scene(DEVICE, res=48, samples=128)

        # 1. Verify STOCK mode is unchanged when Bevel-only switches are toggled.
        _set_bevel_mode(scene, 'STOCK', seed=41)
        stock_a = _render_exr(scene, self.out, "clamped_stock_a")
        M.assert_finite_nonblack(stock_a, "clamped_stock_a")

        _set_bevel_mode(
            scene,
            'STOCK',
            seed=41,
            overrides={
                "bevel_omm": True,
                "bevel_animated_seed": True,
                "bevel_bounded_vndf": True,
            },
        )
        stock_b = _render_exr(scene, self.out, "clamped_stock_b")
        M.assert_finite_nonblack(stock_b, "clamped_stock_b")

        stock_max_abs = M.max_abs(stock_b, stock_a)
        stock_tol = 0.0 if DEVICE == "CPU" else 1e-5
        self.assertLessEqual(
            stock_max_abs,
            stock_tol,
            f"STOCK mode changed when toggling Bevel switches (max_abs={stock_max_abs:g})",
        )

        # 1b. Verify BEVEL mode with bevel_bounded_vndf=False is bit-identical to STOCK.
        _set_bevel_mode(scene, 'BEVEL', seed=41, bounded_vndf=False)
        bevel_off = _render_exr(scene, self.out, "clamped_bevel_vndf_off")
        M.assert_finite_nonblack(bevel_off, "clamped_bevel_vndf_off")
        bevel_off_max_abs = M.max_abs(bevel_off, stock_a)
        self.assertLessEqual(
            bevel_off_max_abs,
            stock_tol,
            f"BEVEL mode with bevel_bounded_vndf=False differed from STOCK "
            f"(max_abs={bevel_off_max_abs:g})",
        )

        # 2. Render in BEVEL mode with sample_clamp_indirect=10.0 and measure energy shift.
        _set_bevel_mode(scene, 'BEVEL', seed=41, bounded_vndf=True)
        bevel = _render_exr(scene, self.out, "clamped_bevel")
        M.assert_finite_nonblack(bevel, "clamped_bevel")

        ratio = M.mean_ratio(stock_a, bevel)
        delta_pct = (ratio - 1.0) * 100.0
        mean_stock = float(np.mean(M.luma709(stock_a), dtype=np.float64))
        mean_bevel = float(np.mean(M.luma709(bevel), dtype=np.float64))
        psnr_val = M.psnr(stock_a, bevel)
        rmse_val = _rmse_rgb(stock_a, bevel)

        print(
            f"[BV-P1-4] Clamped indirect glossy (clamp=10.0, 128 spp, {self.device_key}): "
            f"stock={mean_stock:.5f} bevel={mean_bevel:.5f} "
            f"mean_luma_delta={delta_pct:+.3f}% "
            f"psnr={psnr_val:.2f}dB rmse={rmse_val:.5f} "
            f"stock_repeat_max_abs={stock_max_abs:g}",
            flush=True,
        )

        self.assertLess(
            abs(ratio - 1.0),
            0.02,
            f"Clamped indirect glossy mean luminance delta {delta_pct:+.3f}% exceeds 2.0%",
        )


def _parse_cli(raw: list[str]) -> tuple[str, list[str]]:
    device = "CPU"
    rest: list[str] = []
    i = 0
    while i < len(raw):
        arg = raw[i]
        if arg == "--device" and i + 1 < len(raw):
            device = raw[i + 1].strip().upper()
            i += 2
        elif arg.startswith("--device="):
            device = arg.split("=", 1)[1].strip().upper()
            i += 1
        else:
            rest.append(arg)
            i += 1
    if device not in ("CPU", "CUDA", "OPTIX"):
        raise SystemExit(f"Unsupported --device {device!r}; expected CPU, CUDA, or OPTIX")
    return device, rest


def main() -> None:
    global DEVICE
    raw = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    DEVICE, rest = _parse_cli(raw)
    unittest.main(argv=[sys.argv[0]] + rest, exit=True)


if __name__ == "__main__":
    main()
