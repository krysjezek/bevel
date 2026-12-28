# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-OPTIX-OPAQUE (retired in Phase 3B; legacy no-op toggle kept for .blend compatibility)
"""End-to-end OptiX GPU regression suite for the retired `bevel_optix_opaque` toggle.

The dual-trace `optixTraverse()` + `optixTrace()` path in `kernel/device/optix/bvh.h` was
removed in Phase 3B after Phase 4A RTX 4070 Ti SUPER benchmarks showed +4.7% to +6.8% dynamic
slowdown and +14.5% static PTX register bloat. `bevel_optix_opaque` is retained as a legacy
no-op property for `.blend` backward compatibility.

Verifies on OPTIX that toggling `bevel_optix_opaque` remains 100% bit-equivalent (>= 95 dB PSNR)
without expecting dual-trace `optixTraverse` activation:
1. Pure opaque multi-mesh scene (including emissive mesh light):
   `bevel_optix_opaque=True` vs `False` -> zero NaN/Inf, PSNR >= 95 dB.
2. Mixed feature scene (opaque meshes + alpha-cutout card + transmissive glass + SSS sphere +
   CURVE_RIBBON and CURVE_THICK hair with transparent shadow + volume box + shadow-linked light +
   zero-low-visibility mesh):
   `bevel_optix_opaque=True` vs `False` -> PSNR >= 95 dB, zero NaN/Inf.
3. Dynamic shader edit with `use_persistent_data=True`:
   mutating an opaque blocker shader in-place to transparent (and back to opaque) updates cleanly
   and remains bit-equivalent (>= 95 dB) with `bevel_optix_opaque=True` vs `False`.
4. Stock mode (`bevel_mode='STOCK'`) ignores `bevel_optix_opaque` (>= 95 dB).

Run:
    bevel -b --factory-startup --disable-autoexec --python tests/python/bevel/test_bevel_optix_opaque.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import bpy
import numpy as np


def _enable_optix_gpu(scene: bpy.types.Scene) -> bool:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = 'OPTIX'
    except TypeError:
        return False
    prefs.get_devices()
    used = False
    for dev in prefs.devices:
        dev.use = dev.type == 'OPTIX'
        used |= dev.use
    if not used:
        return False
    scene.cycles.device = 'GPU'
    return True


def _isolate_optix_opaque(
    scene: bpy.types.Scene,
    mode: str,
    optix_opaque: bool,
) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.bevel_optix_opaque = optix_opaque
    # Disable unrelated auto/Phase-4 switches so comparisons strictly isolate `bevel_optix_opaque`.
    for attr in (
        "bevel_adaptive_budget",
        "bevel_path_pool",
        "bevel_denoise_bump_normal",
        "bevel_temporal",
        "bevel_animated_seed",
        "bevel_balanced_tiles",
        "bevel_pipe_vram_hygiene",
        "bevel_pipe_auto_evict",
        "bevel_pipe_image_dedupe",
        "bevel_omm",
        "bevel_bounded_vndf",
        "bevel_light_mixer_denoise",
        "bevel_glass_shadow",
        "bevel_turbo_transport",
        "bevel_fast_volume_indirect",
        "bevel_lt03_glass_shadows",
        "bevel_mat08_round_edges",
        "bevel_shadow_direct",
        "bevel_perceptual_as",
        "bevel_optix_upscale2x",
    ):
        if hasattr(c, attr):
            setattr(c, attr, False)


def _setup_base_scene(
    res_x: int = 192,
    res_y: int = 192,
    samples: int = 16,
    *,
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
    scene.render.use_persistent_data = persistent_data

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.seed = 123
    c.max_bounces = 6
    c.diffuse_bounces = 3
    c.glossy_bounces = 3
    c.transmission_bounces = 4
    c.volume_bounces = 1
    c.transparent_max_bounces = 8
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.10, 0.13, 0.18, 1.0)
            bg.inputs[1].default_value = 0.4
    scene.world = world

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 38.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -6.5, 2.8)
    cam_obj.rotation_euler = (math.radians(66.0), 0.0, 0.0)
    scene.camera = cam_obj

    return scene


def _make_principled(
    name: str,
    color,
    *,
    roughness: float = 0.5,
    metallic: float = 0.0,
    alpha: float = 1.0,
    transmission: float = 0.0,
    subsurface: float = 0.0,
    emission_strength: float = 0.0,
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
    bsdf.inputs['Alpha'].default_value = alpha
    if 'Transmission Weight' in bsdf.inputs:
        bsdf.inputs['Transmission Weight'].default_value = transmission
    if 'Subsurface Weight' in bsdf.inputs and subsurface > 0.0:
        bsdf.inputs['Subsurface Weight'].default_value = subsurface
        if 'Subsurface Scale' in bsdf.inputs:
            bsdf.inputs['Subsurface Scale'].default_value = 0.25
    if 'Emission Strength' in bsdf.inputs and emission_strength > 0.0:
        bsdf.inputs['Emission Color'].default_value = color
        bsdf.inputs['Emission Strength'].default_value = emission_strength
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _make_cutout_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    diff = nt.nodes.new('ShaderNodeBsdfDiffuse')
    diff.inputs['Color'].default_value = (0.18, 0.55, 0.16, 1.0)
    transp = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    checker = nt.nodes.new('ShaderNodeTexChecker')
    checker.inputs['Scale'].default_value = 8.0
    texcoord = nt.nodes.new('ShaderNodeTexCoord')
    nt.links.new(texcoord.outputs['Generated'], checker.inputs['Vector'])
    nt.links.new(checker.outputs['Fac'], mix.inputs['Fac'])
    nt.links.new(diff.outputs['BSDF'], mix.inputs[1])
    nt.links.new(transp.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _make_transparent_hair_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    mix.inputs['Fac'].default_value = 0.55
    diff = nt.nodes.new('ShaderNodeBsdfDiffuse')
    diff.inputs['Color'].default_value = (0.65, 0.42, 0.18, 1.0)
    transp = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(diff.outputs['BSDF'], mix.inputs[1])
    nt.links.new(transp.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _make_volume_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    vol = nt.nodes.new('ShaderNodeVolumePrincipled')
    vol.inputs['Color'].default_value = (0.75, 0.85, 0.95, 1.0)
    vol.inputs['Density'].default_value = 0.7
    nt.links.new(vol.outputs['Volume'], out.inputs['Volume'])
    return mat


def _add_plane(
    scene: bpy.types.Scene,
    name: str,
    size: float,
    location,
    mat: bpy.types.Material,
    *,
    rotation=(0.0, 0.0, 0.0),
) -> bpy.types.Object:
    h = size * 0.5
    mesh = bpy.data.meshes.new(name + "Mesh")
    mesh.from_pydata([(-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0)], [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = rotation
    obj.data.materials.append(mat)
    return obj


def _add_box(
    scene: bpy.types.Scene,
    name: str,
    half_extents,
    location,
    mat: bpy.types.Material,
    *,
    rotation=(0.0, 0.0, 0.0),
) -> bpy.types.Object:
    hx, hy, hz = half_extents
    mesh = bpy.data.meshes.new(name + "Mesh")
    mesh.from_pydata(
        [
            (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
            (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
        ],
        [],
        [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (2, 3, 7, 6),
            (0, 4, 7, 3), (1, 2, 6, 5),
        ],
    )
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = rotation
    obj.data.materials.append(mat)
    return obj


def _add_uv_sphere(
    scene: bpy.types.Scene,
    name: str,
    radius: float,
    location,
    mat: bpy.types.Material,
    segments: int = 16,
    rings: int = 10,
) -> bpy.types.Object:
    verts = []
    faces = []
    verts.append((0.0, 0.0, radius))
    for r in range(1, rings):
        phi = math.pi * r / rings
        z = radius * math.cos(phi)
        s = radius * math.sin(phi)
        for seg in range(segments):
            theta = 2.0 * math.pi * seg / segments
            verts.append((s * math.cos(theta), s * math.sin(theta), z))
    verts.append((0.0, 0.0, -radius))
    south = len(verts) - 1

    for seg in range(segments):
        nxt = (seg + 1) % segments
        faces.append((0, 1 + seg, 1 + nxt))
    for r in range(rings - 2):
        row0 = 1 + r * segments
        row1 = row0 + segments
        for seg in range(segments):
            nxt = (seg + 1) % segments
            faces.append((row0 + seg, row1 + seg, row1 + nxt, row0 + nxt))
    last_row = 1 + (rings - 2) * segments
    for seg in range(segments):
        nxt = (seg + 1) % segments
        faces.append((last_row + seg, south, last_row + nxt))

    mesh = bpy.data.meshes.new(name + "Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def _add_hair_patch(
    scene: bpy.types.Scene,
    name: str,
    location,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    curves = bpy.data.hair_curves.new(name + "Data")
    num_strands = 18
    pts_per_strand = 5
    curves.add_curves([pts_per_strand] * num_strands)

    pos_attr = curves.attributes["position"]
    rad_attr = curves.attributes.get("radius")
    if rad_attr is None:
        rad_attr = curves.attributes.new("radius", 'FLOAT', 'POINT')

    idx = 0
    for s in range(num_strands):
        gx = (s % 6) * 0.18 - 0.45
        gy = (s // 6) * 0.18 - 0.18
        for p in range(pts_per_strand):
            t = p / float(pts_per_strand - 1)
            px = gx + 0.08 * math.sin(t * math.pi + s * 0.4)
            py = gy + 0.05 * t
            pz = t * 1.1
            pos_attr.data[idx].vector = (px, py, pz)
            rad_attr.data[idx].value = 0.045 * (1.0 - 0.45 * t)
            idx += 1

    obj = bpy.data.objects.new(name, curves)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def _add_area_light(
    scene: bpy.types.Scene,
    name: str,
    location,
    rotation,
    energy: float = 180.0,
    size: float = 1.6,
    color=(1.0, 0.97, 0.92),
) -> bpy.types.Object:
    light_data = bpy.data.lights.new(name, type='AREA')
    light_data.energy = energy
    light_data.size = size
    light_data.color = color
    light_obj = bpy.data.objects.new(name, light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = location
    light_obj.rotation_euler = rotation
    return light_obj


def _render_to_array(scene: bpy.types.Scene, out_path: Path) -> np.ndarray:
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(out_path), check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape((h, w, 4))
    finally:
        bpy.data.images.remove(img)


def _compute_psnr(ref: np.ndarray, test: np.ndarray) -> float:
    ref_c = np.clip(ref[..., :3], 0.0, 1.0)
    test_c = np.clip(test[..., :3], 0.0, 1.0)
    mse = float(np.mean((ref_c - test_c) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


class TestBevelOptixOpaque(unittest.TestCase):
    def test_opaque_scene_parity(self) -> None:
        """Pure opaque multi-mesh scene + emissive mesh light: retired toggle ON vs OFF >= 95 dB."""
        scene = _setup_base_scene(192, 192, samples=16)
        self.assertTrue(
            hasattr(scene.cycles, "bevel_optix_opaque"),
            "Legacy bevel_optix_opaque property missing (.blend compatibility)",
        )
        if not _enable_optix_gpu(scene):
            self.skipTest("OptiX GPU device not available")

        _add_plane(scene, "Floor", 12.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.55, 0.55, 0.58, 1.0)))
        _add_box(
            scene,
            "HeroBox",
            (0.75, 0.75, 0.75),
            (-0.9, 0.1, 0.75),
            _make_principled("BoxMat", (0.68, 0.24, 0.18, 1.0), roughness=0.35),
            rotation=(0.0, 0.0, math.radians(24.0)),
        )
        _add_uv_sphere(
            scene,
            "GlossySphere",
            0.65,
            (1.0, 0.3, 0.65),
            _make_principled("SphereMat", (0.22, 0.45, 0.72, 1.0), roughness=0.18, metallic=0.6),
        )
        # Emissive opaque mesh light exercises self-shadow checks on light primitives.
        _add_plane(
            scene,
            "MeshEmitter",
            1.4,
            (-2.2, -1.0, 3.2),
            _make_principled("EmitMat", (1.0, 0.90, 0.75, 1.0), emission_strength=18.0),
            rotation=(math.radians(150.0), math.radians(-20.0), 0.0),
        )
        _add_area_light(scene, "KeyLight", (2.8, -2.2, 4.2), (math.radians(38.0), 0.0, math.radians(36.0)))

        with tempfile.TemporaryDirectory() as tmp:
            _isolate_optix_opaque(scene, 'BEVEL', False)
            img_off = _render_to_array(scene, Path(tmp) / "opaque_off.exr")

            _isolate_optix_opaque(scene, 'BEVEL', True)
            img_on = _render_to_array(scene, Path(tmp) / "opaque_on.exr")

        self.assertTrue(np.all(np.isfinite(img_on)), "NaN/Inf in opaque ON render")
        self.assertGreater(float(np.mean(img_on[..., :3])), 0.02, "Opaque ON render is black")
        psnr = _compute_psnr(img_off, img_on)
        max_abs = float(np.max(np.abs(np.clip(img_off[..., :3], 0.0, 1.0) - np.clip(img_on[..., :3], 0.0, 1.0))))
        self.assertGreaterEqual(
            psnr,
            95.0,
            f"Pure opaque ON vs OFF PSNR too low: {psnr:.2f} dB (max_abs={max_abs:.6f})",
        )

    def test_mixed_scene_parity_ribbon_and_thick_hair(self) -> None:
        """Mixed opaque + cutout + glass + SSS + hair (RIBBON & THICK) + volume + shadow linking (>= 95 dB)."""
        scene = _setup_base_scene(192, 192, samples=16)
        if not _enable_optix_gpu(scene):
            self.skipTest("OptiX GPU device not available")

        _add_plane(scene, "Floor", 14.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.58, 0.58, 0.60, 1.0)))

        # Opaque blocker.
        opaque_blocker = _add_box(
            scene,
            "OpaqueBlocker",
            (0.45, 0.45, 0.65),
            (-1.9, 0.4, 0.65),
            _make_principled("OpaqueMat", (0.62, 0.22, 0.18, 1.0), roughness=0.4),
        )

        # Alpha-cutout card (exercises SD_HAS_TRANSPARENT_SHADOW on meshes).
        _add_plane(
            scene,
            "CutoutCard",
            1.3,
            (-0.75, -0.3, 1.25),
            _make_cutout_material("CutoutMat"),
            rotation=(math.radians(72.0), 0.0, math.radians(15.0)),
        )

        # Transmissive glass pane.
        _add_box(
            scene,
            "GlassPane",
            (0.55, 0.06, 0.7),
            (0.45, -0.6, 0.8),
            _make_principled("GlassMat", (0.90, 0.96, 1.0, 1.0), roughness=0.05, transmission=1.0),
        )

        # SSS sphere (exercises scene_intersect_local / PG_HITL).
        _add_uv_sphere(
            scene,
            "SSSSphere",
            0.55,
            (1.65, 0.2, 0.55),
            _make_principled("SSSMat", (0.85, 0.42, 0.32, 1.0), roughness=0.35, subsurface=1.0),
        )

        # Semi-transparent hair patch (exercises Hair Ribbon & Thick curve BLAS/AH preservation).
        _add_hair_patch(
            scene,
            "HairPatch",
            (0.0, 1.1, 0.0),
            _make_transparent_hair_material("HairMat"),
        )

        # Volume box (exercises geom->is_volume() / shader->has_volume & scene_intersect_volume).
        _add_box(
            scene,
            "VolumeBox",
            (0.6, 0.6, 0.6),
            (-1.4, 1.8, 0.65),
            _make_volume_material("VolMat"),
        )

        # Zero-low-visibility mesh (visible_camera/diffuse/glossy/transmission/volume/shadow all False).
        ghost = _add_box(
            scene,
            "GhostHidden",
            (0.5, 0.5, 0.5),
            (0.0, -1.8, 0.9),
            _make_principled("GhostMat", (0.1, 0.1, 0.1, 1.0)),
        )
        ghost.visible_camera = False
        ghost.visible_diffuse = False
        ghost.visible_glossy = False
        ghost.visible_transmission = False
        ghost.visible_volume_scatter = False
        ghost.visible_shadow = False

        # Key light (normal).
        _add_area_light(
            scene,
            "KeyLight",
            (2.4, -2.5, 4.4),
            (math.radians(36.0), 0.0, math.radians(32.0)),
            energy=160.0,
        )

        # Shadow-linked fill light: ONLY OpaqueBlocker casts shadows for this light.
        link_coll = bpy.data.collections.new("ShadowLinkedBlockers")
        scene.collection.children.link(link_coll)
        link_coll.objects.link(opaque_blocker)
        linked_light = _add_area_light(
            scene,
            "ShadowLinkedLight",
            (-2.6, -2.0, 3.8),
            (math.radians(40.0), 0.0, math.radians(-42.0)),
            energy=130.0,
            color=(0.82, 0.92, 1.0),
        )
        linked_light.light_linking.blocker_collection = link_coll

        with tempfile.TemporaryDirectory() as tmp:
            for shape_name in ('RIBBONS', 'THICK'):
                scene.cycles_curves.shape = shape_name

                _isolate_optix_opaque(scene, 'BEVEL', False)
                img_off = _render_to_array(scene, Path(tmp) / f"mixed_{shape_name}_off.exr")

                _isolate_optix_opaque(scene, 'BEVEL', True)
                img_on = _render_to_array(scene, Path(tmp) / f"mixed_{shape_name}_on.exr")

                self.assertTrue(np.all(np.isfinite(img_on)), f"NaN/Inf in mixed {shape_name} ON render")
                self.assertGreater(
                    float(np.mean(img_on[..., :3])),
                    0.02,
                    f"Mixed {shape_name} ON render is black",
                )
                psnr = _compute_psnr(img_off, img_on)
                max_abs = float(
                    np.max(np.abs(np.clip(img_off[..., :3], 0.0, 1.0) - np.clip(img_on[..., :3], 0.0, 1.0)))
                )
                self.assertGreaterEqual(
                    psnr,
                    95.0,
                    f"Mixed scene ({shape_name}) ON vs OFF PSNR too low: {psnr:.2f} dB (max_abs={max_abs:.6f})",
                )

    def test_dynamic_shader_edit_persistent_data(self) -> None:
        """With use_persistent_data=True, flipping opaque<->transparent stays bit-equivalent (>= 95 dB)."""
        scene = _setup_base_scene(128, 128, samples=16, persistent_data=True)
        if not _enable_optix_gpu(scene):
            self.skipTest("OptiX GPU device not available")

        # Bright white floor directly under a strong overhead light.
        _add_plane(scene, "Floor", 10.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.85, 0.85, 0.85, 1.0)))

        # Blocker plane positioned between the overhead light and the floor (out of direct camera
        # view at z=2.0, casting a large shadow onto the visible floor patch).
        blocker_mat = _make_principled("DynamicBlockerMat", (0.2, 0.2, 0.2, 1.0), alpha=1.0)
        _add_plane(scene, "Blocker", 4.0, (0.0, 0.0, 2.2), blocker_mat)

        # Point camera down at the shadowed floor center.
        scene.camera.location = (0.0, -3.2, 1.3)
        scene.camera.rotation_euler = (math.radians(66.0), 0.0, 0.0)

        _add_area_light(
            scene,
            "OverheadLight",
            (0.0, 0.0, 4.5),
            (0.0, 0.0, 0.0),
            energy=300.0,
            size=1.0,
        )

        bsdf = blocker_mat.node_tree.nodes.get("Principled BSDF")
        self.assertIsNotNone(bsdf)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Start opaque with legacy bevel_optix_opaque=True -> solid dark shadow on floor.
            _isolate_optix_opaque(scene, 'BEVEL', True)
            img_opaque_on = _render_to_array(scene, Path(tmp) / "dyn_opaque_on.exr")
            mean_opaque = float(np.mean(img_opaque_on[..., :3]))

            # 2. Mutate shader in-place to fully transparent (Alpha=0.0) WITHOUT touching mesh.
            bsdf.inputs['Alpha'].default_value = 0.0
            blocker_mat.node_tree.update_tag()
            img_transp_on = _render_to_array(scene, Path(tmp) / "dyn_transp_on.exr")
            mean_transp = float(np.mean(img_transp_on[..., :3]))

            # Compare transparent result against bevel_optix_opaque=False reference.
            _isolate_optix_opaque(scene, 'BEVEL', False)
            img_transp_off = _render_to_array(scene, Path(tmp) / "dyn_transp_off.exr")

            # 3. Flip shader BACK to opaque (Alpha=1.0) under persistent data + bevel_optix_opaque=True.
            _isolate_optix_opaque(scene, 'BEVEL', True)
            bsdf.inputs['Alpha'].default_value = 1.0
            blocker_mat.node_tree.update_tag()
            img_opaque_again_on = _render_to_array(scene, Path(tmp) / "dyn_opaque_again_on.exr")

        self.assertGreater(
            mean_transp,
            mean_opaque * 1.5,
            f"Shadow did not clear after opaque->transparent edit (opaque={mean_opaque:.4f}, transp={mean_transp:.4f})",
        )
        psnr_transp = _compute_psnr(img_transp_off, img_transp_on)
        self.assertGreaterEqual(
            psnr_transp,
            95.0,
            f"Dynamic opaque->transparent PSNR vs OFF too low: {psnr_transp:.2f} dB",
        )
        psnr_roundtrip = _compute_psnr(img_opaque_on, img_opaque_again_on)
        self.assertGreaterEqual(
            psnr_roundtrip,
            95.0,
            f"Dynamic opaque->transparent->opaque roundtrip PSNR too low: {psnr_roundtrip:.2f} dB",
        )

    def test_stock_mode_ignores_toggle(self) -> None:
        """Stock mode (`bevel_mode='STOCK'`) must ignore `bevel_optix_opaque` (>= 95 dB)."""
        scene = _setup_base_scene(128, 128, samples=16)
        if not _enable_optix_gpu(scene):
            self.skipTest("OptiX GPU device not available")

        _add_plane(scene, "Floor", 10.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.55, 0.55, 0.58, 1.0)))
        _add_box(scene, "Box", (0.7, 0.7, 0.7), (0.0, 0.0, 0.7), _make_principled("BoxMat", (0.6, 0.3, 0.2, 1.0)))
        _add_area_light(scene, "KeyLight", (2.5, -2.0, 4.0), (math.radians(38.0), 0.0, math.radians(36.0)))

        with tempfile.TemporaryDirectory() as tmp:
            _isolate_optix_opaque(scene, 'STOCK', False)
            img_stock_off = _render_to_array(scene, Path(tmp) / "stock_off.exr")

            _isolate_optix_opaque(scene, 'STOCK', True)
            img_stock_on = _render_to_array(scene, Path(tmp) / "stock_on.exr")

        self.assertTrue(np.all(np.isfinite(img_stock_on)), "NaN/Inf in Stock ON render")
        psnr = _compute_psnr(img_stock_off, img_stock_on)
        self.assertGreaterEqual(
            psnr,
            95.0,
            f"Stock mode should ignore bevel_optix_opaque, got PSNR={psnr:.2f} dB",
        )


def main() -> int:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBevelOptixOpaque)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
