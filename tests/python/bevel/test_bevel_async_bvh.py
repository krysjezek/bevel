# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-OPTIX-ASYNC-BVH
"""End-to-end OptiX GPU test suite for Bevel Two-Phase Multi-Stream Batched OptiX BLAS Build
(`BV-OPTIX-ASYNC-BVH`) + Viewport TLAS Refit (`BV-OPTIX-TLAS-REFIT`) + Batched Motion-Transform
Upload.

Verifies on OPTIX:
1. Multi-object scene (100+ unique meshes + instanced meshes + curves [RIBBONS & THICK] +
   pointcloud + motion-blurred moving meshes):
   BEVEL (async batched BVH ON) vs BEVEL_DISABLE_ASYNC_BVH=1 -> exact visual identity
   (PSNR >= 95 dB, max_abs < 1e-4, zero NaN/Inf).
2. Coexistence with Phase 4A BV-OPTIX-OPAQUE:
   mixed opaque meshes + alpha-cutout card + transparent hair curves (RIBBONS & THICK) +
   transparent pointcloud with bevel_optix_opaque=True -> async ON vs OFF exact visual identity.
3. use_persistent_data=True multi-frame transform animation + in-place mesh edit rebuild:
   cleanly updates transforms and rebuilds edited BLASes with zero crash or stale handles,
   matching BEVEL_DISABLE_ASYNC_BVH=1.
4. Stock mode (`bevel_mode='STOCK'`) bypasses `bevel_build_bvh_batch` completely and matches
   with/without `BEVEL_DISABLE_ASYNC_BVH=1`.

Run:
    bevel -b --factory-startup --disable-autoexec --python tests/python/bevel/test_bevel_async_bvh.py
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import bpy
import numpy as np


@contextmanager
def _async_bvh_env(*, disabled: bool):
    prev = os.environ.get("BEVEL_DISABLE_ASYNC_BVH")
    if disabled:
        os.environ["BEVEL_DISABLE_ASYNC_BVH"] = "1"
    else:
        os.environ.pop("BEVEL_DISABLE_ASYNC_BVH", None)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("BEVEL_DISABLE_ASYNC_BVH", None)
        else:
            os.environ["BEVEL_DISABLE_ASYNC_BVH"] = prev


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


def _configure_bevel_mode(
    scene: bpy.types.Scene,
    mode: str,
    *,
    optix_opaque: bool = False,
) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    if hasattr(c, "bevel_optix_opaque"):
        c.bevel_optix_opaque = optix_opaque
    # Disable unrelated auto/temporal/upscale switches so tests strictly isolate BV-OPTIX-ASYNC-BVH.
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
    motion_blur: bool = False,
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
    scene.render.use_motion_blur = motion_blur
    if motion_blur:
        scene.render.motion_blur_shutter = 0.5

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.seed = 42
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.volume_bounces = 0
    c.transparent_max_bounces = 8
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.12, 0.15, 0.20, 1.0)
            bg.inputs[1].default_value = 0.45
    scene.world = world

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -8.5, 4.2)
    cam_obj.rotation_euler = (math.radians(63.0), 0.0, 0.0)
    scene.camera = cam_obj

    return scene


def _make_principled(
    name: str,
    color,
    *,
    roughness: float = 0.45,
    metallic: float = 0.0,
    alpha: float = 1.0,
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
    diff.inputs['Color'].default_value = (0.18, 0.58, 0.20, 1.0)
    transp = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    checker = nt.nodes.new('ShaderNodeTexChecker')
    checker.inputs['Scale'].default_value = 7.0
    texcoord = nt.nodes.new('ShaderNodeTexCoord')
    nt.links.new(texcoord.outputs['Generated'], checker.inputs['Vector'])
    nt.links.new(checker.outputs['Fac'], mix.inputs['Fac'])
    nt.links.new(diff.outputs['BSDF'], mix.inputs[1])
    nt.links.new(transp.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _make_transparent_material(name: str, color, fac: float = 0.5) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    mix.inputs['Fac'].default_value = fac
    diff = nt.nodes.new('ShaderNodeBsdfDiffuse')
    diff.inputs['Color'].default_value = color
    transp = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(diff.outputs['BSDF'], mix.inputs[1])
    nt.links.new(transp.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _create_box_mesh(name: str, half_extents) -> bpy.types.Mesh:
    hx, hy, hz = half_extents
    mesh = bpy.data.meshes.new(name)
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
    return mesh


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
    mesh = _create_box_mesh(name + "Mesh", half_extents)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = rotation
    obj.data.materials.append(mat)
    return obj


def _add_hair_patch(
    scene: bpy.types.Scene,
    name: str,
    location,
    mat: bpy.types.Material,
    *,
    num_strands: int = 20,
) -> bpy.types.Object:
    curves = bpy.data.hair_curves.new(name + "Data")
    pts_per_strand = 5
    curves.add_curves([pts_per_strand] * num_strands)

    pos_attr = curves.attributes["position"]
    rad_attr = curves.attributes.get("radius")
    if rad_attr is None:
        rad_attr = curves.attributes.new("radius", 'FLOAT', 'POINT')

    idx = 0
    for s in range(num_strands):
        gx = (s % 5) * 0.20 - 0.40
        gy = (s // 5) * 0.20 - 0.30
        for p in range(pts_per_strand):
            t = p / float(pts_per_strand - 1)
            px = gx + 0.08 * math.sin(t * math.pi + s * 0.5)
            py = gy + 0.05 * t
            pz = t * 1.2
            pos_attr.data[idx].vector = (px, py, pz)
            rad_attr.data[idx].value = 0.04 * (1.0 - 0.45 * t)
            idx += 1

    obj = bpy.data.objects.new(name, curves)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def _add_pointcloud(
    scene: bpy.types.Scene,
    name: str,
    location,
    mat: bpy.types.Material,
    *,
    num_points: int = 28,
) -> bpy.types.Object:
    pc = bpy.data.pointclouds.new(name + "Data")
    pc.resize(num_points)
    for i in range(num_points):
        angle = 2.0 * math.pi * i / float(num_points)
        r = 0.35 + 0.25 * math.sin(i * 1.7)
        pc.points[i].co = (r * math.cos(angle), r * math.sin(angle), 0.15 + 0.03 * i)
        pc.points[i].radius = 0.065 + 0.02 * (i % 3)

    obj = bpy.data.objects.new(name, pc)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def _add_area_light(
    scene: bpy.types.Scene,
    name: str,
    location,
    rotation,
    energy: float = 280.0,
    size: float = 2.2,
    color=(1.0, 0.96, 0.90),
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


def _compute_metrics(ref: np.ndarray, test: np.ndarray) -> tuple[float, float]:
    ref_c = np.clip(ref[..., :3], 0.0, 1.0)
    test_c = np.clip(test[..., :3], 0.0, 1.0)
    diff = np.abs(ref_c - test_c)
    max_abs = float(np.max(diff))
    mse = float(np.mean(diff * diff))
    psnr = 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
    return psnr, max_abs


class TestBevelAsyncBVH(unittest.TestCase):
    def test_multi_object_mixed_scene_identity(self) -> None:
        """100+ unique meshes + instances + curves (RIBBONS & THICK) + pointcloud + motion blur."""
        scene = _setup_base_scene(192, 192, samples=12, motion_blur=True)
        if not _enable_optix_gpu(scene):
            self.skipTest("OptiX GPU device not available")

        floor_mat = _make_principled("FloorMat", (0.52, 0.54, 0.58, 1.0), roughness=0.6)
        _add_plane(scene, "Floor", 22.0, (0.0, 0.0, 0.0), floor_mat)

        # 108 unique meshes (12x9 grid) to exercise multi-stream batched BLAS builds.
        palette = [
            _make_principled("MatA", (0.72, 0.25, 0.20, 1.0), roughness=0.35),
            _make_principled("MatB", (0.22, 0.56, 0.30, 1.0), roughness=0.45),
            _make_principled("MatC", (0.24, 0.40, 0.74, 1.0), roughness=0.25, metallic=0.4),
            _make_principled("MatD", (0.78, 0.64, 0.22, 1.0), roughness=0.50),
        ]
        for gx in range(12):
            for gy in range(9):
                idx = gx * 9 + gy
                px = (gx - 5.5) * 0.55
                py = (gy - 4.0) * 0.55 + 1.0
                hz = 0.14 + 0.06 * (idx % 4)
                _add_box(
                    scene,
                    f"GridBox_{idx:03d}",
                    (0.16, 0.16, hz),
                    (px, py, hz),
                    palette[idx % len(palette)],
                    rotation=(0.0, 0.0, 0.2 * (idx % 7)),
                )

        # Shared instanced mesh (12 objects sharing 1 mesh datablock).
        inst_mesh = _create_box_mesh("SharedInstMesh", (0.14, 0.14, 0.35))
        inst_mat = _make_principled("InstMat", (0.75, 0.35, 0.65, 1.0), roughness=0.25)
        inst_mesh.materials.append(inst_mat)
        for k in range(12):
            angle = 2.0 * math.pi * k / 12.0
            obj = bpy.data.objects.new(f"InstObj_{k:02d}", inst_mesh)
            scene.collection.objects.link(obj)
            obj.location = (3.6 * math.cos(angle), 1.0 + 2.4 * math.sin(angle), 0.35)
            obj.rotation_euler = (0.0, 0.0, angle)

        # Motion-blurred moving meshes (exercises batched OptixSRTMotionTransform upload).
        motion_mat = _make_principled("MotionMat", (0.90, 0.45, 0.12, 1.0), roughness=0.3)
        for m in range(6):
            mover = _add_box(
                scene,
                f"Mover_{m}",
                (0.28, 0.28, 0.28),
                (-2.5 + m * 1.0, -2.0, 0.8 + 0.15 * (m % 2)),
                motion_mat,
            )
            mover.keyframe_insert(data_path="location", frame=1)
            mover.keyframe_insert(data_path="rotation_euler", frame=1)
            mover.location = (-2.1 + m * 1.0, -1.6, 1.0 + 0.15 * (m % 2))
            mover.rotation_euler = (0.2, 0.3, 0.7)
            mover.keyframe_insert(data_path="location", frame=3)
            mover.keyframe_insert(data_path="rotation_euler", frame=3)

        # Hair curves + PointClouds.
        _add_hair_patch(
            scene,
            "HairPatch",
            (-1.6, -1.2, 0.0),
            _make_principled("HairMat", (0.55, 0.32, 0.14, 1.0), roughness=0.4),
        )
        _add_pointcloud(
            scene,
            "PointCloudA",
            (1.6, -1.2, 0.2),
            _make_principled("PCMat", (0.20, 0.72, 0.78, 1.0), roughness=0.35),
        )

        _add_area_light(
            scene,
            "KeyLight",
            (3.5, -4.0, 6.0),
            (math.radians(38.0), 0.0, math.radians(32.0)),
            energy=420.0,
            size=2.5,
        )

        scene.frame_set(2)

        with tempfile.TemporaryDirectory() as tmp:
            for shape_name in ('THICK', 'RIBBONS'):
                scene.cycles_curves.shape = shape_name
                _configure_bevel_mode(scene, 'BEVEL', optix_opaque=False)

                with _async_bvh_env(disabled=True):
                    img_off = _render_to_array(scene, Path(tmp) / f"mixed_{shape_name}_off.exr")

                with _async_bvh_env(disabled=False):
                    img_on = _render_to_array(scene, Path(tmp) / f"mixed_{shape_name}_on.exr")

                self.assertTrue(np.all(np.isfinite(img_on)), f"NaN/Inf in {shape_name} ON render")
                self.assertGreater(
                    float(np.mean(img_on[..., :3])),
                    0.02,
                    f"Multi-object {shape_name} ON render is black",
                )
                psnr, max_abs = _compute_metrics(img_off, img_on)
                self.assertGreaterEqual(
                    psnr,
                    95.0,
                    f"Multi-object ({shape_name}) async ON vs OFF PSNR={psnr:.2f} dB (max_abs={max_abs:.6f})",
                )
                self.assertLess(
                    max_abs,
                    1e-4,
                    f"Multi-object ({shape_name}) async ON vs OFF max_abs={max_abs:.6f}",
                )

    def test_coexistence_with_optix_opaque(self) -> None:
        """Mixed opaque + cutout + transparent hair (RIBBONS & THICK) + pointcloud with BV-OPTIX-OPAQUE."""
        scene = _setup_base_scene(192, 192, samples=12)
        if not _enable_optix_gpu(scene):
            self.skipTest("OptiX GPU device not available")

        _add_plane(scene, "Floor", 16.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.58, 0.58, 0.60, 1.0)))

        # 36 unique opaque meshes.
        opaque_mat = _make_principled("OpaqueMat", (0.64, 0.24, 0.20, 1.0), roughness=0.4)
        for i in range(36):
            gx = (i % 6) - 2.5
            gy = (i // 6) - 2.0
            _add_box(scene, f"OpaqueBox_{i:02d}", (0.20, 0.20, 0.28), (gx * 0.85, gy * 0.85 + 1.5, 0.28), opaque_mat)

        # Alpha-cutout card.
        _add_plane(
            scene,
            "CutoutCard",
            1.6,
            (-1.2, -1.2, 1.1),
            _make_cutout_material("CutoutMat"),
            rotation=(math.radians(72.0), 0.0, math.radians(15.0)),
        )

        # Transparent hair patch and transparent pointcloud (custom primitives + curves).
        _add_hair_patch(
            scene,
            "TransparentHair",
            (0.2, -0.8, 0.0),
            _make_transparent_material("TranspHairMat", (0.65, 0.40, 0.16, 1.0), fac=0.55),
        )
        _add_pointcloud(
            scene,
            "TransparentPC",
            (1.7, -0.8, 0.1),
            _make_transparent_material("TranspPCMat", (0.22, 0.55, 0.78, 1.0), fac=0.45),
        )

        _add_area_light(
            scene,
            "KeyLight",
            (2.8, -3.5, 5.2),
            (math.radians(38.0), 0.0, math.radians(30.0)),
            energy=340.0,
            size=2.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            for shape_name in ('RIBBONS', 'THICK'):
                scene.cycles_curves.shape = shape_name
                _configure_bevel_mode(scene, 'BEVEL', optix_opaque=True)

                with _async_bvh_env(disabled=True):
                    img_off = _render_to_array(scene, Path(tmp) / f"opaque_{shape_name}_off.exr")

                with _async_bvh_env(disabled=False):
                    img_on = _render_to_array(scene, Path(tmp) / f"opaque_{shape_name}_on.exr")

                self.assertTrue(np.all(np.isfinite(img_on)), f"NaN/Inf in opaque+{shape_name} ON render")
                psnr, max_abs = _compute_metrics(img_off, img_on)
                self.assertGreaterEqual(
                    psnr,
                    95.0,
                    f"BV-OPTIX-OPAQUE coexistence ({shape_name}) PSNR={psnr:.2f} dB (max_abs={max_abs:.6f})",
                )
                self.assertLess(
                    max_abs,
                    1e-4,
                    f"BV-OPTIX-OPAQUE coexistence ({shape_name}) max_abs={max_abs:.6f}",
                )

    def test_persistent_data_multiframe_and_mesh_edit(self) -> None:
        """use_persistent_data=True multi-frame transform animation + mesh edit rebuild."""
        scene = _setup_base_scene(160, 160, samples=12, persistent_data=True)
        if not _enable_optix_gpu(scene):
            self.skipTest("OptiX GPU device not available")

        _add_plane(scene, "Floor", 16.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.55, 0.55, 0.58, 1.0)))

        mat_a = _make_principled("PersistMatA", (0.72, 0.28, 0.22, 1.0), roughness=0.4)
        mat_b = _make_principled("PersistMatB", (0.24, 0.54, 0.72, 1.0), roughness=0.35)
        boxes = []
        for i in range(28):
            gx = (i % 7) - 3.0
            gy = (i // 7) - 1.5
            b = _add_box(
                scene,
                f"PersistBox_{i:02d}",
                (0.24, 0.24, 0.35),
                (gx * 0.9, gy * 0.9 + 0.5, 0.35),
                mat_a if (i % 2 == 0) else mat_b,
            )
            boxes.append(b)

        _add_hair_patch(scene, "PersistHair", (-2.0, -1.6, 0.0), mat_a)
        _add_pointcloud(scene, "PersistPC", (2.0, -1.6, 0.1), mat_b)
        _add_area_light(
            scene,
            "KeyLight",
            (2.8, -3.6, 5.0),
            (math.radians(38.0), 0.0, math.radians(30.0)),
            energy=340.0,
            size=2.0,
        )

        _configure_bevel_mode(scene, 'BEVEL', optix_opaque=True)

        with tempfile.TemporaryDirectory() as tmp:
            with _async_bvh_env(disabled=False):
                # Frame 1: initial batched BLAS build.
                img_f1 = _render_to_array(scene, Path(tmp) / "persist_f1.exr")
                self.assertTrue(np.all(np.isfinite(img_f1)))

                # Frame 2: transform-only animation across multiple objects (no mesh edits).
                for idx, b in enumerate(boxes[:10]):
                    b.location.x += 0.35 if (idx % 2 == 0) else -0.35
                    b.location.z += 0.25
                    b.rotation_euler.z += 0.45
                img_f2 = _render_to_array(scene, Path(tmp) / "persist_f2.exr")
                self.assertTrue(np.all(np.isfinite(img_f2)))
                self.assertGreater(
                    float(np.mean(np.abs(img_f1[..., :3] - img_f2[..., :3]))),
                    1e-3,
                    "Transform update under persistent data produced no visual change",
                )

                # Frame 3: edit multiple meshes in-place + add a new mesh (batched BLAS rebuild).
                for b in boxes[:8]:
                    mesh = b.data
                    for v in mesh.vertices:
                        v.co.z *= 1.8
                    mesh.update()
                _add_box(scene, "AddedBox", (0.55, 0.55, 0.65), (0.0, -1.4, 0.65), mat_a)
                img_f3_on = _render_to_array(scene, Path(tmp) / "persist_f3_on.exr")
                self.assertTrue(np.all(np.isfinite(img_f3_on)))
                self.assertGreater(
                    float(np.mean(np.abs(img_f2[..., :3] - img_f3_on[..., :3]))),
                    1e-3,
                    "Mesh edit rebuild under persistent data produced no visual change",
                )

            # Non-persistent reference of the exact final Frame 3 state with async BVH disabled.
            scene.render.use_persistent_data = False
            with _async_bvh_env(disabled=True):
                img_f3_ref = _render_to_array(scene, Path(tmp) / "persist_f3_ref.exr")

        psnr, max_abs = _compute_metrics(img_f3_ref, img_f3_on)
        self.assertGreaterEqual(
            psnr,
            95.0,
            f"Persistent-data Frame 3 async ON vs OFF reference PSNR={psnr:.2f} dB (max_abs={max_abs:.6f})",
        )
        self.assertLess(
            max_abs,
            1e-4,
            f"Persistent-data Frame 3 async ON vs OFF reference max_abs={max_abs:.6f}",
        )

    def test_stock_mode_bypasses_async_bvh(self) -> None:
        """Stock mode (`bevel_mode='STOCK'`) bypasses `bevel_build_bvh_batch` completely."""
        scene = _setup_base_scene(160, 160, samples=12)
        if not _enable_optix_gpu(scene):
            self.skipTest("OptiX GPU device not available")

        _add_plane(scene, "Floor", 14.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.55, 0.55, 0.58, 1.0)))
        mat = _make_principled("StockBoxMat", (0.65, 0.30, 0.22, 1.0), roughness=0.4)
        for i in range(32):
            gx = (i % 8) - 3.5
            gy = (i // 8) - 1.5
            _add_box(scene, f"StockBox_{i:02d}", (0.20, 0.20, 0.30), (gx * 0.75, gy * 0.75 + 1.0, 0.30), mat)
        _add_area_light(
            scene,
            "KeyLight",
            (2.8, -3.5, 5.0),
            (math.radians(38.0), 0.0, math.radians(32.0)),
            energy=300.0,
            size=2.0,
        )

        _configure_bevel_mode(scene, 'STOCK', optix_opaque=False)

        with tempfile.TemporaryDirectory() as tmp:
            with _async_bvh_env(disabled=True):
                img_stock_off = _render_to_array(scene, Path(tmp) / "stock_off.exr")

            with _async_bvh_env(disabled=False):
                img_stock_on = _render_to_array(scene, Path(tmp) / "stock_on.exr")

        self.assertTrue(np.all(np.isfinite(img_stock_on)))
        psnr, max_abs = _compute_metrics(img_stock_off, img_stock_on)
        self.assertGreaterEqual(
            psnr,
            95.0,
            f"Stock mode async ON vs OFF PSNR={psnr:.2f} dB (max_abs={max_abs:.6f})",
        )
        self.assertLess(
            max_abs,
            1e-4,
            f"Stock mode async ON vs OFF max_abs={max_abs:.6f}",
        )


def main() -> int:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBevelAsyncBVH)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
