# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-OPTIX-UPSCALE2X
"""End-to-end OptiX GPU test suite for Bevel F12 2x Upscaled Render (`bevel_optix_upscale2x`).

Verifies:
1. Even resolution (512x512) with OptiX + `bevel_optix_upscale2x=True` vs native 512x512
   (`False`): exact 512x512 output, zero NaN/Inf, non-black, PSNR > 24 dB.
2. Transparent film alpha (`film_transparent=True`) with `bevel_optix_upscale2x=True`: verifies
   no in-place RGBA overlap corruption (background alpha ~ 0, hero alpha ~ 1).
3. Odd resolution (513x513) with `bevel_optix_upscale2x=True`: gracefully falls back to 1x
   without crashing or triggering OPTIX_ERROR_INVALID_VALUE.
4. Stock mode (`bevel_mode='STOCK'`) ignores `bevel_optix_upscale2x=True`.
5. OIDN GPU denoiser ignores `bevel_optix_upscale2x=True` (clamps to 1x cleanly).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_optix_upscale2x.py
"""

from __future__ import annotations

import math
import os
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


def _build_scene(
    res_x: int,
    res_y: int,
    samples: int = 32,
    *,
    transparent_bg: bool = False,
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
    scene.render.film_transparent = transparent_bg
    scene.render.use_compositing = False

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = True
    c.denoiser = 'OPTIX'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.use_guiding = False
    c.seed = 42
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 4
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.18, 0.22, 0.28, 1.0)
            bg.inputs[1].default_value = 0.8
    scene.world = world

    # Camera looking at origin.
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 40.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -5.0, 2.2)
    cam_obj.rotation_euler = (math.radians(68.0), 0.0, 0.0)
    scene.camera = cam_obj

    def _make_principled(name: str, color, roughness: float = 0.5, metallic: float = 0.0):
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

    # Floor plane (omitted when testing transparent background silhouette).
    if not transparent_bg:
        floor_mesh = bpy.data.meshes.new("FloorMesh")
        floor_mesh.from_pydata(
            [(-6.0, -6.0, 0.0), (6.0, -6.0, 0.0), (6.0, 6.0, 0.0), (-6.0, 6.0, 0.0)],
            [],
            [(0, 1, 2, 3)],
        )
        floor_mesh.update()
        floor_obj = bpy.data.objects.new("Floor", floor_mesh)
        scene.collection.objects.link(floor_obj)
        floor_obj.data.materials.append(
            _make_principled("FloorMat", (0.55, 0.55, 0.58, 1.0), roughness=0.6)
        )

    # Hero box centered at (0, 0, 0.8).
    hx, hy, hz = 0.8, 0.8, 0.8
    box_mesh = bpy.data.meshes.new("HeroBoxMesh")
    box_mesh.from_pydata(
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
    box_mesh.update()
    box_obj = bpy.data.objects.new("HeroBox", box_mesh)
    scene.collection.objects.link(box_obj)
    box_obj.location = (0.0, 0.0, 0.8)
    box_obj.rotation_euler = (0.0, 0.0, math.radians(28.0))
    box_obj.data.materials.append(
        _make_principled("HeroMat", (0.65, 0.25, 0.18, 1.0), roughness=0.35)
    )

    # Key area light.
    light_data = bpy.data.lights.new("KeyLight", type='AREA')
    light_data.energy = 120.0
    light_data.size = 2.0
    light_data.color = (1.0, 0.96, 0.90)
    light_obj = bpy.data.objects.new("KeyLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (3.0, -2.5, 4.0)
    light_obj.rotation_euler = (math.radians(40.0), 0.0, math.radians(40.0))

    return scene


def _configure_mode(
    scene: bpy.types.Scene,
    mode: str,
    upscale2x: bool,
    *,
    denoiser: str = 'OPTIX',
) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = True
    c.denoiser = denoiser
    if hasattr(c, "denoising_use_gpu"):
        c.denoising_use_gpu = True
    c.bevel_optix_upscale2x = upscale2x
    # Disable unrelated auto switches so comparisons isolate BV-OPTIX-UPSCALE2X.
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
    ):
        if hasattr(c, attr):
            setattr(c, attr, False)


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
    ref_clamped = np.clip(ref[..., :3], 0.0, 1.0)
    test_clamped = np.clip(test[..., :3], 0.0, 1.0)
    mse = float(np.mean((ref_clamped - test_clamped) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def _luma709(img: np.ndarray) -> np.ndarray:
    rgb = np.clip(img[..., :3], 0.0, 1.0)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _mean_grad_mag(img: np.ndarray) -> float:
    y = _luma709(img)
    gx = y[:, 1:] - y[:, :-1]
    gy = y[1:, :] - y[:-1, :]
    return float(np.mean(np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)))


def _build_textured_and_glass_scene(
    res_x: int,
    res_y: int,
    samples: int = 32,
    *,
    transparent_bg: bool = False,
) -> bpy.types.Scene:
    """Scene with a fine matte diffuse checker wall (left) and refractive glass sphere (right)."""
    scene = _build_scene(res_x, res_y, samples=samples, transparent_bg=transparent_bg)

    # Remove default hero box so our textured wall + glass sphere fill the view cleanly.
    hero = bpy.data.objects.get("HeroBox")
    if hero is not None:
        bpy.data.objects.remove(hero, do_unlink=True)

    # Fine high-frequency matte diffuse checker backdrop wall (left/center).
    wall_mesh = bpy.data.meshes.new("CheckerWallMesh")
    wall_mesh.from_pydata(
        [(-3.2, 1.2, 0.0), (1.0, 1.2, 0.0), (1.0, 1.2, 3.0), (-3.2, 1.2, 3.0)],
        [],
        [(0, 1, 2, 3)],
    )
    wall_mesh.update()
    wall_obj = bpy.data.objects.new("CheckerWall", wall_mesh)
    scene.collection.objects.link(wall_obj)

    wall_mat = bpy.data.materials.new("CheckerMat")
    wall_mat.use_nodes = True
    nt = wall_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Roughness'].default_value = 0.88
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.1
    tex_coord = nt.nodes.new('ShaderNodeTexCoord')
    checker = nt.nodes.new('ShaderNodeTexChecker')
    checker.inputs['Scale'].default_value = 44.0
    checker.inputs['Color1'].default_value = (0.16, 0.22, 0.18, 1.0)
    checker.inputs['Color2'].default_value = (0.78, 0.76, 0.72, 1.0)
    nt.links.new(tex_coord.outputs['Generated'], checker.inputs['Vector'])
    nt.links.new(checker.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    wall_obj.data.materials.append(wall_mat)

    # Smooth refractive glass sphere on the right side.
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.75, location=(1.15, -0.4, 0.85))
    glass_obj = bpy.context.active_object
    glass_obj.name = "GlassSphere"
    for poly in glass_obj.data.polygons:
        poly.use_smooth = True
    glass_mat = bpy.data.materials.new("GlassMat")
    glass_mat.use_nodes = True
    gnt = glass_mat.node_tree
    gnt.nodes.clear()
    gout = gnt.nodes.new('ShaderNodeOutputMaterial')
    gbsdf = gnt.nodes.new('ShaderNodeBsdfGlass')
    gbsdf.inputs['Color'].default_value = (0.96, 0.99, 1.0, 1.0)
    gbsdf.inputs['Roughness'].default_value = 0.02
    gbsdf.inputs['IOR'].default_value = 1.45
    gnt.links.new(gbsdf.outputs['BSDF'], gout.inputs['Surface'])
    glass_obj.data.materials.append(glass_mat)

    # Brighter balanced lighting so checker texture and glass refractions are well-exposed.
    key = bpy.data.lights.get("KeyLight")
    if key is not None:
        key.energy = 260.0

    return scene


class TestBevelOptixUpscale2x(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        cls.has_optix = _enable_optix_gpu(bpy.context.scene)

    def _require_optix(self) -> None:
        if not self.has_optix:
            self.skipTest("No OPTIX GPU device available on this host")

    def test_even_512x512_upscale2x_matches_native(self):
        self._require_optix()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)

            scene = _build_scene(512, 512, samples=32)
            self.assertTrue(_enable_optix_gpu(scene))
            self.assertTrue(
                hasattr(scene.cycles, "bevel_optix_upscale2x"),
                "bevel_optix_upscale2x RNA property must exist",
            )
            self.assertFalse(
                scene.cycles.bevel_optix_upscale2x,
                "bevel_optix_upscale2x must default to False",
            )

            _configure_mode(scene, 'BEVEL', False)
            ref = _render_to_array(scene, out_dir / "native_512.exr")

            _configure_mode(scene, 'BEVEL', True)
            up = _render_to_array(scene, out_dir / "upscale2x_512.exr")

            self.assertEqual(ref.shape, (512, 512, 4))
            self.assertEqual(up.shape, (512, 512, 4))
            self.assertTrue(np.all(np.isfinite(up)), "Upscaled image contains NaN or Inf")
            self.assertGreater(float(np.mean(up[..., :3])), 0.05, "Upscaled image is black")
            self.assertAlmostEqual(float(np.min(up[..., 3])), 1.0, places=2)

            psnr = _compute_psnr(ref, up)
            print(f"[BV-OPTIX-UPSCALE2X] 512x512 native vs upscale2x PSNR = {psnr:.2f} dB")
            self.assertGreater(psnr, 24.0, f"Expected PSNR > 24 dB, got {psnr:.2f} dB")

    def test_transparent_alpha_no_inplace_overlap(self):
        self._require_optix()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            scene = _build_scene(256, 256, samples=16, transparent_bg=True)
            self.assertTrue(_enable_optix_gpu(scene))
            _configure_mode(scene, 'BEVEL', True)

            img = _render_to_array(scene, out_dir / "alpha_256.exr")
            self.assertEqual(img.shape, (256, 256, 4))
            self.assertTrue(np.all(np.isfinite(img)), "Alpha upscaled image contains NaN or Inf")

            corner_alpha = float(np.mean(img[:16, :16, 3]))
            center_alpha = float(np.mean(img[112:144, 112:144, 3]))
            print(
                f"[BV-OPTIX-UPSCALE2X] alpha corner={corner_alpha:.3f} center={center_alpha:.3f}"
            )
            self.assertLess(corner_alpha, 0.05, "Transparent background alpha corrupted")
            self.assertGreater(center_alpha, 0.95, "Opaque object center alpha corrupted")

    def test_odd_resolution_513x513_graceful_fallback(self):
        self._require_optix()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            scene = _build_scene(513, 513, samples=16)
            self.assertTrue(_enable_optix_gpu(scene))
            _configure_mode(scene, 'BEVEL', True)

            img = _render_to_array(scene, out_dir / "odd_513.exr")
            self.assertEqual(img.shape, (513, 513, 4))
            self.assertTrue(np.all(np.isfinite(img)), "Odd-dim fallback image contains NaN or Inf")
            self.assertGreater(float(np.mean(img[..., :3])), 0.05, "Odd-dim fallback image is black")

    def test_stock_mode_ignores_optix_upscale2x(self):
        self._require_optix()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            scene = _build_scene(256, 256, samples=16)
            self.assertTrue(_enable_optix_gpu(scene))

            _configure_mode(scene, 'STOCK', False)
            stock_off = _render_to_array(scene, out_dir / "stock_off.exr")

            _configure_mode(scene, 'STOCK', True)
            stock_on = _render_to_array(scene, out_dir / "stock_on.exr")

            self.assertEqual(stock_off.shape, (256, 256, 4))
            self.assertEqual(stock_on.shape, (256, 256, 4))
            self.assertTrue(np.all(np.isfinite(stock_on)))

            psnr = _compute_psnr(stock_off, stock_on)
            print(f"[BV-OPTIX-UPSCALE2X] STOCK off vs on PSNR = {psnr:.2f} dB")
            self.assertGreater(psnr, 40.0, f"STOCK mode must ignore bevel_optix_upscale2x (PSNR={psnr:.2f} dB)")

    def test_oidn_gpu_clamps_upscale_factor(self):
        self._require_optix()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            scene = _build_scene(256, 256, samples=16)
            self.assertTrue(_enable_optix_gpu(scene))

            _configure_mode(scene, 'BEVEL', False, denoiser='OPENIMAGEDENOISE')
            oidn_off = _render_to_array(scene, out_dir / "oidn_off.exr")

            _configure_mode(scene, 'BEVEL', True, denoiser='OPENIMAGEDENOISE')
            oidn_on = _render_to_array(scene, out_dir / "oidn_on.exr")

            self.assertEqual(oidn_on.shape, (256, 256, 4))
            self.assertTrue(np.all(np.isfinite(oidn_on)))
            psnr = _compute_psnr(oidn_off, oidn_on)
            print(f"[BV-OPTIX-UPSCALE2X] OIDN GPU off vs on PSNR = {psnr:.2f} dB")
            self.assertGreater(psnr, 35.0, f"OIDN GPU must clamp upscale_factor to 1.0 (PSNR={psnr:.2f} dB)")

    def test_sharpen_improves_textured_diffuse_and_protects_glass(self):
        self._require_optix()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            scene = _build_textured_and_glass_scene(512, 512, samples=32)
            self.assertTrue(_enable_optix_gpu(scene))

            if hasattr(scene.cycles, "bevel_optix_upscale2x_sharpen"):
                self.assertTrue(
                    scene.cycles.bevel_optix_upscale2x_sharpen,
                    "bevel_optix_upscale2x_sharpen must default to True",
                )

            _configure_mode(scene, 'BEVEL', False)
            ref = _render_to_array(scene, out_dir / "tex_native.exr")

            prev_env = os.environ.get("BEVEL_DISABLE_UPSCALE2X_SHARPEN")
            try:
                os.environ.pop("BEVEL_DISABLE_UPSCALE2X_SHARPEN", None)
                _configure_mode(scene, 'BEVEL', True)
                if hasattr(scene.cycles, "bevel_optix_upscale2x_sharpen"):
                    scene.cycles.bevel_optix_upscale2x_sharpen = True
                sharp = _render_to_array(scene, out_dir / "tex_u2x_sharp.exr")

                os.environ["BEVEL_DISABLE_UPSCALE2X_SHARPEN"] = "1"
                if hasattr(scene.cycles, "bevel_optix_upscale2x_sharpen"):
                    scene.cycles.bevel_optix_upscale2x_sharpen = False
                unsharp = _render_to_array(scene, out_dir / "tex_u2x_unsharp.exr")
            finally:
                if prev_env is None:
                    os.environ.pop("BEVEL_DISABLE_UPSCALE2X_SHARPEN", None)
                else:
                    os.environ["BEVEL_DISABLE_UPSCALE2X_SHARPEN"] = prev_env

            self.assertEqual(sharp.shape, (512, 512, 4))
            self.assertEqual(unsharp.shape, (512, 512, 4))
            self.assertTrue(np.all(np.isfinite(sharp)), "Sharpened image contains NaN or Inf")
            self.assertAlmostEqual(float(np.min(sharp[..., 3])), 1.0, places=2)

            # Fine matte diffuse checker region (left half, mid-height).
            tex_ref = ref[160:380, 40:260]
            tex_sharp = sharp[160:380, 40:260]
            tex_unsharp = unsharp[160:380, 40:260]

            psnr_sharp = _compute_psnr(tex_ref, tex_sharp)
            psnr_unsharp = _compute_psnr(tex_ref, tex_unsharp)
            grad_sharp = _mean_grad_mag(tex_sharp)
            grad_unsharp = _mean_grad_mag(tex_unsharp)

            luma_sharp = float(np.mean(_luma709(sharp)))
            luma_unsharp = float(np.mean(_luma709(unsharp)))
            luma_drift_pct = abs(luma_sharp / max(luma_unsharp, 1e-6) - 1.0) * 100.0

            # Glass sphere region (right half): ensure zero blowup/halos.
            glass_ref = ref[120:360, 290:480]
            glass_sharp = sharp[120:360, 290:480]
            glass_unsharp = unsharp[120:360, 290:480]
            glass_psnr_sharp = _compute_psnr(glass_ref, glass_sharp)
            glass_psnr_unsharp = _compute_psnr(glass_ref, glass_unsharp)

            print(
                f"[BV-OPTIX-UPSCALE2X SHARPEN] tex PSNR: {psnr_unsharp:.2f} -> {psnr_sharp:.2f} dB, "
                f"grad: {grad_unsharp:.4f} -> {grad_sharp:.4f}, "
                f"luma_drift={luma_drift_pct:.3f}%, "
                f"glass PSNR: {glass_psnr_unsharp:.2f} -> {glass_psnr_sharp:.2f} dB"
            )

            self.assertGreater(
                psnr_sharp,
                psnr_unsharp - 0.5,
                f"RCAS-sharpened UPSCALE2X regressed texture PSNR "
                f"({psnr_unsharp:.2f} -> {psnr_sharp:.2f} dB)",
            )
            self.assertGreater(
                grad_sharp,
                grad_unsharp * 1.02,
                f"RCAS-sharpened UPSCALE2X should increase texture edge sharpness "
                f"({grad_unsharp:.4f} -> {grad_sharp:.4f})",
            )
            self.assertLess(
                luma_drift_pct,
                3.0,
                f"Sharpened mean luma drift too large: {luma_drift_pct:.3f}%",
            )
            self.assertGreater(
                glass_psnr_sharp,
                glass_psnr_unsharp - 0.75,
                f"Glass protection regressed ({glass_psnr_unsharp:.2f} -> {glass_psnr_sharp:.2f} dB)",
            )

    def test_sharpen_persistent_data_multiframe_clean(self):
        self._require_optix()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            scene = _build_textured_and_glass_scene(256, 256, samples=24)
            self.assertTrue(_enable_optix_gpu(scene))
            scene.render.use_persistent_data = True

            prev_env = os.environ.get("BEVEL_DISABLE_UPSCALE2X_SHARPEN")
            try:
                os.environ.pop("BEVEL_DISABLE_UPSCALE2X_SHARPEN", None)
                _configure_mode(scene, 'BEVEL', True)
                if hasattr(scene.cycles, "bevel_optix_upscale2x_sharpen"):
                    scene.cycles.bevel_optix_upscale2x_sharpen = True

                # Frame 1.
                scene.frame_set(1)
                f1_up = _render_to_array(scene, out_dir / "pd_f1_up.exr")

                # Frame 2 with a camera shift (verifies RAII restore of KernelData & buffers).
                scene.frame_set(2)
                scene.camera.location.x += 0.35
                f2_up = _render_to_array(scene, out_dir / "pd_f2_up.exr")

                # Native frame 2 reference with persistent data still active.
                _configure_mode(scene, 'BEVEL', False)
                f2_native = _render_to_array(scene, out_dir / "pd_f2_native.exr")
            finally:
                if prev_env is None:
                    os.environ.pop("BEVEL_DISABLE_UPSCALE2X_SHARPEN", None)
                else:
                    os.environ["BEVEL_DISABLE_UPSCALE2X_SHARPEN"] = prev_env

            self.assertEqual(f1_up.shape, (256, 256, 4))
            self.assertEqual(f2_up.shape, (256, 256, 4))
            self.assertTrue(np.all(np.isfinite(f1_up)))
            self.assertTrue(np.all(np.isfinite(f2_up)))
            self.assertGreater(float(np.mean(f2_up[..., :3])), 0.05)

            # Frame 2 must reflect the moved camera and stay faithful to native frame 2.
            psnr_f2 = _compute_psnr(f2_native, f2_up)
            psnr_f1_f2 = _compute_psnr(f1_up, f2_up)
            print(
                f"[BV-OPTIX-UPSCALE2X PERSISTENT] f2 vs native PSNR={psnr_f2:.2f} dB, "
                f"f1 vs f2 PSNR={psnr_f1_f2:.2f} dB"
            )
            self.assertGreater(psnr_f2, 22.0, f"Persistent-data frame 2 corrupted (PSNR={psnr_f2:.2f} dB)")
            self.assertLess(psnr_f1_f2, 35.0, "Frame 2 appears stuck on Frame 1 camera")


def main() -> None:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv += sys.argv[sys.argv.index("--") + 1 :]
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBevelOptixUpscale2x)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
