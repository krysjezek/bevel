# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-SMART-UPSCALE
"""End-to-end test suite for Cross-Platform Bevel Smart Upscale (`bevel_smart_upscale`).

Verifies:
1. RNA enum property (`OFF`, `QUALITY`, `PERFORMANCE`, `OPTIX_2X`) & `bevel_engine` switch
   registry (`BV-SMART-UPSCALE` on hero panel; legacy `bevel_optix_upscale2x` demoted).
2. `QUALITY` (67% OIDN + Anti-Ringed Lanczos-3 + AMD FidelityFX RCAS sharpening) across CPU, CUDA, and
   OPTIX backends on a diffuse checker + smooth refractive glass sphere + transparent alpha scene:
   exact output resolution, PSNR vs native 100% OIDN (> 30 dB), glass smoothness, and alpha
   preservation (including adaptive sampling on/off).
3. `PERFORMANCE` (50% OIDN) on CPU and OPTIX: exact output resolution (including odd dims),
   finite, non-black, glass clean.
4. `OPTIX_2X` enum mode matches legacy `bevel_optix_upscale2x=True`.
5. Non-denoised AOV passes (`Mist`, `Depth`, `Noisy Image`) read cleanly at exact full
   resolution with zero crash or stride corruption.
6. Stock mode (`bevel_mode='STOCK'`) ignores `bevel_smart_upscale='QUALITY'` bit-identically
   (`max_abs == 0.0` on CPU).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_smart_upscale.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bevel_metrics as M
from cycles import bevel_engine


def _configure_backend(scene: bpy.types.Scene, backend: str) -> bool:
    """Configure Cycles for `'CPU'`, `'CUDA'`, or `'OPTIX'`. Returns False if unavailable."""
    prefs = bpy.context.preferences.addons['cycles'].preferences
    if backend == 'CPU':
        prefs.compute_device_type = 'NONE'
        scene.cycles.device = 'CPU'
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = False
        return True

    try:
        prefs.compute_device_type = backend
    except TypeError:
        return False
    prefs.get_devices()
    used = False
    for dev in prefs.devices:
        dev.use = dev.type == backend
        used |= dev.use
    if not used:
        return False
    scene.cycles.device = 'GPU'
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True
    return True


def _build_scene(
    res_x: int,
    res_y: int,
    samples: int = 32,
    *,
    transparent_bg: bool = False,
    adaptive_sampling: bool = False,
    multilayer: bool = False,
) -> bpy.types.Scene:
    """Scene with a fine matte diffuse checker wall (left) and smooth glass sphere (right)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent_bg
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.use_persistent_data = False
    scene.render.dither_intensity = 0.0
    if multilayer:
        if hasattr(scene.render.image_settings, "media_type"):
            scene.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
        scene.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    else:
        if hasattr(scene.render.image_settings, "media_type"):
            scene.render.image_settings.media_type = 'IMAGE'
        scene.render.image_settings.file_format = 'OPEN_EXR'
        scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = adaptive_sampling
    if adaptive_sampling:
        c.adaptive_threshold = 0.02
        c.adaptive_min_samples = 8
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.use_guiding = False
    c.seed = 42
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 4
    c.transparent_max_bounces = 4
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.18, 0.22, 0.28, 1.0)
            bg.inputs[1].default_value = 0.8
    scene.world = world

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 40.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -5.0, 2.2)
    cam_obj.rotation_euler = (math.radians(68.0), 0.0, 0.0)
    scene.camera = cam_obj

    def _make_principled(name: str, color, roughness: float = 0.5):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
        bsdf.inputs['Base Color'].default_value = color
        bsdf.inputs['Roughness'].default_value = roughness
        nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
        return mat

    # Floor plane (omitted in transparent silhouette tests so corners stay alpha == 0).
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
            _make_principled("FloorMat", (0.55, 0.55, 0.58, 1.0), roughness=0.65)
        )

    # Matte diffuse checker wall on left/center.
    wall_mesh = bpy.data.meshes.new("CheckerWallMesh")
    wall_mesh.from_pydata(
        [(-2.4, 1.2, 0.2), (0.6, 1.2, 0.2), (0.6, 1.2, 2.4), (-2.4, 1.2, 2.4)],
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
    checker.inputs['Scale'].default_value = 24.0
    checker.inputs['Color1'].default_value = (0.18, 0.24, 0.20, 1.0)
    checker.inputs['Color2'].default_value = (0.76, 0.74, 0.70, 1.0)
    nt.links.new(tex_coord.outputs['Generated'], checker.inputs['Vector'])
    nt.links.new(checker.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    wall_obj.data.materials.append(wall_mat)

    # Smooth refractive glass sphere on the right side.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48, ring_count=24, radius=0.72, location=(1.05, -0.35, 0.90)
    )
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

    # Key area light.
    light_data = bpy.data.lights.new("KeyLight", type='AREA')
    light_data.energy = 240.0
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
    smart_upscale: str = 'OFF',
    *,
    denoiser: str = 'OPENIMAGEDENOISE',
    legacy_optix_upscale2x: bool = False,
) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = True
    c.denoiser = denoiser
    c.bevel_smart_upscale = smart_upscale
    c.bevel_optix_upscale2x = legacy_optix_upscale2x
    if hasattr(c, "bevel_optix_upscale2x_sharpen"):
        c.bevel_optix_upscale2x_sharpen = True
    # Disable unrelated auto switches so comparisons isolate BV-SMART-UPSCALE.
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
        "bevel_optix_opaque",
        "bevel_shadow_direct",
        "bevel_perceptual_as",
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


class TestBevelSmartUpscale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        cls.available_backends = ['CPU']
        for backend in ('CUDA', 'OPTIX'):
            if _configure_backend(bpy.context.scene, backend):
                cls.available_backends.append(backend)

    def test_rna_and_registry(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        self.assertTrue(hasattr(scene.cycles, "bevel_smart_upscale"))
        self.assertEqual(scene.cycles.bevel_smart_upscale, 'OFF')
        rna = scene.cycles.bl_rna.properties["bevel_smart_upscale"]
        self.assertEqual(
            [item.identifier for item in rna.enum_items],
            ['OFF', 'QUALITY', 'PERFORMANCE', 'OPTIX_2X'],
        )
        self.assertTrue(bevel_engine.validate_registry())

        smart_matches = [
            sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_smart_upscale"
        ]
        self.assertEqual(len(smart_matches), 1)
        sw = smart_matches[0]
        self.assertEqual((sw.feature_id, sw.category, sw.panel), ("BV-SMART-UPSCALE", "turbo", "bevel"))
        self.assertEqual((sw.default_bevel, sw.default_stock), ("OFF", "OFF"))
        self.assertIs(sw.non_physical, True)

        legacy_matches = [
            sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_optix_upscale2x"
        ]
        self.assertEqual(len(legacy_matches), 1)
        self.assertEqual(legacy_matches[0].panel, "")

    def test_quality_67_cpu_cuda_optix(self):
        """QUALITY (67% OIDN) across CPU, CUDA, and OPTIX: resolution, PSNR > 30 dB, glass
        smoothness, and transparent alpha preservation."""
        for backend in self.available_backends:
            with self.subTest(backend=backend):
                res = 256 if backend == 'CPU' else 384
                samples = 24 if backend == 'CPU' else 32
                with tempfile.TemporaryDirectory() as td:
                    out_dir = Path(td)
                    scene = _build_scene(res, res, samples=samples, adaptive_sampling=True)
                    self.assertTrue(_configure_backend(scene, backend))

                    _configure_mode(scene, 'BEVEL', 'OFF', denoiser='OPENIMAGEDENOISE')
                    ref = _render_to_array(scene, out_dir / f"{backend}_native.exr")

                    _configure_mode(scene, 'BEVEL', 'QUALITY', denoiser='OPENIMAGEDENOISE')
                    qual = _render_to_array(scene, out_dir / f"{backend}_quality.exr")

                    self.assertEqual(ref.shape, (res, res, 4))
                    self.assertEqual(qual.shape, (res, res, 4))
                    self.assertTrue(np.all(np.isfinite(qual)), f"{backend}: NaN/Inf in QUALITY")
                    self.assertGreater(float(np.mean(qual[..., :3])), 0.05)
                    self.assertAlmostEqual(float(np.min(qual[..., 3])), 1.0, places=2)

                    psnr = _compute_psnr(ref, qual)
                    # Glass sphere patch (right half, middle rows): verify zero stippling/blowup.
                    y0, y1 = int(res * 0.25), int(res * 0.72)
                    x0, x1 = int(res * 0.56), int(res * 0.94)
                    glass_ref = ref[y0:y1, x0:x1]
                    glass_qual = qual[y0:y1, x0:x1]
                    glass_psnr = _compute_psnr(glass_ref, glass_qual)
                    glass_grad_ratio = _mean_grad_mag(glass_qual) / max(
                        _mean_grad_mag(glass_ref), 1e-6
                    )
                    print(
                        f"[BV-SMART-UPSCALE QUALITY/{backend}] PSNR={psnr:.2f} dB, "
                        f"glass PSNR={glass_psnr:.2f} dB, glass_grad_ratio={glass_grad_ratio:.3f}"
                    )
                    self.assertGreater(
                        psnr, 30.0, f"{backend} QUALITY PSNR={psnr:.2f} dB (expected > 30 dB)"
                    )
                    self.assertGreater(
                        glass_psnr,
                        28.0,
                        f"{backend} QUALITY glass PSNR={glass_psnr:.2f} dB (expected > 28 dB)",
                    )
                    self.assertLess(
                        glass_grad_ratio,
                        1.25,
                        f"{backend} QUALITY glass over-sharpened/stippled "
                        f"(grad ratio={glass_grad_ratio:.3f})",
                    )

                    # Transparent film alpha preservation check.
                    scene_alpha = _build_scene(
                        192, 192, samples=16, transparent_bg=True, adaptive_sampling=True
                    )
                    self.assertTrue(_configure_backend(scene_alpha, backend))
                    _configure_mode(scene_alpha, 'BEVEL', 'QUALITY', denoiser='OPENIMAGEDENOISE')
                    alpha_img = _render_to_array(scene_alpha, out_dir / f"{backend}_alpha.exr")
                    self.assertEqual(alpha_img.shape, (192, 192, 4))
                    self.assertTrue(np.all(np.isfinite(alpha_img)))
                    corner_alpha = float(np.mean(alpha_img[:12, :12, 3]))
                    # Blender images are bottom-up (row 0 = bottom); the CheckerWall sits in the
                    # upper-left region of the frame (Z in [0.2, 2.4] at Y=1.2).
                    wall_alpha = float(np.mean(alpha_img[130:170, 30:80, 3]))
                    print(
                        f"[BV-SMART-UPSCALE ALPHA/{backend}] corner={corner_alpha:.3f}, "
                        f"wall={wall_alpha:.3f}"
                    )
                    self.assertLess(corner_alpha, 0.05, f"{backend}: transparent corner corrupted")
                    self.assertGreater(wall_alpha, 0.95, f"{backend}: opaque wall alpha corrupted")

    def test_performance_50_optix_and_cpu(self):
        """PERFORMANCE (50% OIDN) on CPU and OPTIX: exact resolution (including odd dims),
        finite, non-black, and glass clean."""
        targets = [b for b in ('CPU', 'OPTIX') if b in self.available_backends]
        for backend in targets:
            with self.subTest(backend=backend):
                res = 257 if backend == 'CPU' else 385
                samples = 20 if backend == 'CPU' else 32
                with tempfile.TemporaryDirectory() as td:
                    out_dir = Path(td)
                    scene = _build_scene(res, res, samples=samples)
                    self.assertTrue(_configure_backend(scene, backend))

                    _configure_mode(scene, 'BEVEL', 'OFF', denoiser='OPENIMAGEDENOISE')
                    ref = _render_to_array(scene, out_dir / f"{backend}_perf_native.exr")

                    _configure_mode(scene, 'BEVEL', 'PERFORMANCE', denoiser='OPENIMAGEDENOISE')
                    perf = _render_to_array(scene, out_dir / f"{backend}_perf.exr")

                    self.assertEqual(perf.shape, (res, res, 4))
                    self.assertTrue(np.all(np.isfinite(perf)), f"{backend}: NaN/Inf in PERFORMANCE")
                    self.assertGreater(float(np.mean(perf[..., :3])), 0.05)

                    psnr = _compute_psnr(ref, perf)
                    y0, y1 = int(res * 0.25), int(res * 0.72)
                    x0, x1 = int(res * 0.56), int(res * 0.94)
                    glass_psnr = _compute_psnr(ref[y0:y1, x0:x1], perf[y0:y1, x0:x1])
                    print(
                        f"[BV-SMART-UPSCALE PERFORMANCE/{backend}] {res}x{res} "
                        f"PSNR={psnr:.2f} dB, glass PSNR={glass_psnr:.2f} dB"
                    )
                    self.assertGreater(psnr, 25.0)
                    self.assertGreater(glass_psnr, 24.0)

    def test_optix_2x_enum_matches_legacy(self):
        if 'OPTIX' not in self.available_backends:
            self.skipTest("No OPTIX GPU device available on this host")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            scene = _build_scene(256, 256, samples=24)
            self.assertTrue(_configure_backend(scene, 'OPTIX'))

            _configure_mode(
                scene, 'BEVEL', 'OFF', denoiser='OPTIX', legacy_optix_upscale2x=True
            )
            legacy_img = _render_to_array(scene, out_dir / "legacy_optix2x.exr")

            _configure_mode(
                scene, 'BEVEL', 'OPTIX_2X', denoiser='OPENIMAGEDENOISE', legacy_optix_upscale2x=False
            )
            enum_img = _render_to_array(scene, out_dir / "enum_optix2x.exr")

            self.assertEqual(legacy_img.shape, (256, 256, 4))
            self.assertEqual(enum_img.shape, (256, 256, 4))
            self.assertTrue(np.all(np.isfinite(enum_img)))
            psnr = _compute_psnr(legacy_img, enum_img)
            print(f"[BV-SMART-UPSCALE OPTIX_2X vs legacy] PSNR={psnr:.2f} dB")
            self.assertGreater(
                psnr, 35.0, f"OPTIX_2X enum diverged from legacy bevel_optix_upscale2x ({psnr:.2f} dB)"
            )

    def test_aov_passes_full_res_clean(self):
        """Non-denoised AOV passes (`Mist`, `Depth`, `Noisy Image`) must upscale cleanly to exact
        full resolution with zero crash or stride corruption."""
        backend = 'OPTIX' if 'OPTIX' in self.available_backends else 'CPU'
        res_x, res_y = 240, 180
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "smart_upscale_aovs.exr"
            scene = _build_scene(
                res_x, res_y, samples=16, adaptive_sampling=True, multilayer=True
            )
            self.assertTrue(_configure_backend(scene, backend))
            _configure_mode(scene, 'BEVEL', 'QUALITY', denoiser='OPENIMAGEDENOISE')

            vl = scene.view_layers[0]
            vl.use_pass_z = True
            vl.use_pass_mist = True
            vl.cycles.denoising_store_passes = True
            scene.world.mist_settings.start = 1.0
            scene.world.mist_settings.depth = 12.0

            scene.render.filepath = str(out_path)
            bpy.ops.render.render(write_still=True)

            passes = M.read_exr_passes(out_path)
            combined = M.require_pass(passes, "Combined")
            noisy = M.require_pass(passes, "Noisy Image")
            depth = M.require_pass(passes, "Depth")
            mist = M.require_pass(passes, "Mist")

            for name, arr in (
                ("Combined", combined),
                ("Noisy Image", noisy),
                ("Depth", depth),
                ("Mist", mist),
            ):
                self.assertEqual(arr.shape[:2], (res_y, res_x), f"{name} wrong resolution")
                self.assertTrue(np.all(np.isfinite(arr)), f"{name} contains NaN or Inf")

            noisy_psnr = _compute_psnr(combined, noisy)
            mist_min, mist_max = float(np.min(mist)), float(np.max(mist))
            depth_hit_min = float(np.min(depth))
            print(
                f"[BV-SMART-UPSCALE AOVs/{backend}] Combined vs Noisy PSNR={noisy_psnr:.2f} dB, "
                f"Mist=[{mist_min:.3f}, {mist_max:.3f}], Depth min={depth_hit_min:.3f}"
            )
            self.assertGreater(noisy_psnr, 20.0, f"Noisy Image AOV corrupted (PSNR={noisy_psnr:.2f} dB)")
            self.assertGreaterEqual(mist_min, -1e-4)
            self.assertLessEqual(mist_max, 1.0 + 1e-4)
            self.assertGreater(mist_max - mist_min, 0.05, "Mist AOV looks flat/corrupted")
            self.assertGreater(depth_hit_min, 0.5, "Depth AOV hit distance invalid")
            self.assertLess(depth_hit_min, 20.0, "Depth AOV missed geometry completely")

    def test_vector_pass_rescaled_to_full_resolution(self):
        """PASS_MOTION (Vector pass) must rescale XY backward & ZW forward pixel displacements by
        `(full_w / low_full_w, full_h / low_full_h)` under Smart Upscale QUALITY (1.5x) and
        PERFORMANCE (2.0x), matching native 100% full-resolution motion vectors."""
        backend = 'CPU'
        res_x, res_y = 240, 180
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)

            def render_vector(smart_mode: str) -> np.ndarray:
                scene = _build_scene(res_x, res_y, samples=8, multilayer=True)
                self.assertTrue(_configure_backend(scene, backend))
                _configure_mode(scene, 'BEVEL', smart_mode, denoiser='OPENIMAGEDENOISE')
                scene.render.use_motion_blur = False
                vl = scene.view_layers[0]
                vl.use_pass_vector = True

                # Animate a large foreground quad translating diagonally across frames 1..3 so
                # both X and Y backward (ch 0, 1) and forward (ch 2, 3) motion vectors are large
                # and uniform across its interior.
                mesh = bpy.data.meshes.new("MoverMesh")
                mesh.from_pydata(
                    [(-1.4, -2.0, 0.4), (1.4, -2.0, 0.4), (1.4, -2.0, 2.2), (-1.4, -2.0, 2.2)],
                    [],
                    [(0, 1, 2, 3)],
                )
                mesh.update()
                mover = bpy.data.objects.new("Mover", mesh)
                scene.collection.objects.link(mover)
                for f, loc in ((1, (-0.35, 0.0, -0.20)), (2, (0.0, 0.0, 0.0)), (3, (0.35, 0.0, 0.20))):
                    scene.frame_set(f)
                    mover.location = loc
                    mover.keyframe_insert(data_path="location", frame=f)

                scene.frame_set(2)
                out_path = out_dir / f"vec_{smart_mode}.exr"
                scene.render.filepath = str(out_path)
                bpy.ops.render.render(write_still=True)
                passes = M.read_exr_passes(out_path)
                vec = M.require_pass(passes, "Vector")
                self.assertEqual(vec.shape, (res_y, res_x, 4))
                self.assertTrue(np.all(np.isfinite(vec)))
                return vec

            vec_native = render_vector('OFF')
            # Sample the moving quad's interior (center crop away from silhouette edges).
            cy0, cy1 = res_y // 3, (2 * res_y) // 3
            cx0, cx1 = res_x // 3, (2 * res_x) // 3
            native_crop = vec_native[cy0:cy1, cx0:cx1, :]
            native_means = np.mean(native_crop, axis=(0, 1))
            for ch in range(4):
                self.assertGreater(
                    abs(float(native_means[ch])),
                    3.0,
                    f"Expected non-trivial native motion vector on ch {ch}, got {native_means}",
                )

            for smart_mode in ('QUALITY', 'PERFORMANCE'):
                vec_up = render_vector(smart_mode)
                up_means = np.mean(vec_up[cy0:cy1, cx0:cx1, :], axis=(0, 1))
                ratios = up_means / native_means
                print(
                    f"[BV-SMART-UPSCALE Vector/{smart_mode}] native={np.round(native_means, 2)} "
                    f"upscaled={np.round(up_means, 2)} ratios={np.round(ratios, 4)}"
                )
                for ch in range(4):
                    self.assertAlmostEqual(
                        float(ratios[ch]),
                        1.0,
                        delta=0.05,
                        msg=f"Vector pass ch {ch} not properly rescaled under {smart_mode}: "
                        f"native={native_means[ch]:.3f}, upscaled={up_means[ch]:.3f}",
                    )

    def test_stock_mode_ignores_smart_upscale_bit_identical_cpu(self):
        """STOCK mode must completely ignore `bevel_smart_upscale='QUALITY'` bit-identically."""
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            scene = _build_scene(160, 160, samples=12)
            self.assertTrue(_configure_backend(scene, 'CPU'))
            scene.render.threads_mode = 'FIXED'
            scene.render.threads = 4

            _configure_mode(scene, 'STOCK', 'OFF', denoiser='OPENIMAGEDENOISE')
            stock_off = _render_to_array(scene, out_dir / "stock_off.exr")

            _configure_mode(scene, 'STOCK', 'QUALITY', denoiser='OPENIMAGEDENOISE')
            stock_on = _render_to_array(scene, out_dir / "stock_on.exr")

            self.assertEqual(stock_off.shape, (160, 160, 4))
            self.assertEqual(stock_on.shape, (160, 160, 4))
            max_abs = float(np.max(np.abs(stock_off - stock_on)))
            print(f"[BV-SMART-UPSCALE STOCK CPU] max_abs={max_abs:.6g}")
            self.assertEqual(
                max_abs, 0.0, f"STOCK mode must ignore bevel_smart_upscale bit-identically (max_abs={max_abs})"
            )


def main() -> None:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv += sys.argv[sys.argv.index("--") + 1 :]
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBevelSmartUpscale)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
