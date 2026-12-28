# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-PERCEPTUAL-AS
"""BV-PERCEPTUAL-AS: Perceptual Tone-Mapped + Denoiser-Guide-Aware Adaptive Sampling E2E tests.

Validates `scene.cycles.bevel_perceptual_as` (KERNEL_FEATURE_BEVEL_PERCEPTUAL_AS, bit 50) across
CPU, CUDA, and OPTIX:

1. `test_denoised_sample_reduction_and_quality`:
   Interior/studio test scene (matte Cornell-style room, soft overhead area light, bright HDR
   specular accent light, high-frequency checker cube, smooth diffuse sphere, glossy sphere) with
   adaptive sampling ON (`noise_threshold=0.02`, `samples=256`, `min_samples=16`) + OIDN ON.
   Verifies `bevel_perceptual_as=True` converges with significantly fewer average samples (measured
   via the `Debug Sample Count` pass) while maintaining high PSNR and SSIM against a 512-spp
   reference.

2. `test_denoise_off_ignores_manual_denoising_passes`:
   Verifies `DENOISING_PASS_BEVEL_DENOISE_ACTIVE` is NOT set when `use_denoising=False`, even when
   `view_layer.cycles.denoising_store_passes=True` (`use_pass_denoising_data`). Comparing
   `denoising_store_passes=False` vs `True` with `use_denoising=False` must yield bit-exact
   identical output on CPU (and identical sample count / >60 dB PSNR on GPU), whereas enabling
   `use_denoising=True` actively engages denoiser-guide headroom and reduces average samples.

3. `test_stock_mode_bit_exact`:
   Verifies `bevel_mode='STOCK'` ignores `bevel_perceptual_as` and renders bit-identically on CPU
   (`max_abs == 0.0` on both Combined and Debug Sample Count).

Usage:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_perceptual_as.py -- \
        [--device CPU|CUDA|OPTIX] [-v]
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
RES: int = 96
ADAPTIVE_SAMPLES: int = 256
ADAPTIVE_MIN_SAMPLES: int = 16
NOISE_THRESHOLD: float = 0.02
REF_SAMPLES: int = 512
SEED: int = 42

# Unrelated Bevel toggles forced OFF so only `bevel_perceptual_as` differs between runs.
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
    "bevel_lt03_glass_shadows",
    "bevel_mat08_round_edges",
    "bevel_optix_opaque",
    "bevel_shadow_direct",
    "bevel_temporal",
)


def _tonemap_reinhard_srgb(rgb: np.ndarray) -> np.ndarray:
    """Display-referred Reinhard + sRGB OETF into [0, 1] for perceptual quality metrics."""
    x = np.maximum(np.asarray(rgb[..., :3], dtype=np.float32), 0.0)
    u = x / (1.0 + x)
    return np.where(u <= 0.0031308, 12.92 * u, 1.055 * np.power(np.maximum(u, 0.0), 1.0 / 2.4) - 0.055)


def _ssim_luma(a_rgb: np.ndarray, b_rgb: np.ndarray, sigma: float = 1.5) -> float:
    """Global mean SSIM on tone-mapped Rec.709 luminance in [0, 1]."""
    ya = M.luma709(_tonemap_reinhard_srgb(a_rgb)).astype(np.float64)
    yb = M.luma709(_tonemap_reinhard_srgb(b_rgb)).astype(np.float64)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu_a = M.gaussian_blur(ya, sigma)
    mu_b = M.gaussian_blur(yb, sigma)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sig_a2 = np.maximum(M.gaussian_blur(ya * ya, sigma) - mu_a2, 0.0)
    sig_b2 = np.maximum(M.gaussian_blur(yb * yb, sigma) - mu_b2, 0.0)
    sig_ab = M.gaussian_blur(ya * yb, sigma) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _diffuse_mat(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _checker_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.75
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = (0.06, 0.06, 0.08, 1.0)
    checker.inputs["Color2"].default_value = (0.82, 0.78, 0.72, 1.0)
    checker.inputs["Scale"].default_value = 8.0
    coords = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(coords.outputs["Object"], checker.inputs["Vector"])
    nt.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _glossy_mat(name: str, roughness: float) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.85, 0.82, 0.78, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.9
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_plane(
    name: str,
    location: tuple[float, float, float],
    rotation: tuple[float, float, float],
    size: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=size, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def _build_studio_scene(device: str) -> tuple[bpy.types.Scene, str]:
    """Cornell-style interior studio with smooth indirect walls, textured edges, glossy sphere,
    and a high-HDR specular accent light."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    device_key = D.enable_device(scene, device)

    r = scene.render
    r.engine = 'CYCLES'
    r.resolution_x = RES
    r.resolution_y = RES
    r.resolution_percentage = 100
    r.threads_mode = 'FIXED'
    r.threads = 8
    r.use_persistent_data = False
    r.use_compositing = False
    r.use_sequencer = False
    r.dither_intensity = 0.0
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = 'MULTI_LAYER_IMAGE'
    r.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    r.image_settings.color_depth = '32'

    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.02, 0.02, 0.025, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world

    # Enclosed studio room (4 x 4 x 3 m).
    mat_white = _diffuse_mat("WallWhite", (0.72, 0.72, 0.70))
    mat_warm = _diffuse_mat("WallWarm", (0.68, 0.24, 0.18))
    mat_cool = _diffuse_mat("WallCool", (0.20, 0.34, 0.66))
    mat_floor = _diffuse_mat("Floor", (0.58, 0.56, 0.54))

    _add_plane("Floor", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 4.0, mat_floor)
    _add_plane("Ceiling", (0.0, 0.0, 3.0), (math.pi, 0.0, 0.0), 4.0, mat_white)
    _add_plane("BackWall", (0.0, 2.0, 1.5), (math.pi / 2.0, 0.0, 0.0), 4.0, mat_white)
    _add_plane("LeftWall", (-2.0, 0.0, 1.5), (0.0, math.pi / 2.0, 0.0), 4.0, mat_warm)
    _add_plane("RightWall", (2.0, 0.0, 1.5), (0.0, -math.pi / 2.0, 0.0), 4.0, mat_cool)

    # Textured checker cube (sharp albedo + normal edges).
    bpy.ops.mesh.primitive_cube_add(size=0.85, location=(-0.75, 0.55, 0.425))
    cube = bpy.context.active_object
    cube.name = "CheckerCube"
    cube.rotation_euler = (0.0, 0.0, 0.42)
    cube.data.materials.append(_checker_mat("CheckerMat"))

    # Smooth diffuse sphere + glossy metallic sphere.
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.45, location=(0.70, 0.40, 0.45))
    sphere_diff = bpy.context.active_object
    sphere_diff.name = "DiffuseSphere"
    for poly in sphere_diff.data.polygons:
        poly.use_smooth = True
    sphere_diff.data.materials.append(_diffuse_mat("ClaySphere", (0.62, 0.58, 0.50)))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.32, location=(0.05, -0.25, 0.32))
    sphere_gloss = bpy.context.active_object
    sphere_gloss.name = "GlossySphere"
    for poly in sphere_gloss.data.polygons:
        poly.use_smooth = True
    sphere_gloss.data.materials.append(_glossy_mat("ChromeBall", 0.08))

    # Main soft overhead ceiling area light (indirect bounce illumination).
    area_data = bpy.data.lights.new("CeilingArea", type='AREA')
    area_data.energy = 120.0
    area_data.size = 1.4
    area_data.color = (1.0, 0.96, 0.90)
    area_obj = bpy.data.objects.new("CeilingArea", area_data)
    scene.collection.objects.link(area_obj)
    area_obj.location = (0.0, 0.1, 2.85)

    # Small high-HDR accent point light (exercises highlight compression + firefly rejection).
    accent_data = bpy.data.lights.new("AccentPoint", type='POINT')
    accent_data.energy = 260.0
    accent_data.shadow_soft_size = 0.04
    accent_data.color = (1.0, 0.92, 0.80)
    accent_obj = bpy.data.objects.new("AccentPoint", accent_data)
    scene.collection.objects.link(accent_obj)
    accent_obj.location = (1.15, -0.75, 2.2)

    # Camera looking cleanly into the studio.
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 38.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.0, -3.35, 1.25))
    cam_obj.rotation_euler = (Vector((0.0, 0.3, 0.85)) - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_obj

    c = scene.cycles
    c.seed = SEED
    c.use_animated_seed = False
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.transmission_bounces = 4
    c.transparent_max_bounces = 4
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 10.0
    if hasattr(c, "use_guiding"):
        c.use_guiding = False

    vl = scene.view_layers[0]
    vl.cycles.pass_debug_sample_count = True

    return scene, device_key


def _configure_mode(
    scene: bpy.types.Scene,
    *,
    mode: str,
    perceptual_as: bool,
    samples: int,
    adaptive: bool,
    noise_threshold: float,
    min_samples: int,
    use_denoising: bool,
    denoising_store_passes: bool,
) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    for prop in _ISOLATE_OFF_PROPS:
        if hasattr(c, prop):
            setattr(c, prop, False)
    if hasattr(c, "bevel_perceptual_as"):
        c.bevel_perceptual_as = perceptual_as

    c.seed = SEED
    c.use_animated_seed = False
    c.samples = samples
    c.use_adaptive_sampling = adaptive
    c.adaptive_threshold = noise_threshold
    c.adaptive_min_samples = min_samples

    c.use_denoising = use_denoising
    if use_denoising:
        c.denoiser = 'OPENIMAGEDENOISE'
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        c.denoising_prefilter = 'ACCURATE'

    vl = scene.view_layers[0]
    vl.cycles.use_denoising = use_denoising
    vl.cycles.denoising_store_passes = denoising_store_passes
    vl.cycles.pass_debug_sample_count = True


def _render_passes(scene: bpy.types.Scene, out_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Render multilayer EXR and return `(combined_rgb, sample_count_spp)`."""
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    passes = M.read_exr_passes(out_path)
    combined = M.require_pass(passes, "Combined")[..., :3]
    # `Debug Sample Count` is stored normalized by `1 / max_samples`.
    sample_norm = M.require_pass(passes, "Debug Sample Count")[..., 0]
    sample_spp = sample_norm * float(scene.cycles.samples)
    return combined, sample_spp


class TestBevelPerceptualAS(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bevel_perceptual_as_")
        self.tmp_dir = Path(self._tmp.name)
        self.scene, self.device_key = _build_studio_scene(DEVICE)
        self.assertTrue(
            hasattr(self.scene.cycles, "bevel_perceptual_as"),
            "scene.cycles.bevel_perceptual_as RNA property is missing",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_denoised_sample_reduction_and_quality(self) -> None:
        """Adaptive sampling ON + OIDN ON: perceptual AS must use significantly fewer samples
        than stock AS while maintaining high PSNR and SSIM vs high-spp reference."""
        # 1. High-spp clean reference.
        _configure_mode(
            self.scene,
            mode='STOCK',
            perceptual_as=False,
            samples=REF_SAMPLES,
            adaptive=False,
            noise_threshold=0.0,
            min_samples=0,
            use_denoising=True,
            denoising_store_passes=False,
        )
        ref_rgb, _ = _render_passes(self.scene, self.tmp_dir / "ref.exr")
        M.assert_finite_nonblack(ref_rgb, "reference")

        # 2. Baseline (Bevel mode with bevel_perceptual_as=False -> stock adaptive stopping).
        _configure_mode(
            self.scene,
            mode='BEVEL',
            perceptual_as=False,
            samples=ADAPTIVE_SAMPLES,
            adaptive=True,
            noise_threshold=NOISE_THRESHOLD,
            min_samples=ADAPTIVE_MIN_SAMPLES,
            use_denoising=True,
            denoising_store_passes=False,
        )
        stock_rgb, stock_spp = _render_passes(self.scene, self.tmp_dir / "stock_as.exr")
        M.assert_finite_nonblack(stock_rgb, "stock_as")

        # 3. Perceptual AS (Bevel mode with bevel_perceptual_as=True).
        _configure_mode(
            self.scene,
            mode='BEVEL',
            perceptual_as=True,
            samples=ADAPTIVE_SAMPLES,
            adaptive=True,
            noise_threshold=NOISE_THRESHOLD,
            min_samples=ADAPTIVE_MIN_SAMPLES,
            use_denoising=True,
            denoising_store_passes=False,
        )
        perc_rgb, perc_spp = _render_passes(self.scene, self.tmp_dir / "perceptual_as.exr")
        M.assert_finite_nonblack(perc_rgb, "perceptual_as")

        mean_spp_stock = float(np.mean(stock_spp, dtype=np.float64))
        mean_spp_perc = float(np.mean(perc_spp, dtype=np.float64))
        spp_ratio = mean_spp_stock / max(mean_spp_perc, 1e-6)

        psnr_stock = M.psnr(_tonemap_reinhard_srgb(stock_rgb), _tonemap_reinhard_srgb(ref_rgb))
        psnr_perc = M.psnr(_tonemap_reinhard_srgb(perc_rgb), _tonemap_reinhard_srgb(ref_rgb))
        ssim_stock = _ssim_luma(stock_rgb, ref_rgb)
        ssim_perc = _ssim_luma(perc_rgb, ref_rgb)

        print(
            f"[BV-PERCEPTUAL-AS] Denoised adaptive ({self.device_key}, thresh={NOISE_THRESHOLD}, "
            f"max={ADAPTIVE_SAMPLES}): "
            f"stock_spp={mean_spp_stock:.2f} perc_spp={mean_spp_perc:.2f} "
            f"reduction={spp_ratio:.2f}x | "
            f"PSNR stock={psnr_stock:.2f}dB perc={psnr_perc:.2f}dB | "
            f"SSIM stock={ssim_stock:.4f} perc={ssim_perc:.4f}",
            flush=True,
        )

        # Significant sample reduction with high post-OIDN perceptual fidelity.
        self.assertLess(
            mean_spp_perc,
            mean_spp_stock * 0.85,
            f"Expected >=15% average sample reduction: stock={mean_spp_stock:.2f} vs "
            f"perceptual={mean_spp_perc:.2f}",
        )
        self.assertGreaterEqual(
            psnr_perc,
            28.0,
            f"Perceptual AS tone-mapped PSNR {psnr_perc:.2f} dB dropped below 28 dB floor",
        )
        self.assertGreaterEqual(
            psnr_perc,
            psnr_stock - 1.5,
            f"Perceptual AS PSNR {psnr_perc:.2f} dB regressed >1.5 dB vs stock {psnr_stock:.2f} dB",
        )
        self.assertGreaterEqual(
            ssim_perc,
            0.94,
            f"Perceptual AS SSIM {ssim_perc:.4f} dropped below 0.94 floor",
        )
        self.assertGreaterEqual(
            ssim_perc,
            ssim_stock - 0.015,
            f"Perceptual AS SSIM {ssim_perc:.4f} regressed >0.015 vs stock {ssim_stock:.4f}",
        )

    def test_denoise_off_ignores_manual_denoising_passes(self) -> None:
        """DENOISING_PASS_BEVEL_DENOISE_ACTIVE must stay OFF when `use_denoising=False`, even if
        `denoising_store_passes=True` (`use_pass_denoising_data`)."""
        _configure_mode(
            self.scene,
            mode='BEVEL',
            perceptual_as=True,
            samples=128,
            adaptive=True,
            noise_threshold=NOISE_THRESHOLD,
            min_samples=ADAPTIVE_MIN_SAMPLES,
            use_denoising=False,
            denoising_store_passes=False,
        )
        rgb_no_pass, spp_no_pass = _render_passes(self.scene, self.tmp_dir / "nodenoise_nopass.exr")
        M.assert_finite_nonblack(rgb_no_pass, "nodenoise_nopass")

        _configure_mode(
            self.scene,
            mode='BEVEL',
            perceptual_as=True,
            samples=128,
            adaptive=True,
            noise_threshold=NOISE_THRESHOLD,
            min_samples=ADAPTIVE_MIN_SAMPLES,
            use_denoising=False,
            denoising_store_passes=True,
        )
        rgb_with_pass, spp_with_pass = _render_passes(
            self.scene, self.tmp_dir / "nodenoise_withpass.exr"
        )
        M.assert_finite_nonblack(rgb_with_pass, "nodenoise_withpass")

        mean_no_pass = float(np.mean(spp_no_pass, dtype=np.float64))
        mean_with_pass = float(np.mean(spp_with_pass, dtype=np.float64))
        spp_max_abs = M.max_abs(spp_no_pass[..., None], spp_with_pass[..., None])
        rgb_max_abs = M.max_abs(rgb_no_pass, rgb_with_pass)

        # Also verify that enabling master denoising DOES engage headroom modulation.
        _configure_mode(
            self.scene,
            mode='BEVEL',
            perceptual_as=True,
            samples=128,
            adaptive=True,
            noise_threshold=NOISE_THRESHOLD,
            min_samples=ADAPTIVE_MIN_SAMPLES,
            use_denoising=True,
            denoising_store_passes=True,
        )
        _, spp_denoised = _render_passes(self.scene, self.tmp_dir / "denoise_on_withpass.exr")
        mean_denoised = float(np.mean(spp_denoised, dtype=np.float64))

        print(
            f"[BV-PERCEPTUAL-AS] Denoise-OFF guard ({self.device_key}): "
            f"no_pass_spp={mean_no_pass:.2f} with_pass_spp={mean_with_pass:.2f} "
            f"denoise_on_spp={mean_denoised:.2f} "
            f"rgb_max_abs={rgb_max_abs:g} spp_max_abs={spp_max_abs:g}",
            flush=True,
        )

        if DEVICE == "CPU":
            self.assertEqual(rgb_max_abs, 0.0, "Manual denoising passes altered non-denoised CPU render")
            self.assertEqual(spp_max_abs, 0.0, "Manual denoising passes altered non-denoised CPU sample count")
        else:
            rel_spp_delta = abs(mean_no_pass - mean_with_pass) / max(mean_no_pass, 1e-6)
            self.assertLess(rel_spp_delta, 0.01, "Manual denoising passes altered non-denoised GPU sample count")
            self.assertGreater(M.psnr(rgb_no_pass, rgb_with_pass), 60.0)

        self.assertLess(
            mean_denoised,
            mean_with_pass,
            f"Master denoise ON ({mean_denoised:.2f} spp) should use fewer samples than denoise OFF ({mean_with_pass:.2f} spp)",
        )

    def test_stock_mode_bit_exact(self) -> None:
        """Stock Cycles mode (`bevel_mode='STOCK'`) must ignore `bevel_perceptual_as` and remain
        bit-exact on CPU."""
        _configure_mode(
            self.scene,
            mode='STOCK',
            perceptual_as=False,
            samples=128,
            adaptive=True,
            noise_threshold=NOISE_THRESHOLD,
            min_samples=ADAPTIVE_MIN_SAMPLES,
            use_denoising=True,
            denoising_store_passes=False,
        )
        rgb_a, spp_a = _render_passes(self.scene, self.tmp_dir / "stock_a.exr")
        M.assert_finite_nonblack(rgb_a, "stock_a")

        _configure_mode(
            self.scene,
            mode='STOCK',
            perceptual_as=True,
            samples=128,
            adaptive=True,
            noise_threshold=NOISE_THRESHOLD,
            min_samples=ADAPTIVE_MIN_SAMPLES,
            use_denoising=True,
            denoising_store_passes=False,
        )
        rgb_b, spp_b = _render_passes(self.scene, self.tmp_dir / "stock_b.exr")
        M.assert_finite_nonblack(rgb_b, "stock_b")

        rgb_max_abs = M.max_abs(rgb_a, rgb_b)
        spp_max_abs = M.max_abs(spp_a[..., None], spp_b[..., None])
        print(
            f"[BV-PERCEPTUAL-AS] Stock mode invariance ({self.device_key}): "
            f"rgb_max_abs={rgb_max_abs:g} spp_max_abs={spp_max_abs:g}",
            flush=True,
        )
        if DEVICE == "CPU":
            self.assertEqual(rgb_max_abs, 0.0, f"Stock mode CPU render drifted (max_abs={rgb_max_abs})")
            self.assertEqual(spp_max_abs, 0.0, f"Stock mode CPU sample count drifted (max_abs={spp_max_abs})")
        else:
            self.assertGreater(M.psnr(rgb_a, rgb_b), 60.0)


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
    raw = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    DEVICE, rest = _parse_cli(raw)
    unittest.main(argv=[sys.argv[0]] + rest, exit=True)


if __name__ == "__main__":
    main()
