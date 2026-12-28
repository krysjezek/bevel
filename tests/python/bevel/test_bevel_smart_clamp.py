# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-SMART-CLAMP
"""BV-SMART-CLAMP: Specular-Chain Preserving C1 Soft-Knee Firefly Suppressor E2E tests.

Validates `scene.cycles.bevel_smart_clamp` (KERNEL_FEATURE_BEVEL_SMART_CLAMP, bit 40) across
CPU, CUDA, and OPTIX:

1. `test_specular_preserved_and_diffuse_firefly_suppressed`:
   Scene with a sharp chrome/mirror sphere (pure specular bounce 1 reflecting a bright HDR
   lit panel via NEE) alongside a matte diffuse floor illuminated exclusively by indirect
   diffuse bounce fireflies from a bright small point light (`sample_clamp_indirect = 2.0`).
   Verifies `bevel_smart_clamp=True` (Bevel mode) preserves significantly brighter specular
   reflections on the mirror sphere than hard-clamped Stock/Default while smoothly suppressing
   the diffuse indirect firefly on the floor below the indirect clamp ceiling.

2. `test_default_off_and_stock_bit_identical`:
   Verifies `bevel_smart_clamp` defaults to `False`, `bevel_smart_clamp=False` (Bevel mode)
   matches `bevel_mode='STOCK'`, and `bevel_mode='STOCK'` ignores `bevel_smart_clamp=True`
   (`max_abs == 0.0` on CPU, `PSNR > 100 dB` on GPU).

3. `test_gpu_shadow_direct_parity`:
   On GPU backends (CUDA/OPTIX), verifies `bevel_smart_clamp=True` produces matching results
   whether `bevel_shadow_direct` is enabled or disabled (exercising both
   `bevel_shadow_direct.h` and `light_passes.h`).

Usage:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_smart_clamp.py -- \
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
RES_X: int = 96
RES_Y: int = 64
SAMPLES: int = 64
IDENTITY_SAMPLES: int = 32
SAMPLE_CLAMP_INDIRECT: float = 2.0
SEED: int = 42

PASS_INDEX_MIRROR_SPHERE: int = 1
PASS_INDEX_DIFFUSE_FLOOR: int = 2

# Unrelated Bevel toggles forced OFF so only `bevel_smart_clamp` differs between runs.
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
    "bevel_optix_upscale2x_sharpen",
    "bevel_lt03_glass_shadows",
    "bevel_mat08_round_edges",
    "bevel_optix_opaque",
    "bevel_shadow_direct",
    "bevel_perceptual_as",
    "bevel_packed_mip_streaming",
    "bevel_multi_work_steal",
    "bevel_auto_portals",
    "bevel_temporal",
)


def _pure_diffuse_mat(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _mirror_chrome_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (1.0, 0.96, 0.90, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_plane(
    name: str,
    location: tuple[float, float, float],
    rotation: tuple[float, float, float],
    size: float,
    mat: bpy.types.Material,
    pass_index: int = 0,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=size, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.pass_index = pass_index
    obj.data.materials.append(mat)
    return obj


def _add_box(
    name: str,
    location: tuple[float, float, float],
    scale: tuple[float, float, float],
    mat: bpy.types.Material,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    return obj


def _build_scene(device: str) -> tuple[bpy.types.Scene, str, bool]:
    """Build dual-region scene:
    - Left: sharp mirror/chrome sphere reflecting a brightly illuminated warm studio panel
      (pure specular bounce 1 -> NEE shadow ray with `bounce=1, diffuse_bounce=0`).
    - Right: matte diffuse floor shielded from direct light, lit solely by diffuse indirect
      bounces off an adjacent wall blasted by a tiny high-energy point light
      (`bounce=1, diffuse_bounce=1, PATH_RAY_DIFFUSE_ANCESTOR`).
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    default_smart_clamp = bool(getattr(scene.cycles, "bevel_smart_clamp", False))
    device_key = D.enable_device(scene, device)

    r = scene.render
    r.engine = 'CYCLES'
    r.resolution_x = RES_X
    r.resolution_y = RES_Y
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

    # Very dim neutral world so both regions are dominated by the designed light paths.
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.01, 0.01, 0.01, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world

    mat_chrome = _mirror_chrome_mat("ChromeMirror")
    mat_reflector = _pure_diffuse_mat("WarmHDRReflectorWall", (0.95, 0.65, 0.25))
    mat_floor = _pure_diffuse_mat("DiffuseFloor", (0.75, 0.75, 0.75))
    mat_bounce_wall = _pure_diffuse_mat("BounceWall", (0.85, 0.85, 0.85))
    mat_black = _pure_diffuse_mat("OpaqueBaffle", (0.0, 0.0, 0.0))

    # 1. Sharp chrome/mirror sphere on the left (pass_index = 1).
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48, ring_count=24, radius=0.65, location=(-0.95, 0.0, 0.70)
    )
    sphere = bpy.context.active_object
    sphere.name = "MirrorSphere"
    sphere.pass_index = PASS_INDEX_MIRROR_SPHERE
    for poly in sphere.data.polygons:
        poly.use_smooth = True
    sphere.data.materials.append(mat_chrome)

    # Large warm studio reflector wall behind camera facing +Y (seen in mirror sphere at bounce=1).
    _add_plane(
        "ReflectorWall",
        location=(-1.0, -6.0, 1.5),
        rotation=(-math.pi / 2.0, 0.0, 0.0),
        size=10.0,
        mat=mat_reflector,
    )

    # Bright area light behind camera pointing -Y onto ReflectorWall.
    # Invisible to camera/glossy/transmission so the mirror sees the brightly lit wall via
    # bounce-1 NEE (`shadow_path.bounce == 1, diffuse_bounce == 0`) rather than direct emission.
    area_data = bpy.data.lights.new("ReflectorAreaLight", type='AREA')
    area_data.energy = 600.0
    area_data.size = 2.0
    area_data.color = (1.0, 0.95, 0.85)
    area_obj = bpy.data.objects.new("ReflectorAreaLight", area_data)
    scene.collection.objects.link(area_obj)
    area_obj.location = (-1.0, -4.5, 1.5)
    area_obj.rotation_euler = (-math.pi / 2.0, 0.0, 0.0)
    area_obj.visible_camera = False
    area_obj.visible_glossy = False
    area_obj.visible_transmission = False

    # 2. Matte diffuse floor on the right (pass_index = 2).
    _add_plane(
        "DiffuseFloor",
        location=(0.75, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0),
        size=1.6,
        mat=mat_floor,
        pass_index=PASS_INDEX_DIFFUSE_FLOOR,
    )

    # Right bounce wall facing -X, intensely lit by a nearby small point light.
    _add_plane(
        "RightBounceWall",
        location=(2.0, 0.0, 1.2),
        rotation=(0.0, -math.pi / 2.0, 0.0),
        size=3.0,
        mat=mat_bounce_wall,
    )

    # Small intense point light close to RightBounceWall -> massive diffuse indirect fireflies.
    pt_data = bpy.data.lights.new("FireflyPointLight", type='POINT')
    pt_data.energy = 15000.0
    pt_data.shadow_soft_size = 0.02
    pt_data.color = (1.0, 0.95, 0.90)
    pt_obj = bpy.data.objects.new("FireflyPointLight", pt_data)
    scene.collection.objects.link(pt_obj)
    pt_obj.location = (1.88, 0.0, 0.90)
    pt_obj.visible_camera = False
    pt_obj.visible_glossy = False
    pt_obj.visible_transmission = False

    # Opaque matte black L-shaped baffle blocking direct rays from FireflyPointLight to both
    # DiffuseFloor and MirrorSphere while leaving upper RightBounceWall brightly lit and visible.
    _add_box("PointBaffleVert", location=(1.65, 0.0, 0.90), scale=(0.02, 2.5, 0.70), mat=mat_black)
    _add_box("PointBaffleBase", location=(1.82, 0.0, 0.55), scale=(0.36, 2.5, 0.02), mat=mat_black)

    # Camera framing both MirrorSphere (left) and DiffuseFloor (right).
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.0, -4.0, 1.0))
    cam_obj.rotation_euler = (
        (Vector((0.0, 0.0, 0.7)) - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()
    )
    scene.camera = cam_obj

    c = scene.cycles
    c.seed = SEED
    c.use_animated_seed = False
    c.max_bounces = 6
    c.diffuse_bounces = 3
    c.glossy_bounces = 3
    c.transmission_bounces = 3
    c.transparent_max_bounces = 2
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = SAMPLE_CLAMP_INDIRECT
    if hasattr(c, "use_guiding"):
        c.use_guiding = False

    vl = scene.view_layers[0]
    vl.use_pass_object_index = True

    return scene, device_key, default_smart_clamp


def _configure_mode(
    scene: bpy.types.Scene,
    *,
    mode: str,
    smart_clamp: bool,
    samples: int,
    shadow_direct: bool = False,
) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    for prop in _ISOLATE_OFF_PROPS:
        if hasattr(c, prop):
            setattr(c, prop, False)
    if hasattr(c, "bevel_shadow_direct"):
        c.bevel_shadow_direct = shadow_direct
    if hasattr(c, "bevel_smart_clamp"):
        c.bevel_smart_clamp = smart_clamp

    c.seed = SEED
    c.use_animated_seed = False
    c.use_light_tree = False  # Isolate Smart Clamp from BV-LIGHT-RAY-FAST <=2-emitter Light-Tree bypass.
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = SAMPLE_CLAMP_INDIRECT

    vl = scene.view_layers[0]
    vl.cycles.use_denoising = False
    vl.use_pass_object_index = True


def _render_combined_and_index(
    scene: bpy.types.Scene, out_path: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Render multilayer EXR and return `(combined_rgb, object_index)`."""
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    passes = M.read_exr_passes(out_path)
    combined = M.require_pass(passes, "Combined")[..., :3]
    idx = passes.get("IndexOB")
    if idx is None:
        idx = passes.get("Object Index")
    if idx is None:
        raise AssertionError(f"Object index pass missing; available passes: {sorted(passes.keys())}")
    return combined, idx[..., 0]


class TestBevelSmartClamp(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bevel_smart_clamp_")
        self.tmp_dir = Path(self._tmp.name)
        self.scene, self.device_key, self.default_smart_clamp = _build_scene(DEVICE)
        self.assertTrue(
            hasattr(self.scene.cycles, "bevel_smart_clamp"),
            "scene.cycles.bevel_smart_clamp RNA property is missing",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_specular_preserved_and_diffuse_firefly_suppressed(self) -> None:
        """`bevel_smart_clamp=True` must preserve bright pure-specular reflections on the mirror
        sphere far above `sample_clamp_indirect` while smoothly suppressing diffuse indirect
        fireflies on the matte floor."""
        _configure_mode(
            self.scene,
            mode='BEVEL',
            smart_clamp=False,
            samples=SAMPLES,
            shadow_direct=(DEVICE != "CPU"),
        )
        rgb_off, obj_idx = _render_combined_and_index(self.scene, self.tmp_dir / "clamp_off.exr")
        M.assert_finite_nonblack(rgb_off, "clamp_off")

        _configure_mode(
            self.scene,
            mode='BEVEL',
            smart_clamp=True,
            samples=SAMPLES,
            shadow_direct=(DEVICE != "CPU"),
        )
        rgb_on, _ = _render_combined_and_index(self.scene, self.tmp_dir / "clamp_on.exr")
        M.assert_finite_nonblack(rgb_on, "clamp_on")

        mirror_mask = np.abs(obj_idx - float(PASS_INDEX_MIRROR_SPHERE)) < 0.25
        floor_mask = np.abs(obj_idx - float(PASS_INDEX_DIFFUSE_FLOOR)) < 0.25
        mirror_px = int(np.count_nonzero(mirror_mask))
        floor_px = int(np.count_nonzero(floor_mask))
        self.assertGreater(mirror_px, 100, f"Mirror sphere mask too small ({mirror_px} px)")
        self.assertGreater(floor_px, 100, f"Diffuse floor mask too small ({floor_px} px)")

        # Cycles internal clamp limit is `3.0 * sample_clamp_indirect` on `|R|+|G|+|B|`.
        internal_indirect_limit = 3.0 * SAMPLE_CLAMP_INDIRECT

        # 1. Pure-specular reflection on the mirror sphere must be significantly brighter.
        mirror_sum_off = np.sum(np.abs(rgb_off[mirror_mask]), axis=-1)
        mirror_sum_on = np.sum(np.abs(rgb_on[mirror_mask]), axis=-1)
        mirror_p95_off = float(np.percentile(mirror_sum_off, 95))
        mirror_p95_on = float(np.percentile(mirror_sum_on, 95))
        mirror_mean_off = float(np.mean(mirror_sum_off, dtype=np.float64))
        mirror_mean_on = float(np.mean(mirror_sum_on, dtype=np.float64))

        # 2. Diffuse indirect fireflies on the matte floor must remain tightly suppressed.
        floor_sum_off = np.sum(np.abs(rgb_off[floor_mask]), axis=-1)
        floor_sum_on = np.sum(np.abs(rgb_on[floor_mask]), axis=-1)
        floor_max_off = float(np.max(floor_sum_off))
        floor_max_on = float(np.max(floor_sum_on))
        floor_mean_off = float(np.mean(floor_sum_off, dtype=np.float64))
        floor_mean_on = float(np.mean(floor_sum_on, dtype=np.float64))

        print(
            f"[BV-SMART-CLAMP] ({self.device_key}) "
            f"mirror_px={mirror_px} p95_sum off={mirror_p95_off:.3f} on={mirror_p95_on:.3f} "
            f"mean_sum off={mirror_mean_off:.3f} on={mirror_mean_on:.3f} | "
            f"floor_px={floor_px} max_sum off={floor_max_off:.3f} on={floor_max_on:.3f} "
            f"mean_sum off={floor_mean_off:.3f} on={floor_mean_on:.3f}",
            flush=True,
        )

        # Mirror reflection under hard clamp is pinned at/below `internal_indirect_limit` (6.0),
        # while Smart Clamp preserves 4x specular headroom (up to 24.0).
        self.assertLessEqual(
            mirror_p95_off,
            internal_indirect_limit * 1.05,
            f"Hard-clamped mirror sphere should be clamped near {internal_indirect_limit}",
        )
        self.assertGreater(
            mirror_p95_on,
            mirror_p95_off * 1.8,
            f"Smart Clamp failed to preserve bright specular reflection "
            f"(on={mirror_p95_on:.3f} vs off={mirror_p95_off:.3f})",
        )
        self.assertGreater(
            mirror_mean_on,
            mirror_mean_off * 1.5,
            f"Smart Clamp mirror mean brightness did not increase sufficiently "
            f"(on={mirror_mean_on:.3f} vs off={mirror_mean_off:.3f})",
        )

        # Diffuse floor must actually receive diffuse indirect illumination and stay suppressed
        # strictly below the indirect clamp ceiling (soft-knee <= hard-clamp per sample).
        self.assertGreater(
            floor_mean_off,
            0.25,
            f"Diffuse floor received insufficient indirect light ({floor_mean_off:.3f})",
        )
        self.assertLess(
            floor_max_on,
            internal_indirect_limit,
            f"Diffuse indirect firefly exceeded clamp ceiling ({floor_max_on:.3f} >= {internal_indirect_limit})",
        )
        self.assertLessEqual(
            floor_mean_on,
            floor_mean_off * 1.02,
            f"Smart Clamp should not boost diffuse indirect fireflies "
            f"(on={floor_mean_on:.3f} vs off={floor_mean_off:.3f})",
        )

    def test_default_off_and_stock_bit_identical(self) -> None:
        """Default `bevel_smart_clamp=False` and `bevel_mode='STOCK'` must be bit-identical on
        CPU (`max_abs == 0.0`) and `PSNR > 100 dB` on GPU."""
        self.assertFalse(
            self.default_smart_clamp,
            "scene.cycles.bevel_smart_clamp must default to False",
        )

        _configure_mode(self.scene, mode='STOCK', smart_clamp=False, samples=IDENTITY_SAMPLES)
        rgb_stock_off, _ = _render_combined_and_index(self.scene, self.tmp_dir / "stock_off.exr")
        M.assert_finite_nonblack(rgb_stock_off, "stock_off")

        _configure_mode(self.scene, mode='STOCK', smart_clamp=True, samples=IDENTITY_SAMPLES)
        rgb_stock_on, _ = _render_combined_and_index(self.scene, self.tmp_dir / "stock_on.exr")
        M.assert_finite_nonblack(rgb_stock_on, "stock_on")

        _configure_mode(self.scene, mode='BEVEL', smart_clamp=False, samples=IDENTITY_SAMPLES)
        rgb_bevel_off, _ = _render_combined_and_index(self.scene, self.tmp_dir / "bevel_off.exr")
        M.assert_finite_nonblack(rgb_bevel_off, "bevel_off")

        stock_max_abs = M.max_abs(rgb_stock_off, rgb_stock_on)
        bevel_off_max_abs = M.max_abs(rgb_stock_off, rgb_bevel_off)
        stock_psnr = M.psnr(rgb_stock_off, rgb_stock_on)
        bevel_off_psnr = M.psnr(rgb_stock_off, rgb_bevel_off)

        print(
            f"[BV-SMART-CLAMP] Identity ({self.device_key}): "
            f"stock_off_vs_on max_abs={stock_max_abs:g} psnr={stock_psnr:.2f}dB | "
            f"stock_vs_bevel_off max_abs={bevel_off_max_abs:g} psnr={bevel_off_psnr:.2f}dB",
            flush=True,
        )

        if DEVICE == "CPU":
            self.assertEqual(
                stock_max_abs, 0.0, f"Stock mode ignored-toggle drift (max_abs={stock_max_abs})"
            )
            self.assertEqual(
                bevel_off_max_abs,
                0.0,
                f"Bevel default-OFF vs Stock CPU drift (max_abs={bevel_off_max_abs})",
            )
        else:
            self.assertGreater(
                stock_psnr, 100.0, f"Stock mode GPU PSNR too low ({stock_psnr:.2f} dB)"
            )
            self.assertGreater(
                bevel_off_psnr,
                100.0,
                f"Bevel default-OFF vs Stock GPU PSNR too low ({bevel_off_psnr:.2f} dB)",
            )

    def test_gpu_shadow_direct_parity(self) -> None:
        """On GPU backends, `bevel_shadow_direct` bypass and `shade_shadow` must apply identical
        smart clamping."""
        if DEVICE == "CPU":
            self.skipTest("bevel_shadow_direct is GPU-only")

        _configure_mode(
            self.scene,
            mode='BEVEL',
            smart_clamp=True,
            samples=IDENTITY_SAMPLES,
            shadow_direct=False,
        )
        rgb_shade_shadow, _ = _render_combined_and_index(
            self.scene, self.tmp_dir / "gpu_shade_shadow.exr"
        )
        M.assert_finite_nonblack(rgb_shade_shadow, "gpu_shade_shadow")

        _configure_mode(
            self.scene,
            mode='BEVEL',
            smart_clamp=True,
            samples=IDENTITY_SAMPLES,
            shadow_direct=True,
        )
        rgb_shadow_direct, _ = _render_combined_and_index(
            self.scene, self.tmp_dir / "gpu_shadow_direct.exr"
        )
        M.assert_finite_nonblack(rgb_shadow_direct, "gpu_shadow_direct")

        parity_psnr = M.psnr(rgb_shade_shadow, rgb_shadow_direct)
        parity_max_abs = M.max_abs(rgb_shade_shadow, rgb_shadow_direct)
        print(
            f"[BV-SMART-CLAMP] GPU shadow-direct parity ({self.device_key}): "
            f"max_abs={parity_max_abs:g} psnr={parity_psnr:.2f}dB",
            flush=True,
        )
        self.assertGreater(
            parity_psnr,
            90.0,
            f"bevel_shadow_direct smart-clamp diverged from film_write_direct_light "
            f"(psnr={parity_psnr:.2f} dB, max_abs={parity_max_abs:g})",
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
    raw = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    DEVICE, rest = _parse_cli(raw)
    unittest.main(argv=[sys.argv[0]] + rest, exit=True)


if __name__ == "__main__":
    main()
