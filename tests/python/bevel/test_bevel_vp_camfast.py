# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-VP-CAMFAST
"""BV-VP-CAMFAST: Camera-Only `Scene::device_update()` Fast Path E2E parity tests.

Validates persistent-data multi-pose camera orbits across three scene classes on CPU, CUDA,
and OPTIX:

1. `test_opaque_scene_persistent_camera_orbit_parity`:
   Opaque multi-object scene with 4 orbit poses (position + rotation + lens changes) rendered
   with `use_persistent_data=True` in Bevel mode vs `use_persistent_data=False` Stock full-sync.
   Verifies every pose is distinct (no stale camera state) and matches Stock full-sync
   (`max_abs == 0.0` CPU / `PSNR > 100 dB` GPU).

2. `test_volumetric_scene_persistent_camera_orbit_parity`:
   Volumetric scatter box scene where the camera orbits from outside -> inside -> outside the
   volume bounds, exercising `camera->device_update_volume()` (`is_inside_volume` transitions)
   on the camera-only fast path. Verifies pixel-identical parity vs Stock full-sync.

3. `test_adaptive_subdivision_scene_persistent_camera_orbit_parity`:
   Scene with a `SUBSURF` adaptive-subdivision displaced mesh (`use_adaptive_subdivision=True`)
   where the camera zooms from far -> close -> oblique. Verifies the `SUBDIVISION_NONE` guard
   bails safely to full `device_update()`, re-dices cleanly, and matches Stock full-sync.

Usage:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_vp_camfast.py -- \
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

import bevel_device_check as D  # noqa: E402
import bevel_metrics as M  # noqa: E402

DEVICE: str = "CPU"
RES_X: int = 96
RES_Y: int = 64
SAMPLES: int = 16
SEED: int = 17

# Disable unrelated Bevel shading/sampling toggles so Bevel vs Stock isolates BV-VP-CAMFAST.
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
    "bevel_smart_clamp",
    "bevel_packed_mip_streaming",
    "bevel_multi_work_steal",
    "bevel_auto_portals",
    "bevel_temporal",
)


def _new_base_scene(device: str) -> tuple[bpy.types.Scene, bpy.types.Object, str]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    device_key = D.enable_device(scene, device)

    r = scene.render
    r.engine = 'CYCLES'
    r.resolution_x = RES_X
    r.resolution_y = RES_Y
    r.resolution_percentage = 100
    r.threads_mode = 'FIXED'
    r.threads = 8
    r.use_compositing = False
    r.use_sequencer = False
    r.dither_intensity = 0.0
    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_mode = 'RGBA'
    r.image_settings.color_depth = '32'

    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.08, 0.10, 0.14, 1.0)
    bg.inputs["Strength"].default_value = 0.5
    scene.world = world

    c = scene.cycles
    c.samples = SAMPLES
    c.use_adaptive_sampling = False
    c.use_denoising = False
    # Disable Light Tree so Stock and Bevel use the same light distribution on <= 2-emitter scenes
    # (isolates BV-VP-CAMFAST from Phase 5A BV-LIGHT-RAY-FAST Light Tree auto-bypass).
    c.use_light_tree = False
    c.seed = SEED
    c.use_animated_seed = False
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.volume_bounces = 1
    c.shading_system = False

    cam_data = bpy.data.cameras.new("OrbitCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("OrbitCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    return scene, cam_obj, device_key


def _configure_mode(scene: bpy.types.Scene, mode: str, persistent_data: bool) -> None:
    scene.render.use_persistent_data = persistent_data
    c = scene.cycles
    if hasattr(c, "bevel_mode"):
        c.bevel_mode = mode
    for prop in _ISOLATE_OFF_PROPS:
        if hasattr(c, prop):
            setattr(c, prop, False)


def _aim_camera(
    cam_obj: bpy.types.Object,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    lens: float = 45.0,
) -> None:
    cam_obj.location = Vector(location)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    cam_obj.data.lens = lens


def _make_principled_mat(
    name: str,
    color: tuple[float, float, float],
    roughness: float = 0.5,
    metallic: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_key_lights(scene: bpy.types.Scene) -> None:
    # Add Sun before Area so Stock and Bevel packed light order (`sun -> bg -> local`) match,
    # isolating BV-VP-CAMFAST from Phase 5A BV-LIGHT-RAY-FAST light-array reordering.
    sun_data = bpy.data.lights.new("RimSun", type='SUN')
    sun_data.energy = 1.5
    sun_data.color = (0.75, 0.85, 1.0)
    sun_obj = bpy.data.objects.new("RimSun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(55.0), 0.0, math.radians(140.0))

    area_data = bpy.data.lights.new("KeyArea", type='AREA')
    area_data.energy = 240.0
    area_data.size = 2.5
    area_data.color = (1.0, 0.94, 0.86)
    area_obj = bpy.data.objects.new("KeyArea", area_data)
    scene.collection.objects.link(area_obj)
    area_obj.location = (3.0, -3.0, 4.0)
    direction = Vector((0.0, 0.0, 0.5)) - area_obj.location
    area_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


def _render_pose(scene: bpy.types.Scene, out_path: Path):
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return M.read_rgba(out_path)[..., :3]


class TestBevelVpCamFast(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bevel_vp_camfast_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_orbit_parity(
        self,
        label: str,
        scene: bpy.types.Scene,
        cam_obj: bpy.types.Object,
        device_key: str,
        poses: list[tuple[tuple[float, float, float], tuple[float, float, float], float]],
    ) -> None:
        # 1. Reference: Stock mode with full sync per pose (`use_persistent_data=False`).
        _configure_mode(scene, mode='STOCK', persistent_data=False)
        stock_imgs = []
        for idx, (loc, target, lens) in enumerate(poses):
            _aim_camera(cam_obj, loc, target, lens)
            img = _render_pose(scene, self.tmp / f"{label}_stock_p{idx}.exr")
            M.assert_finite_nonblack(img, f"{label}_stock_p{idx}")
            stock_imgs.append(img)

        # 2. Candidate: Bevel mode with `use_persistent_data=True` so poses 1..N stay on the
        #    same scene frame and exercise `bevel_try_camera_only_device_update()` (or safely bail
        #    on adaptive subdivision).
        _configure_mode(scene, mode='BEVEL', persistent_data=True)
        bevel_imgs = []
        for idx, (loc, target, lens) in enumerate(poses):
            _aim_camera(cam_obj, loc, target, lens)
            img = _render_pose(scene, self.tmp / f"{label}_bevel_p{idx}.exr")
            M.assert_finite_nonblack(img, f"{label}_bevel_p{idx}")
            bevel_imgs.append(img)

        # Verify camera movement actually produced distinct images (no stale camera matrix!).
        for idx in range(1, len(poses)):
            pose_delta = M.max_abs(bevel_imgs[0], bevel_imgs[idx])
            self.assertGreater(
                pose_delta,
                1e-2,
                f"[{label}] Pose {idx} identical to Pose 0 (stale camera state? delta={pose_delta:g})",
            )

        # Verify every pose matches Stock full-sync (`max_abs == 0` CPU, `PSNR > 100 dB` GPU).
        for idx in range(len(poses)):
            diff_max = M.max_abs(stock_imgs[idx], bevel_imgs[idx])
            diff_psnr = M.psnr(stock_imgs[idx], bevel_imgs[idx])
            print(
                f"[BV-VP-CAMFAST] {label} pose {idx} ({device_key}): "
                f"max_abs={diff_max:g} psnr={diff_psnr:.2f}dB",
                flush=True,
            )
            if DEVICE == "CPU":
                self.assertEqual(
                    diff_max,
                    0.0,
                    f"[{label}] Pose {idx} CPU drift vs Stock full-sync (max_abs={diff_max:g})",
                )
            else:
                self.assertGreater(
                    diff_psnr,
                    100.0,
                    f"[{label}] Pose {idx} GPU PSNR too low vs Stock full-sync "
                    f"(psnr={diff_psnr:.2f} dB, max_abs={diff_max:g})",
                )

    def test_opaque_scene_persistent_camera_orbit_parity(self) -> None:
        scene, cam_obj, device_key = _new_base_scene(DEVICE)
        _add_key_lights(scene)

        mat_floor = _make_principled_mat("Floor", (0.55, 0.52, 0.48), roughness=0.75)
        mat_red = _make_principled_mat("RedGlossy", (0.85, 0.18, 0.15), roughness=0.20)
        mat_gold = _make_principled_mat("GoldMetal", (0.95, 0.72, 0.28), roughness=0.15, metallic=1.0)
        mat_blue = _make_principled_mat("BlueMatte", (0.18, 0.35, 0.80), roughness=0.85)

        bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
        bpy.context.active_object.data.materials.append(mat_floor)

        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.7, location=(-1.1, 0.0, 0.7))
        bpy.context.active_object.data.materials.append(mat_red)

        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.55, location=(1.0, 0.4, 0.55))
        bpy.context.active_object.data.materials.append(mat_gold)

        bpy.ops.mesh.primitive_cube_add(size=0.9, location=(0.0, -0.7, 0.45), rotation=(0.0, 0.0, 0.4))
        bpy.context.active_object.data.materials.append(mat_blue)

        poses = [
            ((0.0, -4.8, 2.0), (0.0, 0.0, 0.5), 45.0),
            ((3.6, -3.2, 2.4), (0.0, 0.0, 0.5), 38.0),
            ((-3.8, -2.5, 1.6), (0.0, 0.0, 0.5), 55.0),
            ((0.5, 4.6, 2.8), (0.0, 0.0, 0.5), 42.0),
        ]
        self._run_orbit_parity("opaque", scene, cam_obj, device_key, poses)

    def test_volumetric_scene_persistent_camera_orbit_parity(self) -> None:
        scene, cam_obj, device_key = _new_base_scene(DEVICE)
        _add_key_lights(scene)

        # Homogeneous volumetric fog box spanning [-2, 2]^3.
        vol_mat = bpy.data.materials.new("VolumeBoxMat")
        vol_mat.use_nodes = True
        nt = vol_mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        scatter = nt.nodes.new("ShaderNodeVolumeScatter")
        scatter.inputs["Color"].default_value = (0.85, 0.90, 0.98, 1.0)
        scatter.inputs["Density"].default_value = 0.25
        scatter.inputs["Anisotropy"].default_value = 0.35
        nt.links.new(scatter.outputs["Volume"], out.inputs["Volume"])

        bpy.ops.mesh.primitive_cube_add(size=4.0, location=(0.0, 0.0, 0.0))
        vol_box = bpy.context.active_object
        vol_box.name = "VolumeDomain"
        vol_box.data.materials.append(vol_mat)

        # Opaque glowing target inside/near the rear of the volume box so both outside and inside
        # camera poses have crisp structure and strong illumination.
        mat_target = _make_principled_mat("TargetCube", (0.90, 0.45, 0.15), roughness=0.35)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 1.0, 0.0), rotation=(0.3, 0.2, 0.5))
        bpy.context.active_object.data.materials.append(mat_target)

        # Orbit transitions: outside -> INSIDE [-2, 2]^3 -> outside again.
        poses = [
            ((0.0, -5.2, 1.2), (0.0, 0.4, 0.0), 42.0),
            ((0.0, -0.8, 0.2), (0.0, 1.0, 0.0), 35.0),
            ((4.2, -3.8, 1.8), (0.0, 0.4, 0.0), 48.0),
        ]
        self._run_orbit_parity("volumetric", scene, cam_obj, device_key, poses)

    def test_adaptive_subdivision_scene_persistent_camera_orbit_parity(self) -> None:
        scene, cam_obj, device_key = _new_base_scene(DEVICE)
        _add_key_lights(scene)

        mat_disp = bpy.data.materials.new("AdaptiveDispMat")
        mat_disp.use_nodes = True
        mat_disp.displacement_method = 'BOTH'
        if hasattr(mat_disp.cycles, "bevel_disp_one_switch"):
            mat_disp.cycles.bevel_disp_one_switch = False
        nt = mat_disp.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.72, 0.58, 0.44, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.45
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.inputs["Scale"].default_value = 4.0
        wave.inputs["Distortion"].default_value = 1.5
        disp = nt.nodes.new("ShaderNodeDisplacement")
        disp.inputs["Scale"].default_value = 0.18
        disp.inputs["Midlevel"].default_value = 0.5
        nt.links.new(tex_coord.outputs["Object"], wave.inputs["Vector"])
        nt.links.new(wave.outputs["Fac"], disp.inputs["Height"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        nt.links.new(disp.outputs["Displacement"], out.inputs["Displacement"])

        bpy.ops.mesh.primitive_cube_add(size=1.8, location=(0.0, 0.0, 0.9))
        hero = bpy.context.active_object
        hero.name = "AdaptiveSubdHero"
        hero.data.materials.append(mat_disp)
        subd = hero.modifiers.new("AdaptiveSubd", 'SUBSURF')
        subd.subdivision_type = 'CATMULL_CLARK'
        subd.levels = 2
        subd.render_levels = 2
        subd.use_adaptive_subdivision = True
        subd.adaptive_pixel_size = 2.0

        # Far -> close -> oblique camera orbit so dicing rate depends directly on camera distance.
        poses = [
            ((0.0, -7.5, 2.0), (0.0, 0.0, 0.9), 45.0),
            ((0.0, -2.8, 1.2), (0.0, 0.0, 0.9), 45.0),
            ((3.2, -3.0, 2.2), (0.0, 0.0, 0.9), 50.0),
        ]
        self._run_orbit_parity("adaptive_subd", scene, cam_obj, device_key, poses)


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
