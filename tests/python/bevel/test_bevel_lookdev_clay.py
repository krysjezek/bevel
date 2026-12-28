# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-LOOKDEV-CLAY
"""End-to-end Blender Python test suite for BV-LOOKDEV-CLAY (`< 0.2 ms` live viewport Clay /
Clay+Preserve-Glass / Clay+Wireframe override via host-only SVM jump-table hot-swap).

Verifies:
1. RNA property & `BEVEL_SWITCHES` registry metadata, defaults, enum items/values, UI drawer
   placement, and `.blend` save/load round-trip without mutating untouched scenes.
2. Stock Cycles mode suppression (`active_overrides_report` returns `[]` in `STOCK` mode).
3. F12 background render suppression & Stock bit-identity:
   - Renders a multi-material scene (colored diffuse, glass, emissive, point light) in F12
     background mode across:
       (a) Stock (`bevel_mode='STOCK'`, `bevel_lookdev_override='OFF'`)
       (b) Stock (`bevel_mode='STOCK'`, `bevel_lookdev_override='CLAY'`)
       (c) Bevel (`bevel_mode='BEVEL'`, `bevel_lookdev_override='OFF'`, other switches isolated)
       (d) Bevel (`bevel_mode='BEVEL'`, `bevel_lookdev_override='CLAY'`, other switches isolated)
       (e) Bevel (`bevel_mode='BEVEL'`, `bevel_lookdev_override='CLAY_PRESERVE_GLASS'`, isolated)
       (f) Bevel (`bevel_mode='BEVEL'`, `bevel_lookdev_override='CLAY_WIREFRAME'`, isolated)
   - Asserts exact bit-identity (`max_abs == 0.0`) across all F12 renders, proving lookdev
     overrides NEVER leak into F12 final renders or Stock Cycles mode.

Run:
    bevel -b --factory-startup --disable-autoexec --python tests/python/bevel/test_bevel_lookdev_clay.py -- [--device CPU|CUDA|OPTIX] [-v]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import unittest

import bpy
from mathutils import Vector

from cycles import bevel_engine

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check
import bevel_metrics as M

REQUESTED_DEVICES: list[str] = []


def _available_backends() -> list[str]:
    candidates = REQUESTED_DEVICES or ["CPU"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    found: list[str] = []
    for dev in candidates:
        try:
            bevel_device_check.enable_device(scene, dev)
            found.append(dev)
        except (RuntimeError, ValueError) as exc:
            print(f"Skipping unavailable backend {dev}: {exc}", flush=True)
    return found


def _isolate_bevel_switches(scene: bpy.types.Scene, mode: str, lookdev_mode: str) -> None:
    """Isolate BV-LOOKDEV-CLAY by resetting unrelated Bevel toggles to their Stock values."""
    c = scene.cycles
    c.bevel_mode = mode
    if mode == 'BEVEL':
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
            "bevel_disp_shot_freeze",
            "bevel_glass_shadow",
            "bevel_turbo_transport",
            "bevel_fast_volume_indirect",
            "bevel_optix_upscale2x",
            "bevel_lt03_glass_shadows",
            "bevel_mat08_round_edges",
            "bevel_shadow_direct",
            "bevel_perceptual_as",
            "bevel_optix_opaque",
            "bevel_packed_mip_streaming",
            "bevel_multi_work_steal",
            "bevel_auto_portals",
            "bevel_smart_clamp",
        ):
            if hasattr(c, attr):
                setattr(c, attr, False)
        if hasattr(c, "bevel_smart_upscale"):
            c.bevel_smart_upscale = 'OFF'
    c.bevel_lookdev_override = lookdev_mode


def _make_diffuse_mat(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfDiffuse')
    bsdf.inputs['Color'].default_value = (*color, 1.0)
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _make_glass_mat(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    glass = nt.nodes.new('ShaderNodeBsdfGlass')
    glass.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    glass.inputs['IOR'].default_value = 1.5
    glass.inputs['Roughness'].default_value = 0.05
    nt.links.new(glass.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _make_emission_mat(
    name: str,
    color: tuple[float, float, float],
    strength: float,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (*color, 1.0)
    em.inputs['Strength'].default_value = strength
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return mat


def _add_quad(
    scene: bpy.types.Scene,
    name: str,
    verts: list[tuple[float, float, float]],
    mat: bpy.types.Material,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def _build_lookdev_test_scene(
    res_x: int = 48,
    res_y: int = 48,
    samples: int = 8,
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

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.seed = 0
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 4
    c.transparent_max_bounces = 8
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.15, 0.2, 0.3, 1.0)
        bg.inputs[1].default_value = 0.5
    scene.world = world

    # Camera looking at origin from -Y.
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector((0.0, -4.5, 1.2))
    direction = Vector((0.0, 0.0, 0.5)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_obj

    # Colored floor + vibrant red backdrop + glass pane + emissive strip + point light.
    mat_floor = _make_diffuse_mat("Mat_Floor", (0.2, 0.6, 0.3))
    mat_red = _make_diffuse_mat("Mat_Red", (0.85, 0.12, 0.08))
    mat_glass = _make_glass_mat("Mat_Glass")
    mat_emit = _make_emission_mat("Mat_Emit", (1.0, 0.85, 0.4), 6.0)

    _add_quad(
        scene,
        "Floor",
        [(-3.0, -3.0, 0.0), (3.0, -3.0, 0.0), (3.0, 3.0, 0.0), (-3.0, 3.0, 0.0)],
        mat_floor,
    )
    _add_quad(
        scene,
        "RedPanel",
        [(-1.2, 1.0, 0.0), (1.2, 1.0, 0.0), (1.2, 1.0, 1.6), (-1.2, 1.0, 1.6)],
        mat_red,
    )
    _add_quad(
        scene,
        "GlassPane",
        [(-0.5, -0.5, 0.1), (0.5, -0.5, 0.1), (0.5, -0.5, 1.2), (-0.5, -0.5, 1.2)],
        mat_glass,
    )
    _add_quad(
        scene,
        "EmissiveStrip",
        [(-0.6, 0.2, 1.8), (0.6, 0.2, 1.8), (0.6, 0.6, 1.8), (-0.6, 0.6, 1.8)],
        mat_emit,
    )

    light_data = bpy.data.lights.new("KeyLight", type='POINT')
    light_data.energy = 80.0
    light_obj = bpy.data.objects.new("KeyLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = Vector((1.5, -1.5, 2.5))

    return scene


class TestBevelLookdevClay(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.backends = _available_backends()
        if not cls.backends:
            raise unittest.SkipTest("No Cycles render backend available")

    def test_01_rna_registry_and_blend_roundtrip(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=False)
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'

        self.assertTrue(bevel_engine.validate_registry())
        matches = [
            sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_lookdev_override"
        ]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(sw.feature_id, "BV-LOOKDEV-CLAY")
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertEqual(sw.default_bevel, "OFF")
        self.assertEqual(sw.default_stock, "OFF")
        self.assertEqual(sw.category, "opt_in")
        self.assertIs(sw.non_physical, True)
        self.assertEqual(sw.panel, "bevel")
        self.assertIn(sw, bevel_engine.switches_for_panel("bevel"))

        rna = scene.cycles.bl_rna.properties["bevel_lookdev_override"]
        self.assertEqual(rna.type, 'ENUM')
        self.assertEqual(rna.default, 'OFF')
        self.assertEqual(
            [(item.identifier, item.value) for item in rna.enum_items],
            [
                ('OFF', 0),
                ('CLAY', 1),
                ('CLAY_PRESERVE_GLASS', 2),
                ('CLAY_WIREFRAME', 3),
            ],
        )
        self.assertIn("Ignored in Stock Cycles mode", rna.description)

        # Untouched scene has no stored ID property.
        self.assertEqual(scene.cycles.bevel_lookdev_override, 'OFF')
        self.assertNotIn("bevel_lookdev_override", scene.cycles.keys())
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

        with tempfile.TemporaryDirectory(prefix="bevel_lookdev_roundtrip_") as tmpdir:
            blend_path = str(Path(tmpdir) / "lookdev_clay.blend")
            scene.cycles.bevel_lookdev_override = 'CLAY_PRESERVE_GLASS'
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)

            bpy.ops.wm.read_factory_settings(use_empty=False)
            self.assertEqual(bpy.context.scene.cycles.bevel_lookdev_override, 'OFF')

            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertEqual(
                bpy.context.scene.cycles.bevel_lookdev_override,
                'CLAY_PRESERVE_GLASS',
            )

    def test_02_stock_mode_suppresses_override_report(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=False)
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'

        for mode in ('CLAY', 'CLAY_PRESERVE_GLASS', 'CLAY_WIREFRAME'):
            scene.cycles.bevel_mode = 'BEVEL'
            scene.cycles.bevel_lookdev_override = mode
            report = bevel_engine.active_overrides_report(scene)
            self.assertEqual([e["feature_id"] for e in report], ["BV-LOOKDEV-CLAY"])
            self.assertEqual(report[0]["prop"], "bevel_lookdev_override")
            self.assertEqual(report[0]["value"], mode)

            scene.cycles.bevel_mode = 'STOCK'
            self.assertEqual(bevel_engine.active_overrides_report(scene), [])

    def test_03_f12_background_render_suppresses_lookdev_and_matches_stock(self) -> None:
        backend = "CPU" if "CPU" in self.backends else self.backends[0]
        with tempfile.TemporaryDirectory(prefix="bevel_lookdev_f12_") as tmpdir:
            tmp = Path(tmpdir)

            def _render(tag: str, bevel_mode: str, lookdev_mode: str):
                scene = _build_lookdev_test_scene(res_x=48, res_y=48, samples=8)
                _isolate_bevel_switches(scene, bevel_mode, lookdev_mode)
                bevel_device_check.enable_device(scene, backend)
                out_path = tmp / f"{tag}.exr"
                scene.render.filepath = str(out_path)
                bpy.ops.render.render(write_still=True)
                img = M.read_exr_rgb(out_path)
                M.assert_finite_nonblack(img, label=tag)
                return img

            ref_stock_off = _render("stock_off", 'STOCK', 'OFF')
            stock_clay = _render("stock_clay", 'STOCK', 'CLAY')
            bevel_off = _render("bevel_off", 'BEVEL', 'OFF')
            bevel_clay = _render("bevel_clay", 'BEVEL', 'CLAY')
            bevel_keep_glass = _render("bevel_keep_glass", 'BEVEL', 'CLAY_PRESERVE_GLASS')
            bevel_wire = _render("bevel_wire", 'BEVEL', 'CLAY_WIREFRAME')

            # F12 background renders MUST be bit-identical regardless of `bevel_lookdev_override`
            # (strictly viewport-only feature):
            # - Stock CLAY == Stock OFF (max_abs == 0.0)
            # - Bevel CLAY / CLAY_PRESERVE_GLASS / CLAY_WIREFRAME == Bevel OFF (max_abs == 0.0)
            # (Note: Bevel OFF may differ from Stock OFF due to always-on Bevel optimizations such
            # as BV-LIGHT-RAY-FAST on the glass/emissive scene.)
            delta_stock = M.max_abs(stock_clay, ref_stock_off)
            self.assertEqual(
                delta_stock,
                0.0,
                f"F12 background render 'stock_clay' diverged from Stock OFF: max_abs={delta_stock}",
            )
            for label, img in (
                ("bevel_clay", bevel_clay),
                ("bevel_keep_glass", bevel_keep_glass),
                ("bevel_wire", bevel_wire),
            ):
                delta = M.max_abs(img, bevel_off)
                self.assertEqual(
                    delta,
                    0.0,
                    f"F12 background render {label!r} diverged from Bevel OFF: max_abs={delta}",
                )


def _parse_args(argv: list[str]) -> tuple[list[str], list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", action="append", default=[])
    known, rest = parser.parse_known_args(argv)
    return [d.upper() for d in known.device], rest


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    devices, unittest_args = _parse_args(argv)
    global REQUESTED_DEVICES
    REQUESTED_DEVICES = devices

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBevelLookdevClay)
    verbosity = 2 if "-v" in unittest_args or "--verbose" in unittest_args else 1
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
