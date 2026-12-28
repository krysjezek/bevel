# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Blender Python round-trip test for Stock 5.3 <-> Bevel 1.0 .blend compatibility.

Verifies:
1. Bevel settings live purely as Cycles RNA/ID properties (zero new .blend DNA).
2. Saving and reloading a .blend preserves scene data and Bevel properties with
   zero DNA / SDNA / readfile warnings.
3. Stripping or omitting Bevel properties (as when opened/saved in Stock 5.3)
   reloads cleanly with identical scene data and default fallback values.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import bpy

_DNA_WARNING_RE = re.compile(
    r"\b(SDNA|DNA struct|DNA block|unknown DNA|readfile.*error|corrupt|versioning error)\b",
    re.IGNORECASE,
)


def _build_test_scene() -> tuple[bpy.types.Scene, dict]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "BevelRoundtripScene"
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = 128
    scene.render.resolution_y = 96
    scene.cycles.samples = 37
    scene.cycles.max_bounces = 9
    scene.cycles.diffuse_bounces = 5

    world = bpy.data.worlds.new("BevelRoundtripWorld")
    scene.world = world
    if world.node_tree and "Background" in world.node_tree.nodes:
        world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.75

    mesh = bpy.data.meshes.new("BevelTestMesh")
    verts = [
        (0.0, 0.0, 0.0),
        (1.5, 0.0, 0.0),
        (1.5, 2.0, 0.0),
        (0.0, 2.0, 0.5),
    ]
    faces = [(0, 1, 2, 3)]
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("BevelTestObj", mesh)
    obj.location = (1.25, -0.5, 0.75)
    scene.collection.objects.link(obj)

    mat = bpy.data.materials.new("BevelTestMat")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (0.2, 0.4, 0.8, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.35
    obj.data.materials.append(mat)

    light_data = bpy.data.lights.new("BevelTestLight", type='AREA')
    light_data.energy = 123.5
    light_obj = bpy.data.objects.new("BevelTestLight", light_data)
    light_obj.location = (0.0, 0.0, 4.0)
    scene.collection.objects.link(light_obj)

    cam_data = bpy.data.cameras.new("BevelTestCam")
    cam_data.lens = 55.0
    cam_obj = bpy.data.objects.new("BevelTestCam", cam_data)
    cam_obj.location = (0.0, -5.0, 2.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    expected = {
        "scene_name": scene.name,
        "res": (128, 96),
        "samples": 37,
        "max_bounces": 9,
        "diffuse_bounces": 5,
        "verts": verts,
        "obj_loc": (1.25, -0.5, 0.75),
        "base_color": (0.2, 0.4, 0.8, 1.0),
        "roughness": 0.35,
        "light_energy": 123.5,
        "cam_lens": 55.0,
    }
    return scene, expected


def _assert_scene_matches(test_case: unittest.TestCase, expected: dict) -> None:
    scene = bpy.context.scene
    test_case.assertEqual(scene.name, expected["scene_name"])
    test_case.assertEqual(scene.render.engine, 'CYCLES')
    test_case.assertEqual((scene.render.resolution_x, scene.render.resolution_y), expected["res"])
    test_case.assertEqual(scene.cycles.samples, expected["samples"])
    test_case.assertEqual(scene.cycles.max_bounces, expected["max_bounces"])
    test_case.assertEqual(scene.cycles.diffuse_bounces, expected["diffuse_bounces"])

    obj = bpy.data.objects["BevelTestObj"]
    for got, exp in zip(tuple(obj.location), expected["obj_loc"]):
        test_case.assertAlmostEqual(got, exp, places=5)
    test_case.assertEqual(len(obj.data.vertices), len(expected["verts"]))
    for v, exp in zip(obj.data.vertices, expected["verts"]):
        for c_got, c_exp in zip(tuple(v.co), exp):
            test_case.assertAlmostEqual(c_got, c_exp, places=5)

    mat = bpy.data.materials["BevelTestMat"]
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    for c_got, c_exp in zip(tuple(bsdf.inputs["Base Color"].default_value), expected["base_color"]):
        test_case.assertAlmostEqual(c_got, c_exp, places=5)
    test_case.assertAlmostEqual(bsdf.inputs["Roughness"].default_value, expected["roughness"], places=5)

    light = bpy.data.lights["BevelTestLight"]
    test_case.assertAlmostEqual(light.energy, expected["light_energy"], places=4)

    cam = bpy.data.cameras["BevelTestCam"]
    test_case.assertAlmostEqual(cam.lens, expected["cam_lens"], places=4)


def _strip_bevel_idprops(datablock) -> None:
    cycles_grp = getattr(datablock, "cycles", None)
    if cycles_grp is None:
        return
    for key in [k for k in list(cycles_grp.keys()) if str(k).startswith("bevel_")]:
        if key in cycles_grp.bl_rna.properties:
            cycles_grp.property_unset(key)
        else:
            del cycles_grp[key]


def _resolve_owner_cycles_group(owner: str):
    """Return the Cycles PropertyGroup instance on the test scene for a BEVEL_SWITCHES owner key."""
    key = owner.lower()
    if key in ("scene", "cyclesrendersettings"):
        return bpy.context.scene.cycles
    if key in ("material", "cyclesmaterialsettings"):
        return bpy.data.materials["BevelTestMat"].cycles
    if key in ("light", "cycleslightsettings"):
        return bpy.data.lights["BevelTestLight"].cycles
    if key in ("world", "cyclesworldsettings"):
        return bpy.context.scene.world.cycles
    if key in ("object", "cyclesobjectsettings"):
        return bpy.data.objects["BevelTestObj"].cycles
    if key in ("view_layer", "cyclesrenderlayersettings", "cyclesviewlayersettings"):
        return bpy.context.scene.view_layers[0].cycles
    raise KeyError(f"Unsupported BEVEL_SWITCHES owner: {owner!r}")


def _pick_non_default_value(rna_prop, default_val):
    """Choose a valid non-default value respecting the RNA property's type and hard bounds."""
    prop_type = rna_prop.type
    if prop_type == 'BOOLEAN':
        return not bool(default_val)
    if prop_type == 'INT':
        lo = int(rna_prop.hard_min)
        hi = int(rna_prop.hard_max)
        cur = int(default_val)
        if cur + 1 <= hi:
            return cur + 1
        if cur - 1 >= lo:
            return cur - 1
        raise AssertionError(
            f"INT property {rna_prop.identifier!r} has degenerate bounds [{lo}, {hi}]"
        )
    if prop_type == 'FLOAT':
        lo = float(rna_prop.hard_min)
        hi = float(rna_prop.hard_max)
        cur = float(default_val)
        if cur + 0.25 <= hi:
            return round(cur + 0.25, 4)
        if cur - 0.25 >= lo:
            return round(cur - 0.25, 4)
        mid = 0.5 * (lo + hi)
        return hi if abs(mid - cur) < 1e-6 else mid
    if prop_type == 'ENUM':
        enum_ids = [item.identifier for item in rna_prop.enum_items]
        alts = [ident for ident in enum_ids if ident != default_val]
        if not alts:
            raise AssertionError(
                f"ENUM property {rna_prop.identifier!r} has no alternative to {default_val!r}"
            )
        return alts[0]
    if prop_type == 'STRING':
        return f"{default_val}_roundtrip"
    raise AssertionError(f"Unsupported RNA property type {prop_type!r} for {rna_prop.identifier!r}")


class BevelBlendRoundtripTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="bevel_roundtrip_")
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def _check_subprocess_load_clean(self, blend_path: Path) -> None:
        exe = bpy.app.binary_path
        if not exe:
            return
        proc = subprocess.run(
            [
                exe,
                "-b",
                "--factory-startup",
                "--debug-exit-on-error",
                str(blend_path),
                "--python-exit-code",
                "1",
                "--python-expr",
                "import bpy; assert bpy.context.scene.name == 'BevelRoundtripScene'",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        self.assertEqual(proc.returncode, 0, f"Subprocess reload failed:\n{combined}")
        self.assertIsNone(
            _DNA_WARNING_RE.search(combined),
            f"Unexpected DNA/readfile warning on reload:\n{combined}",
        )

    def test_bevel_idprops_roundtrip_and_zero_dna_warnings(self):
        scene, expected = _build_test_scene()
        has_bevel_mode = hasattr(scene.cycles, "bevel_mode")
        if has_bevel_mode:
            scene.cycles.bevel_mode = 'STOCK'
        scene.cycles["bevel_roundtrip_flag"] = 42
        bpy.data.materials["BevelTestMat"].cycles["bevel_mat_marker"] = 0.75
        bpy.data.lights["BevelTestLight"].cycles["bevel_light_marker"] = 1.25

        # Verify Bevel settings live as runtime RNA / IDProperties (zero new DNA).
        self.assertIn("bevel_roundtrip_flag", scene.cycles)
        self.assertEqual(scene.cycles["bevel_roundtrip_flag"], 42)
        if has_bevel_mode:
            self.assertTrue(scene.cycles.bl_rna.properties["bevel_mode"].is_runtime)

        blend_path = self.tmp / "bevel_props.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        self.assertTrue(blend_path.is_file())

        # Reload in-process and verify exact data & Bevel props.
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
        _assert_scene_matches(self, expected)
        reloaded = bpy.context.scene
        if has_bevel_mode:
            self.assertEqual(reloaded.cycles.bevel_mode, 'STOCK')
        self.assertEqual(reloaded.cycles["bevel_roundtrip_flag"], 42)
        self.assertAlmostEqual(bpy.data.materials["BevelTestMat"].cycles["bevel_mat_marker"], 0.75, places=6)
        self.assertAlmostEqual(bpy.data.lights["BevelTestLight"].cycles["bevel_light_marker"], 1.25, places=6)

        # Verify clean C-level readfile with zero DNA warnings.
        self._check_subprocess_load_clean(blend_path)

    def test_bevel_mode_both_values_roundtrip(self):
        scene, _ = _build_test_scene()
        if not hasattr(scene.cycles, "bevel_mode"):
            self.skipTest("scene.cycles.bevel_mode not registered in this build")

        for mode in ('STOCK', 'BEVEL'):
            scene.cycles.bevel_mode = mode
            p = self.tmp / f"mode_{mode.lower()}.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(p))
            bpy.ops.wm.open_mainfile(filepath=str(p))
            scene = bpy.context.scene
            self.assertEqual(scene.cycles.bevel_mode, mode)

    def test_stripped_or_absent_bevel_props_fallback_cleanly(self):
        scene, expected = _build_test_scene()
        has_bevel_mode = hasattr(scene.cycles, "bevel_mode")
        if has_bevel_mode:
            scene.cycles.bevel_mode = 'STOCK'
        scene.cycles["bevel_roundtrip_flag"] = 99
        bpy.data.materials["BevelTestMat"].cycles["bevel_mat_marker"] = 0.5
        bpy.data.lights["BevelTestLight"].cycles["bevel_light_marker"] = 2.0

        # Simulate opening in Stock 5.3 with Bevel properties absent/stripped.
        _strip_bevel_idprops(scene)
        _strip_bevel_idprops(bpy.data.materials["BevelTestMat"])
        _strip_bevel_idprops(bpy.data.lights["BevelTestLight"])

        stock_blend = self.tmp / "stock_clean.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(stock_blend))

        bpy.ops.wm.open_mainfile(filepath=str(stock_blend))
        _assert_scene_matches(self, expected)
        reloaded = bpy.context.scene
        self.assertNotIn("bevel_roundtrip_flag", reloaded.cycles)
        if has_bevel_mode:
            # Unset bevel_mode cleanly falls back to its registered default ('BEVEL').
            self.assertFalse(reloaded.cycles.is_property_set("bevel_mode"))
            self.assertEqual(reloaded.cycles.bevel_mode, 'BEVEL')

        self._check_subprocess_load_clean(stock_blend)

    # BEVEL: BV-B10-1 begin
    def test_omm_roundtrip_no_dna(self):
        """`bevel_omm` and its debug overrides are runtime RNA properties (ID properties in the
        file): they round-trip, and stripping them (a Stock 5.3 save) loads cleanly."""
        scene, expected = _build_test_scene()
        if not hasattr(scene.cycles, "bevel_omm"):
            self.skipTest("scene.cycles.bevel_omm not registered in this build")
        debug_props = (
            "debug_bevel_cutout_mode",
            "debug_bevel_cutout_block_shift",
            "debug_bevel_cutout_verify",
            "debug_bevel_cutout_cap_mb",
        )
        for prop in ("bevel_omm", *debug_props):
            self.assertTrue(scene.cycles.bl_rna.properties[prop].is_runtime, prop)
        self.assertFalse(hasattr(scene.cycles, "bevel_omm_hardware"))

        scene.cycles.bevel_omm = False
        scene.cycles.debug_bevel_cutout_mode = 1
        scene.cycles.debug_bevel_cutout_block_shift = 3
        scene.cycles.debug_bevel_cutout_verify = True
        scene.cycles.debug_bevel_cutout_cap_mb = 7
        p = self.tmp / "omm.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(p))
        bpy.ops.wm.open_mainfile(filepath=str(p))
        _assert_scene_matches(self, expected)
        c = bpy.context.scene.cycles
        self.assertEqual(
            (c.bevel_omm, c.debug_bevel_cutout_mode, c.debug_bevel_cutout_block_shift,
             c.debug_bevel_cutout_verify, c.debug_bevel_cutout_cap_mb),
            (False, 1, 3, True, 7),
        )
        self._check_subprocess_load_clean(p)

        _strip_bevel_idprops(bpy.context.scene)
        for prop in debug_props:
            bpy.context.scene.cycles.property_unset(prop)
        stock = self.tmp / "omm_stripped.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(stock))
        bpy.ops.wm.open_mainfile(filepath=str(stock))
        c = bpy.context.scene.cycles
        self.assertFalse(c.is_property_set("bevel_omm"))
        self.assertEqual(
            (c.bevel_omm, c.debug_bevel_cutout_mode, c.debug_bevel_cutout_block_shift,
             c.debug_bevel_cutout_verify, c.debug_bevel_cutout_cap_mb),
            (True, 0, 0, False, 0),
        )
        self._check_subprocess_load_clean(stock)
    # BEVEL: BV-B10-1 end

    def test_unknown_future_bevel_idprop_preserved_without_warnings(self):
        scene, expected = _build_test_scene()
        scene.cycles["bevel_future_v2_setting"] = 12345
        p = self.tmp / "future_prop.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(p))

        bpy.ops.wm.open_mainfile(filepath=str(p))
        _assert_scene_matches(self, expected)
        self.assertEqual(bpy.context.scene.cycles["bevel_future_v2_setting"], 12345)
        self._check_subprocess_load_clean(p)

    # BEVEL: Phase 9 begin
    def test_all_registered_bevel_switches_runtime_and_roundtrip(self):
        """Every switch in `bevel_engine.BEVEL_SWITCHES` (scene/material/light/world/...) must be
        a runtime RNA property (`prop.is_runtime == True`, zero DNA), round-trip non-default
        values cleanly through `.blend` save/reload with zero DNA warnings, and revert cleanly to
        registered defaults when stripped (Stock 5.3 compatibility)."""
        try:
            from cycles import bevel_engine
        except ImportError as exc:
            self.skipTest(f"cycles.bevel_engine not available in this build: {exc}")

        switches = getattr(bevel_engine, "BEVEL_SWITCHES", ())
        self.assertGreater(len(switches), 0, "BEVEL_SWITCHES registry must not be empty")

        _, expected = _build_test_scene()
        recorded = []
        for sw in switches:
            cycles_grp = _resolve_owner_cycles_group(sw.owner)
            self.assertIsNotNone(
                cycles_grp,
                f"{sw.feature_id}: could not resolve Cycles PropertyGroup for owner {sw.owner!r}",
            )
            self.assertIn(
                sw.prop,
                cycles_grp.bl_rna.properties,
                f"{sw.feature_id}: {sw.owner}.{sw.prop} missing from bl_rna.properties",
            )
            rna_prop = cycles_grp.bl_rna.properties[sw.prop]
            self.assertTrue(
                rna_prop.is_runtime,
                f"{sw.feature_id}: {sw.owner}.{sw.prop} MUST be runtime RNA (zero .blend DNA)",
            )

            default_val = getattr(cycles_grp, sw.prop)
            alt_val = _pick_non_default_value(rna_prop, default_val)
            setattr(cycles_grp, sw.prop, alt_val)

            got_immediate = getattr(cycles_grp, sw.prop)
            if rna_prop.type == 'FLOAT':
                self.assertAlmostEqual(
                    got_immediate,
                    alt_val,
                    places=4,
                    msg=f"{sw.feature_id}: {sw.owner}.{sw.prop} immediate write mismatch",
                )
            else:
                self.assertEqual(
                    got_immediate,
                    alt_val,
                    f"{sw.feature_id}: {sw.owner}.{sw.prop} immediate write mismatch",
                )
            recorded.append((sw, rna_prop.type, alt_val, default_val))

        blend_path = self.tmp / "all_bevel_switches.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        self.assertTrue(blend_path.is_file())

        # Reload in-process and verify every single switch preserved its non-default value.
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))
        _assert_scene_matches(self, expected)
        for sw, prop_type, alt_val, _ in recorded:
            cycles_grp = _resolve_owner_cycles_group(sw.owner)
            self.assertTrue(
                cycles_grp.is_property_set(sw.prop),
                f"{sw.feature_id}: {sw.owner}.{sw.prop} lost set state after reload",
            )
            got = getattr(cycles_grp, sw.prop)
            if prop_type == 'FLOAT':
                self.assertAlmostEqual(
                    got,
                    alt_val,
                    places=4,
                    msg=f"{sw.feature_id}: {sw.owner}.{sw.prop} roundtrip value mismatch",
                )
            else:
                self.assertEqual(
                    got,
                    alt_val,
                    f"{sw.feature_id}: {sw.owner}.{sw.prop} roundtrip value mismatch",
                )

        # Verify clean C-level readfile with zero DNA / SDNA / versioning warnings.
        self._check_subprocess_load_clean(blend_path)

        # Strip every registered Bevel switch (simulating Stock 5.3 save) and confirm clean defaults.
        for sw, _, _, _ in recorded:
            cycles_grp = _resolve_owner_cycles_group(sw.owner)
            cycles_grp.property_unset(sw.prop)
        for datablock in (
            bpy.context.scene,
            bpy.data.materials["BevelTestMat"],
            bpy.data.lights["BevelTestLight"],
            bpy.context.scene.world,
            bpy.data.objects["BevelTestObj"],
            bpy.context.scene.view_layers[0],
        ):
            _strip_bevel_idprops(datablock)

        stripped_path = self.tmp / "all_bevel_switches_stripped.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(stripped_path))
        bpy.ops.wm.open_mainfile(filepath=str(stripped_path))
        _assert_scene_matches(self, expected)
        for sw, prop_type, _, default_val in recorded:
            cycles_grp = _resolve_owner_cycles_group(sw.owner)
            self.assertFalse(
                cycles_grp.is_property_set(sw.prop),
                f"{sw.feature_id}: {sw.owner}.{sw.prop} unexpectedly set after stripping",
            )
            got = getattr(cycles_grp, sw.prop)
            if prop_type == 'FLOAT':
                self.assertAlmostEqual(
                    got,
                    default_val,
                    places=4,
                    msg=f"{sw.feature_id}: {sw.owner}.{sw.prop} default fallback mismatch",
                )
            else:
                self.assertEqual(
                    got,
                    default_val,
                    f"{sw.feature_id}: {sw.owner}.{sw.prop} default fallback mismatch",
                )
        self._check_subprocess_load_clean(stripped_path)
    # BEVEL: Phase 9 end


def main():
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()


if __name__ == "__main__":
    main()
