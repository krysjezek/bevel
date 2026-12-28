# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for Bevel 90/10 UI skeleton, switch registry, and engine mode plumbing."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import bpy
from cycles import bevel_engine


class TestBevelEngine(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=False)
        bpy.context.scene.render.engine = 'CYCLES'

    def test_validate_registry_passes(self):
        self.assertTrue(bevel_engine.validate_registry())

    def test_resolve_all_standard_owners(self):
        for owner in ("scene", "material", "light", "object", "world", "view_layer"):
            cls = bevel_engine.resolve_owner_class(owner)
            self.assertIsNotNone(cls, f"Failed to resolve owner {owner!r}")

    def test_validate_registry_rejects_invalid_switch(self):
        bad_prop = (
            bevel_engine.BevelSwitch(
                feature_id="TEST",
                owner="scene",
                prop="bevel_nonexistent_property_xyz",
                default_bevel=True,
                default_stock=False,
                category="override",
                non_physical=False,
                panel="overrides",
            ),
        )
        with self.assertRaises(ValueError):
            bevel_engine.validate_registry(bad_prop)

        bad_owner = (
            bevel_engine.BevelSwitch(
                feature_id="TEST",
                owner="CyclesDoesNotExistSettings",
                prop="bevel_mode",
                default_bevel="BEVEL",
                default_stock="STOCK",
                category="foundation",
            ),
        )
        with self.assertRaises(ValueError):
            bevel_engine.validate_registry(bad_owner)

    def test_bevel_mode_default_and_stock_fallback(self):
        scene = bpy.context.scene
        self.assertEqual(scene.cycles.bevel_mode, 'BEVEL')
        self.assertTrue(bevel_engine.is_bevel_mode(scene))
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(scene.cycles.bevel_mode, 'STOCK')
        self.assertFalse(bevel_engine.is_bevel_mode(scene))
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

        scene.cycles.bevel_mode = 'BEVEL'
        self.assertTrue(bevel_engine.is_bevel_mode(scene))

    def test_active_overrides_report_respects_stock_mode(self):
        scene = bpy.context.scene
        synthetic_switches = (
            bevel_engine.BevelSwitch(
                feature_id="TEST-SCENE",
                owner="scene",
                prop="caustics_reflective",
                default_bevel=True,
                default_stock=True,
                category="override",
                non_physical=False,
                panel="overrides",
            ),
        )
        self.assertTrue(bevel_engine.validate_registry(synthetic_switches))
        self.assertEqual(
            bevel_engine.active_overrides_report(scene, switches=synthetic_switches),
            [],
        )

        scene.cycles.caustics_reflective = False
        report = bevel_engine.active_overrides_report(scene, switches=synthetic_switches)
        self.assertEqual(len(report), 1)
        self.assertEqual(report[0]["feature_id"], "TEST-SCENE")
        self.assertEqual(report[0]["prop"], "caustics_reflective")
        self.assertIs(report[0]["value"], False)

        # Switching to STOCK must suppress all reported overrides.
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(
            bevel_engine.active_overrides_report(scene, switches=synthetic_switches),
            [],
        )

    def test_version_attributes(self):
        # Upstream Blender version must remain untouched for add-on compatibility.
        self.assertEqual(bpy.app.version[:2], (5, 3))
        self.assertEqual(bpy.app.bevel_version, (0, 1, 0))
        self.assertEqual(bpy.app.bevel_version, bevel_engine.BEVEL_VERSION)
        self.assertEqual(bpy.app.bevel_version_string, "0.1.0")
        self.assertEqual(bpy.app.bevel_version_string, bevel_engine.BEVEL_VERSION_STRING)

        # Must be strictly read-only.
        with self.assertRaises(AttributeError):
            bpy.app.bevel_version = (9, 9, 9)

    def test_ui_panels_and_operator_registered(self):
        self.assertTrue(hasattr(bpy.types, "CYCLES_RENDER_PT_bevel"))
        self.assertTrue(hasattr(bpy.types, "CYCLES_RENDER_PT_bevel_overrides"))
        self.assertEqual(bpy.types.CYCLES_RENDER_PT_bevel.bl_order, 0)
        self.assertEqual(
            bpy.types.CYCLES_RENDER_PT_bevel_overrides.bl_parent_id,
            "CYCLES_RENDER_PT_bevel",
        )
        self.assertIn(
            'DEFAULT_CLOSED',
            bpy.types.CYCLES_RENDER_PT_bevel_overrides.bl_options,
        )

        self.assertTrue(hasattr(bpy.types, "BEVEL_OT_copy_system_info"))
        self.assertTrue(hasattr(bpy.ops.bevel, "copy_system_info"))
        result = bpy.ops.bevel.copy_system_info()
        self.assertEqual(result, {'FINISHED'})

        info_text = bevel_engine.build_system_info_text(bpy.context)
        self.assertIn("Bevel Version: 0.1.0", info_text)
        self.assertIn("Engine Mode:", info_text)
        home_dir = str(Path.home())
        if len(home_dir) > 3:
            self.assertNotIn(home_dir, info_text)

    def test_no_mutation_on_blend_load(self):
        for handler in bpy.app.handlers.load_post:
            mod = getattr(handler, "__module__", "")
            self.assertFalse(
                mod.endswith("bevel_engine") or mod.endswith("bevel_ui"),
                f"Unexpected Bevel load_post handler registered: {mod}.{handler}",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            default_blend = str(Path(tmpdir) / "default_scene.blend")
            stock_blend = str(Path(tmpdir) / "stock_scene.blend")

            # Save an untouched default scene.
            bpy.ops.wm.read_factory_settings(use_empty=False)
            self.assertNotIn("bevel_mode", bpy.context.scene.cycles.keys())
            bpy.ops.wm.save_as_mainfile(filepath=default_blend)

            # Save a scene explicitly configured to Stock Cycles.
            bpy.context.scene.cycles.bevel_mode = 'STOCK'
            bpy.ops.wm.save_as_mainfile(filepath=stock_blend)

            # Reopen default scene: must not mutate ID properties on load.
            bpy.ops.wm.open_mainfile(filepath=default_blend)
            self.assertNotIn("bevel_mode", bpy.context.scene.cycles.keys())
            self.assertEqual(bpy.context.scene.cycles.bevel_mode, 'BEVEL')

            # Reopen stock scene: must stay in STOCK mode without being reset.
            bpy.ops.wm.open_mainfile(filepath=stock_blend)
            self.assertEqual(bpy.context.scene.cycles.bevel_mode, 'STOCK')

    def test_registry_defaults_match_rna(self):
        for sw in bevel_engine.BEVEL_SWITCHES:
            cls = bevel_engine.resolve_owner_class(sw.owner)
            self.assertIsNotNone(cls, f"{sw.prop}: could not resolve owner {sw.owner!r}")
            rna_props = cls.bl_rna.properties
            self.assertIn(sw.prop, rna_props.keys(), f"{sw.prop} missing on {cls.__name__}")
            rna_prop = rna_props[sw.prop]
            if rna_prop.type == 'ENUM' and rna_prop.is_enum_flag:
                rna_default = set(rna_prop.default_flag)
            elif getattr(rna_prop, "is_array", False):
                rna_default = tuple(rna_prop.default_array)
            else:
                rna_default = rna_prop.default
            if rna_prop.type == 'FLOAT':
                self.assertAlmostEqual(
                    rna_default, sw.default_bevel, places=6,
                    msg=f"{sw.feature_id}.{sw.prop}: RNA default != default_bevel",
                )
            else:
                self.assertEqual(
                    rna_default, sw.default_bevel,
                    f"{sw.feature_id}.{sw.prop}: RNA default {rna_default!r} != "
                    f"default_bevel {sw.default_bevel!r}",
                )

    def test_registry_switch_list(self):
        # The registry in order: VRAM hygiene, auto-evict, and image deduplication are registered.
        scene = bpy.context.scene
        self.assertEqual(scene.cycles.bevel_mode, 'BEVEL')
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        self.assertEqual(
            [sw.prop for sw in bevel_engine.BEVEL_SWITCHES],
            ["bevel_mode", "bevel_adaptive_budget", "bevel_path_pool", "bevel_denoise_bump_normal",
             "bevel_temporal", "bevel_temporal_overlap", "bevel_animated_seed",
             "bevel_balanced_tiles",
             "bevel_pipe_vram_hygiene", "bevel_pipe_auto_evict", "bevel_pipe_image_dedupe",
             # BEVEL: BV-B10-1
             "bevel_omm",
             # BEVEL: BV-P1-4
             "bevel_bounded_vndf",
             # BEVEL: BV-LT02
             "bevel_light_mixer_denoise",
             # BEVEL: BV-DISP
             "bevel_disp_shot_freeze", "bevel_disp_vram_budget_mb",
             "bevel_disp_one_switch", "bevel_disp_linked",
             "bevel_disp_max_subdivisions", "bevel_disp_dicing_rate",
             "bevel_disp_residual_bump",
             # BEVEL: Phase 2B
             "bevel_glass_shadow", "bevel_turbo_transport",
             "bevel_fast_volume_indirect",
             # BEVEL: BV-SMART-UPSCALE
             "bevel_smart_upscale",
             "bevel_optix_upscale2x",
             "bevel_optix_upscale2x_sharpen",
             # BEVEL: BV-CRAFT
             "bevel_lt03_glass_shadows", "bevel_mat08_round_edges",
             "bevel_round_edges_cache",
             "bevel_camera_mult", "bevel_diffuse_mult", "bevel_glossy_mult",
             "bevel_transmission_mult", "bevel_volume_mult", "bevel_shadow_opacity",
             "bevel_camera_mult", "bevel_diffuse_mult", "bevel_glossy_mult",
             "bevel_transmission_mult", "bevel_volume_mult", "bevel_shadow_opacity",
             # BEVEL: BV-PACKED-MIP
             "bevel_packed_mip_streaming",
             # BEVEL: BV-MG01
             "bevel_multi_work_steal",
             # BEVEL: BV-AUTO-PORTALS
             "bevel_auto_portals",
             "bevel_smart_clamp",
             # BEVEL: BV-SHADOW-DIRECT
             "bevel_shadow_direct",
             # BEVEL: BV-PERCEPTUAL-AS
             "bevel_perceptual_as",
             # BEVEL: BV-LOOKDEV-CLAY
             "bevel_lookdev_override"],
        )
        rna_props = scene.cycles.bl_rna.properties
        self.assertEqual(
            [p.identifier for p in rna_props if p.identifier.startswith("bevel_pipe")],
            ["bevel_pipe_vram_hygiene", "bevel_pipe_auto_evict", "bevel_pipe_image_dedupe"],
        )

    # BEVEL: BV-PACKED-MIP begin
    def test_packed_mip_streaming_switch_listed(self):
        # BV-PACKED-MIP: pressure-triggered packed-image mip/tile streaming, on by default in
        # Bevel mode, forced off in Stock Cycles mode.
        matches = [
            sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_packed_mip_streaming"
        ]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual((sw.feature_id, sw.category, sw.panel),
                         ("BV-PACKED-MIP", "auto", "overrides"))
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_bevel, True)
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.non_physical, False)
        self.assertIn(sw, bevel_engine.switches_for_panel("overrides"))
        self.assertTrue(bevel_engine.validate_registry())

        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_packed_mip_streaming, True)
        self.assertNotIn("bevel_packed_mip_streaming", scene.cycles.keys())
        rna = scene.cycles.bl_rna.properties["bevel_packed_mip_streaming"]
        self.assertEqual(rna.type, 'BOOLEAN')
        self.assertIs(rna.default, True)
        self.assertEqual(rna.name, "Packed Texture Mip Streaming")
        self.assertIn("Stock Cycles", rna.description)

        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        scene.cycles.bevel_packed_mip_streaming = False
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([e["feature_id"] for e in report], ["BV-PACKED-MIP"])
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
    # BEVEL: BV-PACKED-MIP end

    # BEVEL: BV-MG01 begin
    def test_multi_work_steal_switch_listed(self):
        # BV-MG01: multi-GPU adaptive work-stealing, off by default in Bevel mode, forced off in
        # Stock Cycles mode.
        matches = [
            sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_multi_work_steal"
        ]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual((sw.feature_id, sw.category, sw.panel),
                         ("BV-MG01", "opt_in", "overrides"))
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_bevel, False)
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.non_physical, False)
        self.assertIn(sw, bevel_engine.switches_for_panel("overrides"))
        self.assertTrue(bevel_engine.validate_registry())

        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_multi_work_steal, False)
        self.assertNotIn("bevel_multi_work_steal", scene.cycles.keys())
        rna = scene.cycles.bl_rna.properties["bevel_multi_work_steal"]
        self.assertEqual(rna.type, 'BOOLEAN')
        self.assertIs(rna.default, False)
        self.assertTrue(bool(rna.name))
        self.assertTrue(bool(rna.description))

        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        scene.cycles.bevel_multi_work_steal = True
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([e["feature_id"] for e in report], ["BV-MG01"])
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
    # BEVEL: BV-MG01 end

    # BEVEL: BV-LOOKDEV-CLAY begin
    def test_lookdev_clay_switch_listed(self):
        # BV-LOOKDEV-CLAY: live viewport-only clay / clay+glass / wireframe override, opt-in
        # non-physical enum promoted to the Bevel Hero Panel; OFF by default in Bevel and Stock modes.
        matches = [
            sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_lookdev_override"
        ]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(
            (sw.feature_id, sw.category, sw.panel),
            ("BV-LOOKDEV-CLAY", "opt_in", "bevel"),
        )
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertEqual(sw.default_bevel, "OFF")
        self.assertEqual(sw.default_stock, "OFF")
        self.assertIs(sw.non_physical, True)
        self.assertIn(sw, bevel_engine.switches_for_panel("bevel"))
        self.assertNotIn(sw, bevel_engine.switches_for_panel("overrides"))
        self.assertTrue(bevel_engine.validate_registry())

        scene = bpy.context.scene
        self.assertEqual(scene.cycles.bevel_lookdev_override, 'OFF')
        self.assertNotIn("bevel_lookdev_override", scene.cycles.keys())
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

        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        for mode in ('CLAY', 'CLAY_PRESERVE_GLASS', 'CLAY_WIREFRAME'):
            scene.cycles.bevel_lookdev_override = mode
            report = bevel_engine.active_overrides_report(scene)
            self.assertEqual([e["feature_id"] for e in report], ["BV-LOOKDEV-CLAY"])
            self.assertEqual(report[0]["value"], mode)

        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
    # BEVEL: BV-LOOKDEV-CLAY end

    # BEVEL: BV-B10-1 begin
    def test_omm_switch_listed(self):
        # BV-B10-1: Fast Cut-Out Shadows, an auto tick in the overrides drawer, look-neutral;
        # on by default in Bevel mode, off in Stock mode;
        # reported as an override when toggled from its default in Bevel mode.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_omm"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual((sw.feature_id, sw.category, sw.panel), ("BV-B10-1", "auto", "overrides"))
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_bevel, True)
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.non_physical, False)
        self.assertTrue(bevel_engine.validate_registry())

        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_omm, True)
        self.assertFalse(hasattr(scene.cycles, "bevel_omm_hardware"))
        rna = scene.cycles.bl_rna.properties["bevel_omm"]
        self.assertEqual(rna.name, "Fast Cut-Out Shadows")
        self.assertIn("Stock Cycles", rna.description)
        self.assertIn("does not change", rna.description)

        # Debug overrides: not switches (no `bevel_` prefix), defaults 0 / 0 / False / 0.
        self.assertEqual(scene.cycles.debug_bevel_cutout_mode, 0)
        self.assertEqual(scene.cycles.debug_bevel_cutout_block_shift, 0)
        self.assertIs(scene.cycles.debug_bevel_cutout_verify, False)
        self.assertEqual(scene.cycles.debug_bevel_cutout_cap_mb, 0)

        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        scene.cycles.bevel_omm = False
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([e["feature_id"] for e in report], ["BV-B10-1"])
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        self.assertIsInstance(bevel_engine.last_cutout_status(), str)
        self.assertEqual(bevel_engine.last_omm_status(), bevel_engine.last_cutout_status())
        self.assertEqual(
            bevel_engine.cutout_status_label({"has_status": True, "active": False, "reason": "OSL"}),
            "Off: OSL",
        )
        self.assertEqual(
            bevel_engine.cutout_status_label({
                "has_status": True, "active": True, "baked_grids": 2,
                "resident_bytes": 400_000, "text": "on (B4)",
            }),
            "Active (2 images, 0.4 MB)",
        )
        self.assertEqual(
            bevel_engine.cutout_status_label({
                "has_status": True, "active": True, "baked_grids": 0, "cached_grids": 3,
                "resident_bytes": 400_000, "text": "on (B4)",
            }),
            "Active (3 images, 0.4 MB)",
        )
    # BEVEL: BV-B10-1 end

    # BEVEL: BV-P1-4 begin
    def test_bounded_vndf_switch_listed(self):
        # BV-P1-4: Bounded GGX Sampling, an opt-in override tick in the overrides drawer,
        # look-neutral; off by default in Bevel mode and Stock mode;
        # reported as an override when enabled in Bevel mode.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_bounded_vndf"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual((sw.feature_id, sw.category, sw.panel), ("BV-P1-4", "auto", "overrides"))
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_bevel, False)
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.non_physical, False)
        self.assertIn(sw, bevel_engine.switches_for_panel("overrides"))
        self.assertTrue(bevel_engine.validate_registry())

        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_bounded_vndf, False)
        self.assertNotIn("bevel_bounded_vndf", scene.cycles.keys())
        rna = scene.cycles.bl_rna.properties["bevel_bounded_vndf"]
        self.assertTrue(rna.is_runtime)
        self.assertEqual(rna.type, 'BOOLEAN')
        self.assertIs(rna.default, False)
        self.assertEqual(rna.name, "Bounded GGX Sampling")
        self.assertIn("Stock Cycles", rna.description)

        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        scene.cycles.bevel_bounded_vndf = True
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([e["feature_id"] for e in report], ["BV-P1-4"])
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
    # BEVEL: BV-P1-4 end

    # BEVEL: BV-B9-0 begin
    PIPE_SWITCHES = (
        ("bevel_pipe_vram_hygiene", "BV-B9-1", "auto"),
        ("bevel_pipe_auto_evict", "BV-B9-2", "auto"),
        ("bevel_pipe_image_dedupe", "BV-B9-3", "auto"),
    )
    # Defaults: VRAM hygiene and image dedupe are ON, auto-evict is opt-in (OFF).
    PIPE_DEFAULTS = {
        "bevel_pipe_vram_hygiene": True,
        "bevel_pipe_auto_evict": False,
        "bevel_pipe_image_dedupe": True,
    }
    PIPE_READBACK = {
        "bevel_pipe_vram_hygiene": "vram_hygiene",
        "bevel_pipe_auto_evict": "auto_evict",
        "bevel_pipe_image_dedupe": "image_dedupe",
    }

    def test_pipe_switches_registered(self):
        # Three VRAM/pipe switches registered.
        pipe = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop.startswith("bevel_pipe_")]
        self.assertEqual(len(pipe), 3)
        self.assertEqual([(sw.prop, sw.feature_id, sw.category) for sw in pipe],
                         list(self.PIPE_SWITCHES))
        scene = bpy.context.scene
        for sw in pipe:
            self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
            self.assertIs(sw.default_stock, False, sw.prop)
            self.assertIs(sw.default_bevel, self.PIPE_DEFAULTS[sw.prop], sw.prop)
            self.assertIs(sw.non_physical, False, sw.prop)
            self.assertEqual(sw.panel, "overrides", sw.prop)
            self.assertIs(getattr(scene.cycles, sw.prop), self.PIPE_DEFAULTS[sw.prop], sw.prop)
            self.assertNotIn(sw.prop, scene.cycles.keys())
            rna = scene.cycles.bl_rna.properties[sw.prop]
            self.assertEqual(rna.type, 'BOOLEAN')
            self.assertIn("Stock", rna.description, sw.prop)
        self.assertNotIn("bevel_pipe_incremental_sync", scene.cycles.bl_rna.properties.keys())
        self.assertNotIn("bevel_pipe_auto_tx", scene.cycles.bl_rna.properties.keys())
        self.assertIn("bevel_pipe_image_dedupe",
                      [sw.prop for sw in bevel_engine.switches_for_panel("overrides")])

    def test_pipe_stock_mode_forces_off(self):
        # The C++ reader `bevel_pipe_settings()` returns all-off when bevel_mode != 'BEVEL'.
        import _cycles
        scene = bpy.context.scene
        settings = _cycles.bevel_pipe_settings(scene.as_pointer())
        self.assertEqual(settings, {"bevel_mode": True, "vram_hygiene": True,
                                    "auto_evict": False, "image_dedupe": True})
        for prop, _feature_id, _category in self.PIPE_SWITCHES:
            setattr(scene.cycles, prop, True)
        settings = _cycles.bevel_pipe_settings(scene.as_pointer())
        self.assertTrue(all(settings.values()), settings)

        scene.cycles.bevel_mode = 'STOCK'
        settings = _cycles.bevel_pipe_settings(scene.as_pointer())
        self.assertEqual(settings, {"bevel_mode": False, "vram_hygiene": False,
                                    "auto_evict": False, "image_dedupe": False})
        # Turned on in Stock mode they are not reported as active overrides either.
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

        # Each switch is read on its own in Bevel mode.
        scene.cycles.bevel_mode = 'BEVEL'
        for prop, _feature_id, _category in self.PIPE_SWITCHES:
            setattr(scene.cycles, prop, False)
        for prop, field in self.PIPE_READBACK.items():
            setattr(scene.cycles, prop, True)
            settings = _cycles.bevel_pipe_settings(scene.as_pointer())
            on = [k for k, v in settings.items() if v and k != "bevel_mode"]
            self.assertEqual(on, [field], prop)
            setattr(scene.cycles, prop, False)

    def test_pipe_saved_values_roundtrip(self):
        # A value that differs from the default (dedupe off, auto-evict on) is an override and is
        # kept through save and reload; the untouched switch keeps its default.
        with tempfile.TemporaryDirectory() as tmpdir:
            blend_path = str(Path(tmpdir) / "pipe_overrides.blend")
            scene = bpy.context.scene
            scene.cycles.bevel_pipe_image_dedupe = False
            scene.cycles.bevel_pipe_auto_evict = True
            report = bevel_engine.active_overrides_report(scene)
            self.assertEqual(sorted(e["prop"] for e in report),
                             ["bevel_pipe_auto_evict", "bevel_pipe_image_dedupe"])
            self.assertEqual(sorted(e["feature_id"] for e in report), ["BV-B9-2", "BV-B9-3"])
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)

            bpy.ops.wm.read_factory_settings(use_empty=False)
            self.assertIs(bpy.context.scene.cycles.bevel_pipe_image_dedupe, True)
            self.assertIs(bpy.context.scene.cycles.bevel_pipe_auto_evict, False)

            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertIs(bpy.context.scene.cycles.bevel_pipe_image_dedupe, False)
            self.assertIs(bpy.context.scene.cycles.bevel_pipe_auto_evict, True)
            self.assertIs(bpy.context.scene.cycles.bevel_pipe_vram_hygiene, True)
            self.assertEqual(bpy.context.scene.cycles.bevel_mode, 'BEVEL')
    # BEVEL: BV-B9-0 end

    def test_saved_values_survive(self):
        # A file saved in Stock Cycles mode keeps that mode on reload.
        with tempfile.TemporaryDirectory() as tmpdir:
            blend_path = str(Path(tmpdir) / "stock_mode.blend")

            scene = bpy.context.scene
            scene.cycles.bevel_mode = 'STOCK'
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)

            bpy.ops.wm.read_factory_settings(use_empty=False)
            self.assertEqual(bpy.context.scene.cycles.bevel_mode, 'BEVEL')

            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertEqual(bpy.context.scene.cycles.bevel_mode, 'STOCK')
            self.assertEqual(bevel_engine.active_overrides_report(bpy.context.scene), [])

    def test_adaptive_budget_switch(self):
        # BV-B1-1: registered, opt-in (off by default), off in Stock mode, round-trips through save/load.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_adaptive_budget"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(sw.feature_id, "BV-B1-1")
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.default_bevel, False)

        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_adaptive_budget, False)
        self.assertNotIn("bevel_adaptive_budget", scene.cycles.keys())

        # Turned on in Bevel mode it is reported as an override; in Stock mode
        # it is suppressed (sync.cpp ignores it there).
        scene.cycles.bevel_adaptive_budget = True
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([e["prop"] for e in report], ["bevel_adaptive_budget"])
        self.assertEqual(report[0]["feature_id"], "BV-B1-1")
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

        with tempfile.TemporaryDirectory() as tmpdir:
            blend_path = str(Path(tmpdir) / "adaptive_budget.blend")
            scene.cycles.bevel_mode = 'BEVEL'
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)

            bpy.ops.wm.read_factory_settings(use_empty=False)
            self.assertIs(bpy.context.scene.cycles.bevel_adaptive_budget, False)

            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertIs(bpy.context.scene.cycles.bevel_adaptive_budget, True)
            self.assertEqual(bpy.context.scene.cycles.bevel_mode, 'BEVEL')

            bpy.context.scene.cycles.bevel_adaptive_budget = False
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)
            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertIs(bpy.context.scene.cycles.bevel_adaptive_budget, False)

    def test_path_pool_switch(self):
        # BV-B1-4: registered, on by default, off in Stock mode, round-trips through save/load.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_path_pool"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(sw.feature_id, "BV-B1-4")
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.default_bevel, True)
        self.assertEqual(sw.panel, "overrides")

        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_path_pool, True)
        self.assertNotIn("bevel_path_pool", scene.cycles.keys())

        scene.cycles.bevel_path_pool = False
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([e["prop"] for e in report], ["bevel_path_pool"])
        self.assertEqual(report[0]["feature_id"], "BV-B1-4")
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

        with tempfile.TemporaryDirectory() as tmpdir:
            blend_path = str(Path(tmpdir) / "path_pool.blend")
            scene.cycles.bevel_mode = 'BEVEL'
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)

            bpy.ops.wm.read_factory_settings(use_empty=False)
            self.assertIs(bpy.context.scene.cycles.bevel_path_pool, True)

            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertIs(bpy.context.scene.cycles.bevel_path_pool, False)
            self.assertEqual(bpy.context.scene.cycles.bevel_mode, 'BEVEL')

            bpy.context.scene.cycles.bevel_path_pool = True
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)
            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertIs(bpy.context.scene.cycles.bevel_path_pool, True)

    def test_animated_seed_switch_listed(self):
        # BV-B5-5: per-frame noise seed, on by default in Bevel mode, off in Stock mode.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_animated_seed"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(sw.feature_id, "BV-B5-5")
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.default_bevel, True)
        self.assertEqual(sw.category, "auto")
        self.assertEqual(sw.panel, "overrides")
        self.assertIs(bpy.context.scene.cycles.use_animated_seed, False)

    def test_denoise_bump_normal_switch(self):
        # BV-B2-1: registered, on by default, off in Stock mode, round-trips through save/load.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_denoise_bump_normal"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(sw.feature_id, "BV-B2-1")
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_stock, False)
        self.assertIs(sw.default_bevel, True)
        self.assertEqual(sw.category, "auto")
        self.assertEqual(sw.panel, "overrides")

        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_denoise_bump_normal, True)
        self.assertNotIn("bevel_denoise_bump_normal", scene.cycles.keys())

        # Turned off in Bevel mode it is reported as an override; in Stock mode it is suppressed
        # (sync.cpp ignores it there).
        scene.cycles.bevel_denoise_bump_normal = False
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([e["prop"] for e in report], ["bevel_denoise_bump_normal"])
        self.assertEqual(report[0]["feature_id"], "BV-B2-1")
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

        with tempfile.TemporaryDirectory() as tmpdir:
            blend_path = str(Path(tmpdir) / "denoise_bump_normal.blend")
            scene.cycles.bevel_mode = 'BEVEL'
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)

            bpy.ops.wm.read_factory_settings(use_empty=False)
            self.assertIs(bpy.context.scene.cycles.bevel_denoise_bump_normal, True)

            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertIs(bpy.context.scene.cycles.bevel_denoise_bump_normal, False)
            self.assertEqual(bpy.context.scene.cycles.bevel_mode, 'BEVEL')

            bpy.context.scene.cycles.bevel_denoise_bump_normal = True
            bpy.ops.wm.save_as_mainfile(filepath=blend_path)
            bpy.ops.wm.open_mainfile(filepath=blend_path)
            self.assertIs(bpy.context.scene.cycles.bevel_denoise_bump_normal, True)

    def test_temporal_overlap_switch_listed(self):
        # BEVEL: BV-B5-7: temporal overlap during bake, on by default in Bevel mode,
        # off in Stock mode, in the Bevel panel; only Render Temporal Animation
        # whole-range runs use it, and only with 48 GB of system memory or more.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_temporal_overlap"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(sw.feature_id, "BV-B5-7")
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_bevel, True)
        self.assertIs(sw.default_stock, False)
        self.assertEqual(sw.panel, "bevel")
        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_temporal_overlap, True)
        self.assertNotIn("bevel_temporal_overlap", scene.cycles.keys())
        rna = scene.cycles.bl_rna.properties["bevel_temporal_overlap"]
        self.assertIs(rna.default, True)
        self.assertEqual(rna.name, "Blend During the Bake")
        self.assertIn("9 GB", rna.description)
        self.assertIn("48 GB of installed memory", rna.description)
        self.assertIn("free memory is not checked", rna.description)
        # At its default it is no override; turned off in Bevel mode it is one.
        self.assertNotIn("bevel_temporal_overlap",
                         [e["prop"] for e in bevel_engine.active_overrides_report(scene)])
        scene.cycles.bevel_temporal_overlap = False
        self.assertIn("bevel_temporal_overlap",
                      [e["prop"] for e in bevel_engine.active_overrides_report(scene)])
        scene.cycles.bevel_temporal_overlap = True

    def test_system_info_reports_memory(self):
        # BEVEL: BV-B5-7: the system info names the system memory and, under 48 GB, that Blend
        # During the Bake is skipped.
        import os
        key = "BEVEL_TEST_SYSTEM_MEMORY_GB"
        old = os.environ.get(key)
        try:
            os.environ[key] = "32"
            text = bevel_engine.build_system_info_text(bpy.context)
            self.assertIn("System Memory: 32 GB", text)
            self.assertIn("Blend During the Bake skipped: 32.0 GB system memory (< 48 GB installed)", text)
            os.environ[key] = "64"
            text = bevel_engine.build_system_info_text(bpy.context)
            self.assertIn("System Memory: 64 GB", text)
            self.assertNotIn("Blend During the Bake skipped", text)
            os.environ[key] = "0"
            text = bevel_engine.build_system_info_text(bpy.context)
            self.assertIn("System Memory: unknown", text)
            self.assertIn("Blend During the Bake skipped: system memory unknown", text)
        finally:
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old

    def test_balanced_tiles_switch_listed(self):
        # BV-B5-1: balanced tiles / untiled default-size frames, on by default in Bevel mode after
        # Balanced tiles: on by default in Bevel mode, off in Stock mode, in the overrides drawer;
        # forced off in Stock mode and the viewport by the sync code.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_balanced_tiles"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(sw.feature_id, "BV-B5-1")
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_bevel, True)
        self.assertIs(sw.default_stock, False)
        self.assertEqual(sw.category, "auto")
        self.assertEqual(sw.panel, "overrides")
        self.assertIn(sw, bevel_engine.switches_for_panel("overrides"))
        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_balanced_tiles, True)
        rna = scene.cycles.bl_rna.properties["bevel_balanced_tiles"]
        self.assertIs(rna.default, True)
        self.assertEqual(rna.type, 'BOOLEAN')
        self.assertEqual(rna.name, "Balanced Tiles")
        self.assertIn("Stock Cycles", rna.description)
        # At its default it is no override.
        self.assertNotIn("bevel_balanced_tiles",
                         [e["prop"] for e in bevel_engine.active_overrides_report(scene)])

    def test_temporal_switch_listed(self):
        # BV-B3-3: the temporal switch is registered, off in both modes, on the Bevel panel.
        matches = [sw for sw in bevel_engine.BEVEL_SWITCHES if sw.prop == "bevel_temporal"]
        self.assertEqual(len(matches), 1)
        sw = matches[0]
        self.assertEqual(sw.feature_id, "BV-B3-3")
        self.assertEqual(bevel_engine._normalize_owner_key(sw.owner), "scene")
        self.assertIs(sw.default_bevel, False)
        self.assertIs(sw.default_stock, False)
        self.assertEqual(sw.category, "auto")
        self.assertEqual(sw.panel, "bevel")
        self.assertIn(sw, bevel_engine.switches_for_panel("bevel"))
        self.assertTrue(bevel_engine.validate_registry())

        scene = bpy.context.scene
        self.assertIs(scene.cycles.bevel_temporal, False)
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        scene.cycles.bevel_temporal = True
        report = bevel_engine.active_overrides_report(scene)
        self.assertEqual([e["feature_id"] for e in report], ["BV-B3-3"])
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])

    def test_iter_owner_targets_scoped_to_scene(self):
        scene = bpy.context.scene

        orphan_world = bpy.data.worlds.new("OrphanWorld")
        orphan_mat = bpy.data.materials.new("OrphanMaterial")
        override_mat = bpy.data.materials.new("OverrideMaterial")
        orphan_light = bpy.data.lights.new("OrphanLight", type='POINT')

        scene.view_layers[0].material_override = override_mat

        world_names = {name for name, _ in bevel_engine._iter_owner_targets(scene, "world")}
        self.assertNotIn(orphan_world.name, world_names)
        if scene.world is not None:
            self.assertEqual(world_names, {scene.world.name})

        mat_names = {name for name, _ in bevel_engine._iter_owner_targets(scene, "material")}
        self.assertIn(override_mat.name, mat_names)
        self.assertNotIn(orphan_mat.name, mat_names)

        light_names = {name for name, _ in bevel_engine._iter_owner_targets(scene, "light")}
        self.assertNotIn(orphan_light.name, light_names)

    def test_active_switches_and_tooltip_hygiene(self):
        scene = bpy.context.scene
        by_prop = {
            (bevel_engine._normalize_owner_key(sw.owner), sw.prop): sw
            for sw in bevel_engine.BEVEL_SWITCHES
        }

        expected_specs = {
            "bevel_optix_upscale2x_sharpen": ("BV-SMART-UPSCALE", True, False, "auto", "bevel"),
            "bevel_shadow_direct": ("BV-SHADOW-DIRECT", True, False, "auto", "overrides"),
            "bevel_perceptual_as": ("BV-PERCEPTUAL-AS", True, False, "auto", "overrides"),
            "bevel_turbo_transport": ("BV-TURBO-TRANSPORT", False, False, "opt_in", "overrides"),
            "bevel_fast_volume_indirect": ("BV-FAST-VOLUME-INDIRECT", False, False, "opt_in", "overrides"),
            "bevel_lt03_glass_shadows": ("BV-LT03", False, False, "opt_in", "overrides"),
        }
        for prop, (fid, def_b, def_s, cat, panel) in expected_specs.items():
            self.assertIn(("scene", prop), by_prop, f"Missing switch {prop}")
            sw = by_prop[("scene", prop)]
            self.assertEqual((sw.feature_id, sw.category, sw.panel), (fid, cat, panel), prop)
            if isinstance(def_b, float):
                self.assertAlmostEqual(sw.default_bevel, def_b, places=6, msg=prop)
                self.assertAlmostEqual(sw.default_stock, def_s, places=6, msg=prop)
            else:
                self.assertEqual(sw.default_bevel, def_b, prop)
                self.assertEqual(sw.default_stock, def_s, prop)
            self.assertIn(sw, bevel_engine.switches_for_panel(panel), prop)

        self.assertNotIn(
            by_prop[("scene", "bevel_optix_upscale2x_sharpen")],
            bevel_engine.switches_for_category("turbo"),
        )

        # Legacy no-op / superseded properties stay hidden and free of internal codename leaks.
        rna_props = scene.cycles.bl_rna.properties
        opaque_rna = rna_props["bevel_optix_opaque"]
        self.assertTrue(opaque_rna.is_hidden)
        self.assertNotIn("Phase ", opaque_rna.description)
        self.assertTrue(rna_props["bevel_optix_upscale2x"].is_hidden)

        # Smart Upscale RCAS sharpening name/description and removed RNA properties stay absent.
        sharpen_rna = rna_props["bevel_optix_upscale2x_sharpen"]
        self.assertEqual(sharpen_rna.name, "Smart Upscale RCAS Sharpening")
        self.assertIn("RCAS", sharpen_rna.description)
        self.assertIn("Ignored in Stock Cycles mode", sharpen_rna.description)
        for removed in ("bevel_photongi", "bevel_photongi_photons", "bevel_photongi_radius", "bevel_vp_reproject"):
            self.assertNotIn(removed, rna_props.keys(), f"{removed} must be removed from RNA")
            self.assertNotIn(("scene", removed), by_prop, f"{removed} must be removed from BEVEL_SWITCHES")

        bevel_node_rna = bpy.types.ShaderNodeBevel.bl_rna.properties["bevel_ray_free"]
        self.assertIn("Ignored in Stock Cycles mode", bevel_node_rna.description)

        # Overrides drawer 3-section grouping covers every overrides switch cleanly.
        from cycles import bevel_ui
        override_props = {
            sw.prop
            for sw in bevel_engine.switches_for_panel("overrides")
            if bevel_engine._normalize_owner_key(sw.owner) == "scene"
        }
        biased_group = set(bevel_ui._OVERRIDE_BIASED_PROPS)
        workflow_group = set(bevel_ui._OVERRIDE_WORKFLOW_PROPS)
        self.assertFalse(biased_group & workflow_group)
        self.assertTrue(biased_group.issubset(override_props))
        self.assertTrue(workflow_group.issubset(override_props))
        remaining_internals = override_props - biased_group - workflow_group
        self.assertGreater(len(remaining_internals), 0)
        for prop in remaining_internals:
            self.assertIs(by_prop[("scene", prop)].default_bevel, True, prop)
        for prop in ("bevel_adaptive_budget", "bevel_lt03_glass_shadows", "bevel_smart_clamp"):
            self.assertIn(prop, biased_group)
            self.assertIs(by_prop[("scene", prop)].default_bevel, False, prop)
        self.assertIn("bevel_multi_work_steal", workflow_group)
        self.assertIs(by_prop[("scene", "bevel_multi_work_steal")].default_bevel, False)

        # Updated viewport-capable switches must not falsely claim "Ignored in the viewport".
        for prop in ("bevel_adaptive_budget", "bevel_path_pool", "bevel_denoise_bump_normal"):
            self.assertNotIn("Ignored in the viewport", rna_props[prop].description, prop)

        # Artist-facing tooltip for Lookdev Override.
        desc = rna_props["bevel_lookdev_override"].description
        self.assertIn("Ignored in Stock Cycles mode", desc, "bevel_lookdev_override")
        self.assertNotIn("Karras", desc, "bevel_lookdev_override")
        self.assertNotIn("jump-table", desc, "bevel_lookdev_override")

        # Opt-in transport / look-altering switches default OFF with artist-facing tooltips.
        self.assertIs(by_prop[("scene", "bevel_turbo_transport")].non_physical, False)
        self.assertIs(by_prop[("scene", "bevel_fast_volume_indirect")].non_physical, True)
        self.assertIs(by_prop[("scene", "bevel_lt03_glass_shadows")].non_physical, True)
        for prop in (
            "bevel_turbo_transport",
            "bevel_fast_volume_indirect",
            "bevel_lt03_glass_shadows",
        ):
            self.assertIs(getattr(scene.cycles, prop), False, prop)
            desc = rna_props[prop].description
            self.assertIn("Opt-in", desc, prop)
            self.assertIn("Ignored in Stock Cycles mode", desc, prop)
            for forbidden in ("BV-", "LT03", "Phase ", "TIR"):
                self.assertNotIn(forbidden, desc, prop)

    def test_build_system_info_filters_by_compute_device_type(self):
        from types import SimpleNamespace

        fake_devices = [
            SimpleNamespace(name="GPU A", type="CUDA", use=True),
            SimpleNamespace(name="GPU A", type="OPTIX", use=True),
            SimpleNamespace(name="CPU 0", type="CPU", use=False),
        ]
        fake_prefs = SimpleNamespace(
            addons={
                bevel_engine.__package__: SimpleNamespace(
                    preferences=SimpleNamespace(
                        compute_device_type="NONE",
                        devices=fake_devices,
                    )
                )
            }
        )
        fake_ctx = SimpleNamespace(scene=bpy.context.scene, preferences=fake_prefs)
        text_none = bevel_engine.build_system_info_text(fake_ctx)
        self.assertIn("Cycles Compute Backend: NONE", text_none)
        self.assertIn("Cycles Enabled Devices: CPU", text_none)
        self.assertNotIn("GPU A (CUDA)", text_none)

        fake_prefs.addons[bevel_engine.__package__].preferences.compute_device_type = "OPTIX"
        text_optix = bevel_engine.build_system_info_text(fake_ctx)
        self.assertIn("Cycles Compute Backend: OPTIX", text_optix)
        self.assertIn("GPU A (OPTIX)", text_optix)
        self.assertNotIn("GPU A (CUDA)", text_optix)


def main():
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
