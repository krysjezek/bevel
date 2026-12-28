# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for Bevel Phase 5.2 Scene Check operator and _cycles.bevel_nvrtc_status().

Run inside Bevel:
    bevel --background --factory-startup --python-exit-code 1 \
          --python tests/python/bevel/test_bevel_scene_check.py
"""

from __future__ import annotations

import sys
import unittest

import bpy
import _cycles
from cycles import bevel_engine


def _snapshot_scene(scene) -> dict:
    c = scene.cycles
    r = scene.render
    return {
        "bevel_mode": c.bevel_mode,
        "max_bounces": c.max_bounces,
        "diffuse_bounces": c.diffuse_bounces,
        "glossy_bounces": c.glossy_bounces,
        "transmission_bounces": c.transmission_bounces,
        "transparent_max_bounces": c.transparent_max_bounces,
        "texture_limit_render": c.texture_limit_render,
        "use_simplify": r.use_simplify,
        "use_persistent_data": r.use_persistent_data,
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "num_images": len(bpy.data.images),
        "num_objects": len(scene.objects),
    }


class TestBevelSceneCheck(unittest.TestCase):
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=False)
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        # Normalize single-frame default so clean scene tests start deterministic.
        scene.frame_start = 1
        scene.frame_end = 1
        scene.render.use_persistent_data = False
        scene.render.use_simplify = False
        scene.cycles.texture_limit_render = 'OFF'
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 8
        scene.cycles.transparent_max_bounces = 8

    def test_operator_registered_and_read_only_execute(self) -> None:
        self.assertTrue(hasattr(bpy.types, "CYCLES_OT_bevel_scene_check"))
        self.assertTrue(hasattr(bpy.ops.cycles, "bevel_scene_check"))

        scene = bpy.context.scene
        # Trigger multiple warnings to make sure execute() never auto-mutates any setting.
        scene.cycles.max_bounces = 24
        scene.cycles.transparent_max_bounces = 32
        scene.frame_start = 1
        scene.frame_end = 50
        scene.render.use_persistent_data = False

        before = _snapshot_scene(scene)
        result = bpy.ops.cycles.bevel_scene_check()
        after = _snapshot_scene(scene)

        self.assertEqual(result, {'FINISHED'})
        self.assertEqual(before, after, "Scene Check operator must be strictly read-only")

    def test_bevel_nvrtc_status_probe_zero_dll_load(self) -> None:
        self.assertTrue(hasattr(_cycles, "bevel_nvrtc_status"))
        status = _cycles.bevel_nvrtc_status()
        self.assertIsInstance(status, dict)

        expected_keys = {
            "cuda_available",
            "driver_version",
            "nvrtc_available",
            "nvrtc_version",
            "nvrtc_version_str",
            "disabled",
            "loaded",
        }
        self.assertEqual(set(status.keys()), expected_keys)
        self.assertIsInstance(status["cuda_available"], bool)
        self.assertIsInstance(status["driver_version"], int)
        self.assertIsInstance(status["nvrtc_available"], bool)
        self.assertIsInstance(status["nvrtc_version"], int)
        self.assertIsInstance(status["nvrtc_version_str"], str)
        self.assertIsInstance(status["disabled"], bool)
        self.assertIsInstance(status["loaded"], bool)

        # Lightweight probe must NEVER dynamically load NVRTC DLLs in a fresh process.
        self.assertFalse(
            status["loaded"],
            f"_cycles.bevel_nvrtc_status() must not load NVRTC DLLs: {status!r}",
        )

    def test_clean_scene_has_no_scene_warnings(self) -> None:
        scene = bpy.context.scene
        nvrtc_ok = {
            "cuda_available": True,
            "driver_version": 13020,
            "nvrtc_available": True,
            "nvrtc_version": 13040,
            "nvrtc_version_str": "13.4",
            "disabled": False,
            "loaded": False,
        }
        before = _snapshot_scene(scene)
        findings = bevel_engine.analyze_scene_check(scene, nvrtc_status=nvrtc_ok)
        self.assertEqual(before, _snapshot_scene(scene))

        ids = [f["id"] for f in findings]
        self.assertEqual(ids, ["nvrtc_status"])
        self.assertEqual(findings[0]["severity"], "OK")

    def test_check_1_oversized_textures_vs_simplify(self) -> None:
        scene = bpy.context.scene
        img_8k = bpy.data.images.new("HeroTex8K", width=8192, height=4096)
        img_10k = bpy.data.images.new("HeroTex10K", width=10240, height=4096)
        try:
            # Uncapped -> WARNING reporting both >8K and >4K textures.
            findings = bevel_engine.analyze_scene_check(
                scene,
                nvrtc_status={"cuda_available": False},
            )
            tex = [f for f in findings if f["id"] == "oversized_textures"]
            self.assertEqual(len(tex), 1, findings)
            self.assertEqual(tex[0]["severity"], "WARNING")
            self.assertIn(">8K", tex[0]["title"])
            self.assertIn(">4K", tex[0]["title"])

            # Simplify ON + Render Texture Limit <= 4096 -> warning cleared.
            scene.render.use_simplify = True
            scene.cycles.texture_limit_render = '4096'
            findings_capped = bevel_engine.analyze_scene_check(
                scene,
                nvrtc_status={"cuda_available": False},
            )
            self.assertFalse(
                any(f["id"] == "oversized_textures" for f in findings_capped),
                findings_capped,
            )

            # Simplify OFF even with texture_limit_render='2048' -> still WARNING.
            scene.render.use_simplify = False
            scene.cycles.texture_limit_render = '2048'
            findings_off = bevel_engine.analyze_scene_check(
                scene,
                nvrtc_status={"cuda_available": False},
            )
            self.assertTrue(
                any(f["id"] == "oversized_textures" for f in findings_off),
                findings_off,
            )
        finally:
            bpy.data.images.remove(img_8k)
            bpy.data.images.remove(img_10k)

    def test_check_2_excessive_bounces(self) -> None:
        scene = bpy.context.scene
        for prop, bad_val, good_val in (
            ("max_bounces", 16, 12),
            ("diffuse_bounces", 8, 6),
            ("glossy_bounces", 8, 6),
            ("transmission_bounces", 16, 12),
        ):
            setattr(scene.cycles, prop, bad_val)
            findings = bevel_engine.analyze_scene_check(
                scene,
                nvrtc_status={"cuda_available": False},
            )
            bounces = [f for f in findings if f["id"] == "excessive_bounces"]
            self.assertEqual(len(bounces), 1, f"{prop}={bad_val} should warn: {findings}")
            self.assertEqual(bounces[0]["severity"], "WARNING")

            setattr(scene.cycles, prop, good_val)
            findings_ok = bevel_engine.analyze_scene_check(
                scene,
                nvrtc_status={"cuda_available": False},
            )
            self.assertFalse(
                any(f["id"] == "excessive_bounces" for f in findings_ok),
                f"{prop}={good_val} should not warn: {findings_ok}",
            )

    def test_check_3_heavy_transparent_stacks(self) -> None:
        scene = bpy.context.scene
        scene.cycles.transparent_max_bounces = 16
        findings_ok = bevel_engine.analyze_scene_check(
            scene,
            nvrtc_status={"cuda_available": False},
        )
        self.assertFalse(any(f["id"] == "transparent_bounces" for f in findings_ok))

        scene.cycles.transparent_max_bounces = 24
        findings_warn = bevel_engine.analyze_scene_check(
            scene,
            nvrtc_status={"cuda_available": False},
        )
        trans = [f for f in findings_warn if f["id"] == "transparent_bounces"]
        self.assertEqual(len(trans), 1, findings_warn)
        self.assertEqual(trans[0]["severity"], "WARNING")
        self.assertIn("24", trans[0]["detail"])

    def test_check_4_persistent_data_on_animation(self) -> None:
        scene = bpy.context.scene
        # Multi-frame animation with Persistent Data OFF -> INFO finding.
        scene.frame_start = 1
        scene.frame_end = 120
        scene.render.use_persistent_data = False
        findings = bevel_engine.analyze_scene_check(
            scene,
            nvrtc_status={"cuda_available": False},
        )
        pd = [f for f in findings if f["id"] == "persistent_data_animation"]
        self.assertEqual(len(pd), 1, findings)
        self.assertEqual(pd[0]["severity"], "INFO")
        self.assertIn("120", pd[0]["title"])

        # Persistent Data ON -> cleared.
        scene.render.use_persistent_data = True
        findings_on = bevel_engine.analyze_scene_check(
            scene,
            nvrtc_status={"cuda_available": False},
        )
        self.assertFalse(any(f["id"] == "persistent_data_animation" for f in findings_on))

        # Single-frame render with Persistent Data OFF -> cleared.
        scene.frame_start = 10
        scene.frame_end = 10
        scene.render.use_persistent_data = False
        findings_still = bevel_engine.analyze_scene_check(
            scene,
            nvrtc_status={"cuda_available": False},
        )
        self.assertFalse(any(f["id"] == "persistent_data_animation" for f in findings_still))

    def test_check_5_all_four_nvrtc_states(self) -> None:
        scene = bpy.context.scene
        cases = (
            (
                "disabled",
                {
                    "cuda_available": True,
                    "driver_version": 13020,
                    "nvrtc_available": False,
                    "nvrtc_version": 13040,
                    "nvrtc_version_str": "13.4",
                    "disabled": True,
                    "loaded": False,
                },
                "INFO",
                "BEVEL_DISABLE_CUDA_SPEC",
            ),
            (
                "no_cuda",
                {
                    "cuda_available": False,
                    "driver_version": 0,
                    "nvrtc_available": False,
                    "nvrtc_version": 0,
                    "nvrtc_version_str": "",
                    "disabled": False,
                    "loaded": False,
                },
                "INFO",
                "CUDA",
            ),
            (
                "ready",
                {
                    "cuda_available": True,
                    "driver_version": 13020,
                    "nvrtc_available": True,
                    "nvrtc_version": 13040,
                    "nvrtc_version_str": "13.4",
                    "disabled": False,
                    "loaded": False,
                },
                "OK",
                "13.4",
            ),
            (
                "missing_nvrtc",
                {
                    "cuda_available": True,
                    "driver_version": 13020,
                    "nvrtc_available": False,
                    "nvrtc_version": 0,
                    "nvrtc_version_str": "",
                    "disabled": False,
                    "loaded": False,
                },
                "WARNING",
                "13.2",
            ),
        )
        for label, nvrtc_dict, expected_sev, expected_substr in cases:
            findings = bevel_engine.analyze_scene_check(scene, nvrtc_status=nvrtc_dict)
            nv = [f for f in findings if f["id"] == "nvrtc_status"]
            self.assertEqual(len(nv), 1, f"{label}: {findings}")
            self.assertEqual(nv[0]["severity"], expected_sev, f"{label}: {nv[0]}")
            self.assertIn(
                expected_substr,
                nv[0]["title"] + " " + nv[0]["detail"],
                f"{label}: {nv[0]}",
            )

    def test_header_dimension_parser_no_pixel_decode(self) -> None:
        import struct

        # Minimal PNG IHDR (8192x4096).
        png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 8192, 4096)
        self.assertEqual(bevel_engine._parse_image_header_dimensions(png), (8192, 4096))

        # Minimal JPEG SOI + SOF0 (6000x3000).
        jpg = b"\xff\xd8\xff\xc0" + struct.pack(">HBHH", 11, 8, 3000, 6000) + b"\x00" * 6
        self.assertEqual(bevel_engine._parse_image_header_dimensions(jpg), (6000, 3000))

        # Minimal WebP VP8X (5120x2560).
        webp = (
            b"RIFF\x00\x00\x00\x00WEBPVP8X"
            + struct.pack("<I", 10)
            + b"\x00\x00\x00\x00"
            + (5120 - 1).to_bytes(3, "little")
            + (2560 - 1).to_bytes(3, "little")
        )
        self.assertEqual(bevel_engine._parse_image_header_dimensions(webp), (5120, 2560))

        # Minimal OpenEXR dataWindow (0,0)-(4095,2047) -> 4096x2048.
        exr = (
            b"\x76\x2f\x31\x01\x02\x00\x00\x00"
            + b"dataWindow\x00box2i\x00"
            + struct.pack("<Iiiii", 16, 0, 0, 4095, 2047)
            + b"\x00"
        )
        self.assertEqual(bevel_engine._parse_image_header_dimensions(exr), (4096, 2048))

        # Unrecognized garbage returns None safely.
        self.assertIsNone(bevel_engine._parse_image_header_dimensions(b"not an image"))

    def test_bevel_presets_keep_smart_upscale_standalone(self) -> None:
        scene = bpy.context.scene
        cscene = scene.cycles
        self.assertTrue(hasattr(bpy.ops.cycles, "bevel_apply_preset"))
        self.assertEqual(bevel_engine.detect_bevel_preset(scene), "DEFAULT")

        # Enable standalone tools before toggling presets.
        cscene.bevel_smart_upscale = 'QUALITY'
        cscene.bevel_lookdev_override = 'CLAY'
        cscene.bevel_temporal = True
        self.assertEqual(bevel_engine.detect_bevel_preset(scene), "DEFAULT")

        # Apply BIASED preset.
        res = bpy.ops.cycles.bevel_apply_preset(preset='BIASED')
        self.assertEqual(res, {'FINISHED'})
        self.assertEqual(bevel_engine.detect_bevel_preset(scene), "BIASED")
        for prop, expected in bevel_engine.BEVEL_BIASED_PRESET_VALUES.items():
            self.assertEqual(getattr(cscene, prop), expected, prop)
        # Standalone tools untouched.
        self.assertEqual(cscene.bevel_smart_upscale, 'QUALITY')
        self.assertEqual(cscene.bevel_lookdev_override, 'CLAY')
        self.assertTrue(cscene.bevel_temporal)

        # Manual tweak -> CUSTOM.
        cscene.bevel_smart_clamp = False
        self.assertEqual(bevel_engine.detect_bevel_preset(scene), "CUSTOM")

        # Reset to DEFAULT preset -> biased switches off, standalone tools still untouched.
        res = bpy.ops.cycles.bevel_apply_preset(preset='DEFAULT')
        self.assertEqual(res, {'FINISHED'})
        self.assertEqual(bevel_engine.detect_bevel_preset(scene), "DEFAULT")
        for prop in bevel_engine.BEVEL_BIASED_PRESET_VALUES:
            self.assertFalse(getattr(cscene, prop), prop)
        self.assertEqual(cscene.bevel_smart_upscale, 'QUALITY')
        self.assertEqual(cscene.bevel_lookdev_override, 'CLAY')
        self.assertTrue(cscene.bevel_temporal)


def main() -> None:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1 :])
    unittest.main(argv=argv)


if __name__ == "__main__":
    main()
