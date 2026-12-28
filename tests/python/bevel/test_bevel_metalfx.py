# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-DN05
"""Cross-platform verification suite for Apple MetalFX Temporal Viewport Denoiser (BV-DN05).

Verifies:
1. `_cycles.with_metalfx` boolean is exposed (`False` on Windows/Linux, `True` on macOS Metal).
2. `_cycles.available_devices(...)` returns 11-element tuples with boolean `device[10]`
   (`has_metalfx`), always `False` for CPU and on non-Metal platforms.
3. `scene.cycles.preview_denoiser` enum safely excludes `'METALFX'` on non-Metal platforms while
   preserving `'AUTO'`, `'OPENIMAGEDENOISE'`, and `'OPTIX'` (when available).
4. Cycles UI helpers (`has_metalfx_gpu_devices`, `show_preview_metalfx_active`,
   `show_preview_temporal_upscaler_active`, `show_preview_denoise_active`) execute cleanly on
   real Blender contexts and simulated MetalFX/non-MetalFX contexts without errors.

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_metalfx.py
"""

from __future__ import annotations

import platform
import sys
import types
import unittest

import _cycles
import bpy
from cycles import properties as cycles_properties
from cycles import ui as cycles_ui


class TestBevelMetalFX(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.engine = 'CYCLES'

    def test_with_metalfx_flag(self):
        self.assertTrue(hasattr(_cycles, "with_metalfx"))
        self.assertIsInstance(_cycles.with_metalfx, bool)
        if platform.system() != "Darwin":
            self.assertFalse(
                _cycles.with_metalfx,
                "Non-macOS builds must report _cycles.with_metalfx == False",
            )

    def test_available_devices_tuple_has_11_items_with_metalfx_bool(self):
        for query_type in ('NONE', 'CPU', 'CUDA', 'OPTIX', 'METAL'):
            with self.subTest(query_type=query_type):
                devices = _cycles.available_devices(query_type)
                self.assertIsInstance(devices, tuple)
                for dev in devices:
                    self.assertEqual(
                        len(dev),
                        11,
                        f"Expected 11-element device tuple for {query_type}, got {len(dev)}: {dev}",
                    )
                    self.assertIsInstance(dev[10], bool)
                    if dev[1] == 'CPU' or not _cycles.with_metalfx:
                        self.assertFalse(
                            dev[10],
                            f"Expected MetalFX unsupported on {dev[1]} ({dev[0]})",
                        )

    def test_preview_denoiser_enum_cross_platform_safety(self):
        scene = bpy.context.scene
        cscene = scene.cycles
        # preview_denoiser uses a dynamic items callback (enum_preview_denoiser), so
        # bl_rna.properties['preview_denoiser'].enum_items is empty by design in Blender RNA.
        # Query the dynamic callback directly and also verify live RNA assignment rules.
        self.assertIn("preview_denoiser", cscene.bl_rna.properties)
        enum_ids = [item[0] for item in cycles_properties.enum_preview_denoiser(cscene, bpy.context)]

        self.assertIn('AUTO', enum_ids)
        cscene.preview_denoiser = 'AUTO'
        self.assertEqual(cscene.preview_denoiser, 'AUTO')
        if _cycles.with_openimagedenoise:
            self.assertIn('OPENIMAGEDENOISE', enum_ids)

        if not _cycles.with_metalfx:
            self.assertNotIn(
                'METALFX',
                enum_ids,
                "preview_denoiser must exclude 'METALFX' when compiled without Metal",
            )
            with self.assertRaises(TypeError):
                cscene.preview_denoiser = 'METALFX'

        # Ensure OptiX remains preserved if an OptiX device is present on this host.
        prefs = bpy.context.preferences.addons['cycles'].preferences
        if bool(prefs.get_devices_for_type('OPTIX')):
            self.assertIn('OPTIX', enum_ids)

    def test_ui_helpers_safe_on_real_and_mock_contexts(self):
        # 1. Real Blender context must not error and must report False on non-MetalFX hosts.
        ctx = bpy.context
        self.assertIsInstance(cycles_ui.has_metalfx_gpu_devices(ctx), bool)
        self.assertIsInstance(cycles_ui.show_preview_metalfx_active(ctx), bool)
        self.assertIsInstance(cycles_ui.show_preview_temporal_upscaler_active(ctx), bool)
        self.assertIsInstance(cycles_ui.show_preview_denoise_active(ctx), bool)
        if not _cycles.with_metalfx:
            self.assertFalse(cycles_ui.has_metalfx_gpu_devices(ctx))
            self.assertFalse(cycles_ui.show_preview_metalfx_active(ctx))

        # 2. Simulated MetalFX-capable context verifies UI gating matches DLSS semantics.
        mock_device_entry = types.SimpleNamespace(use=True)
        mock_metal_tuple = (
            "Apple M4 Max",
            "METAL",
            "METAL_Apple_M4_Max",
            False,
            True,
            True,
            False,
            True,
            True,
            False,
            True,  # index 10: DENOISER_METALFX
        )
        mock_prefs = types.SimpleNamespace(
            get_compute_device_type=lambda: 'METAL',
            get_device_list=lambda _t: (mock_metal_tuple,),
            find_existing_device_entry=lambda _d: mock_device_entry,
            has_dlss_gpu_devices=lambda: False,
            has_optixdenoiser_gpu_devices=lambda: False,
        )
        mock_addon = types.SimpleNamespace(preferences=mock_prefs)
        mock_cscene = types.SimpleNamespace(
            use_preview_denoising=True,
            preview_denoiser='METALFX',
        )
        mock_ctx = types.SimpleNamespace(
            scene=types.SimpleNamespace(cycles=mock_cscene),
            preferences=types.SimpleNamespace(addons={cycles_ui.__package__: mock_addon}),
        )

        self.assertTrue(cycles_ui.has_metalfx_gpu_devices(mock_ctx))
        self.assertTrue(cycles_ui.show_preview_metalfx_active(mock_ctx))
        self.assertTrue(cycles_ui.show_preview_temporal_upscaler_active(mock_ctx))
        self.assertTrue(cycles_ui.show_preview_denoise_active(mock_ctx))

        # Turning off preview denoising deactivates temporal upscaler gating.
        mock_cscene.use_preview_denoising = False
        self.assertFalse(cycles_ui.show_preview_metalfx_active(mock_ctx))
        self.assertFalse(cycles_ui.show_preview_temporal_upscaler_active(mock_ctx))


def main() -> None:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv += sys.argv[sys.argv.index("--") + 1 :]
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBevelMetalFX)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
