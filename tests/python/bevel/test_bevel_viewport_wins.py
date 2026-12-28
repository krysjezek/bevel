# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-VP-1: Interactive viewport quick wins verification.

Verifies in headless Blender:
1. Viewport sync flags in `intern/cycles/blender/sync.cpp`, `scene/integrator.{h,cpp}`, and
   `integrator/render_scheduler.{h,cpp}` unlock `bevel_adaptive_budget`, viewport-capped 2x
   `bevel_path_pool`, `bevel_denoise_bump_normal`, occupancy compensation, 24 FPS GPU-denoiser
   navigation target, +/-15% divider hysteresis, early-sample OIDN pacing, and time-bounded
   Sample-0 batching strictly in Bevel mode (leaving Stock Cycles 100% untouched).
2. Zero DNA/RNA regressions: all Bevel properties remain runtime RNA properties, viewport
   configuration + `.blend` round-trip reload cleanly with zero DNA/SDNA warnings.
3. Stock Cycles CPU renders remain bitwise-identical regardless of Bevel viewport toggles, and
   Bevel renders with adaptive budget enabled complete cleanly with finite output.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_bevel_temporal as tt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNC_CPP = REPO_ROOT / "intern" / "cycles" / "blender" / "sync.cpp"
INTEGRATOR_CPP = REPO_ROOT / "intern" / "cycles" / "scene" / "integrator.cpp"
SCHEDULER_CPP = REPO_ROOT / "intern" / "cycles" / "integrator" / "render_scheduler.cpp"

_DNA_WARNING_RE = re.compile(
    r"\b(SDNA|DNA struct|DNA block|unknown DNA|readfile.*error|corrupt|versioning error)\b",
    re.IGNORECASE,
)


def _new_test_scene(samples: int = 32) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=False)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = 64
    scene.render.resolution_y = 64
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 8
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = 'Standard'
    c = scene.cycles
    c.device = 'CPU'
    c.samples = samples
    c.preview_samples = 64
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.05
    c.adaptive_min_samples = 0
    c.use_preview_adaptive_sampling = True
    c.preview_adaptive_threshold = 0.05
    c.preview_adaptive_min_samples = 0
    c.use_denoising = False
    c.use_preview_denoising = True
    c.preview_denoiser = 'OPENIMAGEDENOISE'
    c.preview_denoising_use_gpu = True
    c.seed = 0
    c.use_animated_seed = False
    return scene


class TestBevelViewportWins(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="bevel_vp_wins_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_sync_and_scheduler_viewport_wiring_contract(self):
        sync_src = SYNC_CPP.read_text(encoding="utf-8")
        integrator_src = INTEGRATOR_CPP.read_text(encoding="utf-8")
        scheduler_src = SCHEDULER_CPP.read_text(encoding="utf-8")

        # 1. sync.cpp passes viewport flag (`!background`), unlocks adaptive budget, caps viewport
        #    path pool at 2x, and enables viewport OIDN bump normal strictly in Bevel mode.
        self.assertIn("integrator->set_bevel_viewport_mode(!background);", sync_src)
        self.assertIn("min(BEVEL_PATH_POOL_FACTOR, 2)", sync_src)
        self.assertIn("integrator->set_bevel_adaptive_budget(bevel_mode == 0 && !engine_preview", sync_src)
        self.assertIn("viewport_inputs.background = true;", sync_src)

        # 2. integrator.cpp lowers viewport adaptive min_samples to 14 (first filter at 16 spp)
        #    with safe clamp for low viewport sample caps (< 32).
        self.assertIn("if (bevel_viewport_mode_)", integrator_src)
        self.assertIn("if (budget == 0 || budget >= 32)", integrator_src)
        self.assertIn("min(adaptive_sampling.min_samples, 14)", integrator_src)

        # 3. render_scheduler.cpp gates viewport occupancy compensation, 24 FPS GPU-denoiser nav
        #    target, +/-15% hysteresis, early OIDN pacing, and 50 ms Sample-0 cap on bevel_mode_.
        self.assertIn("const bool allow_viewport_occupancy = bevel_mode_", scheduler_src)
        self.assertIn("kBevelViewportOccupancyTimeLimit = 0.125", scheduler_src)
        self.assertIn("return 1.0 / 24.0;", scheduler_src)
        self.assertIn("kBevelDividerHysteresis = 0.15", scheduler_src)
        self.assertIn("kBevelEarlyDenoiseMinInterval = 0.15", scheduler_src)
        self.assertIn("kBevelViewportSample0TimeCap = 0.05", scheduler_src)

    def test_viewport_properties_are_runtime_rna_and_roundtrip_clean(self):
        scene = _new_test_scene()
        c = scene.cycles

        # All Bevel switches remain runtime RNA (zero new .blend DNA).
        for prop_name in (
            "bevel_mode",
            "bevel_adaptive_budget",
            "bevel_path_pool",
            "bevel_denoise_bump_normal",
        ):
            self.assertTrue(hasattr(c, prop_name), f"Missing Cycles property {prop_name}")
            self.assertTrue(
                c.bl_rna.properties[prop_name].is_runtime,
                f"{prop_name} must remain runtime RNA (zero DNA changes)",
            )

        # Configure interactive viewport shading + Bevel flags and round-trip .blend cleanly.
        c.bevel_mode = 'BEVEL'
        c.bevel_adaptive_budget = True
        c.bevel_path_pool = True
        c.bevel_denoise_bump_normal = True
        c.preview_samples = 64
        c.use_preview_adaptive_sampling = True
        c.preview_adaptive_threshold = 0.05
        c.preview_adaptive_min_samples = 0

        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                area.spaces.active.shading.type = 'RENDERED'
                self.assertEqual(area.spaces.active.shading.type, 'RENDERED')
                break

        blend_path = self.tmp / "viewport_wins.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        bpy.ops.wm.open_mainfile(filepath=str(blend_path))

        rc = bpy.context.scene.cycles
        self.assertEqual(rc.bevel_mode, 'BEVEL')
        self.assertIs(rc.bevel_adaptive_budget, True)
        self.assertIs(rc.bevel_path_pool, True)
        self.assertIs(rc.bevel_denoise_bump_normal, True)
        self.assertEqual(rc.preview_samples, 64)
        self.assertIs(rc.use_preview_adaptive_sampling, True)

        exe = bpy.app.binary_path
        if exe:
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
                    (
                        "import bpy; "
                        "c = bpy.context.scene.cycles; "
                        "assert c.bevel_mode == 'BEVEL'; "
                        "assert c.bevel_adaptive_budget is True; "
                        "assert c.preview_samples == 64"
                    ),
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
                f"Unexpected DNA/readfile warning:\n{combined}",
            )

    def test_stock_mode_unaffected_and_bevel_adaptive_budget_renders_cleanly(self):
        # Stock mode must produce bitwise-identical output regardless of Bevel switch values.
        scene = _new_test_scene(samples=16)
        c = scene.cycles
        c.use_adaptive_sampling = False
        c.bevel_mode = 'STOCK'
        c.bevel_adaptive_budget = False
        c.bevel_path_pool = False
        c.bevel_denoise_bump_normal = False
        if hasattr(c, "bevel_bounded_vndf"):
            c.bevel_bounded_vndf = False
        stock_off = tt.render_still(scene, self.tmp / "stock_off.exr")

        c.bevel_adaptive_budget = True
        c.bevel_path_pool = True
        c.bevel_denoise_bump_normal = True
        stock_on = tt.render_still(scene, self.tmp / "stock_on.exr")
        self.assertEqual(tt.max_abs(stock_off, stock_on), 0.0)

        # Bevel mode with adaptive budget active on a 64-sample budget renders valid finite pixels.
        c.bevel_mode = 'BEVEL'
        c.samples = 64
        c.use_adaptive_sampling = True
        c.adaptive_threshold = 0.05
        c.adaptive_min_samples = 0
        c.bevel_adaptive_budget = True
        bevel_img = tt.render_still(scene, self.tmp / "bevel_adaptive.exr")
        self.assertTrue(np.all(np.isfinite(bevel_img)))
        self.assertGreater(float(bevel_img.max()), 0.0)


def main():
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
