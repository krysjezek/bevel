# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-B5-5: per-frame noise seed by default for final renders in Bevel mode (`bevel_animated_seed`).

Renders are CPU, 16 threads, 64 x 64, 8 spp, denoising and adaptive sampling off, in a temporary
directory. With the switch on, Bevel mode renders like Stock mode with `use_animated_seed` True;
the saved `use_animated_seed` is never changed; Stock mode, bakes and the temporal bake seed are
untouched.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import bpy
import numpy as np

import _cycles

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bevel_metrics  # noqa: E402
import test_bevel_temporal as tt  # noqa: E402

RES = 64
SPP = 8


def new_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=False)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = RES
    scene.render.resolution_y = RES
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 16
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = 'Standard'
    c = scene.cycles
    c.device = 'CPU'
    c.samples = SPP
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.seed = 0
    c.use_animated_seed = False
    return scene


class TestBevelSeed(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.scene = new_scene()
        self.n = 0

    def tearDown(self):
        self._tmp.cleanup()

    def frame(self, frame: int, mode: str, switch: bool, animated: bool = False,
              subframe: float = 0.0) -> np.ndarray:
        c = self.scene.cycles
        c.bevel_mode = mode
        c.bevel_animated_seed = switch
        if hasattr(c, "bevel_bounded_vndf"):
            c.bevel_bounded_vndf = False
        c.use_animated_seed = animated
        self.scene.frame_set(frame, subframe=subframe)
        self.n += 1
        return tt.render_still(self.scene, self.tmp / f"r{self.n}.exr")

    def test_frames_differ_when_on(self):
        a = self.frame(1, 'BEVEL', True)
        b = self.frame(2, 'BEVEL', True)
        self.assertGreater(tt.max_abs(a, b), 0.0)

    def test_equals_stock_animated_seed(self):
        for f in (1, 2):
            a = self.frame(f, 'BEVEL', True)
            b = self.frame(f, 'STOCK', False, animated=True)
            self.assertEqual(tt.max_abs(a, b), 0.0)

    def test_switch_off_fixed_seed(self):
        a = self.frame(1, 'BEVEL', False)
        b = self.frame(2, 'BEVEL', False)
        self.assertEqual(tt.max_abs(a, b), 0.0)

    def test_stock_mode_ignores_switch(self):
        a = self.frame(1, 'STOCK', True)
        b = self.frame(2, 'STOCK', True)
        self.assertEqual(tt.max_abs(a, b), 0.0)

    def test_still_uses_frame_seed(self):
        a = self.frame(5, 'BEVEL', True)
        b = self.frame(5, 'STOCK', False, animated=True)
        self.assertEqual(tt.max_abs(a, b), 0.0)
        fixed = self.frame(5, 'STOCK', False)
        self.assertGreater(tt.max_abs(a, fixed), 0.0)

    def test_subframe_seed_matches_stock(self):
        a = self.frame(5, 'BEVEL', True, subframe=0.5)
        b = self.frame(5, 'STOCK', False, animated=True, subframe=0.5)
        self.assertEqual(tt.max_abs(a, b), 0.0)

    def test_saved_checkbox_untouched(self):
        c = self.scene.cycles
        c.bevel_mode = 'BEVEL'
        c.bevel_animated_seed = True
        self.scene.frame_start = 1
        self.scene.frame_end = 2
        tt.render_animation(self.scene, self.tmp / "anim")
        self.assertIs(c.use_animated_seed, False)
        path = str(self.tmp / "saved.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        c = bpy.context.scene.cycles
        self.assertIs(c.use_animated_seed, False)
        self.assertIs(c.bevel_animated_seed, True)

    def bake_ao(self, frame: int, switch: bool) -> np.ndarray:
        scene = self.scene
        c = scene.cycles
        c.bevel_mode = 'BEVEL'
        c.bevel_animated_seed = switch
        scene.frame_set(frame)
        obj = bpy.data.objects['Cube']
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        mat = bpy.data.materials.new("bakemat")
        mat.use_nodes = True
        img = bpy.data.images.new(f"bake{self.n}", 16, 16, float_buffer=True)
        node = mat.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = img
        mat.node_tree.nodes.active = node
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        self.n += 1
        c.bake_type = 'AO'
        res = bpy.ops.object.bake(type='AO')
        self.assertIn('FINISHED', res)
        return np.array(img.pixels[:], dtype=np.float32)

    def test_bake_unaffected(self):
        a = self.bake_ao(1, True)
        b = self.bake_ao(2, True)
        self.assertGreater(float(a.max()), 0.0)
        self.assertEqual(tt.max_abs(a, b), 0.0)

    def temporal_records(self, switch: bool, name: str) -> list[np.ndarray]:
        scene = tt.dolly_scene(frames=3, res=64)
        scene.cycles.bevel_animated_seed = switch
        cache = tt.TestBevelTemporalBake.bake(self, scene, name)
        files = tt.record_files(cache)
        self.assertEqual(len(files), 3)
        return [tt.read_record(f)["pixels"]["Combined"] for f in files]

    def test_temporal_bake_seed_unchanged(self):
        _cycles.bevel_temporal_stage("NONE", "")
        on = self.temporal_records(True, "on")
        off = self.temporal_records(False, "off")
        for a, b in zip(on, off):
            self.assertEqual(tt.max_abs(a, b), 0.0)

    def test_engine_switch_listed(self):
        from cycles import bevel_engine
        sw = [s for s in bevel_engine.BEVEL_SWITCHES if s.prop == "bevel_animated_seed"]
        self.assertEqual(len(sw), 1)
        self.assertEqual(sw[0].feature_id, "BV-B5-5")


def main():
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
