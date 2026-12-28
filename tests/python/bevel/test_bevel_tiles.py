# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-B5-1: balanced tiles, and untiled default-size frames that fit in video memory.

`bevel_balanced_tiles` splits a tiled frame into even tiles (same count per axis as stock, no thin
slivers) and, at the default tile size on CUDA/OptiX, renders untiled when the full frame fits the
shared VRAM budget. These CPU cases check the switch wiring and that the balanced split changes no
pixels: the CPU has no VRAM query, so it always takes the balanced split.

Each render runs in a child Blender (`--debug-cycles --log-level debug`) so its Cycles log can be
read: `Bevel tiles: WxH (<kind>)` from `Session::bevel_tiles_after_scene_update` and stock's
`Using tile size of (x, y)` from `TileManager::reset_scheduling` (the last one is the tile size the
frame renders with). Renders are CPU, 16 threads, factory default cube, written as multilayer EXR
with several passes into a temporary directory.

GPU case (ctest label `bevel_gpu`, run with `-- --gpu [--device OPTIX|CUDA]`; OptiX when present,
else CUDA): a 2560 x 1700 frame at tile size 2048, adaptive sampling off, that fits in VRAM. The
delayed reset schedules it as balanced tiles, `update_scene` adds the SAMPLE_COUNT pass for them,
and `bevel_tiles_after_scene_update` re-schedules it untiled. The frame must keep the pass layout
its buffers were allocated with (one `Effective scene passes` list in the log) and match the
balanced-off render at the GPU repeat floor. Before the fix the second `update_scene` dropped the
pass and the frame came out scrambled (max_abs 1.0, alpha 0.8).

    bevel -b --factory-startup --python test_bevel_tiles.py -- [-v] [--gpu] [--device OPTIX]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

RE_BEVEL_TILES = re.compile(r"Bevel tiles: (\d+)x(\d+) \((\w+)\)")
RE_TILE_SIZE = re.compile(r"Using tile size of \((\d+), (\d+)\)")
RE_SCENE_PASSES = re.compile(r"Effective scene passes:")

RES = (1000, 600)
TILE = 512
SPP = 2

OPTS = {"gpu": False, "device": None}

# GPU case: larger than one 2048 x 2048 tile, small enough to render untiled.
GPU_RES = (2560, 1700)
GPU_TILE = 2048
GPU_SPP = 16


# --------------------------------------------------------------------------------------------
# Child: runs inside the child Blender.


def child_main(job: dict) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=False)
    scene = bpy.context.scene
    r, c = scene.render, scene.cycles
    r.engine = 'CYCLES'
    r.resolution_x, r.resolution_y = job["res"]
    r.resolution_percentage = 100
    r.threads_mode = 'FIXED'
    r.threads = 16
    r.use_compositing = False
    r.use_sequencer = False
    r.use_persistent_data = False
    if job.get("border"):
        r.use_border = True
        r.border_min_x, r.border_min_y = 0.1, 0.1
        r.border_max_x, r.border_max_y = 0.9, 0.9
        r.use_crop_to_border = bool(job.get("crop"))
    scene.view_settings.view_transform = 'Standard'
    device = job.get("device")
    if device:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        if device == "AUTO":
            device = None
            for kind in ("OPTIX", "CUDA"):
                prefs.compute_device_type = kind
                prefs.get_devices()
                if any(d.type == kind for d in prefs.devices):
                    device = kind
                    break
            if device is None:
                print("B5T3_NO_GPU", flush=True)
                return
        prefs.compute_device_type = device
        prefs.get_devices()
        for d in prefs.devices:
            d.use = (d.type == device)
        if not any(d.use for d in prefs.devices):
            raise RuntimeError(f"no {device} device")
        c.device = 'GPU'
    else:
        c.device = 'CPU'
    c.samples = job["spp"]
    c.use_adaptive_sampling = bool(job.get("adaptive"))
    if job.get("adaptive"):
        c.adaptive_threshold = 0.05
        c.adaptive_min_samples = 0
    c.use_denoising = False
    c.seed = 3
    c.use_animated_seed = False
    c.use_auto_tile = True
    c.tile_size = job["tile"]
    vl = scene.view_layers[0]
    if job.get("passes", True):
        vl.use_pass_z = True
        vl.use_pass_normal = True
        vl.use_pass_diffuse_direct = True
        vl.use_pass_glossy_direct = True
        vl.use_pass_ambient_occlusion = True
    c.bevel_mode = job["mode"]
    c.bevel_balanced_tiles = bool(job["switch"])

    img = r.image_settings
    img.media_type = 'MULTI_LAYER_IMAGE'
    img.file_format = 'OPEN_EXR_MULTILAYER'
    img.color_depth = '32'
    img.exr_codec = 'ZIP'
    r.filepath = job["out"]
    print("B5T3_APPLIED " + json.dumps({"mode": c.bevel_mode, "switch": c.bevel_balanced_tiles,
                                        "device": device or "CPU"}), flush=True)
    res = bpy.ops.render.render(write_still=True, scene=scene.name)
    if 'FINISHED' not in res:
        raise RuntimeError(f"render did not finish: {res}")
    print("B5T3_DONE", flush=True)


# --------------------------------------------------------------------------------------------
# Parent.


def _isolated_env(root: Path) -> dict:
    env = dict(os.environ)
    for key, sub in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                     ("BLENDER_USER_EXTENSIONS", "extensions"),
                     ("BLENDER_USER_DATAFILES", "datafiles")):
        d = root / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    return env


def run_child(root: Path, name: str, **job) -> tuple[Path, str]:
    """Renders one frame in a child Blender. Returns the EXR and the merged log."""
    import bpy
    job.setdefault("res", list(RES))
    job.setdefault("tile", TILE)
    job.setdefault("spp", SPP)
    out = root / f"{name}.exr"
    job["out"] = str(out)
    cmd = [bpy.app.binary_path, "-b", "--factory-startup", "--offline-mode",
           "--python-exit-code", "3", "--debug-cycles", "--log-level", "debug",
           "-P", str(Path(__file__).resolve()), "--", "--child", json.dumps(job)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=_isolated_env(root), timeout=1800)
    text = proc.stdout + "\n" + proc.stderr
    if proc.returncode == 0 and "B5T3_NO_GPU" in text:
        raise unittest.SkipTest("no OptiX or CUDA device")
    if proc.returncode != 0 or "B5T3_DONE" not in text:
        raise AssertionError(f"child failed (rc={proc.returncode}) for {job}:\n{text[-4000:]}")
    if not out.exists():
        raise AssertionError(f"no output {out}:\n{text[-4000:]}")
    return out, text


def bevel_tiles(text: str) -> list[tuple[int, int, str]]:
    return [(int(w), int(h), k) for w, h, k in RE_BEVEL_TILES.findall(text)]


def last_tile_size(text: str) -> tuple[int, int]:
    found = RE_TILE_SIZE.findall(text)
    if not found:
        raise AssertionError("no 'Using tile size of' line in the log")
    return int(found[-1][0]), int(found[-1][1])


def applied_device(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("B5T3_APPLIED "):
            return json.loads(line[len("B5T3_APPLIED "):])["device"]
    raise AssertionError("no B5T3_APPLIED line in the log")


def passes(path: Path) -> dict:
    import bevel_metrics
    return bevel_metrics.read_exr_passes(path)


def max_abs(a, b) -> float:
    import numpy as np
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


class TestBevelTiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def assert_same_passes(self, a: Path, b: Path) -> None:
        pa, pb = passes(a), passes(b)
        self.assertEqual(sorted(pa), sorted(pb))
        self.assertGreater(len(pa), 4, f"expected several passes, got {sorted(pa)}")
        for name in pa:
            self.assertEqual(pa[name].shape, pb[name].shape, name)
            self.assertEqual(max_abs(pa[name], pb[name]), 0.0, f"pass {name} differs")

    def test_switch_registered_and_stock_forced_off(self):
        import bpy
        from cycles import bevel_engine
        scene = bpy.context.scene
        self.assertTrue(hasattr(scene.cycles, "bevel_balanced_tiles"))
        self.assertIs(scene.cycles.bevel_balanced_tiles, True)
        prop = scene.cycles.bl_rna.properties["bevel_balanced_tiles"]
        self.assertEqual(prop.name, "Balanced Tiles")
        self.assertIn("Stock Cycles", prop.description)
        sw = [s for s in bevel_engine.BEVEL_SWITCHES if s.prop == "bevel_balanced_tiles"]
        self.assertEqual(len(sw), 1)
        self.assertIs(sw[0].default_stock, False)
        # Stock mode with the switch on: no Bevel tile decision, stock's tile size.
        _, text = run_child(self.root, "stock_forced", mode='STOCK', switch=True)
        self.assertEqual(bevel_tiles(text), [])
        self.assertEqual(last_tile_size(text), (TILE, TILE))

    def test_balanced_matches_stock_pixels_cpu(self):
        on, text_on = run_child(self.root, "bal_on", mode='BEVEL', switch=True)
        off, text_off = run_child(self.root, "bal_off", mode='BEVEL', switch=False)
        self.assertIn((512, 384, "balanced"), bevel_tiles(text_on))
        self.assertEqual(last_tile_size(text_on), (512, 384))
        self.assertEqual(bevel_tiles(text_off), [])
        self.assertEqual(last_tile_size(text_off), (TILE, TILE))
        self.assert_same_passes(on, off)

    def test_balanced_adaptive_look_cpu(self):
        import numpy as np
        on, text_on = run_child(self.root, "ad_on", mode='BEVEL', switch=True, adaptive=True,
                                spp=16)
        off, _ = run_child(self.root, "ad_off", mode='BEVEL', switch=False, adaptive=True, spp=16)
        self.assertIn((512, 384, "balanced"), bevel_tiles(text_on))
        a, b = passes(on)["Combined"], passes(off)["Combined"]
        mean_a, mean_b = float(np.mean(a[..., :3])), float(np.mean(b[..., :3]))
        rel = abs(mean_a - mean_b) / max(abs(mean_b), 1e-12)
        print(f"\nBV-B5-1 adaptive: mean on {mean_a:.6f} off {mean_b:.6f} rel {rel:.2e} "
              f"max_abs {max_abs(a, b):.4g}")
        self.assertLess(rel, 1e-4)

    def test_border_render_matches_stock(self):
        for crop in (False, True):
            with self.subTest(crop=crop):
                # The 800 x 480 border buffer at tile 300 (render tile 384): stock 3 x 2 tiles
                # of 384, balanced 384 x 256.
                on, text_on = run_child(self.root, f"border_on_{crop}", mode='BEVEL',
                                        switch=True, border=True, crop=crop, tile=300)
                off, text_off = run_child(self.root, f"border_off_{crop}", mode='BEVEL',
                                          switch=False, border=True, crop=crop, tile=300)
                self.assertIn((384, 256, "balanced"), bevel_tiles(text_on))
                self.assertEqual(last_tile_size(text_on), (384, 256))
                self.assertEqual(last_tile_size(text_off), (384, 384))
                self.assert_same_passes(on, off)

    def test_stock_mode_ignores_switch(self):
        on, text_on = run_child(self.root, "stock_on", mode='STOCK', switch=True)
        off, text_off = run_child(self.root, "stock_off", mode='STOCK', switch=False)
        self.assertEqual(bevel_tiles(text_on), [])
        self.assertEqual(last_tile_size(text_on), (TILE, TILE))
        self.assertEqual(last_tile_size(text_off), (TILE, TILE))
        self.assert_same_passes(on, off)

    def test_engine_switch_listed(self):
        from cycles import bevel_engine
        sw = [s for s in bevel_engine.BEVEL_SWITCHES if s.prop == "bevel_balanced_tiles"]
        self.assertEqual(len(sw), 1)
        sw = sw[0]
        self.assertEqual(sw.feature_id, "BV-B5-1")
        self.assertIs(sw.default_bevel, True)
        self.assertIs(sw.default_stock, False)
        self.assertEqual(sw.category, "auto")
        self.assertEqual(sw.panel, "overrides")
        self.assertIn(sw, bevel_engine.switches_for_panel("overrides"))
        self.assertTrue(bevel_engine.validate_registry())


class TestBevelTilesGpu(unittest.TestCase):
    """GPU: a frame re-scheduled untiled after the scene update keeps its buffers' pass layout."""

    def setUp(self):
        if not OPTS["gpu"]:
            self.skipTest("GPU cases run with -- --gpu (ctest label bevel_gpu)")
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        if hasattr(self, "_tmp"):
            self._tmp.cleanup()

    def _render(self, name: str, switch: bool, device: str) -> tuple[Path, str]:
        return run_child(self.root, name, mode='BEVEL', switch=switch, device=device,
                         res=list(GPU_RES), tile=GPU_TILE, spp=GPU_SPP, adaptive=False,
                         passes=False)

    def test_untiled_after_balanced_schedule_matches_gpu(self):
        import bevel_data
        import bevel_metrics
        import numpy as np
        on, text_on = self._render("gpu_on", True, OPTS["device"] or "AUTO")
        device = applied_device(text_on)
        off, text_off = self._render("gpu_off", False, device)
        off2, _ = self._render("gpu_off2", False, device)

        a = passes(on)["Combined"]
        b = passes(off)["Combined"]
        b2 = passes(off2)["Combined"]
        self.assertEqual(a.shape, b.shape)
        floor = bevel_metrics.psnr(b, b2)
        threshold = bevel_data.scene_threshold_db(floor)
        got = bevel_metrics.psnr(a, b)
        alpha_floor = max_abs(b[..., 3], b2[..., 3])
        alpha_got = max_abs(a[..., 3], b[..., 3])
        print(f"\nBV-B5-1 GPU untiled ({device}): psnr(on, off) {got:.2f} dB, floor psnr(off, off2) "
              f"{floor:.2f} dB (threshold {threshold:.2f} dB), max_abs {max_abs(a, b):.4g}, alpha max_abs {alpha_got:.4g} "
              f"(floor {alpha_floor:.4g}), mean alpha {float(np.mean(a[..., 3])):.4f}", flush=True)
        self.assertIn((GPU_RES[0], GPU_RES[1], "untiled"), bevel_tiles(text_on),
                      f"{device}: the frame did not render untiled")
        self.assertEqual(last_tile_size(text_on), GPU_RES)
        self.assertEqual(len(RE_SCENE_PASSES.findall(text_on)), 1,
                         f"{device}: the film passes changed after the buffers were allocated")
        self.assertEqual(bevel_tiles(text_off), [])
        self.assertEqual(last_tile_size(text_off), (GPU_TILE, GPU_TILE))
        # The GPU repeat floor rule (`bevel_data.scene_threshold_db`): the measured off/off2 floor
        # minus 10 dB, capped at 74 dB. Untiled and tiled sum in a different order, so
        # they are not bit-identical even when off repeats exactly.
        self.assertGreaterEqual(got, threshold, f"{device}: below the GPU repeat floor")
        self.assertLessEqual(alpha_got, alpha_floor + 1e-4, f"{device}: alpha differs")


def main():
    if "--child" in sys.argv:
        child_main(json.loads(sys.argv[sys.argv.index("--child") + 1]))
        return
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    argv = [sys.argv[0]]
    i = 0
    while i < len(args):
        if args[i] == "--gpu":
            OPTS["gpu"] = True
        elif args[i] == "--device":
            i += 1
            OPTS["device"] = args[i]
        else:
            argv.append(args[i])
        i += 1
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
