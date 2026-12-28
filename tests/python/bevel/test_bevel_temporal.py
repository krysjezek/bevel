# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Block 3 temporal denoising (`scene.cycles.bevel_temporal*`).

BV-B3-3: settings, activation rules, process stage and bake seed. Renders are CPU, 16 threads,
64 x 64, 8 spp, OpenImageDenoise, in a temporary directory that is removed afterwards.

BV-B3-5: the bake stage writes one half-float record per (layer, view, frame) after the frame's
denoise, plus the manifest. Renders are the `temporal_dolly` gate scene, CPU, 16 threads,
128 x 128, 16 spp, OpenImageDenoise. The stage is set directly (the operator comes later).

BV-B3-6: the replay stage renders each frame from its records without sync or path tracing; the
STABLE blend goes into the noisy Combined slot (so a user Noisy Image pass carries it) and the stock
full-buffer output path writes the user's output. Same scene and settings as the bake tests.

BV-B3-7: Render Temporal Animation (`cycles.bevel_temporal`): requirements, cache folder, disk
guard, whole-range and chunked runs, farm stages, cleanup, the command line and the Bevel panel
rows; the dolly at 96 x 96, 16 spp, CPU.

BV-B3-9: ACCUMULATE replay: the window's noisy images are blended before the stock denoiser runs
on the centre's own albedo / normal; records carry Denoising Backward Motion .z (`bevel_back_z`).

BV-B3-10: BOTH: one fused replay. Each output frame is the STABLE blend of the accumulated and
denoised views of the frames around it, made in memory (no intermediate records); the bake halo is
R, a farm replay needs 2R baked frames around each frame.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import bpy
import numpy as np

import _cycles
from cycles import bevel_engine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bevel_metrics  # noqa: E402
import bevel_gate_scenes  # noqa: E402

RES = 64
SPP = 8
THREADS = 16
HINT = bevel_engine.TEMPORAL_RENDER_HINT
CACHE_DIR_NAME = ".bevel_temporal"


def new_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=False)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = RES
    scene.render.resolution_y = RES
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = THREADS
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = 'Standard'
    scene.frame_start = 1
    scene.frame_end = 3
    scene.frame_step = 1

    c = scene.cycles
    # The factory default is BOTH (BV-B3-10); these scenes are STABLE unless a test says otherwise.
    c.bevel_temporal_mode = 'STABLE'
    c.device = 'CPU'
    c.samples = SPP
    c.use_adaptive_sampling = False
    c.seed = 0
    c.use_animated_seed = False
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    scene.view_layers[0].cycles.use_denoising = True
    return scene


def set_exr(scene):
    img = scene.render.image_settings
    img.media_type = 'MULTI_LAYER_IMAGE'
    img.file_format = 'OPEN_EXR_MULTILAYER'
    img.color_depth = '32'
    img.exr_codec = 'ZIP'


def set_png(scene):
    img = scene.render.image_settings
    img.media_type = 'IMAGE'
    img.file_format = 'PNG'
    img.color_mode = 'RGBA'
    img.color_depth = '8'


def render_still(scene, out_path: Path) -> np.ndarray:
    set_exr(scene)
    res = bpy.ops.render.render(write_still=False, scene=scene.name)
    if 'FINISHED' not in res:
        raise RuntimeError(f"render did not finish: {res}")
    bpy.data.images['Render Result'].save_render(str(out_path), scene=scene)
    return bevel_metrics.read_exr_passes(out_path)["Combined"]


def render_animation(scene, out_dir: Path, fmt: str = 'EXR') -> tuple[list[Path], str]:
    """Ctrl+F12 equivalent. Returns the frame files and the captured Python stdout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (set_exr if fmt == 'EXR' else set_png)(scene)
    scene.render.filepath = str(out_dir / "f_")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = bpy.ops.render.render(animation=True, scene=scene.name)
    if 'FINISHED' not in res:
        raise RuntimeError(f"animation render did not finish: {res}")
    ext = ".exr" if fmt == 'EXR' else ".png"
    files = [out_dir / f"f_{f:04d}{ext}" for f in range(scene.frame_start, scene.frame_end + 1)]
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f)
    return files, buf.getvalue()


def combined(path: Path) -> np.ndarray:
    return bevel_metrics.read_exr_passes(path)["Combined"]


def png_pixels(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        return np.array(img.pixels[:], dtype=np.float32)
    finally:
        bpy.data.images.remove(img)


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def hint_count(text: str) -> int:
    return sum(1 for line in text.splitlines() if HINT in line)


def cache_dirs(root: Path) -> list[Path]:
    return [p for p in root.rglob(CACHE_DIR_NAME)]


def default_cache(out: Path, blend: str = "untitled", scene: str = "Scene") -> Path:
    """BV-B3-7: the default cache folder of a run whose output goes to `out`: one folder per
    (.blend file stem, scene) inside `<out>/.bevel_temporal`."""
    return out / CACHE_DIR_NAME / f"{blend}_{scene}"


def manifest_frames(cache: Path) -> dict:
    """Union of the frame statuses of the cache's manifests (a frame is complete when any of them
    says so), as the replay reads them."""
    frames = {}
    for path in sorted(cache.glob("manifest*.json")):
        for frame, status in json.loads(path.read_text(encoding="utf-8"))["frames"].items():
            if status == "complete" or frame not in frames:
                frames[frame] = status
    return frames


def set_run_finished(cache: Path, finished: bool, name: str = "manifest.json") -> None:
    """BV-B3-7: sets the run marker of a manifest (simulates a run that did not finish)."""
    path = cache / name
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["run"]["finished"] = finished
    path.write_text(json.dumps(manifest), encoding="utf-8")


def run_marker(cache: Path, name: str = "manifest.json") -> dict:
    return json.loads((cache / name).read_text(encoding="utf-8"))["run"]


class TestBevelTemporal(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        _cycles.bevel_temporal_stage("NONE", "")

    def tearDown(self):
        _cycles.bevel_temporal_stage("NONE", "")
        self._tmp.cleanup()

    # -- settings ---------------------------------------------------------------------------------

    def test_default_mode_both_and_stable_roundtrip(self):
        """BV-B3-10: a fresh scene's mode is BOTH; a file saved with STABLE reloads as STABLE."""
        bpy.ops.wm.read_factory_settings(use_empty=False)
        self.assertEqual(bpy.context.scene.cycles.bevel_temporal_mode, 'BOTH')
        items = {i.identifier: i.value for i in
                 bpy.context.scene.cycles.bl_rna.properties["bevel_temporal_mode"].enum_items}
        self.assertEqual(items, {'STABLE': 0, 'ACCUMULATE': 1, 'BOTH': 2})
        bpy.context.scene.cycles.bevel_temporal_mode = 'STABLE'
        blend = str(self.tmp / "stable_mode.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        bpy.ops.wm.read_factory_settings(use_empty=False)
        self.assertEqual(bpy.context.scene.cycles.bevel_temporal_mode, 'BOTH')
        bpy.ops.wm.open_mainfile(filepath=blend)
        self.assertEqual(bpy.context.scene.cycles.bevel_temporal_mode, 'STABLE')

    def test_temporal_props(self):
        scene = new_scene()
        scene.cycles.property_unset("bevel_temporal_mode")  # new_scene pins STABLE; back to the default
        props = scene.cycles.bl_rna.properties
        expected = {
            "bevel_temporal": ('BOOLEAN', False),
            "bevel_temporal_mode": ('ENUM', 'BOTH'),
            "bevel_temporal_radius": ('INT', 3),
            "bevel_temporal_cache_dir": ('STRING', ""),
            "bevel_temporal_chunk": ('INT', 0),
            "bevel_temporal_keep_cache": ('BOOLEAN', False),
        }
        for name, (ptype, default) in expected.items():
            self.assertIn(name, props.keys(), name)
            self.assertEqual(props[name].type, ptype, name)
            self.assertEqual(props[name].default, default, name)
            self.assertEqual(getattr(scene.cycles, name), default, name)
            self.assertNotIn(name, scene.cycles.keys(), name)
        self.assertEqual(props["bevel_temporal"].name, "Temporal Denoising (Animation)")
        self.assertEqual([i.identifier for i in props["bevel_temporal_mode"].enum_items],
                         ['STABLE', 'ACCUMULATE', 'BOTH'])
        self.assertEqual((props["bevel_temporal_radius"].hard_min,
                          props["bevel_temporal_radius"].hard_max), (0, 4))
        self.assertEqual((props["bevel_temporal_chunk"].hard_min,
                          props["bevel_temporal_chunk"].hard_max), (0, 64))
        self.assertEqual(props["bevel_temporal_cache_dir"].subtype, 'DIR_PATH')
        # The stage is process state, never an RNA property.
        self.assertEqual([p.identifier for p in props if "stage" in p.identifier], [])

        # Off in Stock mode: the switch's Stock default is off and Stock mode reports nothing.
        sw = [s for s in bevel_engine.BEVEL_SWITCHES if s.prop == "bevel_temporal"]
        self.assertEqual(len(sw), 1)
        self.assertIs(sw[0].default_stock, False)
        scene.cycles.bevel_temporal = True
        self.assertEqual([e["prop"] for e in bevel_engine.active_overrides_report(scene)],
                         ["bevel_temporal"])
        scene.cycles.bevel_mode = 'STOCK'
        self.assertEqual(bevel_engine.active_overrides_report(scene), [])
        scene.cycles.bevel_mode = 'BEVEL'

        values = {
            "bevel_temporal": True,
            "bevel_temporal_mode": 'ACCUMULATE',
            "bevel_temporal_radius": 2,
            "bevel_temporal_cache_dir": "//cache/",
            "bevel_temporal_chunk": 8,
            "bevel_temporal_keep_cache": True,
        }
        for name, value in values.items():
            setattr(scene.cycles, name, value)
        scene.cycles.bevel_temporal_radius = 9
        self.assertEqual(scene.cycles.bevel_temporal_radius, 4)
        scene.cycles.bevel_temporal_radius = 2

        blend = str(self.tmp / "temporal_props.blend")
        _cycles.bevel_temporal_stage("BAKE", str(self.tmp / "manifest.json"))
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        _cycles.bevel_temporal_stage("NONE", "")

        bpy.ops.wm.read_factory_settings(use_empty=False)
        self.assertIs(bpy.context.scene.cycles.bevel_temporal, False)
        bpy.ops.wm.open_mainfile(filepath=blend)
        cs = bpy.context.scene.cycles
        for name, value in values.items():
            self.assertEqual(getattr(cs, name), value, name)
        # The stage set while saving is not in the file and loading does not change it.
        self.assertEqual([k for k in cs.keys() if "stage" in k], [])
        self.assertEqual(_cycles.bevel_temporal_status()["stage"], "NONE")

    def test_stage_api(self):
        status = _cycles.bevel_temporal_status()
        self.assertEqual(status["stage"], "NONE")
        self.assertEqual(status["manifest"], "")
        for key in ("has_last_render", "last_active", "last_stage", "last_reason"):
            self.assertIn(key, status)
        _cycles.bevel_temporal_stage("REPLAY", "m.json")
        status = _cycles.bevel_temporal_status()
        self.assertEqual((status["stage"], status["manifest"]), ("REPLAY", "m.json"))
        with self.assertRaises(ValueError):
            _cycles.bevel_temporal_stage("bake", "")
        with self.assertRaises(TypeError):
            _cycles.bevel_temporal_stage("BAKE")
        self.assertEqual(_cycles.bevel_temporal_status()["stage"], "REPLAY")

    # -- everything outside the temporal operator stays stock ------------------------------------

    def test_still_unaffected(self):
        scene = new_scene()
        scene.render.filepath = str(self.tmp / "out" / "still_")
        off = render_still(scene, self.tmp / "off.exr")
        scene.cycles.bevel_temporal = True
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            on = render_still(scene, self.tmp / "on.exr")
        self.assertEqual(max_abs(on, off), 0.0)
        self.assertEqual(hint_count(buf.getvalue()), 0)
        self.assertEqual(cache_dirs(self.tmp), [])
        status = _cycles.bevel_temporal_status()
        self.assertFalse(status["last_active"])
        self.assertEqual(status["last_reason"], "not an animation render")

    def test_ctrl_f12_unaffected(self):
        scene = new_scene()
        off, out_off = render_animation(scene, self.tmp / "off", fmt='PNG')
        scene.cycles.bevel_temporal = True
        on, out_on = render_animation(scene, self.tmp / "on", fmt='PNG')
        self.assertEqual(len(on), 3)
        for a, b in zip(on, off):
            self.assertTrue(np.array_equal(png_pixels(a), png_pixels(b)), a.name)
        self.assertEqual(HINT, "Bevel temporal is on: use Render Temporal Animation")
        self.assertEqual(hint_count(out_off), 0)
        self.assertEqual(hint_count(out_on), 1, out_on)
        self.assertEqual(cache_dirs(self.tmp), [])
        status = _cycles.bevel_temporal_status()
        self.assertFalse(status["last_active"])
        self.assertEqual(status["last_reason"], "no temporal stage")

    def test_stock_mode_ignores(self):
        scene = new_scene()
        scene.frame_end = 2
        scene.cycles.bevel_mode = 'STOCK'
        scene.cycles.bevel_temporal = True
        ref, _ = render_animation(scene, self.tmp / "none")
        _cycles.bevel_temporal_stage("BAKE", str(self.tmp / "bake" / "manifest.json"))
        baked, out = render_animation(scene, self.tmp / "bake")
        status = _cycles.bevel_temporal_status()
        _cycles.bevel_temporal_stage("NONE", "")
        for a, b in zip(baked, ref):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)
        self.assertFalse(status["last_active"])
        self.assertEqual(status["last_reason"], "stock mode")
        self.assertEqual(hint_count(out), 0)
        self.assertEqual(cache_dirs(self.tmp), [])
        self.assertFalse((self.tmp / "bake" / "manifest.json").exists())

    def test_bake_seed_hashed(self):
        scene = new_scene()
        scene.frame_end = 2
        scene.cycles.use_animated_seed = False
        _cycles.bevel_temporal_stage("BAKE", str(self.tmp / "manifest.json"))
        baked, _ = render_animation(scene, self.tmp / "bake")
        status = _cycles.bevel_temporal_status()
        _cycles.bevel_temporal_stage("NONE", "")
        self.assertTrue(status["last_active"], status)
        self.assertEqual(status["last_stage"], "BAKE")

        b1, b2 = combined(baked[0]), combined(baked[1])
        self.assertGreater(max_abs(b1, b2), 0.0, "bake frames must use per-frame seeds")

        scene.cycles.use_animated_seed = True
        stock, _ = render_animation(scene, self.tmp / "stock")
        for a, b in zip(baked, stock):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)

        # Without the stage the static scene renders identical frames (the Bevel per-frame seed,
        # BV-B5-5, is off here: it would make them differ).
        scene.cycles.use_animated_seed = False
        scene.cycles.bevel_animated_seed = False
        plain, _ = render_animation(scene, self.tmp / "plain")
        self.assertEqual(max_abs(combined(plain[0]), combined(plain[1])), 0.0)


# -- BV-B3-5 bake stage ---------------------------------------------------------------------------

BAKE_RES = 128
BAKE_SPP = 16
BAKE_FRAMES = 6
# Pass names the bake adds (Cycles-only) and the light passes it uses only for the share.
BAKE_RECORD_PASSES = ("Combined", "Noisy Image", "Vector", "Depth", "Denoising Albedo",
                      "Denoising Normal", "Denoising Depth")
SHARE_ONLY_PASSES = ("Glossy Direct", "Glossy Indirect", "Glossy Color", "Transmission Direct",
                     "Transmission Indirect", "Transmission Color")
# Passes the bake adds only for part 1 of the record (dropped from part 0).
PART1_ONLY_PASSES = SHARE_ONLY_PASSES + ("Denoising Backward Motion",)
# Part 1 channels of a record (OpenEXR stores them sorted by name): the reflective share and
# (BV-B3-9) Backward Motion .z.
PART1_CHANNELS = ["bevel_back_z", "bevel_share"]
# Half precision of a record value (relative, round to nearest) plus a floor for tiny values.
HALF_REL = 2.0 ** -11
HALF_FLOOR = 1e-6


def dolly_scene(frames: int = BAKE_FRAMES, res: int = BAKE_RES) -> bpy.types.Scene:
    scene = bevel_gate_scenes.build_temporal_dolly(res, res, BAKE_SPP)
    scene.frame_start = 1
    scene.frame_end = frames
    scene.frame_step = 1
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = THREADS
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = 'Standard'
    c = scene.cycles
    c.bevel_temporal_mode = 'STABLE'  # the factory default is BOTH (BV-B3-10)
    c.device = 'CPU'
    c.samples = BAKE_SPP
    c.use_adaptive_sampling = False
    c.seed = 0
    c.use_animated_seed = False
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    c.use_auto_tile = False
    scene.view_layers[0].cycles.use_denoising = True
    return scene


def read_record(path: Path) -> dict:
    """Record parts as {"spec", "names", "formats", "pixels" (top row first, as stored is bottom
    row first), "share" (all part 1 channels, HxWxN), "part1" (part 1 by channel name: HxW)};
    pixels by pass name: {name: HxWxN float32}."""
    oiio = bevel_metrics.oiio
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise ValueError(f"cannot open {path}: {oiio.geterror()}")
    try:
        spec = inp.spec()
        names = list(spec.channelnames)
        formats = [str(f) for f in spec.channelformats] or [str(spec.format)] * len(names)
        attrs = {k: spec.getattribute(k) for k in (
            "bevel.temporal.frame", "bevel.temporal.layer", "bevel.temporal.view",
            "bevel.temporal.camera", "bevel.temporal.settings_hash", "bevel.temporal.complete",
            "bevel.temporal.samples")}
        data = np.asarray(inp.read_image("float"), dtype=np.float32)
        parts = [{"names": names, "formats": formats}]
        share = None
        if inp.seek_subimage(1, 0):
            s1 = inp.spec()
            parts.append({"names": list(s1.channelnames),
                          "formats": [str(f) for f in s1.channelformats] or
                          [str(s1.format)] * s1.nchannels})
            share = np.asarray(inp.read_image("float"), dtype=np.float32)[::-1]
    finally:
        inp.close()
    data = data[::-1]  # bottom row first on disk -> top row first
    # Keyed by pass name; unnamed (automatic) passes by "#<pass index>".
    passes: dict[str, list[np.ndarray]] = {}
    for i, full in enumerate(names):
        pass_name = full[8:].rsplit(".", 1)[0] or f"#{int(full[:8])}"
        passes.setdefault(pass_name, []).append(data[..., i])
    pixels = {k: np.stack(v, axis=-1) for k, v in passes.items()}
    part1 = {}
    if share is not None:
        part1 = {n: share[..., i] for i, n in enumerate(parts[1]["names"])}
    return {"attrs": attrs, "parts": parts, "pixels": pixels, "share": share, "part1": part1}


def record_files(cache: Path) -> list[Path]:
    return sorted(p for p in cache.glob("*.exr"))


def record_bytes_per_pixel(path: Path) -> int:
    oiio = bevel_metrics.oiio
    inp = oiio.ImageInput.open(str(path))
    total = 0
    try:
        sub = 0
        while sub == 0 or inp.seek_subimage(sub, 0):
            spec = inp.spec()
            fmts = list(spec.channelformats) or [spec.format] * spec.nchannels
            total += sum(f.size() for f in fmts)
            sub += 1
    finally:
        inp.close()
    return total


def within_half(a: np.ndarray, b: np.ndarray, floor: float = HALF_FLOOR) -> float:
    """Largest |a - b| in units of half precision of b (<= 1 passes)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    tol = HALF_REL * np.abs(b) + floor
    return float(np.max(np.abs(a - b) / tol))


# A cancel during sampling, run in a child Blender: a process can raise the render break by SIGINT
# only once (a second SIGINT ends it).
CANCEL_SPP = 512
CANCEL_GUARD_LOG = "not recorded, its render was cancelled or failed"


def cancel_bake_child(cache: Path, tiled: bool, cancel: bool = True) -> int:
    """Bakes frames 1..4 and (when `cancel`) raises the render break during frame 3's path
    tracing."""
    scene = dolly_scene(4)
    scene.cycles.samples = CANCEL_SPP
    if tiled:
        scene.cycles.use_auto_tile = True
        scene.cycles.tile_size = 64
    raised = []

    def cancel_in_sampling(stats, *_):
        if (cancel and bpy.context.scene.frame_current == 3 and not raised
                and isinstance(stats, str)
                and "Sample " in stats):
            raised.append(stats)
            print("cancel raised at:", stats, flush=True)
            signal.raise_signal(signal.SIGINT)

    bpy.app.handlers.render_stats.append(cancel_in_sampling)
    set_png(scene)
    scene.render.filepath = str(cache / "_preview" / "p_")
    _cycles.bevel_temporal_stage("BAKE", str(cache / "manifest.json"))
    try:
        res = bpy.ops.render.render(animation=True, scene=scene.name)
    finally:
        _cycles.bevel_temporal_stage("NONE", "")
    print("cancel child result:", res, "raised:", bool(raised), flush=True)
    if not cancel:
        return 0 if 'FINISHED' in res else 1
    return 0 if raised and 'CANCELLED' in res else 1


class TestBevelTemporalBake(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        _cycles.bevel_temporal_stage("NONE", "")

    def tearDown(self):
        _cycles.bevel_temporal_stage("NONE", "")
        self._tmp.cleanup()

    def bake(self, scene, name: str = "cache") -> Path:
        """Runs the bake stage over the scene range; returns the cache folder."""
        cache = self.tmp / name
        cache.mkdir(parents=True, exist_ok=True)
        set_png(scene)
        scene.render.filepath = str(cache / "_preview" / "p_")
        _cycles.bevel_temporal_stage("BAKE", str(cache / "manifest.json"))
        try:
            res = bpy.ops.render.render(animation=True, scene=scene.name)
        finally:
            _cycles.bevel_temporal_stage("NONE", "")
        self.last_result = res
        return cache

    def stock_render(self, scene, name: str) -> list[Path]:
        """Stock per-frame render with the animated seed (the bake's seed), multilayer EXR."""
        scene.cycles.use_animated_seed = True
        try:
            files, _ = render_animation(scene, self.tmp / name)
        finally:
            scene.cycles.use_animated_seed = False
        return files

    def test_bake_writes_records(self):
        scene = dolly_scene()
        cache = self.bake(scene)
        files = record_files(cache)
        self.assertEqual([f.name for f in files],
                         [f"ViewLayer..{i:06d}.exr" for i in range(1, BAKE_FRAMES + 1)])
        self.assertEqual(list(cache.glob("*.tmp.exr")), [])

        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        status = manifest.get("frames", {})
        self.assertEqual({str(k): v for k, v in status.items()},
                         {str(i): "complete" for i in range(1, BAKE_FRAMES + 1)}, manifest)
        self.assertEqual((manifest["frame_start"], manifest["frame_end"]), (1, BAKE_FRAMES))
        self.assertEqual(len(manifest["settings_hash"]), 32)

        hashes = set()
        for i, f in enumerate(files, start=1):
            rec = read_record(f)
            a = rec["attrs"]
            self.assertEqual(a["bevel.temporal.frame"], i)
            self.assertEqual(a["bevel.temporal.layer"], "ViewLayer")
            self.assertIn(a["bevel.temporal.view"], ("", None))  # an empty string is not stored
            self.assertEqual(a["bevel.temporal.camera"], "Camera|Camera")
            self.assertEqual(a["bevel.temporal.complete"], 1)
            self.assertEqual(a["bevel.temporal.samples"], BAKE_SPP)
            hashes.add(a["bevel.temporal.settings_hash"])

            # Part 0: the stock full-buffer layout (8-digit pass index + name + component).
            names = rec["parts"][0]["names"]
            order = []
            for n in names:
                self.assertRegex(n, r"^\d{8}.*\.[RGBA]$")
                idx = int(n[:8])
                if not order or order[-1] != idx:
                    order.append(idx)
            self.assertEqual(order, list(range(len(order))))
            for p in BAKE_RECORD_PASSES:
                self.assertIn(p, rec["pixels"], (p, sorted(rec["pixels"])))
            for p in PART1_ONLY_PASSES:
                self.assertNotIn(p, rec["pixels"])
            # Part 1: the reflective share and Backward Motion .z.
            self.assertEqual(len(rec["parts"]), 2)
            self.assertEqual(rec["parts"][1]["names"], PART1_CHANNELS)
            self.assertEqual(rec["parts"][1]["formats"], ["half", "half"])
            share = rec["part1"]["bevel_share"]
            self.assertTrue(np.all(np.isfinite(share)))
            self.assertGreaterEqual(float(share.min()), 0.0)
            self.assertLessEqual(float(share.max()), 1.0)
            self.assertGreater(float(share.max()), 0.0, "the glossy floor has a share")
            back_z = rec["part1"]["bevel_back_z"]
            self.assertTrue(np.all(np.isfinite(back_z)))
            if i > 1:
                # The camera pushes in: the previous frame saw the wall from farther away.
                self.assertGreater(float(np.median(back_z)), 0.0)
        self.assertEqual(len(hashes), 1)
        self.assertEqual(len(hashes.pop()), 32)
        # The bake wrote no user frames outside its preview folder.
        self.assertEqual(len(list((cache / "_preview").glob("p_*.png"))), BAKE_FRAMES)

    def test_bake_record_matches_render(self):
        frames = 3
        scene = dolly_scene(frames)
        scene.view_layers[0].cycles.denoising_store_passes = True  # stock "Noisy Image"
        # Stock "Denoising Backward Motion", whose .z the record keeps as `bevel_back_z`.
        scene.view_layers[0].cycles.denoising_store_motion_passes = True
        stock = self.stock_render(scene, "stock")
        cache = self.bake(scene)
        files = record_files(cache)
        self.assertEqual(len(files), frames)
        for f, s in zip(files, stock):
            rec = read_record(f)
            ref = bevel_metrics.read_exr_passes(s)
            denoised = rec["pixels"]["Combined"][..., :3] / BAKE_SPP
            noisy = rec["pixels"]["Noisy Image"][..., :3] / BAKE_SPP
            self.assertLessEqual(within_half(denoised, ref["Combined"][..., :3]), 1.0, f.name)
            self.assertLessEqual(within_half(noisy, ref["Noisy Image"][..., :3]), 1.0, f.name)
            back_z = ref["Denoising Backward Motion"][..., 2]
            self.assertGreater(float(np.max(np.abs(back_z))), 0.0, f.name)
            self.assertLessEqual(within_half(rec["part1"]["bevel_back_z"], back_z), 1.0, f.name)
            # The two slots differ: the record holds the frame after its denoise.
            self.assertGreater(max_abs(denoised, noisy), 1e-3)

    def test_bake_tiled_frame_equals_untiled(self):
        frames = 2
        scene = dolly_scene(frames)
        untiled = record_files(self.bake(scene, "untiled"))
        scene.cycles.use_auto_tile = True
        scene.cycles.tile_size = 64
        tiled = record_files(self.bake(scene, "tiled"))
        self.assertEqual(len(untiled), frames)
        self.assertEqual(len(tiled), frames)
        for a_path, b_path in zip(tiled, untiled):
            a, b = read_record(a_path), read_record(b_path)
            self.assertEqual(a["attrs"]["bevel.temporal.samples"],
                             b["attrs"]["bevel.temporal.samples"])
            # Tiled frames add the sample count pass (proof the frame came back from disk); every
            # untiled pass is in the tiled record.
            self.assertEqual(len(a["parts"][0]["names"]), len(b["parts"][0]["names"]) + 1)
            # Unnamed passes are matched by content, since the extra pass shifts their indices.
            unnamed_a = [p for n, p in a["pixels"].items() if n.startswith("#")]
            for name, pix in b["pixels"].items():
                if name.startswith("#"):
                    self.assertTrue(any(p.shape == pix.shape and within_half(p, pix) <= 1.0
                                        for p in unnamed_a), (a_path.name, name))
                    continue
                self.assertIn(name, a["pixels"])
                self.assertLessEqual(within_half(a["pixels"][name], pix), 1.0, (a_path.name, name))
            self.assertLessEqual(within_half(a["share"], b["share"]), 1.0, a_path.name)

    def run_child(self, cache: Path, tiled: bool, cancel: bool) -> str:
        cmd = [bpy.app.binary_path, "--background", "--factory-startup", "--threads",
               str(THREADS), "--debug-cycles", "--python", str(Path(__file__).resolve()), "--",
               "--cancel-bake", str(cache), "1" if tiled else "0", "1" if cancel else "0"]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              timeout=600)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-3000:])
        return out

    def cancel_in_child(self, tiled: bool):
        cache = self.tmp / ("tiled" if tiled else "untiled")
        cache.mkdir(parents=True)
        out = self.run_child(cache, tiled, cancel=True)
        self.assertIn("cancel raised at:", out)
        # The stock render still writes frame 3's partial result; the bake's guard drops it.
        self.assertIn(CANCEL_GUARD_LOG, out, out[-3000:])
        self.assertEqual([f.name for f in record_files(cache)],
                         ["ViewLayer..000001.exr", "ViewLayer..000002.exr"])
        self.assertEqual([p.name for p in cache.glob("*.tmp*")], [])
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        # Frame 3 was entered (marked incomplete) but never recorded.
        self.assertEqual(manifest["frames"],
                         {"1": "complete", "2": "complete", "3": "incomplete"})

    def test_cancel_during_sampling_untiled(self):
        self.cancel_in_child(tiled=False)

    def test_cancel_during_sampling_tiled(self):
        self.cancel_in_child(tiled=True)

    def test_cancelled_rebake_is_not_complete(self):
        """A same-settings re-bake cancelled in frame 3 leaves frame 3 without a record and not
        complete, although the first bake had completed it."""
        cache = self.tmp / "cache"
        cache.mkdir(parents=True)
        self.run_child(cache, tiled=False, cancel=False)
        first = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(first["frames"], {str(i): "complete" for i in range(1, 5)})
        self.assertEqual(len(record_files(cache)), 4)

        out = self.run_child(cache, tiled=False, cancel=True)
        self.assertIn(CANCEL_GUARD_LOG, out, out[-3000:])
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["settings_hash"], first["settings_hash"])
        self.assertEqual(manifest["frames"],
                         {"1": "complete", "2": "complete", "3": "incomplete", "4": "complete"})
        self.assertEqual([f.name for f in record_files(cache)],
                         ["ViewLayer..000001.exr", "ViewLayer..000002.exr",
                          "ViewLayer..000004.exr"])

    def test_bake_frame_complete_needs_every_layer(self):
        frames = 2
        scene = dolly_scene(frames)
        second = scene.view_layers.new("Second")
        second.cycles.use_denoising = True
        cache = self.bake(scene, "both")
        self.assertEqual([f.name for f in record_files(cache)],
                         ["Second..000001.exr", "Second..000002.exr",
                          "ViewLayer..000001.exr", "ViewLayer..000002.exr"])
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["frames"], {"1": "complete", "2": "complete"})

        # The second layer cannot bake (denoising off): its records are missing, so no frame is
        # complete although the first layer's records are written.
        second.cycles.use_denoising = False
        cache = self.bake(scene, "one")
        self.assertEqual([f.name for f in record_files(cache)],
                         ["ViewLayer..000001.exr", "ViewLayer..000002.exr"])
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["frames"], {"1": "incomplete", "2": "incomplete"})

        # Re-baking into a cache holding complete frames: entering a frame removes its old
        # records, so a frame of the new run is complete only from its own records.
        cache = self.bake(scene, "both")
        self.assertEqual([f.name for f in record_files(cache)],
                         ["ViewLayer..000001.exr", "ViewLayer..000002.exr"])
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["frames"], {"1": "incomplete", "2": "incomplete"})

    def test_bake_border_render(self):
        """Border renders bake the border region (the settings hash holds the border and crop):
        the record is the region, crop on and off alike."""
        scene = dolly_scene(1)
        scene.render.use_border = True
        scene.render.border_min_x, scene.render.border_max_x = 0.25, 0.75
        scene.render.border_min_y, scene.render.border_max_y = 0.5, 1.0
        region = (BAKE_RES // 2, BAKE_RES // 2)  # (height, width)
        records = {}
        for crop in (False, True):
            scene.render.use_crop_to_border = crop
            files = record_files(self.bake(scene, f"crop{int(crop)}"))
            self.assertEqual(len(files), 1)
            rec = read_record(files[0])
            records[crop] = rec
            combined_px = rec["pixels"]["Combined"]
            self.assertEqual(combined_px.shape[:2], region)
            self.assertEqual(rec["share"].shape[:2], region)
            self.assertGreater(float(combined_px[..., :3].max()), 0.0)
        for name, pix in records[False]["pixels"].items():
            self.assertLessEqual(within_half(records[True]["pixels"][name], pix), 1.0, name)
        self.assertNotEqual(records[False]["attrs"]["bevel.temporal.settings_hash"],
                            records[True]["attrs"]["bevel.temporal.settings_hash"])

    def test_cancelled_bake_leaves_no_record(self):
        if signal.getsignal(signal.SIGINT) is not None:
            self.skipTest("Python owns SIGINT here; the render break cannot be raised")
        scene = dolly_scene(4)
        raised = []

        def cancel_in_3(*_):
            # During frame 3's render (status updates), once: Blender's console break handler sets
            # the render break, as Esc or Ctrl+C would. A second SIGINT would end the process.
            if bpy.context.scene.frame_current == 3 and not raised:
                raised.append(True)
                signal.raise_signal(signal.SIGINT)

        bpy.app.handlers.render_stats.append(cancel_in_3)
        try:
            cache = self.bake(scene)
        finally:
            bpy.app.handlers.render_stats.remove(cancel_in_3)
        self.assertEqual(raised, [True])
        self.assertIn('CANCELLED', self.last_result)
        self.assertEqual([f.name for f in record_files(cache)],
                         ["ViewLayer..000001.exr", "ViewLayer..000002.exr"])
        self.assertEqual(list(cache.glob("*.tmp*")), [])
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["frames"],
                         {"1": "complete", "2": "complete", "3": "incomplete"})

    def test_bake_bytes_per_pixel(self):
        scene = dolly_scene(1)
        cache = self.bake(scene)
        files = record_files(cache)
        self.assertEqual(len(files), 1)
        bpp = record_bytes_per_pixel(files[0])
        zip_bpp = files[0].stat().st_size / float(BAKE_RES * BAKE_RES)
        print(f"temporal record: {bpp} B/px uncompressed, {zip_bpp:.2f} B/px zip")
        # Combined both slots, Vector, Depth, Denoising Albedo / Normal / Depth, the share and
        # Backward Motion .z; the orchestrator's disk guard uses the same base.
        from cycles import bevel_temporal
        self.assertEqual(bpp, bevel_temporal.RECORD_BASE_BYTES_PER_PIXEL)
        self.assertLessEqual(bpp, 60)

    def test_bake_user_passes_untouched(self):
        frames = 2
        scene = dolly_scene(frames)
        vl = scene.view_layers[0]
        vl.use_pass_z = True
        vl.use_pass_ambient_occlusion = True
        vl.use_pass_cryptomatte_object = True
        stock = self.stock_render(scene, "stock")

        # The bake with the user's own multilayer EXR output.
        cache = self.tmp / "cache"
        set_exr(scene)
        scene.render.filepath = str(self.tmp / "baked" / "f_")
        _cycles.bevel_temporal_stage("BAKE", str(cache / "manifest.json"))
        try:
            res = bpy.ops.render.render(animation=True, scene=scene.name)
        finally:
            _cycles.bevel_temporal_stage("NONE", "")
        self.assertIn('FINISHED', res)
        baked = [self.tmp / "baked" / f"f_{i:04d}.exr" for i in range(1, frames + 1)]
        files = record_files(cache)
        self.assertEqual(len(files), frames)

        for out, ref, rec_path in zip(baked, stock, files):
            a = bevel_metrics.read_exr_passes(out)
            b = bevel_metrics.read_exr_passes(ref)
            self.assertEqual(sorted(a), sorted(b), out.name)
            for name in ("Depth", "CryptoObject00", "Ambient Occlusion", "Combined"):
                self.assertIn(name, a)
            # Full-float user passes are bit-exact; the others equal stock too.
            for name in a:
                self.assertEqual(max_abs(a[name], b[name]), 0.0, (out.name, name))

            rec = read_record(rec_path)
            fmts = dict(zip(rec["parts"][0]["names"], rec["parts"][0]["formats"]))
            for name in ("Depth", "CryptoObject00", "Ambient Occlusion"):
                self.assertIn(name, rec["pixels"])
            for ch, fmt in fmts.items():
                if "Depth" in ch or "Crypto" in ch:
                    self.assertEqual(fmt, "float", ch)
            # Depth is stored FLOAT (unfiltered, not accumulated): finalised it is the user's Z
            # pass exactly; no hit reads as 1e10.
            raw = rec["pixels"]["Depth"][..., 0]
            depth = np.where(raw == 0.0, np.float32(1e10), raw).astype(np.float32)
            self.assertEqual(max_abs(depth, a["Depth"][..., 0]), 0.0, rec_path.name)


# -- BV-B3-6 replay stage, STABLE mode ------------------------------------------------------------

REPLAY_FRAMES = 5
TIMING_FRAMES = 6
STALE_ERROR = "temporal cache is from different settings or an older scene"
# The approximate shadow catcher's alpha is computed from half records.
SC_ALPHA_TOL = 2.0 ** -9
# Reference samples of the ACCUMULATE noise test.
ACCUM_REF_SPP = 512
# R 0 ACCUMULATE with an approximate shadow catcher: the shown alpha comes from the Shadow Catcher
# pass, which the replay denoises again from its half record.
ACCUM_SC_ALPHA_TOL = 2.0 ** -8


def accum_scene(frames: int) -> bpy.types.Scene:
    """The dolly in ACCUMULATE mode (the mode is part of the settings hash)."""
    scene = dolly_scene(frames)
    scene.cycles.bevel_temporal_mode = 'ACCUMULATE'
    return scene


def shadow_catcher_scene(frames: int, transparent: bool) -> bpy.types.Scene:
    """The dolly with its floor as a shadow catcher (the approximate shadow, as by default)."""
    scene = dolly_scene(frames)
    scene.objects["DollyFloor"].is_shadow_catcher = True
    scene.render.film_transparent = transparent
    return scene


def timing_child(stage: str, cache: Path, out: Path, mode: str = 'STABLE') -> int:
    """Runs one temporal stage over frames 1..TIMING_FRAMES and prints its seconds per frame.
    ACCUMULATE writes multilayer EXR with the Noisy Image pass and prints the render status
    lines ("render status: ...")."""
    scene = dolly_scene(TIMING_FRAMES)
    scene.cycles.bevel_temporal_mode = mode
    if mode == 'ACCUMULATE':
        scene.view_layers[0].cycles.denoising_store_passes = True
        set_exr(scene)

        def print_status(stats, *_):
            if isinstance(stats, str):
                print("render status:", stats, flush=True)

        bpy.app.handlers.render_stats.append(print_status)
    else:
        set_png(scene)
    scene.render.filepath = str(out / "f_")
    _cycles.bevel_temporal_stage(stage, str(cache / "manifest.json"))
    start = time.perf_counter()
    try:
        res = bpy.ops.render.render(animation=True, scene=scene.name)
    finally:
        _cycles.bevel_temporal_stage("NONE", "")
    seconds = (time.perf_counter() - start) / TIMING_FRAMES
    print(f"temporal {stage} seconds per frame: {seconds:.6f}", flush=True)
    return 0 if 'FINISHED' in res else 1


def seconds_per_frame(log: str, stage: str) -> float:
    prefix = f"temporal {stage} seconds per frame: "
    for line in log.splitlines():
        if line.startswith(prefix):
            return float(line[len(prefix):])
    raise AssertionError(f"no timing line for {stage}")


class TestBevelTemporalReplay(unittest.TestCase):
    """Replay renders every frame from its records: no sync, no path tracing; the STABLE blend goes
    into the noisy Combined slot and the stock full-buffer path writes the user's output."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        _cycles.bevel_temporal_stage("NONE", "")

    def tearDown(self):
        _cycles.bevel_temporal_stage("NONE", "")
        self._tmp.cleanup()

    def bake(self, scene, name: str = "cache") -> tuple[Path, list[Path]]:
        """Bake stage with multilayer EXR output: (cache folder, the bake's per-frame frames)."""
        cache = self.tmp / name
        cache.mkdir(parents=True, exist_ok=True)
        _cycles.bevel_temporal_stage("BAKE", str(cache / "manifest.json"))
        try:
            files, _ = render_animation(scene, self.tmp / (name + "_frames"))
        finally:
            _cycles.bevel_temporal_stage("NONE", "")
        return cache, files

    def replay(self, scene, cache: Path, name: str = "replay", farm: bool = False) -> list[Path]:
        extra = (True,) if farm else ()
        _cycles.bevel_temporal_stage("REPLAY", str(cache / "manifest.json"), *extra)
        try:
            files, _ = render_animation(scene, self.tmp / name)
            status = _cycles.bevel_temporal_status()
        finally:
            _cycles.bevel_temporal_stage("NONE", "")
        self.assertTrue(status["last_active"], status)
        self.assertEqual(status["last_stage"], "REPLAY")
        return files

    def check_radius0_equals_perframe(self, scene, name: str = "cache") -> list:
        """R 0: the replay output is the bake's per-frame output up to the half records and the
        blend's log round trip. Returns (replayed, baked) Combined RGBA per frame."""
        scene.cycles.bevel_temporal_radius = 0
        cache, baked = self.bake(scene, name)
        replayed = self.replay(scene, cache, name + "_replay")
        pairs = []
        for a, b in zip(replayed, baked):
            out, ref = combined(a), combined(b)
            self.assertGreaterEqual(bevel_metrics.psnr(out[..., :3], ref[..., :3]), 60.0, a.name)
            self.assertLess(abs(bevel_metrics.mean_ratio(ref[..., :3], out[..., :3]) - 1.0), 1e-3,
                            a.name)
            self.assertGreater(max_abs(out[..., :3], ref[..., :3]), 0.0,
                               "replay output comes from the record")
            pairs.append((out, ref))
        return pairs

    def check_equals_files_driver(self, scene, frames: int, name: str = "cache"):
        """R 3: the replay output equals `bevel_temporal_stable_files` run on the decoded records
        (the inputs the replay blends)."""
        radius = 3
        scene.cycles.bevel_temporal_radius = radius
        cache, baked = self.bake(scene, name)
        records = record_files(cache)
        self.assertEqual(len(records), frames)
        inputs = self.tmp / (name + "_inputs")
        inputs.mkdir()
        for i, rec in enumerate(records, start=1):
            _cycles.bevel_temporal_record_stable_exr(str(rec), str(inputs / f"in_{i:04d}.exr"))
        replayed = self.replay(scene, cache, name + "_replay")

        driver_out = self.tmp / (name + "_driver")
        driver_out.mkdir()
        res = _cycles.bevel_temporal_stable_files(
            str(inputs / "in_%04d.exr"), 1, frames, str(driver_out), radius=radius)
        self.assertEqual(res["frames"], frames)
        self.assertEqual(res["frames_with_share"], frames, res)
        for i, (a, b) in enumerate(zip(replayed, baked), start=1):
            ref = bevel_metrics.read_exr_passes(driver_out / f"in_{i:04d}.exr")["rgba"]
            out = combined(a)[..., :3]
            self.assertLessEqual(max_abs(out, ref[..., :3]), 1e-5, a.name)
            # The blend changed the frame.
            self.assertGreater(max_abs(out, combined(b)[..., :3]), 1e-3, a.name)

    def test_replay_stable_radius0_equals_perframe(self):
        self.check_radius0_equals_perframe(dolly_scene(REPLAY_FRAMES))

    def test_replay_stable_equals_files_driver(self):
        self.check_equals_files_driver(dolly_scene(REPLAY_FRAMES), REPLAY_FRAMES)

    def test_shadow_catcher_radius0_equals_perframe(self):
        """The output shows the shadow catcher matte (approximate shadow, alpha-over on the
        background with an opaque film): the replay blends and writes exactly that."""
        for transparent in (False, True):
            with self.subTest(film_transparent=transparent):
                scene = shadow_catcher_scene(3, transparent)
                pairs = self.check_radius0_equals_perframe(scene, f"sc{int(transparent)}")
                for out, ref in pairs:
                    if transparent:
                        # A real shadow: partly transparent catcher pixels.
                        alpha = ref[..., 3]
                        self.assertGreater(float(np.mean((alpha > 0.02) & (alpha < 0.98))), 0.01)
                    self.assertLessEqual(max_abs(out[..., 3], ref[..., 3]), SC_ALPHA_TOL)

    def test_shadow_catcher_equals_files_driver(self):
        for transparent in (False, True):
            with self.subTest(film_transparent=transparent):
                scene = shadow_catcher_scene(REPLAY_FRAMES, transparent)
                self.check_equals_files_driver(scene, REPLAY_FRAMES, f"sc{int(transparent)}")

    def test_shadow_catcher_pass_refused(self):
        """With the Shadow Catcher pass on, its replay output would be the noisy shadow catcher
        divided against the blend, so temporal denoising does not activate."""
        scene = shadow_catcher_scene(1, True)
        scene.view_layers[0].cycles.use_pass_shadow_catcher = True
        cache, _ = self.bake(scene)
        status = _cycles.bevel_temporal_status()
        self.assertFalse(status["last_active"])
        self.assertEqual(status["last_reason"], "shadow catcher pass on")
        self.assertEqual(record_files(cache), [])

    def test_replay_layers_with_own_samples(self):
        """View layers with their own sample counts share one manifest: every frame is complete
        and both layers replay."""
        frames = 3
        scene = dolly_scene(frames)
        second = scene.view_layers.new("Second")
        second.cycles.use_denoising = True
        second.samples = BAKE_SPP // 2
        cache, _ = self.bake(scene)
        files = record_files(cache)
        self.assertEqual([f.name for f in files],
                         [f"Second..{i:06d}.exr" for i in range(1, frames + 1)] +
                         [f"ViewLayer..{i:06d}.exr" for i in range(1, frames + 1)])
        self.assertEqual(read_record(files[0])["attrs"]["bevel.temporal.samples"], BAKE_SPP // 2)
        self.assertEqual(read_record(files[-1])["attrs"]["bevel.temporal.samples"], BAKE_SPP)
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["frames"], {str(i): "complete" for i in range(1, frames + 1)})
        self.assertEqual(len(self.replay(scene, cache)), frames)

    def run_timing_child(self, stage: str, cache: Path, mode: str = 'STABLE') -> str:
        cmd = [bpy.app.binary_path, "--background", "--factory-startup", "--threads",
               str(THREADS), "--debug-cycles", "--python", str(Path(__file__).resolve()), "--",
               "--timing", stage, str(cache), str(self.tmp / ("out_" + stage)), mode]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              timeout=600)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-3000:])
        return out

    def test_replay_skips_path_tracing(self):
        cache = self.tmp / "cache"
        cache.mkdir()
        bake_log = self.run_timing_child("BAKE", cache)
        replay_log = self.run_timing_child("REPLAY", cache)
        self.assertIn("Path Tracing", bake_log)
        self.assertNotIn("Path Tracing", replay_log)
        bake_s = seconds_per_frame(bake_log, "BAKE")
        replay_s = seconds_per_frame(replay_log, "REPLAY")
        print(f"temporal bake {bake_s:.3f} s/frame, replay {replay_s:.3f} s/frame")
        self.assertLess(replay_s, 0.5 * bake_s)

    def test_replay_wrong_settings_refuses(self):
        scene = dolly_scene(2)
        cache, _ = self.bake(scene)
        scene.cycles.samples = BAKE_SPP + 1
        out = self.tmp / "replay"
        set_exr(scene)
        scene.render.filepath = str(out / "f_")
        _cycles.bevel_temporal_stage("REPLAY", str(cache / "manifest.json"))
        try:
            with self.assertRaises(RuntimeError) as ctx:
                bpy.ops.render.render(animation=True, scene=scene.name)
        finally:
            _cycles.bevel_temporal_stage("NONE", "")
        self.assertIn(STALE_ERROR, str(ctx.exception))
        self.assertIn("bake again", str(ctx.exception))
        self.assertEqual(list(out.glob("*.exr")) if out.exists() else [], [])

    def test_replay_alpha_from_centre(self):
        scene = dolly_scene(3)
        scene.render.film_transparent = True
        cache, baked = self.bake(scene)
        replayed = self.replay(scene, cache)
        for a, b in zip(replayed, baked):
            alpha, ref = combined(a)[..., 3], combined(b)[..., 3]
            self.assertLess(float(ref.min()), 0.5, "the frame shows the transparent world")
            # The record keeps the accumulated transparency as half.
            self.assertLessEqual(max_abs(alpha, ref), 2.0 ** -11, a.name)

    def test_stable_noisy_image_pass(self):
        """Documented: in STABLE mode a user-enabled Noisy Image pass carries the stable image,
        because the replay writes it into the noisy Combined slot."""
        scene = dolly_scene(3)
        scene.view_layers[0].cycles.denoising_store_passes = True
        cache, baked = self.bake(scene)
        replayed = self.replay(scene, cache)
        for a, b in zip(replayed, baked):
            out = bevel_metrics.read_exr_passes(a)
            ref = bevel_metrics.read_exr_passes(b)
            self.assertEqual(max_abs(out["Noisy Image"], out["Combined"]), 0.0, a.name)
            self.assertGreater(max_abs(out["Noisy Image"][..., :3],
                                       ref["Noisy Image"][..., :3]), 1e-3, a.name)

    def test_replay_farm_needs_halo(self):
        scene = dolly_scene(REPLAY_FRAMES)
        cache, _ = self.bake(scene)
        (cache / "ViewLayer..000004.exr").unlink()
        # Outside farm mode a missing record only ends the windows that reach it. Frame 4 itself
        # cannot be replayed, so its output is made to exist already and is skipped.
        local = self.tmp / "local"
        local.mkdir()
        (local / "f_0004.exr").write_bytes(b"")
        scene.render.use_overwrite = False
        self.assertEqual(len(self.replay(scene, cache, "local")), REPLAY_FRAMES)
        self.assertEqual((local / "f_0004.exr").stat().st_size, 0)
        scene.render.use_overwrite = True
        # Farm mode needs every record of the halo.
        set_exr(scene)
        scene.render.filepath = str(self.tmp / "farm" / "f_")
        _cycles.bevel_temporal_stage("REPLAY", str(cache / "manifest.json"), True)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                bpy.ops.render.render(animation=True, scene=scene.name)
        finally:
            _cycles.bevel_temporal_stage("NONE", "")
        self.assertIn("[4]", str(ctx.exception))

    # -- BV-B3-9 ACCUMULATE ------------------------------------------------------------------------

    def test_replay_accum_radius0_equals_perframe(self):
        """R 0: the stock denoiser runs again on the centre's own (half) noisy image and guides, so
        the output is the bake's per-frame output up to the half records; with a shadow catcher
        too (film opaque and transparent)."""
        scene = accum_scene(REPLAY_FRAMES)
        self.check_radius0_equals_perframe(scene, "acc")
        for transparent in (False, True):
            with self.subTest(shadow_catcher=True, film_transparent=transparent):
                scene = shadow_catcher_scene(3, transparent)
                scene.cycles.bevel_temporal_mode = 'ACCUMULATE'
                pairs = self.check_radius0_equals_perframe(scene, f"accsc{int(transparent)}")
                for out, ref in pairs:
                    if transparent:
                        alpha = ref[..., 3]
                        self.assertGreater(float(np.mean((alpha > 0.02) & (alpha < 0.98))), 0.01)
                    self.assertLessEqual(max_abs(out[..., 3], ref[..., 3]), ACCUM_SC_ALPHA_TOL)

    def test_replay_accum_reduces_noise(self):
        """Static dolly (nothing moves) with a plain wall, R 3, centre frame 4 of 7: where the
        share gate lets ACCUMULATE blend (record share < 0.25) outside the emissive marker's
        highlights (reference luminance < 1), the accumulated noisy image is at least 4x closer
        (MSE) to a 512 spp reference than the frame's own noisy image, and the denoised result has
        a lower relMSE than the bake's per-frame denoised frame.

        Measured scope (not the whole frame): the glossy floor is gated by the share and keeps its
        single-frame noise, and the marker's few very bright pixels dominate a whole-frame MSE. The
        wall is plain because the checker's 16 spp noise is texture (albedo) noise, which the
        blend demodulates and the centre frame's own albedo puts back for the denoiser."""
        frames, centre = 7, 4
        scene = accum_scene(frames)
        for name in ("Camera", "DollyBox"):
            scene.objects[name].animation_data_clear()
        checker = bpy.data.materials["DollyChecker"].node_tree.nodes["Checker Texture"]
        checker.inputs["Color2"].default_value = checker.inputs["Color1"].default_value = (
            0.45, 0.45, 0.45, 1.0)
        scene.view_layers[0].cycles.denoising_store_passes = True
        scene.cycles.bevel_temporal_radius = 3
        cache, baked = self.bake(scene)
        replayed = self.replay(scene, cache)

        # Reference: 512 spp, no denoising (static scene, so any frame).
        scene.frame_set(centre)
        scene.cycles.samples = ACCUM_REF_SPP
        scene.cycles.use_denoising = False
        scene.view_layers[0].cycles.use_denoising = False
        ref = render_still(scene, self.tmp / "ref.exr")[..., :3]

        out = bevel_metrics.read_exr_passes(replayed[centre - 1])
        base = bevel_metrics.read_exr_passes(baked[centre - 1])
        share = read_record(record_files(cache)[centre - 1])["part1"]["bevel_share"]
        blended = (share < 0.25) & (bevel_metrics.luma709(ref) < 1.0)
        self.assertGreater(float(blended.mean()), 0.5)

        def mse(img, mask):
            return float(np.mean(((img[..., :3] - ref) ** 2)[mask]))

        everything = np.ones(blended.shape, dtype=bool)
        mse_single = mse(base["Noisy Image"], blended)
        mse_accum = mse(out["Noisy Image"], blended)
        rel_single = bevel_metrics.relmse_trim(base["Combined"], ref)
        rel_accum = bevel_metrics.relmse_trim(out["Combined"], ref)
        print(f"accumulate noisy MSE (blended, {blended.mean():.0%} of pixels) "
              f"{mse_accum:.3e} vs single {mse_single:.3e} ({mse_single / mse_accum:.2f}x); "
              f"whole frame {mse(base['Noisy Image'], everything) / mse(out['Noisy Image'], everything):.2f}x; "
              f"denoised relMSE {rel_accum:.3e} vs per-frame {rel_single:.3e}")
        self.assertGreaterEqual(mse_single, 4.0 * mse_accum)
        self.assertLess(rel_accum, rel_single)

    def test_replay_accum_denoiser_ran(self):
        """The replay's Combined is the stock denoiser's output of the accumulated noisy image:
        it differs from the Noisy Image pass, and the replay log shows the denoise status."""
        cache = self.tmp / "cache"
        cache.mkdir()
        self.run_timing_child("BAKE", cache, "ACCUMULATE")
        log = self.run_timing_child("REPLAY", cache, "ACCUMULATE")
        self.assertNotIn("Path Tracing", log)
        status = [line for line in log.splitlines() if line.startswith("render status:")]
        self.assertTrue(any("Denoising" in line for line in status), status[-20:])
        for i in range(1, TIMING_FRAMES + 1):
            out = bevel_metrics.read_exr_passes(self.tmp / "out_REPLAY" / f"f_{i:04d}.exr")
            self.assertGreater(max_abs(out["Combined"][..., :3], out["Noisy Image"][..., :3]),
                               1e-2, i)

    def test_replay_accum_denoiser_failure_fails_frame(self):
        """Without a usable denoiser (forced by the test hook) the ACCUMULATE replay fails the
        frame with the reason instead of writing the undenoised accumulation as final output."""
        scene = accum_scene(2)
        cache, _ = self.bake(scene)
        out = self.tmp / "replay"
        set_exr(scene)
        scene.render.filepath = str(out / "f_")
        _cycles.bevel_temporal_stage("REPLAY", str(cache / "manifest.json"))
        _cycles.bevel_temporal_test_fail_denoiser(True)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                bpy.ops.render.render(animation=True, scene=scene.name)
        finally:
            _cycles.bevel_temporal_test_fail_denoiser(False)
            _cycles.bevel_temporal_stage("NONE", "")
        self.assertIn("cannot create the denoiser for the temporal replay of frame 1",
                      str(ctx.exception))
        self.assertIn("denoiser disabled by the test hook", str(ctx.exception))
        self.assertEqual(list(out.glob("*.exr")) if out.exists() else [], [])

    def test_replay_accum_noisy_image_pass(self):
        """A user Noisy Image pass carries the accumulated noisy image: the ACCUMULATE core run on
        the decoded records of each window."""
        frames, radius = REPLAY_FRAMES, 3
        scene = accum_scene(frames)
        scene.view_layers[0].cycles.denoising_store_passes = True
        scene.cycles.bevel_temporal_radius = radius
        cache, baked = self.bake(scene)
        replayed = self.replay(scene, cache)
        records = record_files(cache)
        self.assertEqual(len(records), frames)
        decoded = {}
        for i, rec in enumerate(records, start=1):
            f = _cycles.bevel_temporal_record_accum(str(rec))
            decoded[i] = {k: (np.frombuffer(v, dtype=np.float32) if isinstance(v, bytes) else v)
                          for k, v in f.items()}
            self.assertEqual((f["width"], f["height"]), (BAKE_RES, BAKE_RES))
            self.assertIsNotNone(f["share"])
        for t, (a, b) in enumerate(zip(replayed, baked), start=1):
            window = {k: decoded[k] for k in range(max(1, t - radius), min(frames, t + radius) + 1)}
            raw, stats = _cycles.bevel_temporal_accum_arrays(window, t, radius, 0.2)
            expected = np.frombuffer(raw, dtype=np.float32).reshape(BAKE_RES, BAKE_RES, 3)
            out = bevel_metrics.read_exr_passes(a)
            ref = bevel_metrics.read_exr_passes(b)
            noisy = out["Noisy Image"][..., :3]
            # Only the float round trip through the render buffer's scale separates them.
            rel = np.max(np.abs(noisy - expected) / (np.abs(expected) + 1e-4))
            self.assertLessEqual(float(rel), 1e-5, a.name)
            self.assertGreater(stats["mean_weight"], 1.0, a.name)
            self.assertGreater(max_abs(noisy, ref["Noisy Image"][..., :3]), 1e-3, a.name)


# -- BV-B3-7 Render Temporal Animation: operator, CLI, farm ranges, cleanup, UI ------------------

ORCH_RES = 96
CLI_EXPR = "from cycles import bevel_temporal; bevel_temporal.cli()"
# Absolute part of the half tolerance for user passes read back from records (see
# `test_multilayer_passes_preserved`): 1e-4 px of motion, 1e-4 of AO.
PASS_HALF_FLOOR = 1e-4
# Display levels (8-bit) for compositor comparisons.
LEVEL = 1.0 / 255.0


def orch_scene(frames: int, res: int = ORCH_RES) -> bpy.types.Scene:
    """The dolly at `res`, 16 spp, CPU, with temporal denoising switched on."""
    scene = dolly_scene(frames, res)
    scene.cycles.bevel_temporal = True
    return scene


def set_single_exr(scene):
    img = scene.render.image_settings
    img.media_type = 'IMAGE'
    img.file_format = 'OPEN_EXR'
    img.color_mode = 'RGBA'
    img.color_depth = '32'


def exr_channels(path: Path) -> dict[str, np.ndarray]:
    """Every channel of every part of an EXR by full name (top row first)."""
    oiio = bevel_metrics.oiio
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise ValueError(f"cannot open {path}: {oiio.geterror()}")
    out = {}
    try:
        sub = 0
        while sub == 0 or inp.seek_subimage(sub, 0):
            spec = inp.spec()
            data = np.asarray(inp.read_image("float"), dtype=np.float32)
            if data.ndim == 2:
                data = data[..., None]
            view = spec.getattribute("view") or ""
            for i, name in enumerate(spec.channelnames):
                key = name if not view or view in name.split(".") else f"{view}.{name}"
                out[key] = data[..., i]
            sub += 1
    finally:
        inp.close()
    return out


def exr_attributes(path: Path, prefix: str) -> dict[str, str]:
    oiio = bevel_metrics.oiio
    inp = oiio.ImageInput.open(str(path))
    try:
        return {a.name: str(a.value) for a in inp.spec().extra_attribs
                if a.name.startswith(prefix)}
    finally:
        inp.close()


def layer_combined(channels: dict[str, np.ndarray], layer: str, view: str = "") -> np.ndarray:
    """RGBA of `layer`'s Combined (of `view`) from `exr_channels`."""
    found = {}
    for name, data in channels.items():
        parts = name.split(".")
        if layer in parts and "Combined" in parts and (not view or view in parts):
            found[parts[-1]] = data
    if sorted(found) != ["A", "B", "G", "R"]:
        raise KeyError(f"no Combined of {layer!r} {view!r} in {sorted(channels)}")
    return np.stack([found[c] for c in "RGBA"], axis=-1)


def keyed_black_frame(scene, frames: int, black: int):
    """Keys the world, the key light and the emissive marker so frame `black` renders all black
    (keys on every frame, so integer frames do not depend on interpolation)."""
    bg = scene.world.node_tree.nodes["Background"].inputs[1]
    light = bpy.data.objects["DollyKey"].data
    emit = bpy.data.materials["DollyMarkerEmit"].node_tree.nodes["Emission"].inputs["Strength"]
    values = [(bg, "default_value", bg.default_value), (light, "energy", light.energy),
              (emit, "default_value", emit.default_value)]
    for f in range(1, frames + 1):
        for owner, prop, value in values:
            setattr(owner, prop, 0.0 if f == black else value)
            owner.keyframe_insert(prop, frame=f)
    scene.frame_set(1)


def marker_camera_cut(scene, cut: int):
    """A second camera (same motion, its own camera data) bound by a timeline marker at `cut`."""
    cam = scene.camera
    cam2 = cam.copy()
    cam2.name = "CameraB"
    cam2.data = cam.data.copy()
    cam2.data.name = "CameraB"
    scene.collection.objects.link(cam2)
    scene.timeline_markers.new("A", frame=scene.frame_start).camera = cam
    scene.timeline_markers.new("B", frame=cut).camera = cam2


def flat_settings(struct, prefix: str = "", depth: int = 3) -> dict[str, str]:
    """Every property of an RNA struct and its nested (non data-block) structs, as text."""
    out = {}
    for prop in struct.bl_rna.properties:
        name = prop.identifier
        if name == "rna_type" or prop.type == 'COLLECTION':
            continue
        value = getattr(struct, name, None)
        if prop.type == 'POINTER':
            if depth > 0 and value is not None and not isinstance(value, bpy.types.ID):
                out.update(flat_settings(value, prefix + name + ".", depth - 1))
            continue
        if not isinstance(value, (bool, int, float, str, set)):
            value = tuple(value)
        out[prefix + name] = repr(value)
    return out


class FakeLayout:
    """Records what a panel draws: ("prop", owner type, name), ("operator", idname), ("label",
    text)."""

    def __init__(self, log=None):
        self.log = [] if log is None else log
        self.active = True
        self.enabled = True
        self.use_property_split = False
        self.use_property_decorate = True

    def row(self, **_):
        return FakeLayout(self.log)

    column = row
    box = row

    def split(self, **_):
        return FakeLayout(self.log)

    def prop(self, data, name, **_):
        self.log.append(("prop", name))

    def operator(self, idname, **_):
        self.log.append(("operator", idname))
        return type("Props", (), {})()

    def label(self, text="", **_):
        self.log.append(("label", text))

    def separator(self, **_):
        pass


class TestBevelTemporalOrchestration(unittest.TestCase):
    """Render Temporal Animation (operator, `render_temporal_animation`, CLI) end to end: CPU,
    16 threads, the dolly at 96 px, 16 spp, OpenImageDenoise, in a temporary folder."""

    def setUp(self):
        from cycles import bevel_temporal
        self.bt = bevel_temporal
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        _cycles.bevel_temporal_stage("NONE", "")

    def tearDown(self):
        _cycles.bevel_temporal_stage("NONE", "")
        self._tmp.cleanup()

    def run_temporal(self, scene, name: str, fmt: str = 'EXR', **kwargs):
        """`render_temporal_animation` into `<tmp>/<name>/f_####`: (result, frame files present,
        stdout)."""
        out = self.tmp / name
        out.mkdir(parents=True, exist_ok=True)
        {'EXR': set_exr, 'PNG': set_png, 'SINGLE_EXR': set_single_exr}[fmt](scene)
        scene.render.filepath = str(out / "f_")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = self.bt.render_temporal_animation(scene, **kwargs)
        files = sorted(out.glob("f_*.*"))
        return result, files, buf.getvalue()

    def assert_finished(self, result, frames: int | None = None, files=None):
        self.assertEqual(result["status"], 'FINISHED', result)
        if frames is not None:
            self.assertEqual(len(files), frames, files)

    def stock(self, scene, name: str, fmt: str = 'EXR') -> list[Path]:
        """Stock per-frame render with the animated seed (what the bake renders)."""
        scene.cycles.use_animated_seed = True
        try:
            files, _ = render_animation(scene, self.tmp / name, fmt)
        finally:
            scene.cycles.use_animated_seed = False
        return files

    # -- requirements -----------------------------------------------------------------------------

    def assert_refused(self, scene, reason: str):
        self.assertIn(reason, " | ".join(self.bt.check_requirements(scene)))
        result, files, _ = self.run_temporal(scene, "refused")
        self.assertEqual(result["status"], 'REFUSED', result)
        self.assertTrue(any(reason in r for r in result["reasons"]), result["reasons"])
        self.assertEqual(files, [])
        self.assertEqual(cache_dirs(self.tmp), [])

    def test_requirements_order(self):
        scene = orch_scene(2)
        self.assertEqual(self.bt.check_requirements(scene), [])
        scene.cycles.bevel_mode = 'STOCK'
        scene.cycles.use_denoising = False
        scene.render.use_motion_blur = True
        scene.frame_step = 2
        scene.view_layers[0].cycles.use_pass_shadow_catcher = True
        self.assertEqual(self.bt.check_requirements(scene),
                         ["stock mode", "denoising off", "frame step is not 1",
                          "shadow catcher pass on (view layer ViewLayer)"])

    def test_motion_blur_temporal_and_stock_bit_identical(self):
        scene = orch_scene(4)
        scene.cycles.bevel_temporal_mode = 'BOTH'
        scene.cycles.bevel_temporal_radius = 1
        scene.cycles.bevel_temporal_keep_cache = True
        scene.render.use_motion_blur = True
        scene.render.motion_blur_shutter = 0.5
        self.assertEqual(self.bt.check_requirements(scene), [])
        # Animate a mesh object across frames so shutter blur and motion vectors are non-zero.
        hero = next((o for o in scene.objects if o.type == 'MESH'), None)
        self.assertIsNotNone(hero)
        hero.location.x = -1.5
        hero.keyframe_insert(data_path="location", frame=1)
        hero.location.x = 1.5
        hero.keyframe_insert(data_path="location", frame=4)
        for fcurve in hero.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
            for kp in fcurve.keyframe_points:
                kp.interpolation = 'LINEAR'

        result, files, _ = self.run_temporal(scene, "mblur_both", fmt='EXR')
        self.assertEqual(result["status"], 'FINISHED', result)
        self.assertEqual(len(files), 4, files)
        for f in files:
            arr = combined(f)
            self.assertTrue(np.all(np.isfinite(arr)), f"non-finite pixels in {f}")
            self.assertGreater(float(np.max(arr[..., :3])), 0.0, f"black frame {f}")

        # Verify Stock Cycles mode on CPU with use_motion_blur = True is bit-identical across runs
        # and does not activate temporal motion pass side effects.
        scene.cycles.bevel_mode = 'STOCK'
        scene.cycles.device = 'CPU'
        scene.render.threads_mode = 'FIXED'
        scene.render.threads = 4
        scene.frame_set(2)
        a1 = render_still(scene, self.tmp / "mblur_stock_a.exr")
        a2 = render_still(scene, self.tmp / "mblur_stock_b.exr")
        self.assertEqual(max_abs(a1, a2), 0.0)

    def test_frame_step_refuses(self):
        scene = orch_scene(2)
        scene.frame_step = 2
        self.assert_refused(scene, "frame step is not 1")

    def test_stock_mode_refuses(self):
        scene = orch_scene(2)
        scene.cycles.bevel_mode = 'STOCK'
        self.assert_refused(scene, "stock mode")

    def test_denoise_off_refuses(self):
        scene = orch_scene(2)
        scene.cycles.use_denoising = False
        self.assert_refused(scene, "denoising off")
        # A view layer that cannot bake would leave every frame incomplete.
        scene = orch_scene(2)
        scene.view_layers.new("Second").cycles.use_denoising = False
        self.assert_refused(scene, "denoising off (view layer Second)")
        # The replay refuses a layer with the Shadow Catcher pass on.
        scene = orch_scene(2)
        scene.view_layers[0].cycles.use_pass_shadow_catcher = True
        self.assert_refused(scene, "shadow catcher pass on")

    def test_cache_dir_default(self):
        scene = orch_scene(2)
        scene.render.filepath = "//render/"
        with self.assertRaises(ValueError):
            self.bt.cache_dir(scene)
        self.assertIn("output path is relative and the .blend file is not saved",
                      self.bt.check_requirements(scene))
        proj = self.tmp / "proj"
        proj.mkdir()
        bpy.ops.wm.save_as_mainfile(filepath=str(proj / "shot.blend"))
        scene = bpy.context.scene
        # BV-B3-7: one folder per (.blend file stem, scene) in the output folder's cache folder.
        self.assertEqual(os.path.normcase(self.bt.cache_dir(scene)),
                         os.path.normcase(str(default_cache(proj / "render", "shot"))))
        self.assertEqual(self.bt.check_requirements(scene), [])
        scene.render.filepath = "//render/shot_####"
        self.assertEqual(os.path.normcase(self.bt.cache_dir(scene)),
                         os.path.normcase(str(default_cache(proj / "render", "shot"))))
        # Characters other than letters, digits, '-' and '.' become '_' (the manifest records the
        # exact names).
        scene.name = "Shot A/1"
        self.assertEqual(os.path.normcase(self.bt.cache_dir(scene)),
                         os.path.normcase(str(default_cache(proj / "render", "shot", "Shot_A_1"))))
        # An empty output path would put the cache in the working folder: refused.
        scene.render.filepath = ""
        self.assertIn("set an output path or a cache folder", self.bt.check_requirements(scene))
        scene.cycles.bevel_temporal_cache_dir = "//cache"
        self.assertEqual(os.path.normcase(self.bt.cache_dir(scene)),
                         os.path.normcase(str(proj / "cache")))

    def test_disk_guard_refuses(self):
        scene = orch_scene(4)
        per_frame = self.bt.estimate_record_bytes(scene)
        self.assertGreaterEqual(per_frame, ORCH_RES * ORCH_RES * 48)
        saved = self.bt._free_bytes
        self.bt._free_bytes = lambda _path: 10 ** 9
        try:
            result, files, _ = self.run_temporal(scene, "disk")
        finally:
            self.bt._free_bytes = saved
        self.assertEqual(result["status"], 'REFUSED')
        message = result["reasons"][0]
        self.assertIn("not enough free disk space", message)
        self.assertIn("x 4 frames", message)  # the radius ends at the scene range
        self.assertIn("0.93 GB free", message)
        self.assertEqual(files, [])
        self.assertEqual(cache_dirs(self.tmp), [])

    def test_disk_guard_counts_kept_frames(self):
        """Chunks hold chunk + 2R + 1 frames only when they delete; with the cache kept or on a
        farm the whole range stays on disk."""
        scene = orch_scene(12)
        scene.cycles.bevel_temporal_chunk = 2
        saved = self.bt._free_bytes
        self.bt._free_bytes = lambda _path: 10 ** 9
        try:
            # 2 + 2 x 3 + 1 = 9 frames held while chunks delete.
            for keep, farm, held in ((False, False, 9), (True, False, 12), (False, True, 12)):
                with self.subTest(keep=keep, farm=farm):
                    scene.cycles.bevel_temporal_keep_cache = keep
                    result, files, _ = self.run_temporal(scene, "disk", farm=farm)
                    self.assertEqual(result["status"], 'REFUSED')
                    self.assertIn(f"x {held} frames", result["reasons"][0])
                    self.assertEqual(files, [])
        finally:
            self.bt._free_bytes = saved
        # The preview frame is part of the estimate.
        res = ORCH_RES * ORCH_RES
        self.assertEqual(self.bt.estimate_record_bytes(scene),
                         res * (self.bt._layer_bytes_per_pixel(scene.view_layers[0]) +
                                self.bt.PREVIEW_BYTES_PER_PIXEL))

    # -- whole range, cleanup ---------------------------------------------------------------------

    def test_cleanup(self):
        frames = 4
        scene = orch_scene(frames)
        result, files, out = self.run_temporal(scene, "ok")
        self.assert_finished(result, frames, files)
        self.assertTrue(result["cache_deleted"])
        self.assertEqual(cache_dirs(self.tmp), [])
        self.assertEqual(result["baked"], [1, frames])
        self.assertIn("ALL 1-4 finished", self.bt.last_status)

        scene.cycles.bevel_temporal_keep_cache = True
        result, files, _ = self.run_temporal(scene, "kept")
        self.assert_finished(result, frames, files)
        self.assertTrue((default_cache(self.tmp / "kept") / "manifest.json").exists())
        scene.cycles.bevel_temporal_keep_cache = False

        # A replay that fails (frame 3's record disappears while replaying): the cache is kept and
        # the command that resumes is printed.
        def lose_record(scene_arg, *_):
            if (_cycles.bevel_temporal_status()["stage"] == "REPLAY"
                    and scene_arg.frame_current == 3):
                for rec in default_cache(self.tmp / "fail").glob("*.000003.exr"):
                    rec.unlink()

        bpy.app.handlers.render_pre.append(lose_record)
        try:
            result, files, out = self.run_temporal(scene, "fail")
        finally:
            bpy.app.handlers.render_pre.remove(lose_record)
        self.assertEqual(result["status"], 'FAILED', result)
        self.assertIn("cannot read the temporal record", result["error"])
        self.assertEqual([f.name for f in files], ["f_0001.exr", "f_0002.exr"])
        self.assertTrue((default_cache(self.tmp / "fail") / "manifest.json").exists())
        self.assertIn("Bevel temporal: resume with: blender -b", out)
        self.assertIn("--frames 1 4 --stage REPLAY", out)
        self.assertEqual(_cycles.bevel_temporal_status()["stage"], "NONE")
        # The user's output settings are back after the bake.
        self.assertEqual(scene.render.image_settings.file_format, 'OPEN_EXR_MULTILAYER')
        self.assertEqual(scene.render.image_settings.color_depth, '32')
        self.assertEqual(Path(scene.render.filepath), self.tmp / "fail" / "f_")
        self.assertFalse(scene.render.use_compositing)

    def test_shared_cache_dir_keeps_user_files(self):
        """A cache folder set to the output folder: cleanup after ALL and CLEAN removes the
        cache's own files only, never the rendered frames or anything else there."""
        proj = self.tmp / "proj"
        render = proj / "render"
        render.mkdir(parents=True)
        scene = orch_scene(3)
        bpy.ops.wm.save_as_mainfile(filepath=str(proj / "shot.blend"))
        scene = bpy.context.scene
        set_exr(scene)
        scene.render.filepath = "//render/f_"
        scene.cycles.bevel_temporal_cache_dir = "//render/"
        (render / "notes.txt").write_text("keep me", encoding="utf-8")
        (render / "0001.png").write_bytes(b"user")
        user = ["0001.png", "notes.txt"]
        frames = [f"f_{i:04d}.exr" for i in range(1, 4)]
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assert_finished(result)
        self.assertTrue(result["cache_deleted"])
        self.assertEqual(sorted(p.name for p in render.iterdir()), sorted(frames + user))
        self.assertTrue((proj / "shot.blend").exists())

        scene.cycles.bevel_temporal_keep_cache = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene))
        self.assertTrue((render / "manifest.json").exists())
        self.assertTrue((render / "ViewLayer..000001.exr").exists())
        self.assertTrue((render / "_preview").is_dir())
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene, stage="CLEAN")
        self.assert_finished(result)
        self.assertEqual(sorted(p.name for p in render.iterdir()), sorted(frames + user))

        # The project folder itself as the cache: the .blend survives CLEAN and ALL.
        scene.cycles.bevel_temporal_cache_dir = "//"
        scene.cycles.bevel_temporal_keep_cache = False
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene))
        self.assertEqual(sorted(p.name for p in proj.iterdir()), ["render", "shot.blend"])

    def test_clean_without_manifest_refuses(self):
        scene = orch_scene(2)
        folder = self.tmp / "not_a_cache"
        folder.mkdir()
        (folder / "ViewLayer..000001.exr").write_bytes(b"user file named like a record")
        (folder / "notes.txt").write_text("keep me", encoding="utf-8")
        scene.cycles.bevel_temporal_cache_dir = str(folder)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = self.bt.render_temporal_animation(scene, stage="CLEAN")
        self.assertEqual(result["status"], 'REFUSED')
        self.assertIn("has no Bevel temporal manifest.json", result["reasons"][0])
        self.assertIn("nothing deleted", buf.getvalue())
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["ViewLayer..000001.exr", "notes.txt"])

    def test_foreign_files_named_like_records_survive(self):
        """Ownership is positive: only a manifest marked as a Bevel temporal cache's counts, and
        only the records of the (layer, view, frame) it lists are deleted. User frames named like
        records of another layer/view, or of this layer outside the cache's frames, and a foreign
        manifest.json survive ALL and CLEAN."""
        proj = self.tmp / "proj"
        render = proj / "render"
        render.mkdir(parents=True)
        scene = orch_scene(3)
        bpy.ops.wm.save_as_mainfile(filepath=str(proj / "shot.blend"))
        scene = bpy.context.scene
        set_exr(scene)
        scene.render.filepath = "//render/f_"
        scene.cycles.bevel_temporal_cache_dir = "//render/"
        user = {"shot.v2.000003.exr": b"user frame", "ViewLayer..000099.exr": b"user frame",
                "shot.v2.000003.A1b2C3d4.tmp.exr": b"user", "manifest.json": b'{"name": "web"}'}
        for name, data in user.items():
            (render / name).write_bytes(data)

        def assert_user_files():
            for name, data in user.items():
                self.assertEqual((render / name).read_bytes(), data, name)

        # A foreign manifest.json: nothing runs, nothing is deleted or overwritten.
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assertEqual(result["status"], 'REFUSED')
        self.assertIn("manifest.json that is not a Bevel temporal cache's",
                      " ".join(result["reasons"]))
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene, stage="CLEAN")
        self.assertEqual(result["status"], 'REFUSED')
        self.assertIn("has no Bevel temporal manifest.json", result["reasons"][0])
        assert_user_files()

        del user["manifest.json"]
        (render / "manifest.json").unlink()
        frames = [f"f_{i:04d}.exr" for i in range(1, 4)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene))
        assert_user_files()
        self.assertEqual(sorted(p.name for p in render.iterdir()), sorted(frames + list(user)))

        scene.cycles.bevel_temporal_keep_cache = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene))
        manifest = json.loads((render / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["bevel_temporal_manifest"], 1)
        self.assertEqual(manifest["records"], [["ViewLayer", ""]])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, stage="CLEAN"))
        assert_user_files()
        self.assertEqual(sorted(p.name for p in render.iterdir()), sorted(frames + list(user)))

    def test_output_settings_restored(self):
        """The bake writes 8-bit PNG previews; every output and video setting of the user,
        nested colour management included, is back afterwards."""
        scene = orch_scene(2)
        set_exr(scene)
        img = scene.render.image_settings
        img.color_depth = '16'
        img.exr_codec = 'DWAA'
        img.color_management = 'OVERRIDE'
        img.view_settings.view_transform = 'Khronos PBR Neutral'
        img.view_settings.exposure = 0.5
        img.linear_colorspace_settings.name = 'ACEScg'
        ff = scene.render.ffmpeg
        ff.format = 'MKV'
        ff.codec = 'FFV1'
        ff.audio_codec = 'FLAC'
        ff.gopsize = 7
        before_img, before_ff = flat_settings(img), flat_settings(ff)
        out = self.tmp / "settings"
        scene.render.filepath = str(out / "f_")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assert_finished(result, 2, sorted(out.glob("f_*.exr")))
        after_img, after_ff = flat_settings(img), flat_settings(ff)
        self.assertEqual({k: v for k, v in after_img.items() if before_img.get(k) != v}, {})
        self.assertEqual(after_img, before_img)
        self.assertEqual(after_ff, before_ff)
        self.assertEqual(scene.render.image_settings.exr_codec, 'DWAA')

    def test_chunks_delete_previews(self):
        """In chunks the bake's preview frames go with the chunk: at every replayed frame the
        cache holds no more previews than records."""
        scene = orch_scene(8)
        scene.cycles.bevel_temporal_chunk = 2
        scene.cycles.bevel_temporal_radius = 1
        seen = []

        def count(scene_arg, *_):
            if _cycles.bevel_temporal_status()["stage"] == "REPLAY":
                cache = default_cache(self.tmp / "chunks")
                previews = list((cache / "_preview").glob("*.png"))
                seen.append((len(previews), len(list(cache.glob("ViewLayer..*.exr")))))

        bpy.app.handlers.render_pre.append(count)
        try:
            result, files, _ = self.run_temporal(scene, "chunks")
        finally:
            bpy.app.handlers.render_pre.remove(count)
        self.assert_finished(result, 8, files)
        self.assertEqual(len(seen), 8)
        for previews, records in seen:
            self.assertEqual(previews, 0, seen)
            self.assertLessEqual(records, 2 + 2 * 1 + 1, seen)
        self.assertEqual(cache_dirs(self.tmp / "chunks"), [])

    def test_operator_runs(self):
        self.assertTrue(hasattr(bpy.types, "BEVEL_OT_render_temporal_animation"))
        self.assertTrue(hasattr(bpy.types, "BEVEL_OT_temporal_clean_cache"))
        scene = orch_scene(3)
        set_png(scene)
        out = self.tmp / "op"
        scene.render.filepath = str(out / "f_")
        scene.cycles.bevel_temporal_keep_cache = True
        with contextlib.redirect_stdout(io.StringIO()):
            res = bpy.ops.bevel.render_temporal_animation(frame_start=2, frame_end=3)
        self.assertEqual(res, {'FINISHED'})
        self.assertEqual(sorted(p.name for p in out.glob("f_*.png")), ["f_0002.png", "f_0003.png"])
        self.assertTrue((out / CACHE_DIR_NAME).exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bpy.ops.bevel.temporal_clean_cache(), {'FINISHED'})
        self.assertFalse((out / CACHE_DIR_NAME).exists())
        scene.cycles.bevel_mode = 'STOCK'
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            bpy.ops.bevel.render_temporal_animation()
        self.assertIn("Refused: stock mode", self.bt.last_status)

    # -- what the user renders --------------------------------------------------------------------

    def test_compositor_applies_to_temporal(self):
        scene = orch_scene(5)
        tree = bpy.data.node_groups.new("BevelGlare", "CompositorNodeTree")
        tree.interface.new_socket(name="Image", in_out='OUTPUT', socket_type="NodeSocketColor")
        rl = tree.nodes.new("CompositorNodeRLayers")
        glare = tree.nodes.new("CompositorNodeGlare")
        glare.inputs["Threshold"].default_value = 0.5
        output = tree.nodes.new("NodeGroupOutput")
        tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
        tree.links.new(glare.outputs["Image"], output.inputs[0])
        scene.compositing_node_group = tree

        scene.render.use_compositing = True
        res_on, on, _ = self.run_temporal(scene, "on", 'PNG')
        scene.render.use_compositing = False
        res_off, off, _ = self.run_temporal(scene, "off", 'PNG')
        res_exr, exr, _ = self.run_temporal(scene, "exr", 'SINGLE_EXR')
        for res, files in ((res_on, on), (res_off, off), (res_exr, exr)):
            self.assert_finished(res, 5, files)

        # The stock compositor (same Glare) on the replay's own float output of frame 3.
        image = bpy.data.images.load(str(exr[2]))
        tree2 = bpy.data.node_groups.new("BevelGlareOnFile", "CompositorNodeTree")
        tree2.interface.new_socket(name="Image", in_out='OUTPUT', socket_type="NodeSocketColor")
        img_node = tree2.nodes.new("CompositorNodeImage")
        img_node.image = image
        glare2 = tree2.nodes.new("CompositorNodeGlare")
        glare2.inputs["Threshold"].default_value = 0.5
        out2 = tree2.nodes.new("NodeGroupOutput")
        tree2.links.new(img_node.outputs["Image"], glare2.inputs["Image"])
        tree2.links.new(glare2.outputs["Image"], out2.inputs[0])
        scene.compositing_node_group = tree2
        scene.render.use_compositing = True
        scene.cycles.bevel_temporal = False
        set_png(scene)
        ref_path = self.tmp / "ref.png"
        scene.render.filepath = str(ref_path)
        with contextlib.redirect_stdout(io.StringIO()):
            bpy.ops.render.render(write_still=True, scene=scene.name)

        temporal_on = png_pixels(on[2])
        self.assertGreater(max_abs(temporal_on, png_pixels(off[2])), 5 * LEVEL,
                           "the Glare node changes the temporal output")
        self.assertLessEqual(max_abs(temporal_on, png_pixels(ref_path)), 1 * LEVEL + 1e-6)

    def test_multilayer_passes_preserved(self):
        frames = 4
        scene = orch_scene(frames)
        vl = scene.view_layers[0]
        vl.use_pass_z = True
        vl.use_pass_vector = True
        vl.use_pass_ambient_occlusion = True
        vl.use_pass_cryptomatte_object = True
        stock = self.stock(scene, "stock")
        result, files, _ = self.run_temporal(scene, "temporal")
        self.assert_finished(result, frames, files)
        float_passes = ("Depth", "CryptoObject00", "CryptoObject01")
        for out, ref in zip(files, stock):
            a, b = exr_channels(out), exr_channels(ref)
            self.assertEqual(sorted(a), sorted(b), out.name)
            pa, pb = bevel_metrics.read_exr_passes(out), bevel_metrics.read_exr_passes(ref)
            for name in ("Depth", "Vector", "Ambient Occlusion", "CryptoObject00"):
                self.assertIn(name, pa)
            for name in pa:
                if name in ("Combined", "Noisy Image"):
                    # Both carry the replayed image (see `test_stable_noisy_image_pass`).
                    self.assertGreater(max_abs(pa[name], pb[name]), 0.0, "Combined is replayed")
                elif name in float_passes:
                    self.assertEqual(max_abs(pa[name], pb[name]), 0.0, (out.name, name))
                else:
                    # Records hold the accumulated (Vector: weighted) value as half, so values
                    # near zero keep an absolute precision of the half step over the weight.
                    self.assertLessEqual(within_half(pa[name], pb[name], PASS_HALF_FLOOR), 1.0,
                                         (out.name, name))
            crypto_a = exr_attributes(out, "cryptomatte/")
            crypto_b = exr_attributes(ref, "cryptomatte/")
            self.assertTrue(any(k.endswith("/manifest") for k in crypto_b), crypto_b)
            self.assertEqual(crypto_a, crypto_b, out.name)

    def test_video_single_file(self):
        if not bpy.app.build_options.codec_ffmpeg:
            self.skipTest("built without FFmpeg")
        frames = 10
        scene = orch_scene(frames)
        out = self.tmp / "video"
        out.mkdir()
        img = scene.render.image_settings
        img.media_type = 'VIDEO'
        img.file_format = 'FFMPEG'
        scene.render.ffmpeg.format = 'MPEG4'
        scene.render.ffmpeg.codec = 'H264'
        scene.render.filepath = str(out / "v_")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assert_finished(result)
        videos = [p for p in out.iterdir() if p.is_file()]
        self.assertEqual(len(videos), 1, videos)
        clip = bpy.data.movieclips.load(str(videos[0]))
        duration = clip.frame_duration
        bpy.data.movieclips.remove(clip)
        self.assertEqual(duration, frames)
        self.assertEqual(scene.render.image_settings.file_format, 'FFMPEG')

    def test_video_with_chunk_refused(self):
        scene = orch_scene(4)
        scene.render.image_settings.media_type = 'VIDEO'
        scene.render.image_settings.file_format = 'FFMPEG'
        scene.cycles.bevel_temporal_chunk = 2
        scene.render.filepath = str(self.tmp / "video" / "v_")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assertEqual(result["status"], 'REFUSED')
        self.assertTrue(any("video output needs chunk 0" in r for r in result["reasons"]), result)

    def check_replayed_against_stock(self, out_files, stock_files, groups):
        for out, ref in zip(out_files, stock_files):
            a, b = exr_channels(out), exr_channels(ref)
            for layer, view in groups:
                ca, cb = layer_combined(a, layer, view), layer_combined(b, layer, view)
                self.assertGreater(max_abs(ca, cb), 0.0, (out.name, layer, view))
                self.assertGreater(bevel_metrics.psnr(ca[..., :3], cb[..., :3]), 30.0,
                                   (out.name, layer, view))

    def test_two_view_layers(self):
        frames = 4
        scene = orch_scene(frames)
        scene.view_layers.new("Second").cycles.use_denoising = True
        scene.cycles.bevel_temporal_keep_cache = True
        stock = self.stock(scene, "stock")
        result, files, _ = self.run_temporal(scene, "temporal")
        self.assert_finished(result, frames, files)
        cache = default_cache(self.tmp / "temporal")
        self.assertEqual(len(list(cache.glob("Second..*.exr"))), frames)
        self.assertEqual(len(list(cache.glob("ViewLayer..*.exr"))), frames)
        self.check_replayed_against_stock(files, stock, [("ViewLayer", ""), ("Second", "")])

    def test_layers_with_own_denoise(self):
        """View layers that differ only in a per-layer denoise setting share one manifest: both
        bake complete and replay."""
        frames = 3
        scene = orch_scene(frames)
        second = scene.view_layers.new("Second")
        second.cycles.use_denoising = True
        second.cycles.denoising_store_passes = True
        scene.cycles.bevel_temporal_keep_cache = True
        result, files, _ = self.run_temporal(scene, "temporal")
        self.assert_finished(result, frames, files)
        cache = default_cache(self.tmp / "temporal")
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["frames"], {str(i): "complete" for i in range(1, frames + 1)})
        for layer in ("ViewLayer", "Second"):
            layer_combined(exr_channels(files[-1]), layer)

    def test_stereo_views(self):
        frames = 3
        scene = orch_scene(frames)
        scene.render.use_multiview = True
        scene.render.views_format = 'STEREO_3D'
        scene.cycles.bevel_temporal_keep_cache = True
        set_exr(scene)
        scene.render.image_settings.views_format = 'MULTIVIEW'  # both views in one EXR
        stock = self.stock(scene, "stock")
        result, files, _ = self.run_temporal(scene, "temporal")
        self.assert_finished(result, frames, files)
        cache = default_cache(self.tmp / "temporal")
        self.assertEqual(len(list(cache.glob("ViewLayer.left.*.exr"))), frames)
        self.assertEqual(len(list(cache.glob("ViewLayer.right.*.exr"))), frames)
        self.check_replayed_against_stock(files, stock, [("ViewLayer", "left"),
                                                         ("ViewLayer", "right")])

    # -- chunks and farms -------------------------------------------------------------------------

    def run_cli(self, blend: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        cmd = [bpy.app.binary_path, "--factory-startup", "-b", str(blend), "--threads",
               str(THREADS), "--python-expr", CLI_EXPR, "--", *args]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=900)
        if check:
            self.assertEqual(proc.returncode, 0, (proc.stdout + proc.stderr)[-3000:])
        return proc

    def test_chunked_equals_continuous(self):
        """Two farm bakes (1-7 and 4-12, one process each, one after the other) on one cache and
        two farm replays (1-6, 7-12) give exactly the frames of one whole-range run."""
        frames = 12
        scene = orch_scene(frames)
        set_exr(scene)
        scene.render.filepath = "//farm_out/f_"
        scene.cycles.bevel_temporal_cache_dir = "//farm_cache"
        blend = self.tmp / "farm.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        self.run_cli(blend, "--frames", "1", "7", "--stage", "BAKE", "--farm")
        self.run_cli(blend, "--frames", "4", "12", "--stage", "BAKE", "--farm")
        # BV-B3-7: one manifest per farm bake; the replay reads their union.
        self.assertEqual(sorted(p.name for p in (self.tmp / "farm_cache").glob("manifest*")),
                         ["manifest_1_7.json", "manifest_4_12.json"])
        self.assertEqual(manifest_frames(self.tmp / "farm_cache"),
                         {str(i): "complete" for i in range(1, frames + 1)})

        bpy.ops.wm.open_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        with contextlib.redirect_stdout(io.StringIO()):
            for span in ((1, 6), (7, 12)):
                result = self.bt.render_temporal_animation(scene, frames=span, stage="REPLAY",
                                                           farm=True)
                self.assert_finished(result)
        self.assertTrue((self.tmp / "farm_cache" / "manifest_1_7.json").exists(), "farm keeps all")
        farm = [self.tmp / "farm_out" / f"f_{i:04d}.exr" for i in range(1, frames + 1)]

        scene.cycles.bevel_temporal_cache_dir = ""
        result, whole, _ = self.run_temporal(scene, "whole")
        self.assert_finished(result, frames, whole)
        for a, b in zip(farm, whole):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)

        # Local chunks of 4 frames (records deleted as soon as no later frame needs them) give
        # the same frames too.
        scene.cycles.bevel_temporal_chunk = 4
        result, chunked, _ = self.run_temporal(scene, "chunked")
        self.assert_finished(result, frames, chunked)
        # Chunks 1-4, 5-8, 9-12: a frame replays once the frames up to 3 after it are baked.
        self.assertEqual(result["replayed"], [(1, 1), (2, 5), (6, 12)])
        for a, b in zip(chunked, whole):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)
        self.assertEqual(cache_dirs(self.tmp / "chunked"), [])

    def test_missing_halo_fails(self):
        frames = 10
        scene = orch_scene(frames)
        set_exr(scene)
        out = self.tmp / "farm"
        scene.render.filepath = str(out / "f_")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene, stage="BAKE", farm=True)
        self.assert_finished(result)
        cache = default_cache(out)
        (cache / "ViewLayer..000004.exr").unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene, frames=(7, 9), stage="REPLAY",
                                                       farm=True)
        self.assertEqual(result["status"], 'FAILED', result)
        self.assertIn("[4]", result["error"])
        self.assertFalse((out / "f_0007.exr").exists())
        self.assertTrue(cache.exists(), "farm runs never delete")

    # -- Shared output folders, concurrent farm bakes, resume ------------------------------------

    def test_two_blends_share_output_folder(self):
        """Two .blend files (a copy with another material) render into one output folder: each
        has its own cache, the second run never touches the first one's records, a replay of the
        first still equals its own run, and a cache of another file is refused, never used."""
        proj = self.tmp / "proj"
        proj.mkdir()
        scene = orch_scene(3)
        set_exr(scene)
        scene.render.filepath = "//render/shotA_"
        scene.cycles.bevel_temporal_keep_cache = True
        blend_a = proj / "a.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_a))
        scene = bpy.context.scene
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assert_finished(result)
        cache_a = Path(result["cache"])
        records_a = {p.name: p.read_bytes() for p in cache_a.glob("ViewLayer..*.exr")}
        self.assertEqual(len(records_a), 3)
        manifest_a = json.loads((cache_a / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(os.path.normcase(manifest_a["blend_path"]), os.path.normcase(str(blend_a)))
        self.assertEqual(manifest_a["scene"], "Scene")
        first_a = (proj / "render" / "shotA_0002.exr").read_bytes()

        mat = bpy.data.materials["DollyBoxMat"]
        mat.node_tree.nodes["Diffuse BSDF"].inputs["Color"].default_value = (0.8, 0.1, 0.1, 1.0)
        scene.render.filepath = "//render/shotB_"
        blend_b = proj / "b.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_b))
        scene = bpy.context.scene
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assert_finished(result)
        cache_b = Path(result["cache"])
        self.assertNotEqual(os.path.normcase(str(cache_a)), os.path.normcase(str(cache_b)))
        self.assertEqual({p.name: p.read_bytes() for p in cache_a.glob("ViewLayer..*.exr")},
                         records_a, "the other file's bake left these records alone")

        # The first file's replay reads its own records only.
        bpy.ops.wm.open_mainfile(filepath=str(blend_a))
        scene = bpy.context.scene
        (proj / "render" / "shotA_0002.exr").unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, stage="REPLAY"))
        self.assertEqual(max_abs(combined(proj / "render" / "shotA_0002.exr"),
                                 self._combined_bytes(first_a)), 0.0)

        # A cache folder of the other file: every stage refuses, nothing in it changes.
        scene.cycles.bevel_temporal_cache_dir = str(cache_b)
        before = {p.name: p.stat().st_mtime_ns for p in cache_b.iterdir()}
        for stage in ("ALL", "BAKE", "REPLAY", "CLEAN"):
            with self.subTest(stage=stage), contextlib.redirect_stdout(io.StringIO()):
                result = self.bt.render_temporal_animation(scene, stage=stage)
                self.assertEqual(result["status"], 'REFUSED', result)
                self.assertIn("belongs to", " ".join(result["reasons"]))
        self.assertEqual({p.name: p.stat().st_mtime_ns for p in cache_b.iterdir()}, before)

    def _combined_bytes(self, data: bytes) -> np.ndarray:
        path = self.tmp / "bytes_copy.exr"
        path.write_bytes(data)
        return combined(path)

    def test_concurrent_farm_bakes(self):
        """Two farm bakes of disjoint ranges run at the same time in two Blender processes on one
        cache (8 threads each): each writes its own range manifest, so neither loses the other's
        frames, and a farm replay of the whole range finds every frame baked."""
        frames, threads = 12, 8
        scene = orch_scene(frames)
        scene.render.threads = threads
        set_exr(scene)
        scene.render.filepath = "//farm_out/f_"
        scene.cycles.bevel_temporal_cache_dir = "//farm_cache"
        blend = self.tmp / "farm.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        procs = []
        for span in ((1, 6), (7, 12)):
            cmd = [bpy.app.binary_path, "--factory-startup", "-b", str(blend), "--threads",
                   str(threads), "--python-expr", CLI_EXPR, "--", "--frames", str(span[0]),
                   str(span[1]), "--stage", "BAKE", "--farm"]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, errors="replace"))
        for proc in procs:
            log, _ = proc.communicate(timeout=900)
            self.assertEqual(proc.returncode, 0, log[-3000:])
        cache = self.tmp / "farm_cache"
        self.assertEqual(sorted(p.name for p in cache.glob("manifest*")),
                         ["manifest_1_6.json", "manifest_7_12.json"])
        for name, span in (("manifest_1_6.json", (1, 6)), ("manifest_7_12.json", (7, 12))):
            manifest = json.loads((cache / name).read_text(encoding="utf-8"))
            self.assertEqual(manifest["frames"],
                             {str(i): "complete" for i in range(span[0], span[1] + 1)}, name)
        bpy.ops.wm.open_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, stage="REPLAY",
                                                                   farm=True))
        self.assertEqual(len(list((self.tmp / "farm_out").glob("f_*.exr"))), frames)

    def baked_frames(self):
        """Records the frames a bake renders (render_pre during the BAKE stage)."""
        rendered = []

        def record(scene_arg, *_):
            if _cycles.bevel_temporal_status()["stage"] == "BAKE":
                rendered.append(scene_arg.frame_current)

        return rendered, record

    def test_bake_resumes(self):
        """An interrupted bake resumes: records whose manifest status is complete and whose
        header matches the current settings stay, only the missing frames are rendered (plus one
        frame to check the settings when nothing is missing); with other settings every frame is
        baked again. ALL resumes the same way."""
        frames = 6
        scene = orch_scene(frames)
        set_exr(scene)
        out = self.tmp / "resume"
        scene.render.filepath = str(out / "f_")
        # A resume needs the .blend saved and unchanged since the bake.
        bpy.ops.wm.save_as_mainfile(filepath=str(self.tmp / "resume.blend"))
        scene = bpy.context.scene
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene, stage="BAKE")
        self.assert_finished(result)
        cache = Path(result["cache"])

        def interrupt(*lost):
            """Frame lost[0] never finished (status incomplete), the others' records are gone,
            and the run did not finish."""
            path = cache / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["frames"][str(lost[0])] = "incomplete"
            manifest["run"]["finished"] = False
            path.write_text(json.dumps(manifest), encoding="utf-8")
            for f in lost:
                (cache / f"ViewLayer..{f:06d}.exr").unlink()

        interrupt(4, 5)
        kept = {f: (cache / f"ViewLayer..{f:06d}.exr").stat().st_mtime_ns for f in (1, 2, 3, 6)}
        rendered, record = self.baked_frames()
        bpy.app.handlers.render_pre.append(record)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
            self.assertEqual(rendered, [4, 5])
            self.assertEqual({f: (cache / f"ViewLayer..{f:06d}.exr").stat().st_mtime_ns
                              for f in kept}, kept)
            self.assertEqual(manifest_frames(cache),
                             {str(i): "complete" for i in range(1, frames + 1)})

            # Nothing missing (of a run that did not finish): one frame checks the settings.
            set_run_finished(cache, False)
            rendered.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
            self.assertEqual(rendered, [1])

            # Other settings: every frame again.
            set_run_finished(cache, False)
            rendered.clear()
            scene.cycles.samples = BAKE_SPP + 1
            with contextlib.redirect_stdout(io.StringIO()):
                self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
            self.assertEqual(sorted(rendered), list(range(1, frames + 1)))

            # ALL resumes the bake, then replays every frame.
            interrupt(3)
            rendered.clear()
            result, files, _ = self.run_temporal(scene, "resume")
            self.assert_finished(result, frames, files)
            self.assertEqual(rendered, [3])
        finally:
            bpy.app.handlers.render_pre.remove(record)
            scene.cycles.samples = BAKE_SPP

    def test_render_job_runner(self):
        """The button runs the stages as render jobs (`TemporalJob`). Driven here with simulated
        render_complete / render_cancel handler calls (each "job" renders at once, there is no
        window in the background): it launches the next stage only once the job is over, gives
        the frames of a synchronous run, and a cancelled job (Esc) fails the run with the stage
        and the output settings restored and the cache kept."""
        frames = 3
        scene = orch_scene(frames)
        set_exr(scene)
        out = self.tmp / "job"
        scene.render.filepath = str(out / "f_")
        launched = []
        state = {"running": False}

        def launch(request):
            launched.append((request.frame_start, request.frame_end))
            with contextlib.redirect_stdout(io.StringIO()):
                self.bt._render_sync(request)
            state["running"] = True  # the job ends after its handler ran
            return True

        quiet = contextlib.redirect_stdout(io.StringIO())
        job = self.bt.TemporalJob(self.bt.temporal_run(scene), launch, lambda: state["running"])
        with quiet:
            job.start()
            self.assertEqual(launched, [(1, 3)])  # the bake
            job.on_render_complete(scene)
            job.poll()  # the job is still running: nothing moves
            self.assertEqual(launched, [(1, 3)])
            state["running"] = False
            job.poll()
            self.assertEqual(launched, [(1, 3), (1, 3)])  # the replay
            self.assertFalse(job.done)
            state["running"] = False
            job.on_render_complete(scene)
            job.poll()
        self.assertTrue(job.done)
        self.assert_finished(job.result, frames, sorted(out.glob("f_*.exr")))
        self.assertTrue(job.result["cache_deleted"])
        result, sync, _ = self.run_temporal(scene, "sync")
        self.assert_finished(result, frames, sync)
        for a, b in zip(sorted(out.glob("f_*.exr")), sync):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)

        # Esc during the bake: render_cancel.
        scene.render.filepath = str(out / "f_")
        launched.clear()
        job = self.bt.TemporalJob(self.bt.temporal_run(scene), launch, lambda: state["running"])
        with contextlib.redirect_stdout(io.StringIO()) as log:
            job.start()
            state["running"] = False
            job.on_render_cancel(scene)
            job.poll()
        self.assertTrue(job.done)
        self.assertEqual(launched, [(1, 3)])
        self.assertEqual(job.result["status"], 'FAILED', job.result)
        self.assertEqual(job.result["error"], self.bt.JOB_CANCELLED)
        self.assertIn("--frames 1 3 --stage ALL", job.result["resume"])
        self.assertIn("resume with", log.getvalue())
        self.assertTrue(Path(job.result["cache"]).is_dir())
        self.assertEqual(_cycles.bevel_temporal_status()["stage"], "NONE")
        self.assertEqual(Path(scene.render.filepath), out / "f_")
        self.assertEqual(scene.render.image_settings.file_format, 'OPEN_EXR_MULTILAYER')

        # A job that does not start fails the run at once.
        job = self.bt.TemporalJob(self.bt.temporal_run(scene, stage="REPLAY"),
                                  lambda request: False, lambda: False)
        with contextlib.redirect_stdout(io.StringIO()):
            job.start()
        self.assertTrue(job.done)
        self.assertIn("did not start", job.result["error"])
        self.assertEqual(_cycles.bevel_temporal_status()["stage"], "NONE")

    def test_unsaved_file_bakes_every_frame(self):
        """Without a saved .blend the bake cannot tell an edit the hash does not see (a material)
        from none: it never keeps records, every frame is baked again."""
        scene = orch_scene(3)
        set_exr(scene)
        scene.render.filepath = str(self.tmp / "unsaved" / "f_")
        rendered, record = self.baked_frames()
        bpy.app.handlers.render_pre.append(record)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
                self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
        finally:
            bpy.app.handlers.render_pre.remove(record)
        self.assertEqual(rendered, [1, 2, 3, 1, 2, 3])

    def test_chunk_failure_resumes_from_failed_chunk(self):
        """A chunked run whose bake fails (frame 5's record cannot be written) prints a resume
        command from the first frame not yet replayed; that run re-bakes only what it lacks (one
        frame of its first chunk checks the settings) and gives the frames of a whole run."""
        frames = 8
        scene = orch_scene(frames)
        scene.cycles.bevel_temporal_chunk = 2
        scene.cycles.bevel_temporal_radius = 1
        set_exr(scene)
        out = self.tmp / "chunkfail"
        scene.render.filepath = str(out / "f_")
        bpy.ops.wm.save_as_mainfile(filepath=str(self.tmp / "chunkfail.blend"))
        scene = bpy.context.scene
        cache = Path(self.bt.cache_dir(scene))
        # A folder where frame 5's record goes: the record cannot be written.
        block = cache / "ViewLayer..000005.exr"
        block.mkdir(parents=True)
        (block / "keep").write_bytes(b"x")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assertEqual(result["status"], 'FAILED', result)
        self.assertIn("frames not baked: 5", result["error"])
        self.assertEqual(result["replayed"], [(1, 1), (2, 3)])
        self.assertIn("--frames 4 8 --stage ALL", result["resume"])
        (block / "keep").unlink()
        block.rmdir()

        rendered, record = self.baked_frames()
        bpy.app.handlers.render_pre.append(record)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = self.bt.render_temporal_animation(scene, frames=(4, 8))
        finally:
            bpy.app.handlers.render_pre.remove(record)
        self.assert_finished(result)
        # Chunks 3-4 (kept: frame 3 checks the settings), 5-6 (6 kept), 7-8.
        self.assertEqual(rendered, [3, 5, 7, 8])
        resumed = [out / f"f_{i:04d}.exr" for i in range(1, frames + 1)]
        scene.cycles.bevel_temporal_chunk = 0
        result, whole, _ = self.run_temporal(scene, "whole")
        self.assert_finished(result, frames, whole)
        for a, b in zip(resumed, whole):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)

    # -- BV-B3-7 run marker: resume only an unfinished run -----------------------------------------

    def test_finished_cache_rebakes_not_resumes(self):
        """A cache kept from a finished run is never resumed: the screen texture is replaced on
        disk (neither the settings hash nor the .blend date can see it), and the next ALL bakes
        every frame again, so its frames show the new texture."""
        frames = 4
        scene = orch_scene(frames)
        set_exr(scene)
        scene.cycles.bevel_temporal_keep_cache = True
        tex = self.tmp / "screen.exr"
        bevel_metrics.write_exr(tex, np.full((8, 8, 4), (0.1, 0.8, 0.1, 1.0), np.float32))
        mat = bpy.data.materials["DollyBoxMat"]
        image_node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        image_node.image = bpy.data.images.load(str(tex))
        mat.node_tree.links.new(image_node.outputs["Color"],
                                mat.node_tree.nodes["Diffuse BSDF"].inputs["Color"])
        out = self.tmp / "kept"
        scene.render.filepath = str(out / "f_")
        blend = self.tmp / "kept.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assert_finished(result)
        cache = Path(result["cache"])
        first_run = run_marker(cache)
        self.assertIs(first_run["finished"], True)
        files = [out / f"f_{i:04d}.exr" for i in range(1, frames + 1)]
        stale = [combined(f) for f in files]

        # The texture changes on disk; a new session reads it again.
        bevel_metrics.write_exr(tex, np.full((8, 8, 4), (0.9, 0.1, 0.1, 1.0), np.float32))
        bpy.ops.wm.open_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        self.assertFalse(bpy.data.is_dirty)
        rendered, record = self.baked_frames()
        bpy.app.handlers.render_pre.append(record)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as log:
                result = self.bt.render_temporal_animation(scene)
        finally:
            bpy.app.handlers.render_pre.remove(record)
        self.assert_finished(result)
        self.assertEqual(sorted(rendered), list(range(1, frames + 1)))
        self.assertIn("every frame is baked again", log.getvalue())
        self.assertNotIn("resuming the bake", log.getvalue())
        for path, old in zip(files, stale):
            self.assertGreater(max_abs(combined(path), old), 0.05, path.name)
        second_run = run_marker(cache)
        self.assertIs(second_run["finished"], True)
        self.assertNotEqual(second_run["id"], first_run["id"])

    def test_unfinished_run_resumes(self):
        """A run that failed leaves its marker unfinished: the next bake resumes it and renders
        only the missing frame, then marks it finished. A farm range manifest carries its own
        marker: re-baking a finished range bakes it all again and leaves the other node's
        manifest and records alone."""
        frames = 6
        scene = orch_scene(frames)
        set_exr(scene)
        scene.render.filepath = str(self.tmp / "unfinished" / "f_")
        bpy.ops.wm.save_as_mainfile(filepath=str(self.tmp / "unfinished.blend"))
        scene = bpy.context.scene
        cache = Path(self.bt.cache_dir(scene))
        # A folder where frame 4's record goes: the record cannot be written, the bake fails.
        block = cache / "ViewLayer..000004.exr"
        block.mkdir(parents=True)
        (block / "keep").write_bytes(b"x")
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene, stage="BAKE")
        self.assertEqual(result["status"], 'FAILED', result)
        self.assertIn("frames not baked: 4", result["error"])
        failed = run_marker(cache)
        self.assertIs(failed["finished"], False)
        self.assertTrue(failed["id"])
        (block / "keep").unlink()
        block.rmdir()

        rendered, record = self.baked_frames()
        bpy.app.handlers.render_pre.append(record)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as log:
                self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
            self.assertEqual(rendered, [4])
            self.assertIn("resuming the bake, 5 frames kept", log.getvalue())
            resumed = run_marker(cache)
            self.assertIs(resumed["finished"], True)
            self.assertNotEqual(resumed["id"], failed["id"])
            self.assertEqual(manifest_frames(cache),
                             {str(i): "complete" for i in range(1, frames + 1)})

            # Farm: each range manifest has its own marker.
            scene.render.filepath = str(self.tmp / "farm" / "f_")
            farm_cache = Path(self.bt.cache_dir(scene))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assert_finished(self.bt.render_temporal_animation(
                    scene, frames=(4, 6), stage="BAKE", farm=True))
                self.assert_finished(self.bt.render_temporal_animation(
                    scene, frames=(1, 3), stage="BAKE", farm=True))
            self.assertIs(run_marker(farm_cache, "manifest_1_3.json")["finished"], True)
            self.assertIs(run_marker(farm_cache, "manifest_4_6.json")["finished"], True)
            other = (farm_cache / "manifest_4_6.json").read_bytes()
            other_records = {f: (farm_cache / f"ViewLayer..{f:06d}.exr").stat().st_mtime_ns
                             for f in (4, 5, 6)}
            rendered.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assert_finished(self.bt.render_temporal_animation(
                    scene, frames=(1, 3), stage="BAKE", farm=True))
            self.assertEqual(rendered, [1, 2, 3])
            self.assertEqual((farm_cache / "manifest_4_6.json").read_bytes(), other)
            self.assertEqual({f: (farm_cache / f"ViewLayer..{f:06d}.exr").stat().st_mtime_ns
                              for f in (4, 5, 6)}, other_records)
        finally:
            bpy.app.handlers.render_pre.remove(record)

    # -- BV-B3-7 saving and loading during a button run --------------------------------------------

    def test_save_during_run_keeps_user_settings(self):
        """A save during a button run (driven with simulated handler calls) writes the user's
        output settings, not the bake's: the reloaded file holds the user's path and format, the
        run's temporary settings are back after the save, and the save (which changes the .blend
        date between the bake and the replay) is not a scene change for the run."""
        frames = 3
        scene = orch_scene(frames)
        set_exr(scene)
        img = scene.render.image_settings
        img.color_depth = '16'
        img.exr_codec = 'DWAA'
        scene.render.use_sequencer = True
        out = self.tmp / "save"
        scene.render.filepath = str(out / "f_")
        blend = self.tmp / "save.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        user_path = scene.render.filepath
        user_img = flat_settings(scene.render.image_settings)
        user_ff = flat_settings(scene.render.ffmpeg)
        user_flags = (scene.render.use_compositing, scene.render.use_sequencer)
        # An older file date, so the save during the run gives it a new one.
        past = time.time() - 3600
        os.utime(blend, (past, past))

        state = {"running": False}
        seen = {}

        def launch(request):
            with contextlib.redirect_stdout(io.StringIO()):
                self.bt._render_sync(request)
            if not seen:  # the bake, its output settings in effect: Ctrl+S
                render = scene.render
                seen["before"] = (render.filepath, render.image_settings.file_format,
                                  render.use_sequencer)
                bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False)
                seen["after"] = (render.filepath, render.image_settings.file_format,
                                 render.use_sequencer)
            state["running"] = True
            return True

        job = self.bt.TemporalJob(self.bt.temporal_run(scene), launch, lambda: state["running"])
        self.bt.button_run_begin(job)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                job.start()
                job.on_render_complete(scene)
                state["running"] = False
                job.poll()  # the replay
                job.on_render_complete(scene)
                state["running"] = False
                job.poll()
        finally:
            self.bt.button_run_end(job)
        self.assertTrue(job.done)
        self.assert_finished(job.result, frames, sorted(out.glob("f_*.exr")))
        self.assertIn("_preview", seen["before"][0])
        self.assertEqual(seen["before"][1:], ('PNG', False))
        self.assertEqual(seen["after"], seen["before"], "temporary settings re-applied")
        self.assertGreater(os.stat(blend).st_mtime, past + 60)
        handlers = bpy.app.handlers
        for handler_list, fn in ((handlers.save_pre, self.bt._on_save_pre),
                                 (handlers.save_post, self.bt._on_save_post),
                                 (handlers.save_post_fail, self.bt._on_save_post_fail)):
            self.assertNotIn(fn, handler_list)
        self.assertFalse(self.bt.save_gate.active)

        bpy.ops.wm.open_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        self.assertEqual(scene.render.filepath, user_path)
        self.assertEqual(flat_settings(scene.render.image_settings), user_img)
        self.assertEqual(flat_settings(scene.render.ffmpeg), user_ff)
        self.assertEqual((scene.render.use_compositing, scene.render.use_sequencer), user_flags)

    def test_save_gate(self):
        """A save during a button run waits until the render job is inside the engine, and the
        engine does not return while the save runs; outside button runs and for previews the
        gate does nothing."""
        gate = self.bt._SaveGate()
        self.assertFalse(gate.engine_enter(True))
        gate.active = True
        self.assertFalse(gate.engine_enter(False))  # a preview render
        # No render job: the save goes at once.
        gate.begin_save(lambda: False)
        gate.end_save()

        events = []
        in_engine = threading.Event()
        left = threading.Event()

        def job_thread():
            time.sleep(0.3)
            entered = gate.engine_enter(True)
            events.append("enter")
            in_engine.set()
            time.sleep(0.1)
            gate.engine_leave(entered)
            events.append("leave")
            left.set()

        worker = threading.Thread(target=job_thread)
        worker.start()
        start = time.monotonic()
        gate.begin_save(lambda: True)  # the job runs, between frames
        events.append("saving")
        self.assertGreaterEqual(time.monotonic() - start, 0.25)
        self.assertTrue(in_engine.is_set())
        self.assertFalse(left.wait(0.5), "the engine returned during the save")
        events.append("saved")
        gate.end_save()
        self.assertTrue(left.wait(5.0))
        worker.join()
        self.assertEqual(events, ["enter", "saving", "saved", "leave"])

    def test_cancel_after_load(self):
        """Loading a file during a button run: at load_pre (the render job still runs) nothing
        changes, so a frame the job writes still goes to the cache as an 8-bit PNG; the operator's
        cancel(), which Blender calls after it stopped the job, ends the run: stage NONE, the
        user's settings back, handlers gone. A cancel after the old scene is freed raises
        nothing."""
        other = self.tmp / "other.blend"
        scene = orch_scene(3)
        set_exr(scene)
        user_path = str(self.tmp / "load" / "f_")
        scene.render.filepath = user_path
        bpy.ops.wm.save_as_mainfile(filepath=str(other))
        scene = bpy.context.scene
        op = self.bt.BEVEL_OT_render_temporal_animation

        class FakeOperator:
            _cleanup = op._cleanup
            cancel = op.cancel

            def __init__(self, job):
                self._job = job
                self._timer = None

        def start_run():
            job = self.bt.TemporalJob(self.bt.temporal_run(bpy.context.scene),
                                      lambda request: True, lambda: True)
            self.bt.button_run_begin(job)
            with contextlib.redirect_stdout(io.StringIO()):
                job.start()  # the bake job "runs"
            self.assertEqual(_cycles.bevel_temporal_status()["stage"], "BAKE")
            self.assertIn("_preview", bpy.context.scene.render.filepath)
            return job

        # load_pre while the bake job runs (simulated: Blender calls the handlers, then stops
        # the job, then calls cancel, then frees the old scene).
        job = start_run()
        for handler in list(bpy.app.handlers.load_pre):
            handler(str(other), None)
        self.assertEqual(_cycles.bevel_temporal_status()["stage"], "BAKE")
        self.assertIn("_preview", scene.render.filepath)
        self.assertEqual(scene.render.image_settings.file_format, 'PNG')
        self.assertFalse(scene.render.use_compositing)
        self.assertFalse(job.done)
        self.assertIn(job.on_render_complete, bpy.app.handlers.render_complete)
        self.assertIn(self.bt._on_save_pre, bpy.app.handlers.save_pre)
        with contextlib.redirect_stdout(io.StringIO()):
            FakeOperator(job).cancel(bpy.context)
        self.assertTrue(job.done)
        self.assertEqual(_cycles.bevel_temporal_status()["stage"], "NONE")
        self.assertEqual(scene.render.filepath, user_path)
        self.assertEqual(scene.render.image_settings.file_format, 'OPEN_EXR_MULTILAYER')
        self.assertNotIn(job.on_render_complete, bpy.app.handlers.render_complete)
        self.assertNotIn(self.bt._on_save_pre, bpy.app.handlers.save_pre)
        self.assertFalse(self.bt.save_gate.active)

        # The old scene is freed before cancel: cancel still raises nothing and ends the run.
        job = start_run()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                bpy.ops.wm.open_mainfile(filepath=str(other))
            with contextlib.redirect_stdout(io.StringIO()):
                FakeOperator(job).cancel(bpy.context)
        finally:
            self.bt.button_run_end(job)
        self.assertTrue(job.done)
        self.assertEqual(_cycles.bevel_temporal_status()["stage"], "NONE")
        self.assertNotIn(self.bt._on_save_pre, bpy.app.handlers.save_pre)
        self.assertFalse(self.bt.save_gate.active)

    def test_empty_output_path_refused(self):
        """No output path and no cache folder: the cache would land in the working folder."""
        scene = orch_scene(2)
        scene.render.filepath = ""
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene)
        self.assertEqual(result["status"], 'REFUSED', result)
        self.assertIn("set an output path or a cache folder", result["reasons"])
        self.assertFalse(os.path.exists(os.path.join(os.getcwd(), CACHE_DIR_NAME)))

    # -- cuts -------------------------------------------------------------------------------------

    def test_black_frame_is_cut(self):
        """Frame 6 renders all black (world, light and emitter off): it ends every window, so
        frames 1-5 equal a run whose scene ends at 5, and frame 6 is written as baked."""
        scene = orch_scene(8)
        keyed_black_frame(scene, 8, 6)
        stock = self.stock(scene, "stock")
        result, full, _ = self.run_temporal(scene, "full")
        self.assert_finished(result, 8, full)
        # BEVEL: BV-B5-7: as baked, the bake's own frame (its denoised black holds half subnormals,
        # ~5e-7, which the record decode keeps), black below the smallest normal half.
        self.assert_as_baked(full[5], stock[5], scene.cycles.samples)

        scene = orch_scene(5)
        keyed_black_frame(scene, 8, 6)
        result, short, _ = self.run_temporal(scene, "short")
        self.assert_finished(result, 5, short)
        for a, b in zip(full[:5], short):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)

    def assert_as_baked(self, frame, baked, samples: int):
        """`frame` is a cut written as baked: its Combined is the bake's frame (a stock render with
        the animated seed) within the record's precision (half(N v) / N: the smallest half step
        over N samples; a blend differs by more), and black (below the smallest normal half)."""
        self.assertLessEqual(max_abs(combined(frame), combined(baked)), 2.0 ** -24 / samples,
                             frame.name)
        self.assertLess(float(np.max(np.abs(combined(frame)[..., :3]))), 2.0 ** -14, frame.name)

    def test_marker_camera_cut(self):
        """A timeline marker switches the camera at 7: no window crosses 6|7, so frame 6 equals a
        run of frames <= 6 only (and differs without the marker)."""
        scene = orch_scene(10)
        marker_camera_cut(scene, 7)
        result, full, _ = self.run_temporal(scene, "full")
        self.assert_finished(result, 10, full)

        scene = orch_scene(6)
        marker_camera_cut(scene, 7)
        result, short, _ = self.run_temporal(scene, "short")
        self.assert_finished(result, 6, short)
        self.assertEqual(max_abs(combined(full[5]), combined(short[5])), 0.0)

        scene = orch_scene(10)
        result, uncut, _ = self.run_temporal(scene, "uncut")
        self.assert_finished(result, 10, uncut)
        self.assertGreater(max_abs(combined(uncut[5]), combined(short[5])), 0.0)

    def test_stale_cache_ignored(self):
        scene = orch_scene(4)
        set_exr(scene)
        scene.render.filepath = str(self.tmp / "a" / "f_")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
            # Samples changed: the cache is from other settings.
            scene.cycles.samples = BAKE_SPP + 1
            result = self.bt.render_temporal_animation(scene, stage="REPLAY")
        self.assertEqual(result["status"], 'FAILED')
        self.assertIn(STALE_ERROR, result["error"])
        scene.cycles.samples = BAKE_SPP

        # A material change saved after the bake: the hash cannot see it, the file date can.
        blend = self.tmp / "shot.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        scene.render.filepath = str(self.tmp / "b" / "f_")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
        mat = bpy.data.materials["DollyBoxMat"]
        mat.node_tree.nodes["Diffuse BSDF"].inputs["Color"].default_value = (0.8, 0.1, 0.1, 1.0)
        bpy.ops.wm.save_mainfile()
        baked_at = json.loads((default_cache(self.tmp / "b", "shot") / "manifest.json").read_text(
            "utf-8"))["blend_mtime"]
        os.utime(blend, (baked_at + 5, baked_at + 5))
        scene = bpy.context.scene
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.bt.render_temporal_animation(scene, stage="REPLAY")
        self.assertEqual(result["status"], 'FAILED')
        self.assertIn("scene changed since bake", result["error"])

        # Records of other settings in the cache folder are never used: frames 4-6 baked at 16 spp
        # stay beside frames 1-3 re-baked at 12 spp, and the replay equals a clean 12 spp run.
        scene = orch_scene(6)
        scene.cycles.bevel_temporal_cache_dir = str(self.tmp / "mixed_cache")
        scene.render.filepath = str(self.tmp / "mixed" / "f_")
        set_exr(scene)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE"))
            # A finished bake would be deleted first: this one did not finish.
            set_run_finished(self.tmp / "mixed_cache", False)
            scene.cycles.samples = 12
            self.assert_finished(self.bt.render_temporal_animation(scene, frames=(1, 3),
                                                                   stage="BAKE"))
            self.assert_finished(self.bt.render_temporal_animation(scene, frames=(1, 3),
                                                                   stage="REPLAY"))
        self.assertEqual(len(list((self.tmp / "mixed_cache").glob("ViewLayer..*.exr"))), 6)
        scene.cycles.bevel_temporal_cache_dir = str(self.tmp / "clean_cache")
        scene.render.filepath = str(self.tmp / "clean" / "f_")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, frames=(1, 3),
                                                                   stage="BAKE"))
            self.assert_finished(self.bt.render_temporal_animation(scene, frames=(1, 3),
                                                                   stage="REPLAY"))
        for i in range(1, 4):
            a = self.tmp / "mixed" / f"f_{i:04d}.exr"
            b = self.tmp / "clean" / f"f_{i:04d}.exr"
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)

    def test_time_remap(self):
        """Time remapping (old 100, new 50) renders and blends: STABLE flickers less than the
        per-frame render along the motion; ACCUMULATE's pre-denoise noise is lower than the
        per-frame noisy image's."""
        frames = 8
        scene = orch_scene(frames)
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 50
        scene.view_layers[0].use_pass_vector = True
        scene.view_layers[0].cycles.denoising_store_passes = True
        stock = self.stock(scene, "stock")
        result, files, _ = self.run_temporal(scene, "stable")
        self.assert_finished(result, frames, files)
        vectors = [bevel_metrics.read_exr_passes(p)["Vector"] for p in stock]
        everything = {"all": np.ones((ORCH_RES, ORCH_RES), dtype=bool)}
        per_frame = bevel_metrics.temporal_residual([combined(p) for p in stock], vectors,
                                                    everything)["all"]
        stable = bevel_metrics.temporal_residual([combined(p) for p in files], vectors,
                                                 everything)["all"]
        print(f"time remap residual: per-frame {per_frame:.3f}, STABLE {stable:.3f} levels")
        self.assertLess(stable, per_frame)
        # The remapped frames still blend (the vectors follow the remapped motion).
        change = np.mean([np.mean(np.abs(combined(a)[..., :3] - combined(b)[..., :3]))
                          for a, b in zip(files, stock)])
        self.assertGreater(change, 5e-4)
        with self.subTest(mode="ACCUMULATE"):
            scene.cycles.bevel_temporal_mode = 'ACCUMULATE'
            result, accum, _ = self.run_temporal(scene, "accumulate")
            self.assert_finished(result, frames, accum)
            # Reference: the per-frame render at 256 spp without denoising.
            scene.cycles.samples = 256
            scene.cycles.use_denoising = False
            scene.view_layers[0].cycles.use_denoising = False
            refs = [combined(p) for p in self.stock(scene, "reference")]
            single = [bevel_metrics.read_exr_passes(p)["Noisy Image"] for p in stock]
            accumulated = [bevel_metrics.read_exr_passes(p)["Noisy Image"] for p in accum]
            gain = bevel_metrics.noisy_gain(single, accumulated, refs)
            print(f"time remap ACCUMULATE pre-denoise gain {gain:.2f}x")
            self.assertGreater(gain, 1.0)

    def test_accumulate_denoiser_failure_keeps_cache(self):
        """A replay frame without a usable denoiser (test hook) fails the run: no output frame,
        the cache is kept and the resume line names the replay."""
        scene = orch_scene(2)
        scene.cycles.bevel_temporal_mode = 'ACCUMULATE'
        _cycles.bevel_temporal_test_fail_denoiser(True)
        try:
            result, files, _ = self.run_temporal(scene, "failed")
        finally:
            _cycles.bevel_temporal_test_fail_denoiser(False)
        self.assertEqual(result["status"], 'FAILED', result)
        self.assertIn("cannot create the denoiser", result["error"])
        self.assertEqual(files, [])
        self.assertFalse(result["cache_deleted"])
        self.assertTrue(Path(result["cache"]).is_dir())
        self.assertIn("--stage REPLAY", result["resume"])

    # -- BV-B3-10 BOTH ----------------------------------------------------------------------------

    def both_scene(self, frames: int, radius: int):
        scene = orch_scene(frames)
        scene.cycles.bevel_temporal_mode = 'BOTH'
        scene.cycles.bevel_temporal_radius = radius
        return scene

    def test_both_equals_manual_stack(self):
        """BOTH equals the STABLE files driver run on the ACCUMULATE replay's linear output (its
        Combined half-rounded as the fused replay rounds the accumulated view's colour) with the
        raw records' Vector, Depth and share. 7 frames with R 2 bake every frame in both runs, so
        every frame is interior (its baked frames within 2R are all there)."""
        frames, radius = 7, 2
        scene = self.both_scene(frames, radius)
        result, both, _ = self.run_temporal(scene, "both")
        self.assert_finished(result, frames, both)
        self.assertEqual(result["baked"], [1, frames])
        self.assertEqual(cache_dirs(self.tmp / "both"), [])

        scene.cycles.bevel_temporal_mode = 'ACCUMULATE'
        scene.cycles.bevel_temporal_keep_cache = True
        result, accum, _ = self.run_temporal(scene, "accum")
        self.assert_finished(result, frames, accum)
        records = sorted(default_cache(self.tmp / "accum").glob("ViewLayer..*.exr"))
        self.assertEqual(len(records), frames)

        oiio = bevel_metrics.oiio
        inputs = self.tmp / "inputs"
        inputs.mkdir()
        for i, (rec, out) in enumerate(zip(records, accum), start=1):
            path = inputs / f"in_{i:04d}.exr"
            _cycles.bevel_temporal_record_stable_exr(str(rec), str(path))
            inp = oiio.ImageInput.open(str(path))
            names = list(inp.spec().channelnames)
            data = np.array(inp.read_image("float"), dtype=np.float32)
            inp.close()
            rgb = combined(out)[..., :3].astype(np.float16).astype(np.float32)
            for c, channel in enumerate("RGB"):
                data[..., names.index(f"Bevel.Combined.{channel}")] = rgb[..., c]
            bevel_metrics.write_exr(path, data, tuple(names))
        driver_out = self.tmp / "driver"
        driver_out.mkdir()
        res = _cycles.bevel_temporal_stable_files(
            str(inputs / "in_%04d.exr"), 1, frames, str(driver_out), radius=radius)
        self.assertEqual(res["frames_with_share"], frames, res)
        worst = 0.0
        for i, (a, b) in enumerate(zip(both, accum), start=1):
            ref = bevel_metrics.read_exr_passes(driver_out / f"in_{i:04d}.exr")["rgba"][..., :3]
            out = combined(a)[..., :3]
            worst = max(worst, max_abs(out, ref))
            self.assertLessEqual(max_abs(out, ref), 1e-5, a.name)
            # STABLE changed the ACCUMULATE frame.
            self.assertGreater(max_abs(out, combined(b)[..., :3]), 1e-3, a.name)
        print(f"BOTH vs STABLE files driver on the ACCUMULATE output: max_abs {worst:.3g}")

    def test_both_halo_is_r(self):
        """ALL in BOTH bakes the frames plus R on each side (clamped to the scene range), like the
        other modes, and every frame replays, the end frames with a shorter accumulate window."""
        frames, radius = 12, 2
        scene = self.both_scene(frames, radius)
        scene.cycles.bevel_temporal_keep_cache = True
        result, files, _ = self.run_temporal(scene, "mid", frames=(5, 8))
        self.assert_finished(result, 4, files)
        self.assertEqual(result["baked"], [3, 10])
        cache = default_cache(self.tmp / "mid")
        self.assertEqual(sorted(int(f) for f, s in manifest_frames(cache).items()
                                if s == "complete"), list(range(3, 11)))
        self.assertEqual(len(list(cache.glob("ViewLayer..*.exr"))), 8)
        # At the scene's ends the halo is clamped.
        result, files, _ = self.run_temporal(scene, "ends", frames=(1, 2))
        self.assert_finished(result, 2, files)
        self.assertEqual(result["baked"], [1, 4])

    def test_both_farm_needs_2r(self):
        """A farm replay in BOTH needs 2R baked frames around each of its frames (R for the
        accumulated views it blends, R more for theirs): with frames t - 2R and t + 2R missing it
        fails naming exactly those two (both bounds of the check), once they are baked it
        renders."""
        frames, radius = 12, 2
        scene = self.both_scene(frames, radius)
        set_exr(scene)
        out = self.tmp / "farm"
        scene.render.filepath = str(out / "f_")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(
                scene, frames=(3, 9), stage="BAKE", farm=True))
            result = self.bt.render_temporal_animation(scene, frames=(6, 6), stage="REPLAY",
                                                       farm=True)
        self.assertEqual(result["status"], 'FAILED', result)
        self.assertIn("misses frames [2, 10] ", result["error"])
        self.assertFalse((out / "f_0006.exr").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            for f in (2, 10):
                self.assert_finished(self.bt.render_temporal_animation(
                    scene, frames=(f, f), stage="BAKE", farm=True))
            self.assert_finished(self.bt.render_temporal_animation(
                scene, frames=(6, 6), stage="REPLAY", farm=True))
        self.assertTrue((out / "f_0006.exr").exists())
        self.assertFalse((default_cache(out) / "accum").exists())

    def foreign_cache_files(self, cache: Path, layers=("ViewLayer",)) -> list[str]:
        """What the cache holds besides the raw bake records: an `accum` folder, or any .exr that
        is not the record of a (layer, frame) the cache's manifests list."""
        problems = ["accum"] if (cache / "accum").exists() else []
        listed = {int(f) for f in manifest_frames(cache)}
        raw = {Path(_cycles.bevel_temporal_record_path(str(cache), layer, "", f)).name
               for layer in layers for f in listed}
        problems += [str(p) for p in cache.rglob("*.exr")
                     if p.parent != cache or p.name not in raw]
        return problems

    def assert_only_raw_records(self, cache: Path, layers=("ViewLayer",)):
        self.assertEqual(self.foreign_cache_files(cache, layers), [])

    def test_both_writes_no_records(self):
        """During and after a BOTH run, the cache holds no .exr but the raw bake records."""
        frames = 6
        scene = self.both_scene(frames, 1)
        scene.cycles.bevel_temporal_keep_cache = True
        scene.cycles.bevel_temporal_chunk = 3
        out = self.tmp / "norec"
        scans = []

        def scan(*_):
            # Handler exceptions do not reach the test: collect, assert afterwards.
            if _cycles.bevel_temporal_status()["stage"] == "REPLAY":
                scans.append(self.foreign_cache_files(default_cache(out)))

        bpy.app.handlers.render_post.append(scan)
        try:
            result, files, _ = self.run_temporal(scene, "norec")
        finally:
            bpy.app.handlers.render_post.remove(scan)
        self.assert_finished(result, frames, files)
        self.assertEqual(scans, [[]] * frames)
        self.assert_only_raw_records(default_cache(out))

    def test_both_cleanup(self):
        """No `accum` folder is ever created; ALL removes the cache, and with the cache kept,
        CLEAN leaves nothing."""
        frames = 5
        scene = self.both_scene(frames, 1)
        result, files, _ = self.run_temporal(scene, "ok")
        self.assert_finished(result, frames, files)
        self.assertTrue(result["cache_deleted"])
        self.assertEqual(cache_dirs(self.tmp), [])

        scene.cycles.bevel_temporal_keep_cache = True
        result, files, _ = self.run_temporal(scene, "kept")
        self.assert_finished(result, frames, files)
        cache = default_cache(self.tmp / "kept")
        self.assertFalse((cache / "accum").exists())
        self.assertEqual(len(list(cache.glob("ViewLayer..*.exr"))), frames)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, stage="CLEAN"))
        self.assertFalse(cache.exists())
        self.assertEqual(cache_dirs(self.tmp / "kept"), [])

    def test_both_chunked_equals_continuous(self):
        """Chunks in BOTH bake R around the range but replay a frame only once the frames up to
        2R after it are baked (or the bake has ended), and keep the baked frames from 2R before
        the next frame; the frames equal a whole-range run bit for bit and the cache is gone
        afterwards."""
        frames = 10
        scene = self.both_scene(frames, 1)
        result, whole, _ = self.run_temporal(scene, "whole")
        self.assert_finished(result, frames, whole)
        scene.cycles.bevel_temporal_chunk = 3
        seen = []

        def count(scene_arg, *_):
            status = _cycles.bevel_temporal_status()
            if status["stage"] == "REPLAY":
                cache = default_cache(self.tmp / "chunked")
                seen.append(len(list(cache.glob("ViewLayer..*.exr"))))

        bpy.app.handlers.render_pre.append(count)
        try:
            result, chunked, _ = self.run_temporal(scene, "chunked")
        finally:
            bpy.app.handlers.render_pre.remove(count)
        self.assert_finished(result, frames, chunked)
        self.assertEqual(result["replayed"], [(1, 1), (2, 4), (5, 7), (8, 10)])
        for a, b in zip(chunked, whole):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)
        self.assertEqual(len(seen), frames)
        for baked in seen:
            # Baked records up to 2R before the next frame go: at most chunk + 4R remain.
            self.assertLessEqual(baked, 3 + 4 * 1, seen)
        self.assertEqual(cache_dirs(self.tmp / "chunked"), [])

    def test_both_two_view_layers(self):
        """Both view layers are replayed, without records."""
        frames = 3
        scene = self.both_scene(frames, 1)
        scene.view_layers.new("Second").cycles.use_denoising = True
        scene.cycles.bevel_temporal_keep_cache = True
        result, files, _ = self.run_temporal(scene, "temporal")
        self.assert_finished(result, frames, files)
        cache = default_cache(self.tmp / "temporal")
        self.assert_only_raw_records(cache, ("ViewLayer", "Second"))
        for path in files:
            channels = exr_channels(path)
            a = layer_combined(channels, "ViewLayer")
            b = layer_combined(channels, "Second")
            self.assertGreater(float(np.max(a[..., :3])), 0.0, path.name)
            self.assertGreater(float(np.max(b[..., :3])), 0.0, path.name)

    def test_both_concurrent_farm_replays(self):
        """Two farm replays of neighbouring ranges (1-6 and 7-12, R 1: the accumulated views they
        blend overlap at 6-7) run at the same time in two Blender processes on one baked cache:
        both finish, write no records, and their frames equal a whole-range run. 8 threads per
        process (16 in all)."""
        frames, threads = 12, 8
        scene = self.both_scene(frames, 1)
        scene.render.threads = threads
        set_exr(scene)
        scene.render.filepath = "//farm_out/f_"
        scene.cycles.bevel_temporal_cache_dir = "//farm_cache"
        blend = self.tmp / "farm.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        scene = bpy.context.scene
        with contextlib.redirect_stdout(io.StringIO()):
            self.assert_finished(self.bt.render_temporal_animation(scene, stage="BAKE", farm=True))
        procs = []
        for span in ((1, 6), (7, 12)):
            cmd = [bpy.app.binary_path, "--factory-startup", "-b", str(blend), "--threads",
                   str(threads), "--python-expr", CLI_EXPR, "--", "--frames", str(span[0]),
                   str(span[1]), "--stage", "REPLAY", "--farm"]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, errors="replace"))
        for proc in procs:
            log, _ = proc.communicate(timeout=900)
            self.assertEqual(proc.returncode, 0, log[-3000:])
        self.assert_only_raw_records(self.tmp / "farm_cache")
        farm = [self.tmp / "farm_out" / f"f_{i:04d}.exr" for i in range(1, frames + 1)]

        scene.cycles.bevel_temporal_cache_dir = ""
        result, whole, _ = self.run_temporal(scene, "whole")
        self.assert_finished(result, frames, whole)
        for a, b in zip(farm, whole):
            self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)

    def test_both_accumulate_failure_blocks_output(self):
        """A denoiser failure in a BOTH replay (no usable denoiser, test hook) fails the frame:
        no output frame, the cache is kept and the resume line names the replay."""
        scene = self.both_scene(3, 1)
        _cycles.bevel_temporal_test_fail_denoiser(True)
        try:
            result, files, _ = self.run_temporal(scene, "failed")
        finally:
            _cycles.bevel_temporal_test_fail_denoiser(False)
        self.assertEqual(result["status"], 'FAILED', result)
        self.assertIn("cannot create the denoiser", result["error"])
        self.assertEqual(files, [])
        self.assertEqual(result["replayed"], [])
        self.assertTrue(Path(result["cache"]).is_dir())
        self.assertIn("--stage REPLAY", result["resume"])

    def test_both_disk_guard(self):
        """BOTH holds only the baked records: chunks of 2 with R 1 replay a frame once 2R frames
        after it are baked, so 2 + 2 x 2 + 1 = 7 baked frames are held; a farm replay holds none."""
        scene = self.both_scene(12, 1)
        scene.cycles.bevel_temporal_chunk = 2
        saved = self.bt._free_bytes
        self.bt._free_bytes = lambda _path: 10 ** 9
        try:
            result, files, _ = self.run_temporal(scene, "disk")
            self.assertEqual(result["status"], 'REFUSED')
            self.assertIn("x 7 frames", result["reasons"][0])
            self.assertNotIn("accumulated", result["reasons"][0])
            self.assertEqual(files, [])
            # A replay writes nothing to the cache, so the guard does not refuse it (it fails for
            # want of a bake instead).
            result, _, _ = self.run_temporal(scene, "disk_replay", stage="REPLAY", farm=True)
            self.assertNotEqual(result["status"], 'REFUSED', result)
        finally:
            self.bt._free_bytes = saved

    # -- command line and UI ----------------------------------------------------------------------

    def test_cli_runs(self):
        scene = orch_scene(6)
        set_png(scene)
        scene.render.filepath = "//out/f_"
        blend = self.tmp / "cli.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend))
        proc = self.run_cli(blend, "--frames", "1", "4", "--stage", "ALL")
        out = self.tmp / "out"
        self.assertEqual(sorted(p.name for p in out.glob("f_*.png")),
                         [f"f_{i:04d}.png" for i in range(1, 5)])
        self.assertEqual(cache_dirs(self.tmp), [])
        self.assertIn("Bevel temporal: ALL 1-4 finished", proc.stdout)
        refused = self.run_cli(blend, "--frames", "0", "9", "--stage", "ALL", check=False)
        self.assertEqual(refused.returncode, 1, refused.stdout[-2000:])
        self.assertIn("Refused: frames 0-9 are not inside the scene range 1-6", refused.stdout)

    def draw_panel(self, scene) -> list:
        layout = FakeLayout()
        panel = type("Panel", (), {"layout": layout})()
        context = type("Context", (), {"scene": scene, "engine": 'CYCLES'})()
        bpy.types.CYCLES_RENDER_PT_bevel.draw(panel, context)
        return layout.log

    def test_ui_panel_draws(self):
        scene = orch_scene(2)
        self.bt.last_status = "ALL 1-2 finished"
        log = self.draw_panel(scene)
        props = [name for kind, name in log if kind == "prop"]
        for name in ("bevel_temporal", "bevel_temporal_mode", "bevel_temporal_radius",
                     "bevel_temporal_cache_dir"):
            self.assertIn(name, props)
        self.assertIn(("operator", "bevel.render_temporal_animation"), log)
        self.assertTrue(any(kind == "label" and "ALL 1-2 finished" in text
                            for kind, text in log), log)

        scene.cycles.bevel_temporal = False
        props = [name for kind, name in self.draw_panel(scene) if kind == "prop"]
        self.assertIn("bevel_temporal", props)
        self.assertNotIn("bevel_temporal_mode", props)

        scene.cycles.bevel_mode = 'STOCK'
        log = self.draw_panel(scene)
        self.assertFalse(any(kind == "prop" and name.startswith("bevel_temporal")
                             for kind, name in log), log)
        self.assertNotIn(("operator", "bevel.render_temporal_animation"), log)
        self.bt.last_status = ""


# BEVEL: BV-B5-7 begin

# -- BV-B5-7 temporal work during the bake (`bevel_temporal_overlap`) ------------------------------

OVERLAP_FRAMES = 14
OVERLAP_OUTPUT = (4, 11)
# BEVEL: BV-B5-7 -- test-only: fakes the system memory figure (GB) the overlap guard reads.
MEMORY_ENV = "BEVEL_TEST_SYSTEM_MEMORY_GB"


def overlap_scene(mode: str) -> bpy.types.Scene:
    """The dolly at 96 px, 16 spp, R 3, frames 1-14 with a camera cut at 8 and a black frame at
    10 (output 4-11 bakes 1-14)."""
    scene = orch_scene(OVERLAP_FRAMES)
    scene.cycles.bevel_temporal_mode = mode
    scene.cycles.bevel_temporal_radius = 3
    marker_camera_cut(scene, 8)
    keyed_black_frame(scene, OVERLAP_FRAMES, 10)
    return scene


def overlap_files_diff(a: list, b: list) -> float:
    """Largest difference over every channel of matching frame files (inf when the frame sets or
    channels differ)."""
    if [p.name for p in a] != [p.name for p in b] or not a:
        return float("inf")
    worst = 0.0
    for pa, pb in zip(a, b):
        ca, cb = exr_channels(pa), exr_channels(pb)
        if sorted(ca) != sorted(cb):
            return float("inf")
        for key in ca:
            worst = max(worst, max_abs(ca[key], cb[key]))
    return worst


def overlap_run(scene, out: Path, cache: Path, overlap: bool, cancel_at: int = 0,
                configure: bool = True, wait_worker: bool = False) -> dict:
    """Render Temporal Animation of the output frames into `out` with cache folder `cache`; with
    `cancel_at`, Esc (the render break) during the bake of that frame. `configure` False: the
    scene is already set up (a saved file stays unchanged, so its run can resume). `wait_worker`:
    the bake of `cancel_at` starts only once the worker has finished a frame (20 ms polls, 60 s;
    STABLE only, whose worker needs no denoise served by the bake), so Esc always finds it holding
    results; `worker_wait` in the result: the seconds waited, or "timeout"."""
    from cycles import bevel_temporal as bt
    out.mkdir(parents=True, exist_ok=True)
    if configure:
        scene.cycles.bevel_temporal_overlap = overlap
        scene.cycles.bevel_temporal_cache_dir = str(cache)
        set_exr(scene)
        scene.render.filepath = str(out / "f_")
    raised = []
    waited = {}

    def wait_for_worker(*_):
        if (wait_worker and not waited and bpy.context.scene.frame_current == cancel_at
                and _cycles.bevel_temporal_status()["stage"] == "BAKE"):
            t0 = time.monotonic()
            waited["worker_wait"] = "timeout"
            while time.monotonic() - t0 < 60.0:
                if _cycles.bevel_temporal_overlap_status()["done"] > 0:
                    waited["worker_wait"] = round(time.monotonic() - t0, 3)
                    break
                time.sleep(0.02)

    def cancel_in_sampling(stats, *_):
        if (cancel_at and bpy.context.scene.frame_current == cancel_at and not raised
                and _cycles.bevel_temporal_status()["stage"] == "BAKE"
                and isinstance(stats, str) and "Sample " in stats):
            raised.append(stats)
            signal.raise_signal(signal.SIGINT)

    bpy.app.handlers.render_pre.append(wait_for_worker)
    bpy.app.handlers.render_stats.append(cancel_in_sampling)
    try:
        result = bt.render_temporal_animation(scene, frames=OVERLAP_OUTPUT)
    finally:
        bpy.app.handlers.render_stats.remove(cancel_in_sampling)
        bpy.app.handlers.render_pre.remove(wait_for_worker)
    return {"raised": bool(raised), "result": result, **waited,
            "overlap": dict(_cycles.bevel_temporal_overlap_status()),
            "files": [str(f) for f in sorted(out.glob("f_*.exr"))]}


def overlap_child(out: Path, scenario: str) -> int:
    """BV-B5-7 runs that need the render break (Esc) or a saved file, in a child process; prints
    `OVERLAP_CHILD <json>`."""
    info = {}
    if scenario == "esc_stable":
        # STABLE: output 4 is ready once frames 1-7 are baked, so at bake frame 9 the worker is
        # computing or holding results when Esc arrives.
        scene = overlap_scene('STABLE')
        scene.cycles.samples = CANCEL_SPP
        info = overlap_run(scene, out / "esc", out / "cache", True, cancel_at=9, wait_worker=True)
    elif scenario == "stale":
        # Esc a run, change a material (the settings hash stays), run again with the switch on:
        # it must equal a fresh run of the changed scene with the switch off.
        scene = overlap_scene('STABLE')
        scene.cycles.samples = CANCEL_SPP
        first = overlap_run(scene, out / "first", out / "cache", True, cancel_at=9,
                            wait_worker=True)
        emit = bpy.data.materials["DollyMarkerEmit"].node_tree.nodes["Emission"].inputs[0]
        emit.default_value = (0.1, 0.9, 0.2, 1.0)

        # A slow frame start (a heavy scene's sync): the record of frame k is on disk well before
        # frame k + 1 starts and marks its old record incomplete, so the worker always sees the
        # earlier run's "complete" status of the next frame.
        def slow_frame_start(*_):
            if _cycles.bevel_temporal_status()["stage"] == "BAKE":
                time.sleep(0.5)

        bpy.app.handlers.render_pre.append(slow_frame_start)
        try:
            on = overlap_run(scene, out / "on", out / "cache", True)
        finally:
            bpy.app.handlers.render_pre.remove(slow_frame_start)
        off = overlap_run(scene, out / "off", out / "cache_off", False)
        info = {"first": first, "on": on, "off": off,
                "diff": overlap_files_diff([Path(f) for f in on["files"]],
                                           [Path(f) for f in off["files"]])}
    elif scenario in ("resume", "resume_race"):
        # A saved, unchanged file: Esc, then the same run again resumes the kept frames; with the
        # switch on it must equal a fresh run with it off.
        scene = overlap_scene('BOTH')
        scene.cycles.samples = CANCEL_SPP
        off = overlap_run(scene, out / "off", out / "cache_off", False)
        # The run's settings, saved: the cancelled run and its resume use the file as saved.
        scene.cycles.bevel_temporal_overlap = True
        scene.cycles.bevel_temporal_cache_dir = str(out / "cache")
        set_exr(scene)
        (out / "first").mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out / "first" / "f_")
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "resume.blend"))
        scene = bpy.context.scene
        first = overlap_run(scene, out / "first", out / "cache", True, cancel_at=9,
                            configure=False)
        if scenario == "resume_race":
            # N1: every read of the baked frames is slow, so the last bake-time read is still in
            # flight when the bake finishes.
            _cycles.bevel_temporal_overlap_test(0, False, 1500)
        try:
            on = overlap_run(scene, out / "first", out / "cache", True, configure=False)
        finally:
            _cycles.bevel_temporal_overlap_test(0, False, 0)
        info = {"first": first, "on": on, "off": off,
                "diff": overlap_files_diff([Path(f) for f in on["files"]],
                                           [Path(f) for f in off["files"]])}
    print("OVERLAP_CHILD " + json.dumps(info, default=str), flush=True)
    return 0


class TestBevelTemporalOverlap(unittest.TestCase):
    """BV-B5-7: with `bevel_temporal_overlap` on, a whole-range Render Temporal Animation runs the
    replay's computation during the bake; the output files equal a run with it off."""

    run_temporal = TestBevelTemporalOrchestration.run_temporal
    assert_finished = TestBevelTemporalOrchestration.assert_finished

    def setUp(self):
        TestBevelTemporalOrchestration.setUp(self)
        # BEVEL: BV-B5-7 -- the worker is armed only with 48 GB of system memory or more: these
        # tests (and their child processes) fake 64 GB so they run the same on any machine.
        self.old_memory_env = os.environ.get(MEMORY_ENV)
        os.environ[MEMORY_ENV] = "64"

    def tearDown(self):
        if self.old_memory_env is None:
            os.environ.pop(MEMORY_ENV, None)
        else:
            os.environ[MEMORY_ENV] = self.old_memory_env
        self.bt.overlap_test_budget_kib = 0
        _cycles.bevel_temporal_overlap_test(0, False)
        _cycles.bevel_temporal_test_fail_denoiser(False)
        _cycles.bevel_temporal_test_poison_frame(0)
        TestBevelTemporalOrchestration.tearDown(self)

    def test_overlap_on_by_default(self):
        """BV-B5-7: overlap is on by default in Bevel mode; a run that leaves the switch
        alone arms the worker on machines with 64 GB RAM."""
        scene = overlap_scene('BOTH')
        self.assertIs(scene.cycles.bevel_temporal_overlap, True)
        self.assertEqual(scene.cycles.bevel_mode, 'BEVEL')
        self.bt.last_overlap_status = None
        result, files, out = self.run_temporal(scene, "default", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, files)
        status = self.bt.last_overlap_status
        self.assertIsNotNone(status, out)
        self.assertEqual(status["taken"], 8, status)
        self.assertNotIn("Blend During the Bake skipped", out)
        self.assertEqual(self.bt.last_overlap_skip, "")

    def test_overlap_skipped_under_48_gb(self):
        """Under 48 GB of system memory the switch acts as off: the worker is not armed, one INFO
        line says why, and the output equals a run at 64 GB."""
        scene = overlap_scene('STABLE')
        self.assertIs(scene.cycles.bevel_temporal_overlap, True)
        result, armed, _ = self.run_temporal(scene, "mem64", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, armed)
        self.assertEqual(self.bt.last_overlap_status["taken"], 8)

        os.environ[MEMORY_ENV] = "32"
        self.bt.last_overlap_status = None
        result, skipped, out = self.run_temporal(scene, "mem32", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, skipped)
        line = "Blend During the Bake skipped: 32.0 GB system memory (< 48 GB installed)"
        # One INFO line; the run's status line (Bevel panel, operator report) also names it.
        self.assertEqual(out.splitlines().count("Bevel temporal: " + line), 1, out)
        self.assertIsNone(self.bt.last_overlap_status)
        self.assertFalse(_cycles.bevel_temporal_overlap_status()["armed"])
        self.assertFalse(_cycles.bevel_temporal_overlap_status()["worker_alive"])
        self.assertEqual(self.bt.last_overlap_skip, line)
        self.assertEqual(result["overlap_skipped"], line)
        self.assertIn(line, self.bt.last_status)
        self.assert_identical(armed, skipped)

    def test_overlap_denormal_black_frame_is_cut(self):
        """The black frame's denoised colour holds only half subnormals (~5e-7). Blender runs its
        render threads with flush-to-zero / denormals-are-zero, the worker thread started
        without; the record decode keeps the subnormals on every thread and the cut test treats
        everything below the smallest normal half as black, so frame 6 is a cut, written as baked,
        with the switch off and on alike: it ends frame 5's window (frames 1-5 equal a run whose
        scene ends at 5; a lit frame 6 would join it), and frame 5 is blended."""
        scene = orch_scene(8)
        keyed_black_frame(scene, 8, 6)
        stock = TestBevelTemporalOrchestration.stock(self, scene, "stock")
        scene.cycles.bevel_temporal_overlap = False
        result, off, _ = self.run_temporal(scene, "black_off")
        self.assert_finished(result, 8, off)
        scene.cycles.bevel_temporal_overlap = True
        self.bt.last_overlap_status = None
        result, on, _ = self.run_temporal(scene, "black_on")
        self.assert_finished(result, 8, on)
        self.assertEqual(self.bt.last_overlap_status["taken"], 8)
        self.assert_identical(off, on)
        samples = scene.cycles.samples
        short_scene = orch_scene(5)
        keyed_black_frame(short_scene, 8, 6)
        short_scene.cycles.bevel_temporal_overlap = False
        result, short, _ = self.run_temporal(short_scene, "black_short")
        self.assert_finished(result, 5, short)
        for files in (off, on):
            TestBevelTemporalOrchestration.assert_as_baked(self, files[5], stock[5], samples)
            self.assertGreater(max_abs(combined(files[4]), combined(stock[4])), 1e-3)
            for a, b in zip(files[:5], short):
                self.assertEqual(max_abs(combined(a), combined(b)), 0.0, a.name)

    def test_overlap_nan_frame_is_cut(self):
        """A record whose denoised colour holds NaN and +-Inf (the bake writes
        them into frame 6 through a test hook: the film never does) is a cut, written as baked, with
        the switch off and on alike: frames 1-5 equal a run whose scene ends at 5, frame 6 keeps
        its non-finite pixels, and both runs' files are identical bit for bit."""
        def frames_equal(a, b):
            ca, cb = exr_channels(a), exr_channels(b)
            self.assertEqual(sorted(ca), sorted(cb), a.name)
            for key in ca:
                self.assertTrue(np.array_equal(ca[key], cb[key], equal_nan=True), (a.name, key))

        runs = {}
        for overlap in (False, True):
            scene = orch_scene(8)
            scene.cycles.bevel_temporal_overlap = overlap
            _cycles.bevel_temporal_test_poison_frame(6)
            self.bt.last_overlap_status = None
            result, files, _ = self.run_temporal(scene, f"nan_{overlap}")
            _cycles.bevel_temporal_test_poison_frame(0)
            self.assert_finished(result, 8, files)
            if overlap:
                self.assertEqual(self.bt.last_overlap_status["taken"], 8)
            runs[overlap] = files
        scene = orch_scene(5)
        result, short, _ = self.run_temporal(scene, "nan_short")
        self.assert_finished(result, 5, short)
        for overlap, files in runs.items():
            with self.subTest(overlap=overlap):
                for a, b in zip(files[:5], short):
                    frames_equal(a, b)
                self.assertEqual(int(np.sum(~np.isfinite(combined(files[5])[..., :3]))), 3)
        for a, b in zip(runs[False], runs[True]):
            frames_equal(a, b)

    def test_system_memory_figure(self):
        """The real figure comes from Cycles' `system_physical_ram()`; the env var fakes it."""
        real = _cycles.bevel_system_memory()
        self.assertGreater(real, 1 << 30)
        os.environ.pop(MEMORY_ENV, None)
        self.assertEqual(self.bt.system_memory_bytes(), real)
        self.assertEqual(self.bt.system_memory_gb(), round(real / (1 << 30)))
        # Compare raw RAM against 44 GiB; a 48 GB machine reads under 48 GiB (Linux
        # 46.8-47.4), so it still arms. The displayed figure is rounded.
        for gb, armed in (("47.6", True), ("46.9", True), ("44", True), ("43.9", False),
                          ("43", False), ("40", False), ("32", False)):
            os.environ[MEMORY_ENV] = gb
            with self.subTest(gb=gb):
                self.assertEqual(self.bt.overlap_memory_skip() == "", armed)
        os.environ[MEMORY_ENV] = "43"
        self.assertEqual(self.bt.overlap_memory_skip(),
                         "Blend During the Bake skipped: 43.0 GB system memory (< 48 GB installed)")
        os.environ[MEMORY_ENV] = "43.6"
        self.assertEqual(self.bt.overlap_memory_skip(),
                         "Blend During the Bake skipped: 43.6 GB system memory (< 48 GB installed)")
        # M-6: an unknown figure (0) says so.
        os.environ[MEMORY_ENV] = "0"
        self.assertEqual(self.bt.system_memory_text(), "unknown")
        self.assertEqual(self.bt.overlap_memory_skip(),
                         "Blend During the Bake skipped: system memory unknown")
        # M-2: a malformed value is ignored with one warning; the real figure is used.
        for bad in ("abc", "-5", "nan", "inf"):
            os.environ[MEMORY_ENV] = bad
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(self.bt.system_memory_bytes(), real)
                self.assertEqual(self.bt.system_memory_bytes(), real)
            self.assertEqual(buf.getvalue().count("ignoring " + MEMORY_ENV), 1, (bad, buf.getvalue()))

    def test_overlap_armed_at_46_9_gb(self):
        """A 48 GB Linux machine (46.9 GiB reported) arms the worker; 43 GB skips it."""
        scene = overlap_scene('STABLE')
        os.environ[MEMORY_ENV] = "46.9"
        self.bt.last_overlap_status = None
        result, files, out = self.run_temporal(scene, "mem469", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, files)
        self.assertEqual(self.bt.last_overlap_status["taken"], 8)
        self.assertNotIn("Blend During the Bake skipped", out)
        os.environ[MEMORY_ENV] = "43"
        self.bt.last_overlap_status = None
        result, files, out = self.run_temporal(scene, "mem43", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, files)
        self.assertIsNone(self.bt.last_overlap_status)
        self.assertIn("Blend During the Bake skipped: 43.0 GB system memory (< 48 GB installed)", out)

    def run_pair(self, scene, name: str, **kwargs):
        """The run with the switch off, then on: (files off, files on, result on, status on)."""
        scene.cycles.bevel_temporal_overlap = False
        result, off, _ = self.run_temporal(scene, name + "_off", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, off)
        scene.cycles.bevel_temporal_overlap = True
        self.bt.last_overlap_status = None
        result, on, out = self.run_temporal(scene, name + "_on", frames=OVERLAP_OUTPUT, **kwargs)
        return off, on, result, self.bt.last_overlap_status, out

    def assert_identical(self, off, on):
        self.assertEqual([p.name for p in on], [p.name for p in off])
        for a, b in zip(on, off):
            ca, cb = exr_channels(a), exr_channels(b)
            self.assertEqual(sorted(ca), sorted(cb), a.name)
            for key in ca:
                self.assertEqual(max_abs(ca[key], cb[key]), 0.0, (a.name, key))

    def test_overlap_output_identical(self):
        for mode in ('STABLE', 'ACCUMULATE', 'BOTH'):
            with self.subTest(mode=mode):
                off, on, result, status, _ = self.run_pair(overlap_scene(mode), mode)
                self.assert_finished(result, 8, on)
                self.assert_identical(off, on)
                self.assertEqual(status["done"], 8, status)
                self.assertEqual(status["taken"], 8, status)
                self.assertFalse(status["failed"], status)

    def test_overlap_frames_in_order(self):
        _off, _on, result, status, _ = self.run_pair(overlap_scene('BOTH'), "order")
        self.assert_finished(result)
        self.assertEqual(status["computed"], list(range(4, 12)))

    def test_overlap_replay_skips_compute(self):
        """Every replayed frame takes the worker's result (no computation in the replay), and in
        BOTH the worker's view denoises ran on the bake's and the replay's sessions."""
        _off, _on, result, status, out = self.run_pair(overlap_scene('BOTH'), "skip")
        self.assert_finished(result)
        self.assertEqual(status["taken"], 8, status)
        # The bake's session served some of the worker's denoises (between bake frames).
        self.assertGreater(status["served_bake"], 0, status)
        self.assertIn("8 frames blended during the bake, 8 used", out)

    def test_overlap_memory_budget_spills_or_pauses(self):
        scene = overlap_scene('BOTH')
        # A result is ~252 KiB at 96 px (RGB + denoised Combined): the budget holds one frame.
        self.bt.overlap_test_budget_kib = 300
        off, on, result, status, _ = self.run_pair(scene, "spill")
        self.assert_finished(result, 8, on)
        self.assertGreater(status["spilled"], 0, status)
        self.assertLessEqual(status["peak_bytes"], 300 << 10, status)
        self.assert_identical(off, on)
        self.assertFalse((Path(result["cache"]) / "_overlap").exists())
        # Without disk room the worker pauses; the replay computes the rest.
        _cycles.bevel_temporal_overlap_test(0, True)
        scene.cycles.bevel_temporal_overlap = True
        result, paused, _ = self.run_temporal(scene, "paused", frames=OVERLAP_OUTPUT)
        status = self.bt.last_overlap_status
        self.assert_finished(result, 8, paused)
        self.assertGreater(status["paused_at"], 0, status)
        self.assertEqual(status["spilled"], 0, status)
        self.assert_identical(off, paused)

    def run_child(self, scenario: str) -> dict:
        out = self.tmp / scenario
        out.mkdir()
        cmd = [bpy.app.binary_path, "--background", "--factory-startup", "--threads",
               str(THREADS), "--python", str(Path(__file__).resolve()), "--",
               "--overlap-child", str(out), scenario]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=1800)
        text = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, text[-3000:])
        line = next(l for l in text.splitlines() if l.startswith("OVERLAP_CHILD "))
        info = json.loads(line[len("OVERLAP_CHILD "):])
        info["text"] = text
        return info

    def assert_cancelled_clean(self, run: dict):
        self.assertTrue(run["raised"], run)
        result = run["result"]
        self.assertEqual(result["status"], 'FAILED', result)
        # The worker is gone: no native thread, discarded, nothing held, no spill folder.
        self.assertFalse(run["overlap"]["worker_alive"], run)
        self.assertFalse(run["overlap"]["armed"], run)
        self.assertEqual(run["overlap"]["held_bytes"], 0, run)
        cache = Path(result["cache"])
        self.assertFalse((cache / "_overlap").exists())
        self.assertIn("--stage ALL", result["resume"])

    def test_overlap_esc_mid_bake(self):
        info = self.run_child("esc_stable")
        # The bake of frame 9 waited for the worker's first frame (and did not time out).
        self.assertIn("worker_wait", info)
        self.assertNotEqual(info["worker_wait"], "timeout", info)
        self.assert_cancelled_clean(info)
        # Esc came while the worker had output frames in hand.
        self.assertGreater(info["overlap"]["done"], 0, info)
        cache = Path(info["result"]["cache"])
        self.assertEqual([f.name for f in record_files(cache)],
                         [f"ViewLayer..{k:06d}.exr" for k in range(1, 9)])
        self.assertIn("Bevel temporal: resume with:", info["text"])

    def test_overlap_stale_records_never_used(self):
        """Records of an earlier, cancelled run (same settings hash, a changed material) are
        never blended: the worker uses only frames this run baked."""
        info = self.run_child("stale")
        self.assertIn("worker_wait", info["first"])
        self.assertNotEqual(info["first"]["worker_wait"], "timeout", info["first"])
        self.assert_cancelled_clean(info["first"])
        self.assertEqual(info["on"]["result"]["status"], 'FINISHED', info["on"])
        self.assertEqual(info["off"]["result"]["status"], 'FINISHED', info["off"])
        self.assertEqual(len(info["on"]["files"]), 8)
        self.assertEqual(info["diff"], 0.0, info)
        self.assertGreater(info["on"]["overlap"]["taken"], 0, info["on"])

    def test_overlap_resume_identical(self):
        """A resumed run (kept frames of the cancelled run) with the switch on equals a fresh run
        with it off; kept frames are used only once the bake has finished."""
        info = self.run_child("resume")
        self.assert_cancelled_clean(info["first"])
        self.assertIn("resuming the bake", info["text"])
        self.assertEqual(info["on"]["result"]["status"], 'FINISHED', info["on"])
        self.assertEqual(info["diff"], 0.0, info)
        self.assertGreater(info["on"]["overlap"]["taken"], 0, info["on"])

    def test_overlap_resume_bake_end_race(self):
        """N1: the bake ends while the worker's last bake-time read is in flight; the kept frames
        are used only after a read made after the bake: the worker still hands frames over and the
        output equals a fresh run with the switch off."""
        info = self.run_child("resume_race")
        self.assert_cancelled_clean(info["first"])
        self.assertIn("resuming the bake", info["text"])
        self.assertEqual(info["on"]["result"]["status"], 'FINISHED', info["on"])
        self.assertEqual(info["diff"], 0.0, info)
        self.assertFalse(info["on"]["overlap"]["failed"], info["on"])
        self.assertGreater(info["on"]["overlap"]["taken"], 0, info["on"])

    def test_overlap_two_view_layers(self):
        scene = overlap_scene('BOTH')
        scene.view_layers.new("Second").cycles.use_denoising = True
        off, on, result, status, _ = self.run_pair(scene, "layers")
        self.assert_finished(result, 8, on)
        self.assert_identical(off, on)
        self.assertEqual(status["taken"], 16, status)

    def test_overlap_failure_keeps_resume(self):
        scene = overlap_scene('BOTH')
        scene.cycles.bevel_temporal_overlap = False
        result, off, _ = self.run_temporal(scene, "fail_off", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, off)
        # A failure of the worker alone (test hook at output frame 6): the worker stops and the
        # replay computes frames 6-11 itself; the output is unchanged.
        scene.cycles.bevel_temporal_overlap = True
        _cycles.bevel_temporal_overlap_test(6, False)
        result, worker_failed, _ = self.run_temporal(scene, "fail_worker", frames=OVERLAP_OUTPUT)
        _cycles.bevel_temporal_overlap_test(0, False)
        status = self.bt.last_overlap_status
        self.assert_finished(result, 8, worker_failed)
        self.assertTrue(status["failed"], status)
        self.assertIn("frame 6", status["error"])
        self.assertEqual(status["computed"], [4, 5])
        self.assert_identical(off, worker_failed)
        # A failure that the replay meets too (no denoiser): the run fails, the records are kept
        # and the resume command finishes it with the same output.
        _cycles.bevel_temporal_test_fail_denoiser(True)
        try:
            result, files, _ = self.run_temporal(scene, "fail_run", frames=OVERLAP_OUTPUT)
        finally:
            _cycles.bevel_temporal_test_fail_denoiser(False)
        self.assertEqual(result["status"], 'FAILED', result)
        self.assertEqual(files, [])
        cache = Path(result["cache"])
        self.assertEqual(len(record_files(cache)), OVERLAP_FRAMES)
        self.assertFalse((cache / "_overlap").exists())
        self.assertIn("--frames 4 11 --stage", result["resume"])
        stage = result["resume"].split("--stage ")[1].split()[0]
        result, resumed, _ = self.run_temporal(scene, "fail_run", frames=OVERLAP_OUTPUT,
                                               stage=stage)
        self.assert_finished(result, 8, resumed)
        self.assert_identical(off, resumed)

    def test_overlap_chunked_and_farm_unchanged(self):
        scene = overlap_scene('BOTH')
        scene.cycles.bevel_temporal_overlap = False
        result, off, _ = self.run_temporal(scene, "cf_off", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, off)
        scene.cycles.bevel_temporal_overlap = True
        # Chunked: no worker.
        scene.cycles.bevel_temporal_chunk = 4
        self.bt.last_overlap_status = None
        result, chunked, _ = self.run_temporal(scene, "cf_chunk", frames=OVERLAP_OUTPUT)
        scene.cycles.bevel_temporal_chunk = 0
        self.assert_finished(result, 8, chunked)
        self.assertIsNone(self.bt.last_overlap_status)
        self.assert_identical(off, chunked)
        # Farm: bake, then replay; no worker.
        scene.cycles.bevel_temporal_keep_cache = True
        out = self.tmp / "cf_farm"
        out.mkdir()
        set_exr(scene)
        scene.render.filepath = str(out / "f_")
        with contextlib.redirect_stdout(io.StringIO()):
            baked = self.bt.render_temporal_animation(scene, frames=(1, OVERLAP_FRAMES),
                                                      stage="BAKE", farm=True)
            self.assert_finished(baked)
            replayed = self.bt.render_temporal_animation(scene, frames=OVERLAP_OUTPUT,
                                                         stage="REPLAY", farm=True)
        self.assert_finished(replayed)
        self.assertIsNone(self.bt.last_overlap_status)
        self.assertFalse(_cycles.bevel_temporal_overlap_status()["armed"])
        self.assert_identical(off, sorted(out.glob("f_*.exr")))

    def test_overlap_stock_mode_refused(self):
        scene = overlap_scene('BOTH')
        scene.cycles.bevel_temporal_overlap = True
        scene.cycles.bevel_mode = 'STOCK'
        self.bt.last_overlap_status = None
        result, files, _ = self.run_temporal(scene, "stock", frames=OVERLAP_OUTPUT)
        self.assertEqual(result["status"], 'REFUSED', result)
        self.assertIn("stock mode", " | ".join(result["reasons"]))
        self.assertEqual(files, [])
        self.assertIsNone(self.bt.last_overlap_status)

    def test_overlap_switch_out_of_the_hash(self):
        """The switch changes no pixel, so it is not in the settings hash: a cache baked with it
        off replays with it on."""
        scene = overlap_scene('STABLE')
        scene.cycles.bevel_temporal_keep_cache = True
        scene.cycles.bevel_temporal_overlap = False
        out = self.tmp / "hash"
        out.mkdir()
        set_exr(scene)
        scene.render.filepath = str(out / "f_")
        with contextlib.redirect_stdout(io.StringIO()):
            baked = self.bt.render_temporal_animation(scene, frames=(1, OVERLAP_FRAMES),
                                                      stage="BAKE")
            self.assert_finished(baked)
            scene.cycles.bevel_temporal_overlap = True
            replayed = self.bt.render_temporal_animation(scene, frames=OVERLAP_OUTPUT,
                                                         stage="REPLAY")
        self.assert_finished(replayed)
        replay_files = sorted(out.glob("f_*.exr"))
        scene.cycles.bevel_temporal_keep_cache = False
        scene.cycles.bevel_temporal_overlap = False
        result, fresh, _ = self.run_temporal(scene, "hash_fresh", frames=OVERLAP_OUTPUT)
        self.assert_finished(result, 8, fresh)
        self.assert_identical(fresh, replay_files)
# BEVEL: BV-B5-7 end


def main():
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    if len(argv) == 5 and argv[1] == "--cancel-bake":
        sys.exit(cancel_bake_child(Path(argv[2]), argv[3] == "1", argv[4] == "1"))
    if len(argv) == 4 and argv[1] == "--overlap-child":  # BEVEL: BV-B5-7
        sys.exit(overlap_child(Path(argv[2]), argv[3]))
    if len(argv) == 6 and argv[1] == "--timing":
        sys.exit(timing_child(argv[2], Path(argv[3]), Path(argv[4]), argv[5]))
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
