# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for the Block 5 animation gate (`bevel_gate_anim.py`, BEVEL: BV-B5-0): timing, handler
order, file hashes, end frames, sequence specs and plan. Plain Python (no Blender, no renders)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

_BEVEL_DIR = str(Path(__file__).resolve().parent)
if _BEVEL_DIR not in sys.path:
    sys.path.insert(0, _BEVEL_DIR)

import bevel_gate as G
import bevel_gate_anim as A
import bevel_gate_anim_bench as BENCH
import bevel_gate_scenes as S
import bevel_gate_verdict as V


def serial_events(frames=(1, 2, 3), size=100, t0=10.0, stats=True, final=True):
    """Stock interleave: init, then per frame pre, stats, post, write; complete; final sizes."""
    ev = [["render_init", frames[0], t0, -1]]
    t = t0
    for f in frames:
        t += 1.0
        ev.append(["render_pre", f, t, -1])
        if stats:
            t += 0.5
            ev.append(["render_stats", f, t, -1])
        t += 0.5
        ev.append(["render_post", f, t, size])
        t += 0.5
        ev.append(["render_write", f, t, size])
    ev.append(["render_complete", frames[-1], t + 1.0, -1])
    if final:
        ev += [["final", f, t + 2.0, size] for f in frames]
    return ev


def index_of(ev, name, frame):
    return next(i for i, e in enumerate(ev) if e[0] == name and e[1] == frame)


class PerFrameTimes(unittest.TestCase):
    def test_per_frame_times(self):
        # init 10.0; pre at 11.0, 13.5, 16.0 (3 s per frame); complete 18.5 -> (18.5 - 10) / 3
        t = A.per_frame_times(serial_events())
        self.assertEqual(t["n"], 3)
        self.assertAlmostEqual(t["per_output_frame"], (18.5 - 10.0) / 3)
        self.assertEqual(t["deltas"], [2.5, 2.5])
        self.assertAlmostEqual(t["steady"], 2.5)

    def test_steady_needs_two_frames(self):
        ev = [e for e in serial_events(frames=(1,)) if e[0] != "final"]
        self.assertIsNone(A.per_frame_times(ev)["steady"])
        self.assertIsNotNone(A.per_frame_times(ev)["per_output_frame"])

    def test_steady_excludes_first_frame_and_is_median(self):
        ev = [["render_init", 1, 0.0, -1]]
        for f, t in ((1, 1.0), (2, 2.0), (3, 5.0), (4, 6.0)):  # deltas 1, 3, 1; init-to-pre(1) = 1 is not one
            ev += [["render_pre", f, t, -1], ["render_post", f, t + 0.1, 5], ["render_write", f, t + 0.2, 5]]
        ev.append(["render_complete", 4, 9.0, -1])
        t = A.per_frame_times(ev)
        self.assertEqual(t["deltas"], [1.0, 3.0, 1.0])
        self.assertAlmostEqual(t["steady"], 1.0)


class HandlerOrder(unittest.TestCase):
    def test_handler_order_stock(self):
        ev = serial_events()
        self.assertEqual(A.handler_order_ok(ev, False), (True, "ok"))
        self.assertEqual(A.handler_order_ok(ev, True), (True, "ok"))
        self.assertTrue(A.handler_order_ok(serial_events(stats=False), False)[0])

    @staticmethod
    def _async_events():
        # pre(2) fires before post(1): frame 1's save overlaps frame 2's render.
        return [["render_init", 1, 0.0, -1],
                ["render_pre", 1, 1.0, -1], ["render_stats", 1, 2.0, -1],
                ["render_pre", 2, 2.5, -1],
                ["render_post", 1, 3.0, 50], ["render_write", 1, 3.5, 50],
                ["render_stats", 2, 4.0, -1], ["render_post", 2, 4.5, 50], ["render_write", 2, 5.0, 50],
                ["render_complete", 2, 6.0, -1],
                ["final", 1, 7.0, 50], ["final", 2, 7.0, 50]]

    def test_handler_order_async(self):
        ev = self._async_events()
        ok, why = A.handler_order_ok(ev, False)
        self.assertFalse(ok)
        self.assertIn("frame 2", why)
        self.assertEqual(A.handler_order_ok(ev, True), (True, "ok"))

    def test_handler_order_rejects_early_write(self):
        ev = serial_events()
        ev[index_of(ev, "render_write", 2)][3] = -1
        ok, why = A.handler_order_ok(ev, False)
        self.assertFalse(ok)
        self.assertIn("frame 2", why)
        ev = serial_events()
        ev[index_of(ev, "render_write", 3)][3] = 60  # smaller than the final 100
        ok, why = A.handler_order_ok(ev, True)
        self.assertFalse(ok)
        self.assertIn("frame 3", why)

    def test_handler_order_rejects_out_of_order(self):
        ev = serial_events()
        i, j = index_of(ev, "render_write", 1), index_of(ev, "render_write", 2)
        ev[i], ev[j] = ev[j], ev[i]
        self.assertFalse(A.handler_order_ok(ev, True)[0])
        ev = [e for e in serial_events() if e[0] != "render_complete"]
        self.assertFalse(A.handler_order_ok(ev, True)[0])  # no render_complete
        ev = serial_events()
        ev.insert(index_of(ev, "render_complete", 3), ["render_pre", 9, 99.0, -1])
        self.assertFalse(A.handler_order_ok(ev, True)[0])  # frame 9 never posted or written
        ev = serial_events()
        ev.insert(index_of(ev, "render_complete", 3) + 1, ["render_stats", 3, 99.0, -1])
        self.assertFalse(A.handler_order_ok(ev, True)[0])  # an event after render_complete
        ev = serial_events()
        i, j = index_of(ev, "render_stats", 2), index_of(ev, "render_post", 2)
        ev[i], ev[j] = ev[j], ev[i]
        self.assertFalse(A.handler_order_ok(ev, True)[0])  # stats after post

    def test_cancel_is_not_ok(self):
        ev = serial_events()
        ev.insert(index_of(ev, "render_complete", 3), ["render_cancel", 3, 50.0, -1])
        self.assertFalse(A.handler_order_ok(ev, True)[0])


class FilesIdentical(unittest.TestCase):
    def test_files_identical_lists_frames(self):
        a = {1: "x", 2: "y", 3: "z"}
        self.assertEqual(A.files_identical(a, dict(a)), (True, []))
        self.assertEqual(A.files_identical(a, {1: "x", 2: "q", 3: "z"}), (False, [2]))
        self.assertEqual(A.files_identical(a, {"1": "x", "3": "z"}), (False, [2]))  # JSON string keys, missing
        self.assertEqual(A.files_identical({1: None}, {1: None}), (False, [1]))  # an unwritten frame never matches

    def test_anim_time_ok(self):
        self.assertTrue(A.anim_time_ok(1.02, 1.0, 0.02))
        self.assertFalse(A.anim_time_ok(1.03, 1.0, 0.02))
        self.assertFalse(A.anim_time_ok(None, 1.0, 0.02))
        self.assertTrue(V.anim_time_ok(0.5, 1.0, 0.0))


class EndFrames(unittest.TestCase):
    def test_end_frames(self):
        self.assertEqual(A.end_frames(1, 24, 3, False), {1, 2, 3, 22, 23, 24})
        self.assertEqual(len(A.end_frames(1, 24, 3, False)), 6)
        self.assertEqual(len(A.end_frames(1, 24, 3, True)), 12)
        self.assertEqual(A.end_frames(1, 24, 3, True), set(range(1, 7)) | set(range(19, 25)))

    def test_short_sequences_collapse(self):
        self.assertEqual(A.end_frames(1, 4, 3, False), {1, 2, 3, 4})
        self.assertEqual(A.end_frames(5, 5, 2, True), {5})
        self.assertEqual(A.end_frames(1, 24, 0, False), set())


class ExrNormalize(unittest.TestCase):
    @staticmethod
    def _exr(date: bytes, total: bytes, pixels: bytes, version: int = 2) -> bytes:
        def attr(name: bytes, value: bytes, typ: bytes = b"string") -> bytes:
            return name + b"\0" + typ + b"\0" + len(value).to_bytes(4, "little") + value

        header = (attr(b"Date", date) + attr(b"Frame", b"7") + attr(b"cycles.ViewLayer.total_time", total)
                  + attr(b"compression", b"\x03", b"compression"))
        return b"v/1\x01" + version.to_bytes(4, "little") + header + b"\0" + pixels

    def test_volatile_attributes_ignored(self):
        a = self._exr(b"2026/12/09 22:32:12", b"00:00.13", b"PIXELS")
        b = self._exr(b"2026/12/09 22:32:13", b"00:00.14", b"PIXELS")
        self.assertNotEqual(a, b)
        self.assertEqual(BENCH.exr_normalized(a), BENCH.exr_normalized(b))
        self.assertEqual(len(BENCH.exr_normalized(a)), len(a))

    def test_pixel_and_other_attribute_changes_stay_visible(self):
        a = self._exr(b"2026/12/09 22:32:12", b"00:00.13", b"PIXELS")
        self.assertNotEqual(BENCH.exr_normalized(a), BENCH.exr_normalized(self._exr(b"2026/12/09 22:32:12", b"00:00.13", b"PIXELT")))
        c = a.replace(b"\x03", b"\x04", 1)  # the compression attribute
        self.assertNotEqual(BENCH.exr_normalized(a), BENCH.exr_normalized(c))

    def test_non_exr_and_garbage_unchanged(self):
        self.assertEqual(BENCH.exr_normalized(b"\x89PNG...."), b"\x89PNG....")
        truncated = b"v/1\x01\x02\0\0\0Date\0string\0"
        self.assertEqual(BENCH.exr_normalized(truncated), truncated)


class SeqScenes(unittest.TestCase):
    EXAMPLE = Path(_BEVEL_DIR) / "gate_scenes.example.json"

    def test_seq_scene_specs(self):
        shots = S.load_shots(self.EXAMPLE)
        self.assertEqual(shots["seq_a"].frames, (10, 24))
        self.assertEqual(shots["seq_a"].scene, "interior_a")
        self.assertIn("seq_b", shots)
        self.assertEqual(shots["seq_b"].scene, "interior_b")
        self.assertEqual({s.name for s in S.anim_sequences("render", self.EXAMPLE)}, {"seq_a", "seq_b"})
        self.assertEqual({s.name for s in S.anim_sequences("main", self.EXAMPLE)}, {"seq_a"})

    def test_seq_wrong_range_rejected(self):
        data = json.loads(self.EXAMPLE.read_text(encoding="utf-8"))
        data["shots"]["seq_a"]["frames"] = [10, 26]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gate_scenes.local.json"
            p.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seq_a"):
                S.anim_sequences("main", p)
        self.assertEqual(S.anim_sequences("main", Path(_BEVEL_DIR) / "no_such.json"), [])

    def test_no_user_paths_in_example(self):
        text = self.EXAMPLE.read_text(encoding="utf-8")
        self.assertNotRegex(text, r"(?i)[A-Za-z]:[/\\]Users[/\\]")
        self.assertNotIn("/Users/", text)


def _args(**kw):
    base = dict(machine="main", device="CPU", stock="stock.exe", bevel="bevel.exe", out="o", configs="stock,bstock",
                scenes="product", frames=[1, 4], shots="", scenes_json="none.json", format="exr_ml_half_zip",
                denoise="scene", smoke=True, res_div=None, spp=None, keep=False, verify_dir=None,
                busy_threshold=10.0)
    base.update(kw)
    return argparse.Namespace(**base)


class Plan(unittest.TestCase):
    HASHES = {"stock.exe": "s" * 8, "bevel.exe": "b" * 8}

    def test_plan_smoke(self):
        args = _args()
        jobs = A.plan_jobs(args, A.select_items(args), self.HASHES)
        self.assertEqual([j["tag"] for j in jobs], ["product__stock", "product__bstock"])
        j = jobs[1]
        self.assertEqual(j["frames"], [1, 4])
        self.assertEqual((j["res_div"], j["spp"], j["reduced"], j["threads"]), (G.SMOKE_DIV, G.SMOKE_SPP, True, 16))
        self.assertEqual(j["exe"], "bevel.exe")
        self.assertEqual(jobs[0]["exe"], "stock.exe")
        self.assertEqual(j["scene"]["builder_kwargs"]["samples"], G.SMOKE_SPP)

    def test_temporal_mode_must_be_explicit(self):
        args = _args(configs="feat:bevel_temporal=true")
        with self.assertRaisesRegex(ValueError, "bevel_temporal_mode"):
            A.plan_jobs(args, A.select_items(args), self.HASHES)
        args = _args(configs="feat:bevel_temporal=true,bevel_temporal_mode=BOTH")
        self.assertEqual(len(A.plan_jobs(args, A.select_items(args), self.HASHES)), 1)

    def test_scenes_need_frames(self):
        with self.assertRaisesRegex(ValueError, "--frames"):
            A.select_items(_args(frames=None))
        with self.assertRaisesRegex(ValueError, "unknown scene"):
            A.select_items(_args(scenes="nope"))


class AnalyzeScene(unittest.TestCase):
    @staticmethod
    def _rec(tag, events, files, reduced=False):
        return {"tag": tag, "reduced": reduced, "bench": {"events": events, "files": files, "wall": 1.0}}

    def test_analyze_scene_verdicts(self):
        ev = serial_events()
        a = argparse.Namespace(identical=["bstock"], tax_configs=["bstock"], async_configs=[])
        files = {1: "a", 2: "b", 3: "c"}
        recs = {"s__stock": self._rec("s__stock", ev, files), "s__bstock": self._rec("s__bstock", ev, dict(files))}
        rep = A.analyze_scene("s", recs, a)
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(rep["configs"]["bstock"]["files"]["verdict"], "PASS")
        recs["s__bstock"] = self._rec("s__bstock", ev, {1: "a", 2: "X", 3: "c"})
        rep = A.analyze_scene("s", recs, a)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertEqual(rep["configs"]["bstock"]["files"]["differing_frames"], [2])
        recs["s__bstock"] = self._rec("s__bstock", ev, dict(files), reduced=True)
        self.assertEqual(A.analyze_scene("s", recs, a)["configs"]["bstock"]["time"]["verdict"], "SKIPPED")
        self.assertEqual(A.analyze_scene("t", recs, a)["verdict"], G.INCOMPLETE)


# BEVEL: BV-B5-0 async save drain tests begin
def _late_complete(ev, extra):
    """Same per-frame cadence, but render_complete comes `extra` seconds later (an async save's drain)."""
    ev = [list(e) for e in ev]
    for e in ev:
        if e[0] == "render_complete":
            e[2] += extra
    return ev


def _ns(**kw):
    base = dict(identical=["bstock"], tax_configs=["bstock"], async_configs=[])
    base.update(kw)
    return argparse.Namespace(**base)


def _rec(tag, events, files, reduced=False):
    return {"tag": tag, "reduced": reduced, "bench": {"events": events, "files": files, "wall": 1.0}}


class FixRound1(unittest.TestCase):
    FILES = {1: "a", 2: "b", 3: "c"}

    def _scene(self, cfg_events, stock_events=None, **ns):
        recs = {"s__stock": _rec("s__stock", stock_events or serial_events(), self.FILES),
                "s__bstock": _rec("s__bstock", cfg_events, dict(self.FILES))}
        return A.analyze_scene("s", recs, _ns(**ns))

    def test_tax_judges_per_output_frame_drain(self):
        # identical steady pre-to-pre cadence, but the last save drains 5 s after the last frame
        slow = _late_complete(serial_events(), 5.0)
        self.assertAlmostEqual(A.per_frame_times(slow)["steady"], 2.5)
        rep = self._scene(slow)
        time = rep["configs"]["bstock"]["time"]
        self.assertEqual(time["verdict"], "FAIL")
        self.assertEqual(time["checks"]["steady"]["verdict"], "PASS")
        self.assertEqual(time["checks"]["per_output_frame"]["verdict"], "FAIL")
        self.assertEqual(rep["verdict"], "FAIL")
        ok = self._scene(serial_events())["configs"]["bstock"]["time"]
        self.assertEqual(ok["verdict"], "PASS")
        self.assertEqual(set(ok["checks"]), {"steady", "per_output_frame"})

    def test_tax_steady_still_judged(self):
        ev = [list(e) for e in serial_events()]
        for e in ev:  # frame 3 starts 4 s later; init and complete stay: steady slower
            if e[1] == 3 and e[0] == "render_pre":
                e[2] += 4.0
        time = self._scene(ev)["configs"]["bstock"]["time"]
        self.assertEqual(time["checks"]["steady"]["verdict"], "FAIL")
        self.assertEqual(time["verdict"], "FAIL")

    def test_single_frame_judges_per_output_frame_only(self):
        one = serial_events(frames=(1,))
        time = self._scene(one, one)["configs"]["bstock"]["time"]
        self.assertEqual(time["verdict"], "PASS")
        self.assertEqual(set(time["checks"]), {"per_output_frame"})
        slow = _late_complete(one, 3.0)
        self.assertEqual(self._scene(slow, one)["configs"]["bstock"]["time"]["verdict"], "FAIL")

    def test_unjudged_config_warns(self):
        recs = {"s__stock": _rec("s__stock", serial_events(), self.FILES),
                "s__bstock": _rec("s__bstock", serial_events(), dict(self.FILES)),
                "s__feat_bevel_x_1": _rec("s__feat_bevel_x_1", serial_events(), dict(self.FILES))}
        rep = A.analyze_scene("s", recs, _ns())
        self.assertEqual(len(rep["warnings"]), 1)
        self.assertIn("feat_bevel_x_1", rep["warnings"][0])
        self.assertIn("WARNING", rep["warnings"][0])
        self.assertIn("WARNING", A.report_md({"verdict": "PASS", "device": "CPU", "scenes": [rep]}))
        rep = A.analyze_scene("s", recs, _ns(identical=["bstock", "feat_bevel_x_1"],
                                             tax_configs=["bstock", "feat_bevel_x_1"]))
        self.assertEqual(rep["warnings"], [])

    def test_analyze_prints_warning(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            lines = [_rec("s__stock", serial_events(), self.FILES), _rec("s__bstock", serial_events(), dict(self.FILES)),
                     _rec("s__solo_bevel_y_1", serial_events(), dict(self.FILES))]
            (out / "results.jsonl").write_text("".join(json.dumps({**r, "ok": True}) + "\n" for r in lines),
                                               encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = A.analyze(argparse.Namespace(out=str(out), device="CPU", **vars(_ns())))
            self.assertEqual(rc, 0)
            self.assertIn("WARNING: s__solo_bevel_y_1", buf.getvalue())

    def test_nothing_judged_is_no_verdict(self):
        recs = {"s__stock": _rec("s__stock", serial_events(), self.FILES),
                "s__stock_repeat": _rec("s__stock_repeat", serial_events(), dict(self.FILES))}
        self.assertEqual(A.analyze_scene("s", recs, _ns())["verdict"], "NO VERDICT")
        recs["s__bstock"] = _rec("s__bstock", serial_events(), dict(self.FILES), reduced=True)
        self.assertEqual(A.analyze_scene("s", recs, _ns())["verdict"], "PASS")  # required files check ran
        recs = {"s__stock": recs["s__stock"], "s__feat_a": _rec("s__feat_a", serial_events(), self.FILES, reduced=True)}
        self.assertEqual(A.analyze_scene("s", recs, _ns())["verdict"], "NO VERDICT")

    def test_no_verdict_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            rec = {**_rec("s__stock", serial_events(), self.FILES), "ok": True}
            (out / "results.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            rc = A.analyze(argparse.Namespace(out=str(out), device="CPU", **vars(_ns())))
            self.assertEqual(rc, 1)
            self.assertIn("NO VERDICT", (out / "anim_report.md").read_text(encoding="utf-8"))


class SequenceRange(unittest.TestCase):
    EXAMPLE = Path(_BEVEL_DIR) / "gate_scenes.example.json"

    def _args(self, local, **kw):
        return _args(machine="render", scenes="", frames=None, shots="seq_a,seq_b",
                     scenes_json=str(local), **kw)

    def test_seq_b_range_resolved_from_scene(self):
        items = {d["name"]: (d, fr) for d, fr in A.select_items(self._args(self.EXAMPLE))}
        self.assertEqual(items["seq_a"][1], [10, 24])
        self.assertFalse(items["seq_a"][0].get("frames_from_scene"))
        d, fr = items["seq_b"]
        self.assertEqual(d["frames_from_scene"], 15)  # run time: (frame_start, frame_start + 14)
        jobs = A.plan_jobs(self._args(self.EXAMPLE, configs="stock", bevel=None), [(d, fr)], {"stock.exe": "s"})
        self.assertEqual(jobs[0]["scene"]["frames_from_scene"], 15)
        self.assertEqual(A.run_key(jobs[0])[-3], ("scene", 15))

    def test_resolve_scene_range(self):
        self.assertEqual(S.resolve_scene_range(101), (101, 115))
        self.assertEqual(S.resolve_scene_range(1, 15), (1, 15))

    def test_seq_a_range_enforced_in_run_path(self):
        data = json.loads(self.EXAMPLE.read_text(encoding="utf-8"))
        data["shots"]["seq_a"]["frames"] = [10, 26]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gate_scenes.local.json"
            p.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seq_a"):
                A.select_items(self._args(p))


# BEVEL: BV-B5-0 async save drain tests end


def main():
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()


if __name__ == "__main__":
    main()
