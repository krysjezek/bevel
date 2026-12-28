# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for the Block 3 sequence gate (`bevel_gate_temporal.py`): shot specs, job plan,
temporal verdicts and the disk guard. Plain Python (no Blender, no renders)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_BEVEL_DIR = str(Path(__file__).resolve().parent)
if _BEVEL_DIR not in sys.path:
    sys.path.insert(0, _BEVEL_DIR)

try:
    import numpy as np
except ImportError:  # plain Python without numpy: the numeric tests skip
    np = None
try:
    import bpy
except ImportError:  # run under the build's Blender for the scene tests
    bpy = None

import bevel_gate as G
import bevel_gate_temporal_bench as BENCH
import bevel_metrics as M
import bevel_gate_scenes as S
import bevel_gate_temporal as T
import bevel_gate_verdict as V

LOCAL = {
    "schema_version": 1,
    "scenes": {
        "interior_a": {"blend": "C:/scenes/interior_a.blend", "pct": 50, "spp": 64, "ref_spp": 2048,
                       "machines": ["main", "render"]},
    },
    "shots": {
        "interior_static": {"scene": "interior_a", "frames": [10, 33], "halo": 3, "camera": "lock:21",
                            "border": [0.25, 0.2, 0.75, 0.8], "spp": 32, "ref_spp": 1024,
                            "machines": ["render"]},
        "interior_moving": {"scene": "interior_a", "frames": [10, 33], "machines": ["render", "main"]},
    },
}


def _local_json(tmp: Path, data: dict = LOCAL) -> Path:
    p = tmp / "gate_scenes.local.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _args(**kw) -> argparse.Namespace:
    base = dict(device="OPTIX", configs="stock,temporal_stable", reference=True, ladder="", seeds=1,
                ladder_frames=3, stock="C:/stock/blender.exe", bevel="C:/bevel/blender.exe",
                busy_threshold=10.0)
    base.update(kw)
    return argparse.Namespace(**base)


HASHES = {"C:/stock/blender.exe": "s" * 64, "C:/bevel/blender.exe": "b" * 64}


class ShotSpecParse(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_parse_halo_lock_border(self):
        shots = S.load_shots(_local_json(self.tmp))
        s = shots["interior_static"]
        self.assertEqual((s.frames, s.halo, s.camera), ((10, 33), 3, "lock:21"))
        self.assertEqual(S.lock_frame(s.camera), 21)
        self.assertEqual(s.border, (0.25, 0.2, 0.75, 0.8))
        self.assertEqual((s.spp, s.ref_spp, s.machines), (32, 1024, ("render",)))
        self.assertEqual(s.blend, "C:/scenes/interior_a.blend")
        self.assertEqual(s.pct, 50)  # inherited from the scene entry
        self.assertTrue(s.production)
        self.assertTrue(s.static)

    def test_defaults(self):
        m = S.load_shots(_local_json(self.tmp))["interior_moving"]
        self.assertEqual((m.halo, m.camera, m.border, m.spp, m.ref_spp), (3, "scene", None, 32, 1024))
        self.assertIsNone(S.lock_frame(m.camera))
        self.assertFalse(m.static)

    def test_bad_specs_raise(self):
        bad = [
            {"scene": "nope", "frames": [1, 2]},
            {"scene": "interior_a", "frames": [5, 2]},
            {"scene": "interior_a", "frames": [1, 2], "halo": -1},
            {"scene": "interior_a", "frames": [1, 2], "camera": "lock:x"},
            {"scene": "interior_a", "frames": [1, 2], "camera": "orbit"},
            {"scene": "interior_a", "frames": [1, 2], "border": [0.5, 0.0, 0.4, 1.0]},
            {"scene": "interior_a", "frames": [1, 2], "border": [0.0, 0.0, 1.2, 1.0]},
        ]
        for entry in bad:
            data = {**LOCAL, "shots": {"x": entry}}
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                S.load_shots(_local_json(self.tmp, data))

    def test_missing_file_and_procedural_shot(self):
        self.assertEqual(S.load_shots(self.tmp / "missing.json"), {})
        dolly = S.PROCEDURAL_SHOTS["temporal_dolly"]
        self.assertEqual(dolly.builder, "build_temporal_dolly")
        self.assertEqual(dolly.halo, 2)
        self.assertEqual(dolly.frames[1] - dolly.frames[0] + 1, 12)
        self.assertEqual((dolly.spp, dolly.ref_spp), (16, 512))
        self.assertEqual((dolly.builder_kwargs["res_x"], dolly.builder_kwargs["res_y"]), (128, 128))
        names = [s.name for s in S.shot_set("main", _local_json(self.tmp))]
        self.assertIn("temporal_dolly", names)
        self.assertIn("interior_moving", names)
        self.assertNotIn("interior_static", names)  # render machine only

    def test_still_gate_scene_set_unchanged(self):
        """The sequence shot never joins the still gate's scene list."""
        names = [s.name for s in S.scene_set("main", _local_json(self.tmp))]
        self.assertNotIn("temporal_dolly", names)


class JobPlan(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.shots = S.load_shots(_local_json(Path(self._tmp.name)))

    def tearDown(self):
        self._tmp.cleanup()

    def _plan(self, **kw):
        return T.plan_jobs(_args(**kw), [self.shots["interior_static"]], HASHES)

    def test_frames_seed_and_denoise(self):
        jobs = {j["config"]: j for j in self._plan()}
        self.assertEqual(set(jobs), {"stock", "temporal_stable", "ref"})
        self.assertEqual(jobs["temporal_stable"]["frames"], list(range(7, 37)))
        self.assertEqual(jobs["temporal_stable"]["scored"], list(range(10, 34)))
        self.assertEqual(jobs["stock"]["frames"], list(range(7, 37)))  # halo for sliding-window methods
        self.assertEqual(jobs["stock"]["scored"], list(range(10, 34)))
        self.assertEqual(jobs["ref"]["frames"], list(range(10, 34)))
        ref = jobs["ref"]
        self.assertIs(ref["denoise"], False)
        self.assertEqual(ref["seed"], G.REF_SEED)
        self.assertEqual(ref["spp"], 1024)
        self.assertEqual(jobs["stock"]["seed"], G.SEED)
        self.assertEqual(jobs["stock"]["denoise"], "oidn")
        self.assertEqual(jobs["stock"]["spp"], 32)
        self.assertEqual(jobs["stock"]["exe"], "C:/stock/blender.exe")
        self.assertEqual(jobs["ref"]["exe"], "C:/stock/blender.exe")
        self.assertEqual(jobs["temporal_stable"]["exe"], "C:/bevel/blender.exe")
        self.assertEqual(jobs["temporal_stable"]["feat"],
                         {"bevel_temporal": True, "bevel_temporal_mode": "STABLE",
                          "bevel_temporal_overlap": False})
        for j in jobs.values():
            self.assertEqual(j["tag"], f"interior_static__{j['config']}")
            self.assertTrue(j["animated_seed"])

    def test_lock_recorded(self):
        for j in self._plan():
            self.assertEqual(j["camera_lock"], 21)
            self.assertEqual(j["shot"]["border"], [0.25, 0.2, 0.75, 0.8])
        moving = T.plan_jobs(_args(), [self.shots["interior_moving"]], HASHES)
        self.assertTrue(all(j["camera_lock"] is None for j in moving))

    def test_ref_once_and_no_bevel_needed_for_stock_only(self):
        jobs = T.plan_jobs(_args(configs="stock,ref", bevel=None), [self.shots["interior_static"]], HASHES)
        self.assertEqual([j["config"] for j in jobs], ["stock", "ref"])
        with self.assertRaises(ValueError):
            T.plan_jobs(_args(bevel=None), [self.shots["interior_static"]], HASHES)
        with self.assertRaises(ValueError):
            T.plan_jobs(_args(configs="stock,bogus"), [self.shots["interior_static"]], HASHES)

    def test_ladder_and_seeds(self):
        jobs = self._plan(ladder="64,128", seeds=2, ladder_frames=3)
        by = {j["config"]: j for j in jobs}
        self.assertIn("stock_l64", by)
        self.assertIn("stock_l128", by)
        self.assertEqual(by["stock_l64"]["spp"], 64)
        self.assertEqual(by["stock_l64"]["frames"], [10, 21, 33])
        self.assertEqual(by["stock_l64"]["denoise"], "oidn")
        self.assertEqual(by["stock_s2"]["seed"], G.SEED + 1)
        self.assertEqual(by["temporal_stable_s2"]["seed"], G.SEED + 1)
        self.assertEqual(by["temporal_stable_s2"]["frames"], by["temporal_stable"]["frames"])
        self.assertNotIn("ref_s2", by)

    def test_temporal_feat_config(self):
        names = "temporal_stable,temporal_accum,temporal_both,temporal_stable_feat"
        by = {j["config"]: j for j in self._plan(configs="stock," + names)}
        self.assertEqual(by["temporal_stable"]["bevel_config"], "solo_bevel_temporal")
        self.assertEqual(by["temporal_stable_feat"]["bevel_config"], "feat_bevel_temporal")
        self.assertEqual(by["temporal_stable_feat"]["feat"], T.TEMPORAL_CONFIGS["temporal_stable"])
        self.assertEqual(by["temporal_accum"]["feat"]["bevel_temporal_mode"], "ACCUMULATE")
        self.assertEqual(by["temporal_both"]["feat"]["bevel_temporal_mode"], "BOTH")
        self.assertEqual(T.TEMPORAL_CONFIGS["temporal_both"],
                         {"bevel_temporal": True, "bevel_temporal_mode": "BOTH", "bevel_temporal_overlap": False})
        self.assertTrue(all(by[n]["temporal"] for n in by if n.startswith("temporal")))

    # BEVEL: BV-B5-7 begin
    def test_overlap_configs(self):
        # Overlap switch on top of each mode, solo and feat.
        names = "temporal_both,temporal_both_overlap,temporal_stable_overlap_feat"
        by = {j["config"]: j for j in self._plan(configs="stock," + names)}
        self.assertEqual(by["temporal_both_overlap"]["feat"],
                         {"bevel_temporal": True, "bevel_temporal_mode": "BOTH", "bevel_temporal_overlap": True})
        self.assertEqual(by["temporal_both_overlap"]["bevel_config"], "solo_bevel_temporal")
        self.assertEqual(by["temporal_stable_overlap_feat"]["bevel_config"], "feat_bevel_temporal")
        self.assertEqual(by["temporal_stable_overlap_feat"]["feat"]["bevel_temporal_mode"], "STABLE")
        self.assertTrue(by["temporal_stable_overlap_feat"]["feat"]["bevel_temporal_overlap"])
        # The base configs set it off explicitly (on by default in Bevel mode since 2026-12-11).
        self.assertIs(by["temporal_both"]["feat"]["bevel_temporal_overlap"], False)
        for name in ("temporal_stable", "temporal_accum", "temporal_both"):
            self.assertIs(T.TEMPORAL_CONFIGS[name]["bevel_temporal_overlap"], False, name)
            self.assertIs(T.TEMPORAL_CONFIGS[name + "_overlap"]["bevel_temporal_overlap"], True, name)
        self.assertEqual(by["temporal_both_overlap"]["frames"], by["temporal_both"]["frames"])
    # BEVEL: BV-B5-7 end

    def test_both_renders_the_halo(self):
        # BV-B3-10: BOTH bakes R around the scored range like the other modes (one fused replay).
        by = {j["config"]: j for j in self._plan(configs="stock,temporal_both,temporal_both_feat,temporal_accum")}
        self.assertEqual(by["temporal_both"]["frames"], list(range(7, 37)))  # halo 3
        self.assertEqual(by["temporal_both_feat"]["frames"], list(range(7, 37)))
        self.assertEqual(by["temporal_both"]["scored"], list(range(10, 34)))
        self.assertEqual(by["temporal_accum"]["frames"], list(range(7, 37)))
        self.assertEqual(by["temporal_both"]["frames"], by["stock"]["frames"])

    def test_clean_reference_job(self):
        moving = self.shots["interior_moving"]
        jobs = {j["config"]: j for j in T.plan_jobs(
            _args(configs="stock", ladder="64", ladder_at="13,21,29", clean_ref_spp=16384),
            [moving], HASHES)}
        cref = jobs[T.CLEAN_REF]
        self.assertEqual(cref["frames"], [13, 21, 29])
        self.assertEqual(jobs["stock_l64"]["frames"], [13, 21, 29])
        self.assertEqual((cref["spp"], cref["seed"], cref["denoise"], cref["adaptive"]), (16384, G.REF_SEED, False, False))
        self.assertEqual(cref["exe"], "C:/stock/blender.exe")
        self.assertEqual(T.job_timeout(cref), G.REF_TIMEOUT)
        self.assertNotIn("temporal", cref)
        # static (lock:) shot: its clean reference is the mean of the reference frames
        static = {j["config"] for j in self._plan(ladder="64", clean_ref_spp=16384)}
        self.assertNotIn(T.CLEAN_REF, static)
        with self.assertRaisesRegex(ValueError, "ladder-at"):
            T.plan_jobs(_args(configs="stock", ladder_at="300"), [moving], HASHES)
        self.assertFalse(T._is_judged(T.CLEAN_REF))

    def test_run_key_tracks_frames_and_shot(self):
        jobs = self._plan()
        j = next(x for x in jobs if x["config"] == "stock")
        k = T.run_key(j)
        j2 = dict(j, frames=j["frames"][:-1])
        self.assertNotEqual(k, T.run_key(j2))
        self.assertEqual(k[:len(G.run_key(j))], G.run_key(j))


class TemporalVerdicts(unittest.TestCase):
    def test_gain(self):
        self.assertFalse(V.temporal_gain_ok(1.99, static=True))
        self.assertTrue(V.temporal_gain_ok(2.0, static=True))
        self.assertTrue(V.temporal_gain_ok(1.5, static=False))
        self.assertFalse(V.temporal_gain_ok(1.49, static=False))

    def test_bias(self):
        fr = {"all": 1.0, "glossy": 0.3, "tiny": 0.004}
        self.assertFalse(V.temporal_bias_ok({"all": 0.0, "glossy": 0.0101}, fr)[0])  # no stock bias known
        self.assertTrue(V.temporal_bias_ok({"all": 0.0, "glossy": -0.01}, fr)[0])
        ok, bad, rules = V.temporal_bias_ok({"all": 0.0, "tiny": 0.5}, fr)
        self.assertTrue(ok)  # regions under 0.5 % of pixels are not judged
        self.assertEqual(bad, [])
        self.assertEqual(rules, {"all": "absolute", "tiny": "not judged"})

    def test_bias_vs_stock(self):
        fr = {"glossy": 0.3}
        # Keeping stock's own denoiser bias passes via the vs-stock rule.
        ok, bad, rules = V.temporal_bias_ok({"glossy": -0.0128}, fr, {"glossy": -0.0128})
        self.assertTrue(ok)
        self.assertEqual(rules["glossy"], "vs_stock")
        ok, bad, rules = V.temporal_bias_ok({"glossy": -0.02}, fr, {"glossy": -0.0128})
        self.assertFalse(ok)  # 2 % > |stock| + 0.5 %
        self.assertEqual((bad, rules["glossy"]), (["glossy"], "fail"))
        ok, bad, rules = V.temporal_bias_ok({"glossy": 0.009}, fr, {"glossy": -0.03})
        self.assertTrue(ok)
        self.assertEqual(rules["glossy"], "absolute")
        ok, _, rules = V.temporal_bias_ok({"glossy": -0.0128}, fr)  # no stock bias known
        self.assertFalse(ok)
        self.assertTrue(V.temporal_bias_ok({"glossy": -0.0173}, fr, {"glossy": -0.0128})[0])  # 0.45 %
        self.assertFalse(V.temporal_bias_ok({"glossy": float("nan")}, fr, {"glossy": 0.0})[0])

    def test_residual_gain(self):
        self.assertAlmostEqual(V.temporal_residual_gain(0.10, 0.07, 1.0), 0.03)
        self.assertAlmostEqual(V.temporal_residual_gain(-0.15, -0.10, 1.0), -0.05)
        self.assertIsNone(V.temporal_residual_gain(0.1, 0.0, 0.0))
        self.assertIsNone(V.temporal_residual_gain(0.1, 0.0, float("nan")))
        self.assertIsNone(V.temporal_residual_gain(0.1, 0.0, None))

    def test_residual(self):
        raw = {"all": 1.0, "diffuse": 1.0, "glossy": 1.0}
        # Negative stock excess: test -0.10 vs stock -0.15 is worse -> gain -0.05 -> FAIL everywhere.
        neg = {"all": -0.15, "diffuse": -0.15, "glossy": -0.15}
        verdict, bad, gains = V.temporal_residual_ok({"all": -0.10, "diffuse": -0.10, "glossy": -0.10}, neg, raw)
        self.assertEqual(verdict, "FAIL")
        self.assertEqual(sorted(bad), ["all", "diffuse", "glossy"])
        self.assertAlmostEqual(gains["diffuse"], -0.05)
        # Stock excess exactly 0, test 0.01, raw 0.5 -> gain -0.02 -> FAIL on diffuse and on glossy.
        zero = {"all": 0.0, "diffuse": 0.0, "glossy": 0.0}
        half = {"all": 0.5, "diffuse": 0.5, "glossy": 0.5}
        verdict, bad, gains = V.temporal_residual_ok({"all": 0.01, "diffuse": 0.01, "glossy": 0.01}, zero, half)
        self.assertEqual(verdict, "FAIL")
        self.assertIn("diffuse", bad)
        self.assertIn("glossy", bad)
        self.assertAlmostEqual(gains["glossy"], -0.02)
        # Stock 0.10, test 0.07, raw 1.0 -> gain 0.03 -> PASS (inclusive); glossy at 0.0 passes.
        stock = {"all": 0.10, "diffuse": 0.10, "glossy": 0.10}
        verdict, bad, gains = V.temporal_residual_ok({"all": 0.07, "diffuse": 0.07, "glossy": 0.10}, stock, raw)
        self.assertEqual((verdict, bad), ("PASS", []))
        self.assertAlmostEqual(gains["diffuse"], 0.03)
        self.assertEqual(V.temporal_residual_ok({"all": 0.07, "diffuse": 0.0701, "glossy": 0.10}, stock, raw)[0],
                         "FAIL")
        # Raw stock residual 0 -> SKIPPED with a reason; a missing (nan) region is not judged.
        verdict, bad, gains = V.temporal_residual_ok({"all": 0.07, "diffuse": 0.07}, stock,
                                                     {"all": 1.0, "diffuse": 0.0})
        self.assertEqual(verdict, "SKIPPED")
        self.assertTrue(any("diffuse" in b for b in bad))
        self.assertIsNone(gains["diffuse"])
        self.assertNotIn("glossy", gains)
        nan = float("nan")
        verdict, _, gains = V.temporal_residual_ok({"all": 0.07, "diffuse": 0.07, "glossy": nan},
                                                   {**stock, "glossy": nan}, raw)
        self.assertEqual(verdict, "PASS")
        self.assertNotIn("glossy", gains)

    def test_detail_and_efficiency(self):
        self.assertTrue(V.temporal_detail_ok(1.02, 1.0))
        self.assertFalse(V.temporal_detail_ok(1.0201, 1.0))
        self.assertAlmostEqual(V.stock_time_at(96, {64: 2.0, 128: 4.0}), 3.0)
        self.assertAlmostEqual(V.stock_time_at(256, {64: 2.0, 128: 4.0}), 8.0)
        self.assertAlmostEqual(V.stock_time_at(32, {64: 2.0}), 1.0)
        self.assertAlmostEqual(V.temporal_efficiency(3.0, 2.0), 1.5)
        self.assertFalse(V.temporal_efficiency_ok(1.0))
        self.assertTrue(V.temporal_efficiency_ok(1.0001))

    def test_verdict_table(self):
        stock = {"excess": {"all": 1.0, "diffuse": 1.0, "glossy": 1.0},
                 "residual": {"all": 2.0, "diffuse": 2.0, "glossy": 2.0},
                 "bias": {"all": 0.0, "glossy": -0.0128}, "detail": 0.5}
        good = {"gain": 2.0, "bias": {"all": 0.0, "glossy": 0.005}, "fractions": {"all": 1.0, "glossy": 0.2},
                "excess": {"all": 0.9, "diffuse": 0.9, "glossy": 1.0},
                "residual": {"all": 1.9, "diffuse": 1.9, "glossy": 2.0}, "detail": 0.5, "efficiency": 1.1}
        rows = T.judge_config(good, stock, static=True)
        self.assertEqual({k: r["verdict"] for k, r in rows.items()},
                         {"gain": "PASS", "bias": "PASS", "residual": "PASS", "detail": "SKIPPED",
                          "efficiency": "PASS"})
        self.assertEqual(T.overall(rows), "PASS")
        cases = [("gain", 1.99, "gain"), ("bias", {"all": 0.0, "glossy": 0.0201}, "bias"),
                 ("excess", {"all": 0.971, "diffuse": 0.9, "glossy": 1.0}, "residual")]
        for key, value, row in cases:
            with self.subTest(row=row):
                rows = T.judge_config({**good, key: value}, stock, static=True)
                self.assertEqual(rows[row]["verdict"], "FAIL")
                self.assertEqual(T.overall(rows), "FAIL")
        moving = T.judge_config({**good, "gain": 1.6, "detail": 0.52}, stock, static=False)
        self.assertEqual(moving["gain"]["verdict"], "PASS")
        self.assertEqual(moving["detail"]["verdict"], "FAIL")  # 0.52 > 1.02 * 0.5
        missing = T.judge_config({**good, "gain": None, "efficiency": None}, stock, static=True)
        self.assertEqual(missing["gain"]["verdict"], "SKIPPED")
        self.assertEqual(T.overall(missing), "INCOMPLETE")
        # Bias rows carry test, stock and the rule; residual rows carry raw, excess and gain_r.
        kept = T.judge_config({**good, "bias": {"all": 0.0, "glossy": -0.0128}}, stock, static=True)
        self.assertEqual(kept["bias"]["verdict"], "PASS")
        self.assertEqual(kept["bias"]["value"]["glossy"],
                         {"bias_test": -0.0128, "bias_stock": -0.0128, "rule": "vs_stock"})
        res = kept["residual"]["value"]["all"]
        self.assertAlmostEqual(res["gain_r"], 0.05)
        self.assertEqual((res["excess_test"], res["excess_stock"], res["raw_test"], res["raw_stock"]),
                         (0.9, 1.0, 1.9, 2.0))
        flat = T.judge_config(good, {**stock, "residual": {"all": 0.0, "diffuse": 2.0, "glossy": 2.0}}, static=True)
        self.assertEqual(flat["residual"]["verdict"], "SKIPPED")
        self.assertIn("all", flat["residual"]["reason"])
        self.assertEqual(T.overall(flat), "INCOMPLETE")


class DiskGuard(unittest.TestCase):
    def test_refuses_below_estimate_plus_2gb(self):
        est = 5 * 1024 ** 3
        usage = mock.Mock(return_value=mock.Mock(free=est + 2 * 1024 ** 3 - 1, total=1, used=0))
        with mock.patch.object(T.shutil, "disk_usage", usage):
            ok, msg = T.check_disk(Path("."), est)
        self.assertFalse(ok)
        self.assertIn("GB", msg)
        usage = mock.Mock(return_value=mock.Mock(free=est + 2 * 1024 ** 3, total=1, used=0))
        with mock.patch.object(T.shutil, "disk_usage", usage):
            self.assertTrue(T.check_disk(Path("."), est)[0])

    def test_estimate_scales_with_frames_and_crop(self):
        shot = S.PROCEDURAL_SHOTS["temporal_dolly"]
        jobs = T.plan_jobs(_args(device="CPU", configs="stock", reference=False, bevel=None), [shot], HASHES)
        one = T.estimate_bytes(jobs)
        self.assertEqual(one, (12 + 2 * 2) * 128 * 128 * T.BYTES_PER_PX)  # 12 scored + halo 2 each side
        border = T.plan_jobs(_args(device="CPU", configs="stock", reference=False, bevel=None),
                             [S.ShotSpec(**{**shot.__dict__, "border": (0.0, 0.0, 0.5, 0.5)})], HASHES)
        self.assertEqual(T.estimate_bytes(border), one // 4)

    def test_render_refuses_without_rendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            usage = mock.Mock(return_value=mock.Mock(free=0, total=1, used=1))
            with mock.patch.object(T.shutil, "disk_usage", usage), \
                    mock.patch.object(T, "current_build", return_value=("s" * 64, "s" * 64)), \
                    mock.patch.object(T, "_run_job") as run_job:
                rc = T.main(["render", "--machine", "main", "--device", "CPU", "--shots", "temporal_dolly",
                             "--configs", "stock", "--stock", "C:/stock/blender.exe", "--out", tmp,
                             "--scenes-json", str(Path(tmp) / "none.json")])
            self.assertEqual(rc, 2)
            run_job.assert_not_called()


EXAMPLE = Path(__file__).resolve().parent / "gate_scenes.example.json"


class HarnessV2(unittest.TestCase):
    """One-sided bias rule, mode configs, example shots, reference comparison, and edge cases."""

    def test_example_shots_frames(self):
        shots = S.load_shots(EXAMPLE)
        self.assertEqual(list(shots["interior_moving"].frames), [10, 33])
        self.assertEqual(shots["interior_static"].camera, "lock:22")
        self.assertEqual(list(shots["interior_static"].frames), [10, 33])
        self.assertEqual((shots["interior_moving"].halo, shots["interior_static"].halo), (3, 3))

    def test_bias_one_sided(self):
        fr = {"glossy": 0.3}

        def run(test, stock):
            ok, _, rules = V.temporal_bias_ok({"glossy": test}, fr, {"glossy": stock})
            return ok, rules["glossy"]

        self.assertEqual(run(-0.0020, -0.0185), (True, "absolute"))
        self.assertEqual(run(-0.0230, -0.0185), (True, "vs_stock"))
        self.assertEqual(run(-0.0240, -0.0185), (False, "fail"))
        self.assertEqual(run(0.012, -0.003), (False, "fail"))
        self.assertFalse(run(float("nan"), -0.0185)[0])

    def test_stable_matches_tstable(self):
        base = {"gain": 2.13, "gain_r": {"diffuse": 0.10, "all": 0.10}, "bias": {"all": 0.001, "glossy": -0.01},
                "fractions": {"all": 1.0, "glossy": 0.2, "tiny": 0.001}, "detail": 0.5}
        ok, why = V.stable_matches_tstable({**base, "gain": 2.03}, base)
        self.assertTrue(ok, why)
        ok, why = V.stable_matches_tstable({**base, "gain": 2.00}, base)
        self.assertFalse(ok)
        self.assertTrue(any("gain" in w for w in why))
        ok, why = V.stable_matches_tstable({**base, "bias": {"all": 0.001, "glossy": -0.004}}, base)  # 0.006
        self.assertFalse(ok)
        ok, _ = V.stable_matches_tstable({**base, "bias": {"all": 0.001, "glossy": -0.01, "tiny": 0.5}}, base)
        self.assertTrue(ok)  # regions under 0.5 % of pixels are not judged
        self.assertFalse(V.stable_matches_tstable({**base, "gain_r": {"diffuse": 0.06, "all": 0.10}}, base)[0])
        self.assertTrue(V.stable_matches_tstable({**base, "gain_r": {"diffuse": 0.08, "all": 0.10}}, base)[0])
        self.assertFalse(V.stable_matches_tstable({**base, "detail": 0.506}, base)[0])
        self.assertTrue(V.stable_matches_tstable({**base, "detail": 0.504}, base)[0])

    @unittest.skipIf(np is None, "numpy missing")
    def test_clean_reference_valid_and_drift(self):
        rng = np.random.default_rng(1)
        h = w = 64
        ref = (0.3 + 0.4 * np.linspace(0, 1, w)[None, :, None] * np.ones((h, 1, 3))).astype(np.float32)
        sigma = 0.05
        frames = [ref + rng.normal(0, sigma, ref.shape).astype(np.float32) for _ in range(24)]
        mean, info = T.clean_reference(frames)
        self.assertTrue(info["valid"])
        self.assertLess(info["drift"], 0.005)
        self.assertAlmostEqual(float((mean - ref).std()), sigma / math.sqrt(24), delta=0.1 * sigma / math.sqrt(24))
        frames[10] = frames[10] * 1.01
        _, info = T.clean_reference(frames)
        self.assertFalse(info["valid"])
        self.assertAlmostEqual(info["drift"], 0.01, delta=0.001)

    def test_reference_animated_seed(self):
        shot = S.PROCEDURAL_SHOTS["temporal_dolly"]
        jobs = {j["config"]: j for j in T.plan_jobs(_args(device="CPU", configs="stock,ref", bevel=None), [shot], HASHES)}
        self.assertIs(jobs["ref"]["animated_seed"], True)
        self.assertEqual(jobs["ref"]["seed"], G.REF_SEED)
        over = {j["config"]: j for j in T.plan_jobs(_args(device="CPU", configs="ref", ref_spp=99, bevel=None),
                                                    [shot], HASHES)}
        self.assertEqual(over["ref"]["spp"], 99)

    def test_ladder_default_not_empty(self):  # M1
        a = T.build_parser().parse_args(["render", "--device", "CPU", "--shots", "x", "--out", "o", "--stock", "s"])
        self.assertEqual(a.ladder, "64,128,256")
        self.assertIsNone(a.ref_spp)

    def test_halo_at_least_radius(self):  # M6
        shot = S.PROCEDURAL_SHOTS["temporal_dolly"]  # halo 2
        with self.assertRaisesRegex(ValueError, "halo 2 < temporal radius 3"):
            T.plan_jobs(_args(device="CPU", configs="stock", radius=3, bevel=None), [shot], HASHES)
        T.plan_jobs(_args(device="CPU", configs="stock", radius=2, bevel=None), [shot], HASHES)

    def test_job_timeout_60min(self):  # M8
        self.assertEqual(T.job_timeout({"config": "temporal_stable", "temporal": True}), 3600.0)
        self.assertEqual(T.job_timeout({"config": "stock"}), 3600.0)
        self.assertEqual(T.job_timeout({"config": "ref"}), 4 * 3600.0)

    def test_disk_estimate_uses_shot_resolution(self):  # M11
        data = json.loads(json.dumps(LOCAL))
        data["shots"]["interior_static"].update({"res": [1920, 1080], "pct": 100, "border": [0.0, 0.0, 0.5, 0.5],
                                                 "frames": [1, 2]})
        with tempfile.TemporaryDirectory() as tmp:
            shot = S.load_shots(_local_json(Path(tmp), data))["interior_static"]
        self.assertEqual(shot.res, (1920, 1080))
        jobs = T.plan_jobs(_args(configs="stock", reference=False, bevel=None), [shot], HASHES)
        self.assertEqual(jobs[0]["shot"]["res"], [1920, 1080])
        self.assertEqual(T.estimate_bytes(jobs), (2 + 2 * 3) * 960 * 540 * T.BYTES_PER_PX)  # stock renders halo 3
        self.assertNotEqual(T.estimate_bytes(jobs), (2 + 2 * 3) * 1920 * 1080 * T.BYTES_PER_PX)  # default 4K res

    def test_methods_disk_guard_and_threads(self):  # M2
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "temporal" / "main-cpu"
            rd.mkdir(parents=True)
            ref = {"tag": "x__ref", "ok": True, "scored": [1, 2], "shot_name": "x",
                   "shot": {"name": "x", "res": [1920, 1080], "pct": 100, "camera": "scene"}}
            (rd / "results.jsonl").write_text(json.dumps(ref) + "\n", encoding="utf-8")
            argv = ["methods", "--machine", "main", "--device", "CPU", "--shots", "x", "--out", tmp,
                    "--methods", "tstable", "--methods-dir", tmp]
            need = 2 * 1920 * 1080 * T.BYTES_PER_PX
            tight = mock.Mock(return_value=mock.Mock(free=need + 2 * 1024 ** 3 - 1, total=1, used=0))
            with mock.patch.object(T.shutil, "disk_usage", tight), mock.patch.object(T.subprocess, "run") as run:
                self.assertEqual(T.main(argv), 2)
                run.assert_not_called()
            roomy = mock.Mock(return_value=mock.Mock(free=need + 2 * 1024 ** 3, total=1, used=0))
            fake = mock.Mock(returncode=0, stdout="", stderr="")
            stale = rd / "exr" / "x__tstable"
            stale.mkdir(parents=True)
            (stale / "0009.exr").write_bytes(b"old")
            with mock.patch.object(T.shutil, "disk_usage", roomy), \
                    mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "64"}), \
                    mock.patch.object(T.subprocess, "run", return_value=fake) as run:
                T.main(argv)
            env = run.call_args.kwargs["env"]
            self.assertLessEqual(int(env["OMP_NUM_THREADS"]), 16)
            self.assertFalse((stale / "0009.exr").exists())  # stale frames cleaned

    def test_equivalent_spp_non_monotone_flag_and_gmean(self):  # M9
        info = M.equivalent_spp_info(0.015, {32: 0.02, 64: 0.021, 128: 0.01})
        self.assertEqual(info["flag"], "non_monotone")
        self.assertTrue(math.isnan(info["spp"]))
        self.assertTrue(math.isnan(T._gmean([math.inf, 0.0])))
        self.assertTrue(math.isnan(T._gmean([math.nan, 2.0])))
        self.assertEqual(T._gmean([math.inf, 2.0]), math.inf)
        self.assertEqual(T._gmean([0.0, 2.0]), 0.0)
        self.assertAlmostEqual(T._gmean([2.0, 8.0]), 4.0)

    def test_missing_vector_raises(self):  # M7
        with self.assertRaisesRegex(ValueError, "missing pass Vector"):
            M.require_pass({"Combined": 1}, "Vector")
        self.assertEqual(M.require_pass({"Vector": 5}, "Vector"), 5)


@unittest.skipIf(np is None, "numpy missing")
class AnalyzeFake(unittest.TestCase):
    """analyze_shot / analyze on synthetic EXR passes (read_exr_passes patched)."""

    H = W = 16

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.rd = Path(self._tmp.name) / "temporal" / "main-cpu"
        (self.rd / "exr").mkdir(parents=True)
        self.scored = [1, 2, 3, 4]
        self.drop = ()
        self.noise = {}  # config -> noise sigma (default 0.05)

    def tearDown(self):
        self._tmp.cleanup()

    def _rec(self, tag, frames=None, spp=16, camera="scene", **kw):
        frames = self.scored if frames is None else frames
        (self.rd / "exr" / tag).mkdir(parents=True, exist_ok=True)
        for f in frames:
            (self.rd / "exr" / tag / f"{f:04d}.exr").write_bytes(b"x")
        return {"tag": tag, "ok": True, "scored": frames, "scored_out": frames, "frames": frames, "spp": spp,
                "shot": {"name": "s", "camera": camera}, "bench": {"wall_times": [1.0] * len(frames)}, **kw}

    def _read(self, path):
        tag, f = Path(path).parent.name, int(Path(path).stem)
        seed = int.from_bytes(hashlib.sha1(f"{tag}/{f}".encode()).digest()[:4], "little")  # stable per process
        rng = np.random.default_rng(seed)
        base = np.full((self.H, self.W, 4), 0.5, np.float32)
        base[..., :3] += 0.3 * (np.indices((self.H, self.W)).sum(axis=0) % 4 < 2)[..., None]  # texture
        noise = 0.0 if tag.endswith(("__ref", f"__{T.CLEAN_REF}")) else self.noise.get(tag.split("__", 1)[1], 0.05)
        base[..., :3] += rng.normal(0, noise, (self.H, self.W, 3)).astype(np.float32)
        out = {"Combined": base, "Vector": np.zeros((self.H, self.W, 4), np.float32),
               "Depth": np.ones((self.H, self.W, 1), np.float32)}
        for k in self.drop:
            out.pop(k)
        return out

    def _analyze_shot(self, recs):
        with mock.patch.object(M, "read_exr_passes", self._read):
            return T.analyze_shot(self.rd, "s", recs, None)

    def test_ref_and_clean_fields(self):
        recs = {"s__ref": self._rec("s__ref", camera="lock:2", spp=64),
                "s__stock": self._rec("s__stock", camera="lock:2")}
        rep = self._analyze_shot(recs)
        self.assertEqual(rep["ref"], "clean")
        self.assertIn("per_frame", rep["configs_by_ref"])
        recs["s__ref"]["shot"]["camera"] = "scene"
        rep = self._analyze_shot(recs)
        self.assertEqual(rep["ref"], "per_frame")

    def test_analyze_rejects_mismatched_ref(self):  # M3
        recs = {"s__ref": self._rec("s__ref"), "s__stock": self._rec("s__stock", frames=[1, 2, 3])}
        with self.assertRaisesRegex(ValueError, r"s__stock.*differ.*1\.\.4"):
            self._analyze_shot(recs)

    def test_seed_flicker_static_only(self):  # M4
        for camera, expect_none in (("scene", True), ("lock:2", False)):
            recs = {"s__ref": self._rec("s__ref", camera=camera), "s__stock": self._rec("s__stock", camera=camera),
                    "s__stock_s2": self._rec("s__stock_s2", camera=camera)}
            rep = self._analyze_shot(recs)
            flick = rep["configs"]["stock"]["seed_flicker"]
            self.assertEqual(flick is None, expect_none, camera)

    # BEVEL: BV-B5-0 begin
    def test_analyze_shot_splits_end_interior(self):
        recs = {"s__ref": self._rec("s__ref", radius=1), "s__stock": self._rec("s__stock"),
                "s__temporal_both": self._rec("s__temporal_both", feat={"bevel_temporal_mode": "BOTH"})}
        rep = self._analyze_shot(recs)
        self.assertEqual(rep["radius"], 1)
        split = rep["configs"]["stock"]["split"]
        self.assertEqual(split["end"]["frames"], [1, 4])
        self.assertEqual(split["interior"]["frames"], [2, 3])
        self.assertFalse(split["both"])
        for part in ("end", "interior"):
            for key in ("relmse_mean", "bias", "detail"):
                self.assertIsNotNone(split[part][key], (part, key))
        self.assertIsNotNone(split["interior"]["residual"])  # frames 2, 3 are consecutive
        self.assertIsNone(split["end"]["residual"])  # frames 1 and 4 are not
        self.assertIn("bias", rep["configs"]["stock"])  # the full-sequence metrics stay
        # BOTH: ends are 2R wide, so every frame of this 4-frame shot is an end frame
        both = rep["configs"]["temporal_both"]["split"]
        self.assertTrue(both["both"])
        self.assertEqual(both["end"]["frames"], [1, 2, 3, 4])
        self.assertEqual(both["interior"]["frames"], [])
        self.assertIsNone(both["interior"]["relmse_mean"])

    def test_report_md_has_split_rows(self):
        recs = {"s__ref": self._rec("s__ref", radius=1), "s__stock": self._rec("s__stock")}
        rep = self._analyze_shot(recs)
        md = T.report_md({"run_dir": "x", "device": "CPU", "verdict": "INFO", "shots": [rep]})
        self.assertIn("End vs interior", md)
        self.assertIn("| stock | end | 2 |", md)
        self.assertIn("| stock | interior | 2 |", md)

    def test_no_split_without_radius(self):
        rep = self._analyze_shot({"s__ref": self._rec("s__ref"), "s__stock": self._rec("s__stock")})
        self.assertNotIn("split", rep["configs"]["stock"])
        self.assertIsNone(rep["radius"])

    def test_split_radius_argument(self):
        recs = {"s__ref": self._rec("s__ref"), "s__stock": self._rec("s__stock")}
        with mock.patch.object(M, "read_exr_passes", self._read):
            rep = T.analyze_shot(self.rd, "s", recs, None, radius=1)
        self.assertEqual(rep["configs"]["stock"]["split"]["end"]["frames"], [1, 4])
    # BEVEL: BV-B5-0 end

    def test_missing_vector_in_analysis(self):  # M7
        self.drop = ("Vector",)
        recs = {"s__ref": self._rec("s__ref")}
        with self.assertRaisesRegex(ValueError, "missing pass Vector"):
            self._analyze_shot(recs)

    def test_purge_on_analysis_exception(self):  # M5
        (self.rd / "results.jsonl").write_text(json.dumps(self._rec("s__ref")) + "\n", encoding="utf-8")
        args = argparse.Namespace(machine="main", device="CPU", shots="s", out=self._tmp.name, run=None,
                                  purge_exr=True)
        self.assertTrue((self.rd / "exr" / "s__ref").exists())
        with mock.patch.object(T, "analyze_shot", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                T.analyze(args)
        self.assertFalse((self.rd / "exr" / "s__ref").exists())

    def _analyze_args(self):
        (self.rd / "results.jsonl").write_text(json.dumps(self._rec("s__ref")) + "\n", encoding="utf-8")
        return argparse.Namespace(machine="main", device="CPU", shots="s", out=self._tmp.name, run=None,
                                  purge_exr=True)

    def test_ctrl_c_keeps_exrs(self):
        """KeyboardInterrupt (Ctrl-C) is not a crash of the analysis: hours of renders stay."""
        args = self._analyze_args()
        with mock.patch.object(T, "analyze_shot", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                T.analyze(args)
        self.assertTrue((self.rd / "exr" / "s__ref").exists())

    def test_failing_purge_keeps_original_exception(self):
        args = self._analyze_args()
        with mock.patch.object(T, "analyze_shot", side_effect=RuntimeError("boom")), \
                mock.patch.object(T, "purge_exr", side_effect=OSError("locked")), \
                mock.patch("sys.stderr"):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                T.analyze(args)

    def test_clean_points_score_detail_and_gain(self):
        """A moving shot's `cref` frames become the detail reference and give a clean gain."""
        lad = [2, 3]
        recs = {"s__ref": self._rec("s__ref"), "s__stock": self._rec("s__stock"),
                "s__stock_l64": self._rec("s__stock_l64", frames=lad, spp=64),
                "s__cref": self._rec("s__cref", frames=lad, spp=16384),
                "s__temporal_stable": self._rec("s__temporal_stable", temporal=True)}
        self.noise = {"stock_l64": 0.025, "temporal_stable": 0.03}
        rep = self._analyze_shot(recs)
        self.assertEqual(rep["clean_points"], lad)
        self.assertNotIn("cref", rep["configs"])
        st, ts = rep["configs"]["stock"], rep["configs"]["temporal_stable"]
        for row in (st, ts):
            self.assertEqual(row["detail_ref"], "clean_points")
            self.assertEqual(row["detail"], row["clean"]["detail"])
            self.assertIn("detail_seq_ref", row)
        self.assertEqual(rep["configs"]["stock_l64"]["clean"]["frames"], lad)
        self.assertNotIn("detail_ref", rep["configs"]["stock_l64"])  # not a full-sequence row
        self.assertGreater(ts["clean"]["gain"], 1.0)
        self.assertEqual(ts["verdicts"]["detail"]["value"], ts["clean"]["detail"])
        # without cref the detail stays against the per-frame reference
        del recs["s__cref"]
        rep = self._analyze_shot(recs)
        self.assertNotIn("clean", rep["configs"]["stock"])
        self.assertIsNone(rep["clean_points"])

    def test_stable_vs_tstable_with_skipped_residual(self):
        """A SKIPPED residual verdict's value is the excess dict of floats: no AttributeError."""
        def row(gain):
            return {"gain": gain, "bias": {"all": 0.0}, "fractions": {"all": 1.0}, "detail": 0.5,
                    "verdicts": {"residual": {"verdict": "SKIPPED", "value": {"all": 0.1, "diffuse": 0.2}}}}

        cmp = T._stable_vs_tstable({"temporal_stable": row(2.1), "tstable": row(2.1)})
        self.assertFalse(cmp["ok"])
        self.assertTrue(any("gain_r diffuse not finite" in w for w in cmp["reasons"]))


@unittest.skipIf(bpy is None, "needs Blender (bpy)")
class CameraLock(unittest.TestCase):
    def _scene(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, 10
        cams = {}
        for name, x in (("A", 0.0), ("B", 5.0)):
            data = bpy.data.cameras.new(name)
            obj = bpy.data.objects.new(name, data)
            scene.collection.objects.link(obj)
            obj.location = (x, -4.0, 1.0)
            cams[name] = obj
        scene.camera = cams["A"]
        # Blender uses the FIRST marker's camera before it, so A needs its own marker at the start.
        for name, frame in ("A", 1), ("B", 5):
            scene.timeline_markers.new(f"cam_{name}", frame=frame).camera = cams[name]
        scene.frame_set(1)
        return scene, cams

    def test_lock_camera_uses_marker_camera(self):
        scene, cams = self._scene()
        info = BENCH.lock_camera(scene, 6)
        self.assertEqual(info["camera"], "B")
        self.assertEqual(info["markers_unbound"], 2)
        ref = None
        for f in range(1, 11):
            scene.frame_set(f)
            self.assertEqual(scene.camera.name, "B", f)
            m = [list(r) for r in scene.camera.matrix_world]
            ref = ref or m
            self.assertEqual(m, ref)
        scene, cams = self._scene()
        self.assertEqual(BENCH.lock_camera(scene, 2)["camera"], "A")

    def test_shot_crossing_camera_cut_refused(self):
        scene, _ = self._scene()
        reason = BENCH.check_single_camera(scene, 3, 8, 0)
        self.assertIsNotNone(reason)
        self.assertIn("frame 5", reason)
        self.assertIsNone(BENCH.check_single_camera(scene, 6, 9, 0))
        self.assertIsNotNone(BENCH.check_single_camera(scene, 6, 9, 2))  # halo reaches frame 4
        self.assertEqual(BENCH.camera_timeline(scene, 4, 5), [(4, "A"), (5, "B")])


def main():
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()


if __name__ == "__main__":
    main()
