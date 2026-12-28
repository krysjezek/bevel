# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for the Bevel benchmark gate (verdict module and analyzer)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_BEVEL_DIR = str(Path(__file__).resolve().parent)
if _BEVEL_DIR not in sys.path:
    sys.path.insert(0, _BEVEL_DIR)

import bevel_gate_verdict as V


class GateVerdictTest(unittest.TestCase):
    def test_timing_stats(self):
        s = V.timing_stats([2.0, 2.0, 2.2, 1.8])
        self.assertEqual((s.n, s.min, s.median), (4, 1.8, 2.0))
        self.assertAlmostEqual(s.cv, 0.0707107, places=6)

    def test_timing_stats_needs_two(self):
        with self.assertRaises(ValueError):
            V.timing_stats([2.0])

    def test_time_tolerance_floor_and_noise(self):
        self.assertEqual(V.time_tolerance(V.TimingStats(5, 3.0, 3.0, 0.004)), 0.02)
        self.assertAlmostEqual(V.time_tolerance(V.TimingStats(5, 3.0, 3.0, 0.015)), 0.03)

    def test_noisy(self):
        self.assertTrue(V.is_noisy(V.TimingStats(5, 3.0, 3.0, 0.031)))
        self.assertTrue(V.is_noisy(V.TimingStats(5, 1.5, 1.9, 0.001)))
        self.assertFalse(V.is_noisy(V.TimingStats(5, 3.0, 3.0, 0.01)))

    def test_identity_threshold_caps_inf(self):
        self.assertEqual(V.identity_threshold_db(float("inf")), 74.0)
        self.assertEqual(V.identity_threshold_db(60.0), 54.0)

    def test_identity_cpu_and_gpu(self):
        self.assertTrue(V.identity_ok("CPU", 0.0, float("inf"), None))
        self.assertFalse(V.identity_ok("CPU", 1e-7, 140.0, None))
        self.assertTrue(V.identity_ok("OPTIX", 0.01, 55.0, 60.0))
        self.assertFalse(V.identity_ok("OPTIX", 0.01, 53.9, 60.0))
        with self.assertRaises(ValueError):
            V.identity_ok("OPTIX", 0.0, 80.0, None)

    def test_tax(self):
        stock = V.TimingStats(5, 10.0, 10.1, 0.005)
        self.assertTrue(V.tax_ok(V.TimingStats(5, 10.2, 10.3, 0.005), stock))
        self.assertFalse(V.tax_ok(V.TimingStats(5, 10.21, 10.3, 0.005), stock))

    def test_time_tolerance_with_repeat(self):
        stock = V.TimingStats(5, 3.0, 3.0, 0.004)
        self.assertEqual(V.time_tolerance_with_repeat(stock, None), 0.02)
        self.assertAlmostEqual(V.time_tolerance_with_repeat(stock, V.TimingStats(5, 3.075, 3.08, 0.004)), 0.025)
        self.assertAlmostEqual(V.time_tolerance_with_repeat(stock, V.TimingStats(5, 2.94, 2.95, 0.004)), 0.02)
        self.assertAlmostEqual(V.repeat_ratio(stock, V.TimingStats(5, 2.91, 2.95, 0.004)), 0.03)
        self.assertTrue(V.tax_ok(V.TimingStats(5, 3.07, 3.1, 0.004), stock, tolerance=0.025))
        self.assertFalse(V.tax_ok(V.TimingStats(5, 3.07, 3.1, 0.004), stock))

    def test_energy(self):
        self.assertTrue(V.energy_ok(1.0099, False))
        self.assertFalse(V.energy_ok(0.989, False))
        self.assertTrue(V.energy_ok(0.80, True))

    def test_look(self):
        self.assertTrue(V.look_ok(1.005))
        self.assertTrue(V.look_ok(0.995))
        self.assertFalse(V.look_ok(1.02))
        self.assertFalse(V.look_ok(0.98))

    def test_efficiency(self):
        self.assertAlmostEqual(V.efficiency(1.0, 2.0, 0.5, 2.0), 2.0)
        self.assertFalse(V.efficiency_ok(1.0, True))
        self.assertTrue(V.efficiency_ok(0.97, False))
        self.assertFalse(V.efficiency_ok(0.969, False))


WARM = [3.0, 3.0, 3.01, 2.99, 3.0]
CONFIGS = ("stock", "stock_repeat", "bstock", "alloff", "defaults")


def _image(value: float = 0.5) -> np.ndarray:
    img = np.full((16, 16, 4), value, dtype=np.float32)
    img[..., 3] = 1.0
    return img


STOCK_HASH = "stockhash0001"
BEVEL_HASH = "bevelhash0001"


def _bench(config, build_hash=None, is_bevel=None) -> dict:
    stock = config in ("stock", "stock_repeat", "ref")
    return {"build_hash": build_hash or (STOCK_HASH if stock else BEVEL_HASH),
            "is_bevel_build": (not stock) if is_bevel is None else is_bevel}


class GateAnalyzeTest(unittest.TestCase):
    """bevel_gate.analyze on a hand-written results.jsonl plus synthetic EXRs."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._n = 0
        self.new_out()

    def tearDown(self):
        self._tmp.cleanup()

    def new_out(self) -> None:
        self._n += 1
        self.out = self._root / f"out{self._n}"
        (self.out / "exr").mkdir(parents=True)
        self.lines: list[dict] = []

    def add(self, scene, config, img=None, warm=WARM, **extra) -> None:
        import bevel_metrics

        tag = f"{scene}__{config}"
        bevel_metrics.write_exr(self.out / "exr" / f"{tag}.exr", _image() if img is None else img)
        rec = {
            "tag": tag,
            "scene": scene,
            "config": config,
            "ok": True,
            "renders": [{"no_sync": t} for t in [warm[0] * 1.5, *warm]],
        }
        rec.update(extra)
        self.lines.append(rec)

    def add_scene(self, scene="pinhole", warm=WARM, skip=()) -> None:
        for cfg in CONFIGS:
            if cfg not in skip:
                self.add(scene, cfg, warm=warm)

    def analyze(self, device="CPU", required=("pinhole",), targets=None) -> dict:
        """Records are stamped with the analyzed device and `isolated_user: true` unless they set
        their own; a key set to None is dropped (to write a record without it)."""
        import bevel_gate_analyze

        recs = [{"device": device, "isolated_user": True, "bench": _bench(rec.get("config")), **rec}
                for rec in self.lines]
        recs = [{k: v for k, v in rec.items() if v is not None} for rec in recs]
        (self.out / "results.jsonl").write_text(
            "".join(json.dumps(rec) + "\n" for rec in recs), encoding="utf-8"
        )
        return bevel_gate_analyze.analyze(self.out, device, required, targets)

    def test_non_isolated_stock_repeat_gives_no_gpu_floor(self):
        self.add_scene(skip=("stock_repeat",))
        self.add("pinhole", "stock_repeat", img=_image(0.6), isolated_user=None)
        rep = self.analyze(device="OPTIX")
        scene = rep["scenes"]["pinhole"]
        self.assertIsNone(scene["repeat_psnr_db"])
        self.assertEqual(scene["configs"]["bstock"]["identity"], "SKIPPED")
        self.assertEqual(scene["configs"]["bstock"]["identity_reason"], "stock_repeat not isolated")
        self.assertNotEqual(scene["identity"], "PASS")
        self.assertNotEqual(rep["overall"], "PASS")

    def test_shared_gpu_threshold_tax_is_advisory(self):
        for cfg in CONFIGS:
            self.add("pinhole", cfg, busy_threshold=40.0)
        rep = self.analyze(device="OPTIX")
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(scene["identity"], "PASS")
        self.assertEqual(scene["configs"]["alloff"]["tax"], "NOISY")
        self.assertEqual(scene["configs"]["alloff"]["tax_reason"], "shared GPU (busy threshold 40%), advisory only")
        self.assertEqual(scene["tax"], "NOISY")
        self.assertEqual(scene["busy_thresholds"], [40.0])
        self.assertIn("40", (self.out / "gate_report.md").read_text(encoding="utf-8"))
        self.assertEqual(rep["overall"], "PASS_WITH_NOISY")

        self.new_out()
        for cfg in CONFIGS:
            self.add("pinhole", cfg, busy_threshold=10.0)
        rep = self.analyze(device="OPTIX")
        self.assertEqual(rep["scenes"]["pinhole"]["tax"], "PASS")

    def test_non_isolated_record_not_used_for_identity(self):
        self.add_scene(skip=("bstock",))
        self.add("pinhole", "bstock", isolated_user=None)
        rep = self.analyze()
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(scene["configs"]["bstock"]["identity"], "SKIPPED")
        self.assertEqual(scene["configs"]["bstock"]["identity_reason"], "not isolated")
        self.assertEqual(scene["identity"], "SKIPPED")
        self.assertNotEqual(rep["overall"], "PASS")

    def test_identical_scene_passes(self):
        self.add_scene()
        rep = self.analyze()
        scene = rep["scenes"]["pinhole"]
        self.assertEqual((scene["identity"], scene["tax"]), ("PASS", "PASS"))
        self.assertEqual(rep["overall"], "PASS")
        self.assertTrue((self.out / "gate_report.json").exists())
        self.assertTrue((self.out / "gate_report.md").exists())

    def test_tax_fails(self):
        self.add_scene(skip=("alloff",))
        self.add("pinhole", "alloff", warm=[3.3] * 5)
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["tax"], "FAIL")
        self.assertEqual(rep["scenes"]["pinhole"]["configs"]["alloff"]["tax"], "FAIL")
        self.assertEqual(rep["overall"], "FAIL")

    def test_busy_never_passes(self):
        self.add_scene(skip=("alloff",))
        self.lines.append({"tag": "pinhole__alloff", "scene": "pinhole", "config": "alloff",
                           "ok": False, "status": "BUSY"})
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["verdict"], "BUSY")
        self.assertEqual(rep["overall"], "INCOMPLETE")

    def test_missing_required_scene(self):
        self.add_scene()
        rep = self.analyze(required=["pinhole", "interior_a"])
        self.assertEqual(rep["scenes"]["pinhole"]["verdict"], "PASS")
        self.assertEqual(rep["scenes"]["interior_a"]["verdict"], "SKIPPED")
        self.assertEqual(rep["overall"], "INCOMPLETE")

    def test_bit_identical_gpu_repeat(self):
        self.add_scene()
        rep = self.analyze(device="OPTIX")
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(scene["threshold_db"], 74.0)
        self.assertEqual(scene["configs"]["bstock"]["identity"], "PASS")
        self.assertEqual(rep["overall"], "PASS")

        self.new_out()
        self.add_scene(skip=("bstock",))
        off = _image()
        off[3, 5, :3] += 1.0
        self.add("pinhole", "bstock", img=off)
        rep = self.analyze(device="OPTIX")
        self.assertEqual(rep["scenes"]["pinhole"]["configs"]["bstock"]["identity"], "FAIL")
        self.assertEqual(rep["scenes"]["pinhole"]["identity"], "FAIL")
        self.assertEqual(rep["overall"], "FAIL")

    def test_short_render_is_noisy(self):
        self.add_scene(warm=[1.2] * 5)
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["tax"], "NOISY")
        self.assertTrue(rep["scenes"]["pinhole"]["noisy"])
        self.assertEqual(rep["overall"], "PASS_WITH_NOISY")

    def test_unrun_configs_are_not_judged(self):
        self.add_scene(skip=("stock_repeat", "alloff", "defaults"))
        rep = self.analyze()
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(list(scene["configs"]), ["bstock"])
        self.assertEqual(scene["configs"]["bstock"]["identity"], "PASS")
        self.assertEqual(scene["missing_configs"], ["alloff", "defaults"])
        self.assertEqual((scene["identity"], scene["tax"], scene["verdict"]), ("SKIPPED", "SKIPPED", "SKIPPED"))
        self.assertEqual(rep["overall"], "INCOMPLETE")

    def test_no_required_list_never_passes(self):
        self.add_scene()
        for required in (None, []):
            rep = self.analyze(required=required)
            self.assertEqual(rep["scenes"]["pinhole"]["verdict"], "PASS")
            self.assertEqual(rep["overall"], "INCOMPLETE")

    def test_other_device_record_not_used(self):
        for cfg in CONFIGS:
            self.add("pinhole", cfg, device="CPU")
        rep = self.analyze(device="CUDA")
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(scene["configs"]["bstock"]["identity"], "SKIPPED")
        self.assertEqual(scene["configs"]["bstock"]["tax"], "SKIPPED")
        self.assertIsNone(scene["repeat_psnr_db"])
        self.assertEqual(rep["overall"], "INCOMPLETE")

    def test_smoke_record_gives_no_tax_pass(self):
        for cfg in CONFIGS:
            self.add("pinhole", cfg, res_div=12)
        rep = self.analyze()
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(scene["identity"], "PASS")
        self.assertEqual(scene["tax"], "NOISY")
        self.assertNotIn("timing", scene["configs"]["alloff"])
        self.assertEqual(rep["overall"], "PASS_WITH_NOISY")

    def test_smoke_and_full_records_not_compared(self):
        self.add_scene(skip=("bstock",))
        self.add("pinhole", "bstock", img=np.full((8, 8, 4), 0.5, np.float32), res_div=12)
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["configs"]["bstock"]["identity"], "SKIPPED")
        self.assertEqual(rep["overall"], "INCOMPLETE")

    # Item 1: one Bevel build per scene; build hashes printed in the report.
    def test_mixed_bevel_builds_not_pass(self):
        self.add_scene(skip=("alloff",))
        self.add("pinhole", "alloff", bench=_bench("alloff", build_hash="bevelhash0002"))
        rep = self.analyze()
        scene = rep["scenes"]["pinhole"]
        self.assertEqual((scene["identity"], scene["tax"]), ("SKIPPED", "SKIPPED"))
        self.assertEqual(scene["reason"], "mixed Bevel builds")
        self.assertEqual(rep["overall"], "INCOMPLETE")
        md = (self.out / "gate_report.md").read_text(encoding="utf-8")
        self.assertIn(STOCK_HASH, md)
        self.assertIn("bevelhash0002", md)

    def test_report_prints_build_hashes(self):
        self.add_scene()
        self.analyze()
        head = (self.out / "gate_report.md").read_text(encoding="utf-8").split("| scene |")[0]
        self.assertIn(f"Stock build: {STOCK_HASH}", head)
        self.assertIn(f"Bevel build: {BEVEL_HASH}", head)

    # Item 2: stock must be a stock build and differ from the Bevel build.
    def test_stock_record_from_bevel_build_is_skipped(self):
        self.add_scene(skip=("stock",))
        self.add("pinhole", "stock", bench=_bench("stock", build_hash="otherbevel", is_bevel=True))
        rep = self.analyze()
        bstock = rep["scenes"]["pinhole"]["configs"]["bstock"]
        self.assertEqual((bstock["identity"], bstock["tax"]), ("SKIPPED", "SKIPPED"))
        self.assertEqual(bstock["identity_reason"], "stock record came from a Bevel build")
        self.assertNotEqual(rep["overall"], "PASS")

    def test_compared_record_from_stock_build_is_skipped(self):
        self.add_scene(skip=("bstock",))
        self.add("pinhole", "bstock", bench=_bench("bstock", build_hash="otherstock", is_bevel=False))
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["configs"]["bstock"]["identity"], "SKIPPED")
        self.assertNotEqual(rep["overall"], "PASS")

    def test_same_build_hash_fails(self):
        self.add_scene(skip=("stock",))
        self.add("pinhole", "stock", bench=_bench("stock", build_hash=BEVEL_HASH, is_bevel=False))
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["configs"]["bstock"]["identity"], "FAIL")
        self.assertEqual(rep["overall"], "FAIL")

    # Item 3: spp_scale must match; overall label split and exit codes.
    def test_spp_scale_mismatch_not_comparable(self):
        self.add_scene(skip=("alloff",))
        self.add("pinhole", "alloff", spp_scale=2)
        rep = self.analyze()
        alloff = rep["scenes"]["pinhole"]["configs"]["alloff"]
        self.assertEqual((alloff["identity"], alloff["tax"]), ("SKIPPED", "SKIPPED"))
        self.assertNotEqual(rep["overall"], "PASS")

    def test_overall_labels_and_exit_codes(self):
        import bevel_gate_analyze

        self.add_scene()
        self.assertEqual(self.analyze()["overall"], "PASS")
        self.new_out()
        self.add_scene(warm=[1.2] * 5)
        self.assertEqual(self.analyze()["overall"], "PASS_WITH_NOISY")
        self.new_out()
        self.add_scene(warm=[1.2] * 5)
        self.assertEqual(self.analyze(required=["pinhole", "interior_a"])["overall"], "INCOMPLETE")
        self.assertEqual([bevel_gate_analyze.exit_code(o) for o in ("PASS", "PASS_WITH_NOISY", "INCOMPLETE", "FAIL")],
                         [0, 2, 1, 1])

    # Item 4: reduced (res_div / spp override) production records: identity yes, timing never.
    def test_reduced_production_records_identity_only(self):
        import bevel_gate
        import bevel_gate_scenes as S

        spec = S.SceneSpec(name="interior_a", builder=None, builder_kwargs={}, blend="C:/x/interior_a.blend", pct=50,
                           spp=64, ref_spp=2048, machines=("main",), production=True)
        args = bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CPU", "--stock", "s", "--bevel", "b", "--out", "o",
             "--res-div", "4", "--spp", "16"])
        jobs = bevel_gate.plan_jobs(args, [spec], {"s": "sha-s", "b": "sha-b"})
        for job in jobs:
            self.assertEqual((job["res_div"], job["spp"], job["reduced"]), (4, 16, True))
            keys = {k: job[k] for k in ("res_div", "spp", "reduced", "exe_sha256")}
            self.add("interior_a", job["config"], **keys)
        rep = self.analyze(required=["interior_a"])
        scene = rep["scenes"]["interior_a"]
        self.assertEqual(scene["identity"], "PASS")
        self.assertEqual(scene["tax"], "NOISY")
        self.assertNotIn("timing", scene["configs"]["alloff"])

    def test_spp_override_alone_gives_no_timing_verdict(self):
        for cfg in CONFIGS:
            self.add("pinhole", cfg, reduced=True, spp=16)
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["tax"], "NOISY")

    # Item 5: GPU shared during the render.
    def test_busy_after_render_is_noisy(self):
        self.add_scene(skip=("alloff",))
        self.add("pinhole", "alloff", busy_after=True)
        rep = self.analyze()
        alloff = rep["scenes"]["pinhole"]["configs"]["alloff"]
        self.assertEqual(alloff["tax"], "NOISY")
        self.assertEqual(alloff["tax_reason"], "GPU shared during render")

    # Item 6: between-process noise from stock_repeat.
    def test_repeat_ratio_widens_tolerance(self):
        self.add_scene(skip=("stock_repeat", "alloff"))
        self.add("pinhole", "stock_repeat", warm=[3.075, 3.08, 3.08, 3.09, 3.08])
        self.add("pinhole", "alloff", warm=[3.06, 3.07, 3.07, 3.07, 3.07])
        rep = self.analyze()
        scene = rep["scenes"]["pinhole"]
        self.assertAlmostEqual(scene["repeat_time_ratio"], 3.075 / 2.99 - 1, places=6)
        self.assertEqual(scene["configs"]["alloff"]["tax"], "PASS")
        self.assertIn("repeat time ratio", (self.out / "gate_report.md").read_text(encoding="utf-8"))

        self.new_out()
        self.add_scene(skip=("alloff",))
        self.add("pinhole", "alloff", warm=[3.06, 3.07, 3.07, 3.07, 3.07])
        self.assertEqual(self.analyze()["scenes"]["pinhole"]["configs"]["alloff"]["tax"], "FAIL")

    def test_unrepeatable_stock_is_noisy(self):
        self.add_scene(skip=("stock_repeat",))
        self.add("pinhole", "stock_repeat", warm=[3.2] * 5)
        rep = self.analyze()
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(scene["tax"], "NOISY")
        self.assertEqual(scene["configs"]["alloff"]["tax_reason"], "stock not repeatable across processes")

    # Item 9: stock frame plausibility.
    def test_black_stock_frame_fails(self):
        black = _image(0.0)
        for cfg in CONFIGS:
            self.add("pinhole", cfg, img=black)
        rep = self.analyze()
        bstock = rep["scenes"]["pinhole"]["configs"]["bstock"]
        self.assertEqual(bstock["identity"], "FAIL")
        self.assertEqual(bstock["identity_reason"], "stock frame black or non-finite")
        self.assertEqual(rep["overall"], "FAIL")

    def test_nonfinite_stock_frame_fails(self):
        bad = _image()
        bad[0, 0, 0] = np.nan
        self.add_scene(skip=("stock",))
        self.add("pinhole", "stock", img=bad)
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["configs"]["bstock"]["identity_reason"], "stock frame black or non-finite")

    # Production CPU rule (strict on the UV-stripped copy, look check on the scene itself).
    def _prod_spec(self):
        import bevel_gate_scenes as S

        return S.SceneSpec(name="interior_a", builder=None, builder_kwargs={}, blend="C:/nope/interior_a.blend", pct=50,
                           spp=64, ref_spp=2048, machines=("main",), production=True)

    def _plan(self, device="CPU", specs=None):
        import bevel_gate

        args = bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", device, "--stock", "s", "--bevel", "b", "--out", "o",
             "--res-div", "4", "--spp", "16"])
        return bevel_gate.plan_jobs(args, specs or [self._prod_spec()], {"s": "sha-s", "b": "sha-b"})

    def add_prod(self, scene="interior_a", imgs=None, skip=(), **extra) -> None:
        imgs = imgs or {}
        for cfg in CONFIGS:
            if cfg not in skip:
                self.add(scene, cfg, img=imgs.get(cfg), production=True, res_div=4, spp=16, reduced=True,
                         **extra)

    def add_nouv(self, scene="interior_a", imgs=None, configs=("stock", "bstock", "alloff", "defaults")) -> None:
        imgs = imgs or {}
        for cfg in configs:
            self.add(f"{scene}_nouv", cfg, img=imgs.get(cfg), production=True, nouv=True, res_div=4, spp=16,
                     reduced=True, threads=1)

    def test_production_cpu_plans_nouv_jobs(self):
        import bevel_gate

        jobs = self._plan()
        tags = [j["tag"] for j in jobs]
        self.assertEqual(tags, [f"interior_a__{c}" for c in CONFIGS] + [f"interior_a_nouv__{c}" for c in CONFIGS])
        for job in jobs:
            nouv = job["tag"].startswith("interior_a_nouv__")
            self.assertEqual(bool(job.get("nouv")), nouv)
            self.assertEqual(job["scene"]["name"], "interior_a_nouv" if nouv else "interior_a")
            self.assertEqual(job["exe"], "s" if job["config"] == "stock" or job["config"] == "stock_repeat" else "b")
            # _nouv jobs are single-threaded; normal jobs keep the CPU thread count.
            self.assertEqual(job["threads"], 1 if nouv else bevel_gate.CPU_THREADS)
        self.assertIn("interior_a_nouv__stock_repeat", tags)
        self.assertEqual(next(j for j in jobs if j["tag"] == "interior_a_nouv__stock_repeat")["exe"], "s")
        # The record carries nouv/production/threads (blend missing -> SKIPPED before any render).
        with tempfile.TemporaryDirectory() as tmp:
            rec = bevel_gate._run_job(jobs[-1], Path(tmp), {})
            normal = bevel_gate._run_job(jobs[0], Path(tmp), {})
        self.assertEqual((rec["status"], rec["nouv"], rec["production"], rec["scene"], rec["threads"]),
                         ("SKIPPED", True, True, "interior_a_nouv", 1))
        self.assertEqual(normal["threads"], bevel_gate.CPU_THREADS)
        # GPU and procedural scenes plan no nouv jobs.
        self.assertFalse(any(j.get("nouv") for j in self._plan(device="OPTIX")))
        import bevel_gate_scenes as S
        self.assertFalse(any(j.get("nouv") for j in self._plan(specs=[S.PROCEDURAL["pinhole"]])))

    def test_nouv_records_identity_only(self):
        self.add_prod()
        self.add_nouv()
        rep = self.analyze(required=["interior_a"])
        self.assertEqual(rep["required"], ["interior_a", "interior_a_nouv"])
        nouv = rep["scenes"]["interior_a_nouv"]
        self.assertEqual(nouv["identity"], "PASS")
        self.assertEqual(nouv["tax"], "NOISY")
        self.assertEqual(nouv["configs"]["bstock"]["tax_reason"], "UV-stripped run: no timing verdict")
        self.assertNotIn("timing", nouv["configs"]["bstock"])
        self.assertEqual(rep["overall"], "PASS_WITH_NOISY")

    def test_nouv_stock_repeat_spread_is_informational(self):
        off = _image()
        off[3, 3, 1] += 2e-6
        self.add_prod()
        self.add_nouv(configs=CONFIGS, imgs={"stock_repeat": off})
        rep = self.analyze(required=["interior_a"])
        nouv = rep["scenes"]["interior_a_nouv"]
        self.assertEqual(nouv["identity_rule"], "strict (UV-stripped)")
        self.assertAlmostEqual(nouv["stock_spread"]["max_abs"], 2e-6, delta=1e-7)  # float32 rounding
        self.assertNotIn("stock_repeat", nouv["configs"])
        self.assertEqual(nouv["identity"], "PASS")  # a non-zero control spread never fails the twin
        self.assertEqual(rep["overall"], "PASS_WITH_NOISY")
        md = (self.out / "gate_report.md").read_text(encoding="utf-8")
        self.assertIn("## interior_a_nouv\n\nIdentity rule: strict (UV-stripped)\n\nStock's own spread", md)

    def test_identity_and_tax_reasons_both_kept(self):
        self.add_prod()
        self.add_nouv(imgs={"stock": _image(0.0), "bstock": _image(0.0), "alloff": _image(0.0),
                            "defaults": _image(0.0)})
        rep = self.analyze(required=["interior_a"])
        bstock = rep["scenes"]["interior_a_nouv"]["configs"]["bstock"]
        self.assertEqual((bstock["identity"], bstock["identity_reason"]),
                         ("FAIL", "stock frame black or non-finite"))
        self.assertEqual((bstock["tax"], bstock["tax_reason"]), ("NOISY", "UV-stripped run: no timing verdict"))
        self.assertNotIn("reason", bstock)
        md = (self.out / "gate_report.md").read_text(encoding="utf-8")
        self.assertIn("| identity reason | tax reason |", md)
        self.assertIn("| stock frame black or non-finite | UV-stripped run: no timing verdict |", md)

    def test_nouv_strict_max_abs(self):
        off = _image()
        off[2, 2, 0] += 1e-7
        self.add_prod()
        self.add_nouv(imgs={"bstock": off})
        rep = self.analyze(required=["interior_a"])
        self.assertEqual(rep["scenes"]["interior_a_nouv"]["configs"]["bstock"]["identity"], "FAIL")
        self.assertEqual(rep["overall"], "FAIL")

        self.new_out()
        self.add_prod()
        rep = self.analyze(required=["interior_a"])
        self.assertEqual(rep["scenes"]["interior_a_nouv"]["verdict"], "SKIPPED")  # twin missing
        self.assertEqual(rep["overall"], "INCOMPLETE")

    def test_production_cpu_look_check(self):
        near = _image() * np.float32(1.005)
        near[..., 3] = 1.0
        near[4, 4, :3] += 0.07
        self.add_prod(imgs={"bstock": near})
        self.add_nouv()
        rep = self.analyze(required=["interior_a"])
        scene = rep["scenes"]["interior_a"]
        bstock = scene["configs"]["bstock"]
        self.assertEqual(scene["identity_rule"], "look")
        self.assertEqual(bstock["identity"], "PASS")
        self.assertGreater(bstock["diff"]["max_abs"], 0.07)
        self.assertAlmostEqual(bstock["look_mean_ratio"], 1.0055, places=3)
        self.assertEqual(scene["stock_spread"], {"max_abs": 0.0, "psnr_db": None})
        md = (self.out / "gate_report.md").read_text(encoding="utf-8")
        self.assertIn("look check", md)
        self.assertIn("Stock's own spread", md)

        self.new_out()
        far = _image() * np.float32(1.02)
        far[..., 3] = 1.0
        self.add_prod(imgs={"bstock": far})
        self.add_nouv()
        rep = self.analyze(required=["interior_a"])
        self.assertEqual(rep["scenes"]["interior_a"]["configs"]["bstock"]["identity"], "FAIL")
        self.assertEqual(rep["overall"], "FAIL")

        self.new_out()
        self.add_prod(imgs={"bstock": _image(0.0)})
        self.add_nouv()
        rep = self.analyze(required=["interior_a"])
        self.assertEqual(rep["scenes"]["interior_a"]["configs"]["bstock"]["identity"], "FAIL")  # black config frame

    def test_procedural_cpu_still_strict(self):
        off = _image()
        off[2, 2, 0] += 1e-7
        self.add_scene(skip=("bstock",))
        self.add("pinhole", "bstock", img=off, production=False)
        rep = self.analyze()
        self.assertEqual(rep["scenes"]["pinhole"]["configs"]["bstock"]["identity"], "FAIL")
        self.assertNotIn("identity_rule", rep["scenes"]["pinhole"])

    def test_gpu_production_keeps_repeat_floor(self):
        near = _image() * np.float32(1.005)
        near[..., 3] = 1.0
        self.add_prod(imgs={"bstock": near})
        rep = self.analyze(device="OPTIX", required=["interior_a"])
        scene = rep["scenes"]["interior_a"]
        self.assertEqual(rep["required"], ["interior_a"])
        self.assertNotIn("identity_rule", scene)
        self.assertEqual(scene["threshold_db"], 74.0)
        self.assertEqual(scene["configs"]["bstock"]["identity"], "FAIL")  # 1 % look would pass; floor does not
        self.assertNotIn("look_mean_ratio", scene["configs"]["bstock"])

    # Enforce a single Bevel build across the whole run.
    def test_mixed_builds_across_scenes_not_pass(self):
        self.add_scene("pinhole")
        for cfg in CONFIGS:
            bench = _bench(cfg, build_hash=None if cfg in ("stock", "stock_repeat") else "bevelhash0002")
            self.add("cornell", cfg, bench=bench)
        rep = self.analyze(required=["pinhole", "cornell"])
        self.assertEqual(rep["scenes"]["pinhole"]["verdict"], "PASS")
        self.assertEqual(rep["scenes"]["cornell"]["verdict"], "PASS")
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertEqual(rep["reason"], "mixed Bevel builds across scenes")
        self.assertIn("mixed Bevel builds across scenes", (self.out / "gate_report.md").read_text(encoding="utf-8"))

    def test_alloff_no_switches_is_noted(self):
        self.add_scene(skip=("alloff",))
        self.add("pinhole", "alloff", bevel_switches_checked=[], bevel_switches_note="no switches")
        rep = self.analyze()
        alloff = rep["scenes"]["pinhole"]["configs"]["alloff"]
        self.assertEqual(alloff["alloff_note"], "no switches")
        self.assertEqual(alloff["identity"], "PASS")
        self.assertIn("alloff: no switches", (self.out / "gate_report.md").read_text(encoding="utf-8"))

        self.new_out()
        self.add_scene(skip=("alloff",))
        self.add("pinhole", "alloff", bevel_switches_checked=["bevel_a"])
        alloff = self.analyze()["scenes"]["pinhole"]["configs"]["alloff"]
        self.assertNotIn("alloff_note", alloff)
        self.assertEqual(alloff["bevel_switches_checked"], ["bevel_a"])

    # Feature verdicts against the converged reference.
    FEAT = "feat_bevel_adaptive_budget"

    def _feature_scene(self, feat_img, feat_warm=WARM, base_img=None):
        for cfg in CONFIGS:
            self.add("pinhole", cfg, img=base_img)
        self.add("pinhole", "ref", img=_image())
        self.add("pinhole", self.FEAT, img=feat_img, warm=feat_warm)

    def test_energy_verdict(self):
        for scale, verdict in ((1.009, "PASS"), (1.011, "FAIL")):
            self.new_out()
            img = _image(0.5 * scale)
            self._feature_scene(img)
            rep = self.analyze()
            feat = rep["scenes"]["pinhole"]["features"][self.FEAT]
            self.assertAlmostEqual(feat["mean_ratio"], scale, places=4)
            self.assertEqual(feat["energy"], verdict, scale)
            self.assertEqual(rep["scenes"]["pinhole"]["feature"] == "FAIL", verdict == "FAIL")
            if verdict == "FAIL":
                self.assertEqual(rep["overall"], "FAIL")
            self.assertIn(self.FEAT, (self.out / "gate_report.md").read_text(encoding="utf-8"))

    def test_efficiency_verdict_targets(self):
        noisy = _image()
        noisy[::2, ::2, :3] += 0.05
        noisy[1::2, 1::2, :3] -= 0.05
        slower = [t / 0.98 for t in WARM]
        for targets, verdict in ((None, "PASS"), (["pinhole"], "FAIL")):
            self.new_out()
            self._feature_scene(noisy, feat_warm=slower, base_img=noisy)
            rep = self.analyze(targets=targets)
            feat = rep["scenes"]["pinhole"]["features"][self.FEAT]
            self.assertAlmostEqual(feat["efficiency_value"], 0.98, places=6)
            self.assertEqual(feat["targeted"], bool(targets))
            self.assertEqual(feat["efficiency"], verdict, targets)
            self.assertEqual(feat["energy"], "PASS")

    # Noise & convergence edge cases ------------------------------------------------------------

    def _noisy_image(self):
        img = _image()
        img[::2, ::2, :3] += 0.05
        img[1::2, 1::2, :3] -= 0.05
        return img

    def _timed_feature_scene(self, stock_warm=WARM, repeat_warm=WARM, feat_warm=None, ref_extra=None,
                             scene="pinhole", feat=None, defaults_warm=WARM, skip=(), bstock_warm=WARM):
        """Noisy-but-identical frames (relMSE > 0) so efficiency is computable; timings set per config."""
        img = self._noisy_image()
        for cfg in CONFIGS:
            if cfg in skip:
                continue
            warm = {"stock": stock_warm, "stock_repeat": repeat_warm, "defaults": defaults_warm,
                    "bstock": bstock_warm}.get(cfg, WARM)
            self.add(scene, cfg, img=img, warm=warm)
        self.add(scene, "ref", img=_image(), **(ref_extra or {}))
        self.add(scene, feat or self.FEAT, img=img, warm=feat_warm or [t * 0.9 for t in WARM])

    def test_efficiency_noisy_timings(self):  # I1
        cases = (
            ({"defaults_warm": [3.0, 3.3, 2.7, 3.0, 3.0]}, "defaults timing noisy"),
            ({"stock_warm": [3.0, 3.3, 2.7, 3.0, 3.0], "repeat_warm": [3.0, 3.3, 2.7, 3.0, 3.0],
              "skip": ("defaults",)}, "stock timing noisy"),
            ({"repeat_warm": [3.2] * 5}, "stock not repeatable across processes"),
            ({"feat_warm": [2.7]}, "fewer than 2 warm renders"),
        )
        for kwargs, reason in cases:
            self.new_out()
            self._timed_feature_scene(**kwargs)
            feat = self.analyze(targets=["pinhole"])["scenes"]["pinhole"]["features"][self.FEAT]
            self.assertEqual((feat["efficiency"], feat["efficiency_reason"]), ("NOISY", reason), kwargs)
        self.new_out()
        self._timed_feature_scene()
        feat = self.analyze(targets=["pinhole"])["scenes"]["pinhole"]["features"][self.FEAT]
        self.assertEqual(feat["efficiency"], "PASS")

    def test_energy_unconverged_reference_is_noisy(self):  # I2
        import bevel_gate
        import bevel_gate_scenes as S

        for ref_extra in ({"ref_spp_reduced": True}, {"reduced": True, "spp": 8}):
            self.new_out()
            self._feature_scene(_image(0.5 * 1.05))
            for rec in self.lines:
                if rec["config"] == "ref":
                    rec.update(ref_extra)
            feat = self.analyze(targets=["pinhole"])["scenes"]["pinhole"]["features"][self.FEAT]
            self.assertEqual((feat["energy"], feat["energy_reason"]),
                             ("NOISY", "reference not converged (spp override)"), ref_extra)
        # The planner marks a ref rendered at an spp override; --res-div alone keeps ref_spp.
        for extra, reduced in ((["--smoke"], True), (["--spp", "16"], True), (["--res-div", "4"], False), ([], False)):
            args = bevel_gate.build_parser().parse_args(
                ["run", "--machine", "main", "--device", "CPU", "--stock", "s", "--bevel", "b", "--out", "o",
                 "--reference", *extra])
            ref = [j for j in bevel_gate.plan_jobs(args, [S.PROCEDURAL["pinhole"]], {"s": "a", "b": "b"})
                   if j["config"] == "ref"][0]
            self.assertEqual(ref["ref_spp_reduced"], reduced, extra)

    def test_targets_required_and_known(self):  # I3
        self._timed_feature_scene()
        rep = self.analyze(targets=["pinhole"])
        self.assertEqual(rep["scenes"]["pinhole"]["feature"], "PASS")
        self.assertEqual(rep["overall"], "PASS")

        rep = self.analyze()
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertEqual(rep["reason"], "feat configs judged without --targets")

        rep = self.analyze(targets=["cornel"])
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertEqual(rep["reason"], "unknown target cornel")
        self.assertIn("unknown target cornel", (self.out / "gate_report.md").read_text(encoding="utf-8"))

    def test_rebuild_between_jobs_is_mixed_builds(self):  # I4
        import bevel_gate
        import bevel_gate_scenes as S
        from unittest import mock

        tmp = self._root / "install"
        stock, bevel = tmp / "stock" / "blender.exe", tmp / "bevel" / "blender.exe"
        kernel = tmp / "bevel" / "5.3" / "scripts" / "addons_core" / "cycles" / "lib" / "kernel.ptx.zst"
        kernel.parent.mkdir(parents=True)
        stock.parent.mkdir(parents=True)
        stock.write_bytes(b"stock exe")
        bevel.write_bytes(b"bevel exe")
        kernel.write_bytes(b"kernel v1")
        run_out = self._root / "run"
        for sub in ("jobs", "logs"):
            (run_out / sub).mkdir(parents=True)
        args = bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CPU", "--stock", str(stock), "--bevel", str(bevel),
             "--out", str(run_out), "--configs", "alloff"])
        hashes = bevel_gate.exe_hashes(args)
        jobs = bevel_gate.plan_jobs(args, [S.PROCEDURAL["pinhole"], S.PROCEDURAL["cornell"]], hashes)

        def fake_run(cmd, stdout=None, **kwargs):  # the child echoes the job's build hash, as the bench does
            job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            stdout.write("GATE_JSON " + json.dumps({"build_hash": job["build_hash"], "is_bevel_build": True}) + "\n")
            return mock.Mock(returncode=0)

        with mock.patch.object(bevel_gate.subprocess, "run", fake_run):
            first = bevel_gate._run_job(jobs[0], run_out, {})
            kernel.write_bytes(b"kernel v2 (rebuilt mid-run)")
            second = bevel_gate._run_job(jobs[1], run_out, {})
        self.assertEqual(first["bench"]["build_hash"], hashes[str(bevel)])
        self.assertNotEqual(second["bench"]["build_hash"], first["bench"]["build_hash"])
        self.assertEqual(second["build_hash"], second["bench"]["build_hash"])
        self.assertEqual(second["planned_build_hash"], hashes[str(bevel)])

        # Those two build hashes in one run -> mixed builds -> not PASS.
        for scene, rec in (("pinhole", first), ("cornell", second)):
            for cfg in CONFIGS:
                bench = _bench(cfg, build_hash=None if cfg in ("stock", "stock_repeat") else rec["bench"]["build_hash"])
                self.add(scene, cfg, bench=bench)
        rep = self.analyze(required=["pinhole", "cornell"])
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertEqual(rep["reason"], "mixed Bevel builds across scenes")

    def test_feature_without_reference_is_skipped(self):
        self.add_scene()
        self.add("pinhole", self.FEAT)
        rep = self.analyze()
        feat = rep["scenes"]["pinhole"]["features"][self.FEAT]
        self.assertEqual((feat["energy"], feat["efficiency"]), ("SKIPPED", "SKIPPED"))
        self.assertEqual(rep["overall"], "INCOMPLETE")

    # Final fix wave: per-feature targets (I2 + M-a) and same-build controls (I1). -----------------

    FEAT_B = "feat_bevel_path_pool"
    SLOWER = [t / 0.98 for t in WARM]  # efficiency 0.98: PASS off-target, FAIL on a target

    def _two_feature_run(self, skip_b_on=()):
        """pinhole: A gains, B is 2 % slower; cornell: A is 2 % slower, B gains."""
        for scene, a_warm, b_warm in (("pinhole", None, self.SLOWER), ("cornell", self.SLOWER, None)):
            self._timed_feature_scene(scene=scene, feat_warm=a_warm)
            if scene not in skip_b_on:
                self.add(scene, self.FEAT_B, img=self._noisy_image(), warm=b_warm or [t * 0.9 for t in WARM],
                         feat={"bevel_path_pool": True})

    def test_per_feature_targets_judged_separately(self):
        self._two_feature_run()
        rep = self.analyze(required=["pinhole", "cornell"],
                           targets=["bevel_adaptive_budget=pinhole", "bevel_path_pool=cornell"])
        feats = {s: rep["scenes"][s]["features"] for s in ("pinhole", "cornell")}
        self.assertEqual([feats["pinhole"][self.FEAT]["targeted"], feats["cornell"][self.FEAT]["targeted"],
                          feats["pinhole"][self.FEAT_B]["targeted"], feats["cornell"][self.FEAT_B]["targeted"]],
                         [True, False, False, True])
        self.assertEqual(feats["cornell"][self.FEAT]["efficiency"], "PASS")  # 0.98 off-target
        self.assertEqual(rep["targets"], {self.FEAT: ["pinhole"], self.FEAT_B: ["cornell"]})
        self.assertEqual(rep["overall"], "PASS")
        md = (self.out / "gate_report.md").read_text(encoding="utf-8")
        self.assertIn(f"{self.FEAT}: pinhole; {self.FEAT_B}: cornell", md)

        # The tag (with or without the feat_ prefix) and several scenes joined with + also work.
        rep = self.analyze(required=["pinhole", "cornell"],
                           targets=[f"{self.FEAT}=pinhole", "bevel_path_pool=cornell+pinhole"])
        self.assertEqual(rep["targets"][self.FEAT_B], ["cornell", "pinhole"])
        self.assertEqual(rep["scenes"]["pinhole"]["features"][self.FEAT_B]["efficiency"], "FAIL")

    def test_plain_targets_still_mean_every_feature(self):
        self._two_feature_run()
        rep = self.analyze(required=["pinhole", "cornell"], targets=["pinhole", "cornell"])
        self.assertEqual(rep["targets"], {self.FEAT: ["pinhole", "cornell"], self.FEAT_B: ["pinhole", "cornell"]})
        self.assertTrue(all(f["targeted"] for s in ("pinhole", "cornell")
                            for f in rep["scenes"][s]["features"].values()))
        self.assertEqual(rep["scenes"]["cornell"]["features"][self.FEAT]["efficiency"], "FAIL")
        self.assertEqual(rep["overall"], "FAIL")  # the per-run artifact the per-feature form avoids

        import bevel_gate
        import bevel_gate_analyze

        args = bevel_gate.build_parser().parse_args(
            ["analyze", "--out", str(self.out), "--device", "CPU", "--targets", "pinhole,bevel_path_pool=a+b"])
        self.assertEqual(bevel_gate_analyze.parse_targets(bevel_gate_analyze._names(args.targets)),
                         (["pinhole"], {"bevel_path_pool": ["a", "b"]}))

    def test_missing_target_record_not_pass(self):  # M-a
        self._two_feature_run(skip_b_on=("pinhole",))
        rep = self.analyze(required=["pinhole", "cornell"],
                           targets=["bevel_adaptive_budget=pinhole", "bevel_path_pool=cornell+pinhole"])
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertIn(f"{self.FEAT_B} has no records on target pinhole", rep["reason"])

        rep = self.analyze(required=["pinhole", "cornell"], targets=["bevel_adaptive_budget=pinhole"])
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertIn(f"feat configs judged without --targets: {self.FEAT_B}", rep["reason"])

        rep = self.analyze(required=["pinhole", "cornell"],
                           targets=["bevel_adaptive_budget=pinhole", "bevel_path_pool=cornell", "bevel_nope=cornell"])
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertEqual(rep["reason"], "unknown target feature bevel_nope")

        # A target record that cannot be judged (BUSY) is not PASS either, even off the required list.
        self.new_out()
        self._two_feature_run()
        for rec in self.lines:
            if rec["tag"] == f"cornell__{self.FEAT_B}":
                rec.update(ok=False, status="BUSY")
        rep = self.analyze(required=["pinhole"],
                           targets=["bevel_adaptive_budget=pinhole", "bevel_path_pool=cornell"])
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertIn(f"{self.FEAT_B} not judged on target cornell", rep["reason"])

    def test_tax_against_same_build_bstock(self):  # I1
        stock_warm = [3.15, 3.15, 3.16, 3.15, 3.15]  # the stock binary is 5 % slower than the Bevel build
        self.add("pinhole", "stock", warm=stock_warm)
        self.add("pinhole", "stock_repeat", warm=stock_warm)
        self.add("pinhole", "bstock", warm=[3.0] * 5)
        self.add("pinhole", "alloff", warm=[3.09] * 5)  # a 3 % hook cost over bstock
        self.add("pinhole", "defaults", warm=[3.0] * 5)
        rep = self.analyze()
        cfgs = rep["scenes"]["pinhole"]["configs"]
        self.assertEqual((cfgs["alloff"]["tax"], cfgs["alloff"]["tax_control"]), ("FAIL", "bstock"))
        self.assertAlmostEqual(cfgs["alloff"]["tax_vs_stock_binary"], 3.09 / 3.15, places=6)  # info only
        self.assertEqual((cfgs["defaults"]["tax"], cfgs["defaults"]["tax_control"]), ("PASS", "bstock"))
        self.assertEqual((cfgs["bstock"]["tax"], cfgs["bstock"]["tax_control"]), ("PASS", "stock"))
        self.assertEqual(cfgs["bstock"]["identity"], "PASS")  # identity stays vs the stock binary
        self.assertEqual(rep["overall"], "FAIL")
        self.assertIn("vs stock binary (info)", (self.out / "gate_report.md").read_text(encoding="utf-8"))

    def test_efficiency_against_same_build_defaults(self):  # I1
        fast = [t * 0.9 for t in WARM]  # Bevel at defaults is 10 % faster than the stock binary
        self._timed_feature_scene(defaults_warm=fast, bstock_warm=fast, feat_warm=fast)
        for rec in self.lines:
            if rec["config"] == "alloff":
                rec["renders"] = [{"no_sync": t} for t in [fast[0] * 1.5, *fast]]
        rep = self.analyze(targets=["pinhole"])
        feat = rep["scenes"]["pinhole"]["features"][self.FEAT]
        self.assertEqual(feat["efficiency_control"], "defaults")
        self.assertAlmostEqual(feat["efficiency_value"], 1.0, places=6)  # own gain: none
        self.assertAlmostEqual(feat["efficiency_vs_stock_binary"], 1 / 0.9, places=6)  # info only
        self.assertEqual(feat["efficiency"], "FAIL")
        self.assertEqual(rep["overall"], "FAIL")

    def test_controls_fall_back_to_stock_without_bstock_or_defaults(self):  # Block 0-style run
        self._timed_feature_scene(skip=("bstock", "defaults"))
        rep = self.analyze(targets=["pinhole"])
        scene = rep["scenes"]["pinhole"]
        alloff = scene["configs"]["alloff"]
        self.assertEqual((alloff["tax"], alloff["tax_control"], alloff["tax_control_note"]),
                         ("PASS", "stock", "no bstock record: tax vs the stock binary (fallback)"))
        feat = scene["features"][self.FEAT]
        self.assertEqual((feat["efficiency"], feat["efficiency_control"], feat["efficiency_control_note"]),
                         ("PASS", "stock", "no defaults record: efficiency vs the stock binary (fallback)"))
        self.assertAlmostEqual(feat["efficiency_value"], 1 / 0.9, places=6)
        self.assertEqual(scene["missing_configs"], ["bstock", "defaults"])
        self.assertEqual(rep["overall"], "INCOMPLETE")  # missing compared configs, as before
        md = (self.out / "gate_report.md").read_text(encoding="utf-8")
        self.assertIn("no bstock record", md)
        self.assertIn("no defaults record", md)

    def test_report_dir(self):
        import bevel_gate_analyze

        self.add_scene()
        self.analyze()
        dest = self.out / "report_fixwave"
        bevel_gate_analyze.analyze(self.out, "CPU", ["pinhole"], None, dest)
        self.assertTrue((dest / "gate_report.json").exists())
        self.assertTrue((dest / "gate_report.md").exists())

    # Denoised detail verdict, solo configs -----------------------------------------------------

    DENOISED = [True, "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL", "ACCURATE"]

    def _detail_feature(self, e_stock, e_cfg, targeted, denoised=True):
        import bevel_gate_analyze as A

        cfg = "solo_bevel_x"
        recs = {}
        for config in ("stock", cfg, "ref"):
            bench = _bench(config)
            if config == "stock":
                bench["denoise"] = self.DENOISED if denoised else [False, *self.DENOISED[1:]]
            recs[f"s__{config}"] = {"tag": f"s__{config}", "scene": "s", "config": config, "ok": True,
                                    "isolated_user": True, "bench": bench,
                                    "renders": [{"no_sync": t} for t in [4.5, *WARM]]}
        reference = {"stock": {"mean_ratio": 1.0, "detail_error": e_stock},
                     cfg: {"mean_ratio": 1.0, "detail_error": e_cfg}}
        return A._feature(recs, "s", cfg, reference, targeted)

    def test_detail_verdict_targets(self):
        for e_cfg, targeted, verdict in ((0.475, True, "PASS"), (0.476, True, "FAIL"),
                                         (0.51, False, "PASS"), (0.511, False, "FAIL")):
            f = self._detail_feature(0.50, e_cfg, targeted)
            self.assertEqual(f["detail"], verdict, (e_cfg, targeted))
            self.assertEqual(f["detail_error"], e_cfg)
            self.assertEqual(f["stock_detail_error"], 0.50)
            self.assertEqual(f["stock_mean_ratio"], 1.0)
        self.assertTrue(V.detail_ok(0.475, 0.50, True))
        self.assertFalse(V.detail_ok(0.476, 0.50, True))
        self.assertTrue(V.detail_ok(0.51, 0.50, False))
        self.assertFalse(V.detail_ok(0.511, 0.50, False))

    # Defaults look rule, stock-relative energy, bstock in the config sets ----------------------

    def _defaults_scene(self, defaults_img, nonstock):
        from unittest import mock

        import bevel_gate_analyze as A

        self.add_scene(skip=("defaults",))
        self.add("pinhole", "defaults", img=defaults_img)
        with mock.patch.object(A, "nonstock_switches", return_value=nonstock):
            return self.analyze()["scenes"]["pinhole"]["configs"]

    def test_defaults_with_nonstock_switch_is_judged_by_look(self):
        img = _image() * np.float32(1.003)
        img[..., 3] = 1.0
        img[4, 4, :3] += 0.05
        cfgs = self._defaults_scene(img, ["bevel_path_pool"])
        self.assertEqual(cfgs["defaults"]["identity"], "PASS")
        self.assertGreater(cfgs["defaults"]["diff"]["max_abs"], 0.0)
        self.assertEqual(cfgs["defaults"]["identity_rule"], "look (non-stock switches: bevel_path_pool)")
        self.assertAlmostEqual(cfgs["defaults"]["look_mean_ratio"], 1.0055, places=2)
        self.assertEqual(cfgs["bstock"]["identity_rule"], "identity")  # bstock keeps identity
        self.assertEqual(cfgs["alloff"]["identity_rule"], "identity")
        far = _image() * np.float32(1.02)
        far[..., 3] = 1.0
        self.new_out()
        self.assertEqual(self._defaults_scene(far, ["bevel_path_pool"])["defaults"]["identity"], "FAIL")

    def test_defaults_with_only_stock_valued_switches_is_identity(self):
        img = _image()
        img[2, 2, 0] += 1e-7
        cfgs = self._defaults_scene(img, [])
        self.assertEqual(cfgs["defaults"]["identity"], "FAIL")
        self.assertEqual(cfgs["defaults"]["identity_rule"], "identity")
        self.assertNotIn("look_mean_ratio", cfgs["defaults"])

    def test_nonstock_switches_come_from_the_registry(self):
        import bevel_gate_analyze as A

        names = A.nonstock_switches()
        self.assertIn("bevel_path_pool", names)
        self.assertNotIn("bevel_mode", names)
        self.assertIn("bevel_denoise_bump_normal", names)  # BV-B2-1 defaults on in Bevel mode
        path, source = A.find_switch_registry()
        self.assertEqual(source, "source")  # this checkout
        self.assertEqual(path.name, "bevel_engine.py")

    # Registry of the build under test, or of the tools package ---------------------------------

    _FAKE_REGISTRY = (
        "from dataclasses import dataclass\n"
        "from typing import Any\n"
        "@dataclass(frozen=True)\n"
        "class BevelSwitch:\n"
        "    prop: str\n"
        "    default_bevel: Any\n"
        "    default_stock: Any\n"
        "BEVEL_SWITCHES = (BevelSwitch('bevel_mode', 'BEVEL', 'STOCK'),\n"
        "                  BevelSwitch('{on}', True, False),\n"
        "                  BevelSwitch('bevel_off_x', False, False))\n"
    )

    def _fake_install(self, root: Path, on_prop: str) -> Path:
        """`<root>/bevel.exe` plus `<root>/5.3/scripts/addons_core/cycles/bevel_engine.py`."""
        addon = root / "5.3" / "scripts" / "addons_core" / "cycles"
        addon.mkdir(parents=True)
        (addon / "bevel_engine.py").write_text(self._FAKE_REGISTRY.format(on=on_prop), encoding="utf-8")
        exe = root / "bevel.exe"
        exe.write_bytes(b"")
        return exe

    def test_registry_from_the_exe_under_test(self):
        import bevel_gate_analyze as A

        exe = self._fake_install(self._root / "pkg_exe", "bevel_from_build")
        path, source = A.find_switch_registry(exe)
        self.assertEqual(source, "build")
        self.assertEqual(path, exe.parent / "5.3" / "scripts" / "addons_core" / "cycles" / "bevel_engine.py")
        self.assertEqual(A.nonstock_switches(exe), ["bevel_from_build"])
        # An exe without an add-on (e.g. a record from another PC) falls back to the source tree.
        self.assertEqual(A.find_switch_registry(self._root / "nowhere" / "bevel.exe")[1], "source")

    def test_registry_in_packaged_tools_layout(self):
        # secondary GPU node: tools at `<package>/bevel_tools/tests/python/bevel/`, no source tree.
        from unittest import mock

        import bevel_gate_analyze as A

        pkg = self._root / "bevel-block2-v4"
        self._fake_install(pkg, "bevel_from_package")
        tools = pkg / "bevel_tools"
        src = tools / "intern" / "cycles" / "blender" / "addon" / "bevel_engine.py"
        with mock.patch.object(A, "_TOOLS_ROOT", tools), mock.patch.object(A, "_SOURCE_ENGINE_PATH", src):
            path, source = A.find_switch_registry()
            self.assertEqual(source, "package")
            self.assertEqual(A.nonstock_switches(), ["bevel_from_package"])
            # The record's exe still wins over the package the tools came in.
            exe = self._fake_install(self._root / "other_build", "bevel_from_build")
            self.assertEqual(A.find_switch_registry(exe)[1], "build")
            self.assertEqual(A.nonstock_switches(exe), ["bevel_from_build"])

    def test_missing_registry_is_reported_not_silent(self):
        from unittest import mock

        import bevel_gate_analyze as A

        nowhere = self._root / "no_tools" / "bevel_tools"
        self.add_scene()
        src = nowhere / "bevel_engine.py"
        with mock.patch.object(A, "_TOOLS_ROOT", nowhere), mock.patch.object(A, "_SOURCE_ENGINE_PATH", src):
            self.assertEqual(A.find_switch_registry(), (None, "missing"))
            rep = self.analyze()
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(scene["registry_note"], A.REGISTRY_MISSING)
        self.assertEqual(scene["switch_registry"], {"source": "missing", "path": None})
        self.assertEqual(scene["configs"]["defaults"]["identity_rule"], "identity")
        self.assertEqual(rep["overall"], "INCOMPLETE")
        self.assertIn(A.REGISTRY_MISSING, rep["reason"])
        self.assertIn(A.REGISTRY_MISSING, (self.out / "gate_report.md").read_text(encoding="utf-8"))

    def test_registry_follows_the_record_exe(self):
        import bevel_gate_analyze as A

        exe = self._fake_install(self._root / "rec_build", "bevel_from_build")
        img = _image() * np.float32(1.003)
        img[..., 3] = 1.0
        self.add_scene(skip=("defaults",))
        self.add("pinhole", "defaults", img=img, exe=str(exe))
        scene = self.analyze()["scenes"]["pinhole"]
        self.assertEqual(scene["switch_registry"]["source"], "build")
        self.assertNotIn("registry_note", scene)
        self.assertEqual(scene["configs"]["defaults"]["identity_rule"], "look (non-stock switches: bevel_from_build)")
        self.assertIn("Switch registry (defaults rule): build", (self.out / "gate_report.md").read_text(encoding="utf-8"))

    def _energy_feature(self, ref_stock, ref_test, with_stock_row=True):
        import bevel_gate_analyze as A

        cfg = "solo_bevel_x"
        recs = {}
        for config in ("stock", cfg, "ref"):
            recs[f"s__{config}"] = {"tag": f"s__{config}", "scene": "s", "config": config, "ok": True,
                                    "isolated_user": True, "bench": _bench(config),
                                    "renders": [{"no_sync": t} for t in [4.5, *WARM]]}
        reference = {cfg: {"mean_ratio": ref_test}}
        if with_stock_row:
            reference["stock"] = {"mean_ratio": ref_stock}
        return A._feature(recs, "s", cfg, reference, False)

    def test_energy_passes_relative_to_stock_when_ref_is_off(self):
        f = self._energy_feature(0.980, 0.980)  # ref off by 2 %: stock fails too, test equals stock
        self.assertEqual((f["energy"], f["energy_rule"]), ("PASS", "stock-relative"))
        f = self._energy_feature(1.0, 1.004)
        self.assertEqual((f["energy"], f["energy_rule"]), ("PASS", "absolute"))
        self.assertEqual(V.energy_rule(0.980, 0.980), "stock-relative")

    def test_energy_fails_when_off_from_ref_and_stock(self):
        f = self._energy_feature(0.980, 0.970)
        self.assertEqual((f["energy"], f["energy_rule"]), ("FAIL", "none"))
        f = self._energy_feature(0.980, 0.980, with_stock_row=False)  # no stock row: absolute only
        self.assertEqual(f["energy"], "FAIL")
        self.assertTrue(V.energy_rule(0.976, 0.980) == "stock-relative")
        self.assertIsNone(V.energy_rule(0.974, 0.980))

    def test_bstock_in_every_config_set(self):
        import bevel_gate

        self.assertIn("bstock", bevel_gate.split_configs(bevel_gate.DEFAULT_CONFIGS))
        self.assertIn("bstock", bevel_gate.NOUV_CONFIGS)
        self.assertIn("bstock", bevel_gate.COMPARED)

    def test_detail_skipped_undenoised(self):
        f = self._detail_feature(0.50, 0.40, True, denoised=False)
        self.assertEqual((f["detail"], f["detail_reason"]), ("SKIPPED", "not denoised"))

    def _checker_image(self, n=32):
        img = np.empty((n, n, 4), np.float32)
        yy, xx = np.mgrid[0:n, 0:n]
        img[..., :3] = np.where((yy + xx) % 2 == 0, 0.4, 0.6)[..., None]
        img[..., 3] = 1.0
        return img

    def test_solo_and_feat_both_judged(self):
        img = self._checker_image()
        for cfg in CONFIGS:
            extra = {"bench": {**_bench(cfg), "denoise": self.DENOISED}} if cfg == "stock" else {}
            self.add("pinhole", cfg, img=img, **extra)
        self.add("pinhole", "ref", img=img)
        self.add("pinhole", "feat_p", img=img)
        self.add("pinhole", "solo_p", img=img)
        rep = self.analyze(targets=["pinhole"])
        scene = rep["scenes"]["pinhole"]
        self.assertEqual(sorted(scene["features"]), ["feat_p", "solo_p"])
        for name, f in scene["features"].items():
            for key in ("energy", "efficiency", "detail"):
                self.assertIn(key, f, name)
            self.assertEqual(f["detail"], "PASS", name)
            self.assertEqual(f["stock_mean_ratio"], 1.0)
        self.assertAlmostEqual(scene["reference"]["stock"]["detail_error"], 0.0, delta=1e-12)
        md = (self.out / "gate_report.md").read_text(encoding="utf-8")
        self.assertIn("solo_p", md)
        self.assertIn("detail", md)

        # An undenoised scene: detail is SKIPPED "not denoised" but does not block the feature.
        self.new_out()
        self._timed_feature_scene()
        rep = self.analyze(targets=["pinhole"])
        feat = rep["scenes"]["pinhole"]["features"][self.FEAT]
        self.assertEqual((feat["detail"], feat["detail_reason"]), ("SKIPPED", "not denoised"))
        self.assertEqual(rep["scenes"]["pinhole"]["feature"], "PASS")
        self.assertNotIn("detail_error", rep["scenes"]["pinhole"]["reference"]["stock"])

    # Rebase onto the Block 1 fix wave: solo_* controls and targets --------------------------------

    SOLO = "solo_bevel_path_pool"

    def test_efficiency_control_solo_is_alloff(self):
        import bevel_gate_analyze as A

        recs = {f"s__{c}": {} for c in ("stock", "alloff", "defaults")}
        self.assertEqual(A.efficiency_control(recs, "s", "solo_bevel_x"), ("alloff", None))
        self.assertEqual(A.efficiency_control(recs, "s", "feat_bevel_x"), ("defaults", None))
        del recs["s__alloff"]
        self.assertEqual(A.efficiency_control(recs, "s", "solo_bevel_x"), ("stock", A.STOCK_FALLBACK_SOLO))
        self.assertEqual(A.efficiency_control(recs, "s", "feat_bevel_x"), ("defaults", None))

    def test_solo_efficiency_against_alloff(self):
        # defaults is 20 % faster than alloff; a solo switch 10 % faster than alloff must not be
        # judged against defaults (where it would look 12 % slower).
        self._timed_feature_scene(feat=self.SOLO, defaults_warm=[t * 0.8 for t in WARM])
        self.add("pinhole", self.FEAT, img=self._noisy_image(), warm=[t * 0.9 for t in WARM],
                 feat={"bevel_adaptive_budget": True})
        rep = self.analyze(targets=["pinhole"])
        feats = rep["scenes"]["pinhole"]["features"]
        solo, feat = feats[self.SOLO], feats[self.FEAT]
        self.assertEqual((solo["efficiency_control"], solo["efficiency"]), ("alloff", "PASS"))
        self.assertAlmostEqual(solo["efficiency_value"], 1 / 0.9, places=6)
        self.assertEqual((feat["efficiency_control"], feat["efficiency"]), ("defaults", "FAIL"))
        self.assertAlmostEqual(feat["efficiency_value"], 0.8 / 0.9, places=6)

        # Without an alloff record the solo config falls back to the stock binary, and says so.
        self.new_out()
        self._timed_feature_scene(feat=self.SOLO, skip=("alloff",))
        solo = self.analyze(targets=["pinhole"])["scenes"]["pinhole"]["features"][self.SOLO]
        self.assertEqual((solo["efficiency_control"], solo["efficiency_control_note"]),
                         ("stock", "no alloff record: efficiency vs the stock binary (fallback)"))

    def test_solo_detail_against_alloff(self):
        import bevel_gate_analyze as A

        cfg = "solo_bevel_x"
        recs = {}
        for config in ("stock", "alloff", cfg, "ref"):
            bench = _bench(config)
            if config == "stock":
                bench["denoise"] = self.DENOISED
            recs[f"s__{config}"] = {"tag": f"s__{config}", "scene": "s", "config": config, "ok": True,
                                    "isolated_user": True, "bench": bench,
                                    "renders": [{"no_sync": t} for t in [4.5, *WARM]]}
        reference = {"stock": {"mean_ratio": 1.0, "detail_error": 0.50},
                     "alloff": {"mean_ratio": 1.0, "detail_error": 0.40},
                     cfg: {"mean_ratio": 1.0, "detail_error": 0.39}}
        f = A._feature(recs, "s", cfg, reference, True)
        # 0.39 would pass vs stock (<= 0.475) but not vs alloff (> 0.38).
        self.assertEqual(f["detail"], "FAIL")
        self.assertEqual((f["control_detail_error"], f["stock_detail_error"]), (0.40, 0.50))
        reference[cfg]["detail_error"] = 0.38
        self.assertEqual(A._feature(recs, "s", cfg, reference, True)["detail"], "PASS")

    def test_solo_targets(self):
        import bevel_gate_analyze as A

        recs = {}
        for scene in ("alu", "chrome_pattern"):
            for cfg, feat in (("feat_bevel_denoise_bump_normal", {"bevel_denoise_bump_normal": True}),
                              ("solo_bevel_denoise_bump_normal", {"bevel_denoise_bump_normal": True}),
                              ("solo_bevel_path_pool", {"bevel_path_pool": True})):
                recs[f"{scene}__{cfg}"] = {"scene": scene, "config": cfg, "feat": feat}
        feat, solo, pool = ("feat_bevel_denoise_bump_normal", "solo_bevel_denoise_bump_normal",
                            "solo_bevel_path_pool")
        # A property key targets every feat and solo config that sets it.
        resolved, reasons = A.resolve_targets(recs, ["bevel_denoise_bump_normal=alu", "bevel_path_pool=alu"])
        self.assertEqual(resolved, {feat: ["alu"], solo: ["alu"], pool: ["alu"]})
        self.assertEqual(reasons, [])
        # A tag key (with or without its solo_ prefix) targets that config only.
        resolved, reasons = A.resolve_targets(
            recs, [f"{solo}=chrome_pattern", "bevel_path_pool=alu", f"{feat}=alu"])
        self.assertEqual(resolved, {feat: ["alu"], solo: ["chrome_pattern"], pool: ["alu"]})
        self.assertEqual(reasons, [])
        resolved, reasons = A.resolve_targets(recs, ["bevel_path_pool=alu"])
        self.assertEqual(resolved[pool], ["alu"])
        self.assertIn(f"feat configs judged without --targets: {feat}, {solo}", reasons)

        # End to end: a per-feature solo target marks only that scene as targeted.
        self.new_out()
        for scene in ("pinhole", "cornell"):
            self._timed_feature_scene(scene=scene, feat=self.SOLO)
        rep = self.analyze(required=["pinhole", "cornell"], targets=["bevel_path_pool=cornell"])
        self.assertEqual(rep["targets"], {self.SOLO: ["cornell"]})
        self.assertEqual([rep["scenes"][s]["features"][self.SOLO]["targeted"] for s in ("pinhole", "cornell")],
                         [False, True])
        self.assertEqual(rep["overall"], "PASS")

    def test_load_production_missing_file(self):
        import bevel_gate_scenes

        self.assertEqual(bevel_gate_scenes.load_production(Path("nope.json")), {})


class GateRunTest(unittest.TestCase):
    """GPU busy check (fake readings, injected sleep) and run-key resume."""

    def _check(self, readings):
        import bevel_gate

        it = iter(readings)
        sleeps: list[float] = []
        idle, samples = bevel_gate.wait_gpu_idle(
            sleep=sleeps.append, read=lambda: next(it), log=lambda msg: None)
        return idle, samples, sleeps

    def test_busy_then_idle(self):
        idle, samples, sleeps = self._check([50, 60, 40, 5, 0, 2])
        self.assertTrue(idle)
        self.assertEqual(samples, [[50, 60, 40], [5, 0, 2]])
        # 3 s settle, 1 s between samples, 5 s quick re-sample (clock-down tail), no 60 s wait.
        self.assertEqual(sleeps, [3.0, 1.0, 1.0, 5.0, 1.0, 1.0])

    def test_clock_down_tail_uses_quick_resamples(self):
        import bevel_gate

        busy = [40.0] * 3 * bevel_gate.QUICK_RESAMPLES
        idle, samples, sleeps = self._check(busy + [0, 0, 0])
        self.assertTrue(idle)
        self.assertEqual(sleeps.count(5.0), bevel_gate.QUICK_RESAMPLES)
        self.assertNotIn(60.0, sleeps)

    def test_busy_every_attempt_gives_up_after_retry_cap(self):
        import bevel_gate

        per_attempt = bevel_gate.QUICK_RESAMPLES + 1
        idle, samples, sleeps = self._check([90.0] * 3 * per_attempt * (bevel_gate.BUSY_RETRIES + 1))
        self.assertFalse(idle)
        self.assertEqual(len(samples), per_attempt * (bevel_gate.BUSY_RETRIES + 1))
        self.assertEqual(sleeps.count(60.0), bevel_gate.BUSY_RETRIES)
        self.assertEqual(sleeps.count(5.0), bevel_gate.QUICK_RESAMPLES * (bevel_gate.BUSY_RETRIES + 1))

    def test_gpu_after_render_sample(self):
        import bevel_gate

        self.assertEqual(bevel_gate.gpu_after(lambda: 5.0, 10.0), {"util_after": 5.0, "busy_after": False})
        self.assertEqual(bevel_gate.gpu_after(lambda: 50.0, 10.0), {"util_after": 50.0, "busy_after": True})
        self.assertEqual(bevel_gate.gpu_after(lambda: None, 10.0), {"util_after": None, "busy_after": True})

    def test_probe_spp_scale(self):
        import bevel_gate

        times = {1: 0.5, 2: 1.0, 4: 2.1, 8: 4.0}
        calls = []

        def render(scale):
            calls.append(scale)
            return times[scale]

        self.assertEqual(bevel_gate.probe_spp_scale(render, 2.0), 4)
        self.assertEqual(calls, [1, 2, 4])
        self.assertEqual(bevel_gate.probe_spp_scale(lambda s: 0.1, 2.0), 8)
        self.assertEqual(bevel_gate.probe_spp_scale(lambda s: 3.0, 2.0), 1)
        self.assertEqual(bevel_gate.probe_spp_scale(lambda s: None, 2.0), 1)

    def test_probe_scale_applies_to_every_job_of_the_scene(self):
        import bevel_gate
        import bevel_gate_scenes as S

        args = bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CPU", "--stock", "s", "--bevel", "b", "--out", "o"])
        jobs = bevel_gate.plan_jobs(args, [S.PROCEDURAL["pinhole"]], {"s": "a", "b": "b"})
        for job in jobs:
            bevel_gate.apply_spp_scale(job, 4)
            self.assertEqual((job["spp"], job["spp_scale"], job["scene"]["builder_kwargs"]["samples"]),
                             (256, 4, 256))
        self.assertEqual(bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CPU", "--stock", "s", "--bevel", "b", "--out", "o",
             "--min-stock-sec", "2.5"]).min_stock_sec, 2.5)

    def test_busy_threshold_flag(self):
        import bevel_gate

        def check(threshold):
            it = iter([30, 30, 30] * (bevel_gate.QUICK_RESAMPLES + 1) * (bevel_gate.BUSY_RETRIES + 1))
            idle, _ = bevel_gate.wait_gpu_idle(sleep=lambda s: None, read=lambda: next(it),
                                               log=lambda msg: None, threshold=threshold)
            return idle

        self.assertTrue(check(40))
        self.assertFalse(check(10))
        args = bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CUDA", "--stock", "s", "--bevel", "b", "--out", "o"])
        self.assertEqual(args.busy_threshold, 10.0)
        args = bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CUDA", "--stock", "s", "--bevel", "b", "--out", "o",
             "--busy-threshold", "40"])
        self.assertEqual(args.busy_threshold, 40.0)
        for bad in ("150", "-1"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                bevel_gate.build_parser().parse_args(
                    ["run", "--machine", "main", "--device", "CUDA", "--stock", "s", "--bevel", "b",
                     "--out", "o", "--busy-threshold", bad])

    def test_child_env_isolates_user_dirs(self):
        import bevel_gate

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            base = {"PATH": "C:/bin", "UNRELATED": "keep", "BLENDER_USER_SCRIPTS": "C:/leaky/scripts"}
            env = bevel_gate.child_env(out, base)
            root = (out / "isolated_user").resolve()
            for var in ("BLENDER_USER_CONFIG", "BLENDER_USER_SCRIPTS", "BLENDER_USER_EXTENSIONS",
                        "BLENDER_USER_DATAFILES"):
                d = Path(env[var]).resolve()
                self.assertTrue(d.is_dir(), var)
                self.assertEqual(list(d.iterdir()), [], var)
                self.assertEqual(d.parent, root, var)
            self.assertEqual(len({env[v] for v in env if v.startswith("BLENDER_USER_")}), 4)
            self.assertNotEqual(env["BLENDER_USER_SCRIPTS"], "C:/leaky/scripts")
            self.assertEqual((env["PATH"], env["UNRELATED"]), ("C:/bin", "keep"))
            self.assertEqual(base["BLENDER_USER_SCRIPTS"], "C:/leaky/scripts")

    def test_no_reading_is_not_idle(self):
        idle, samples, sleeps = self._check([None, None, None])
        self.assertFalse(idle)
        self.assertEqual(samples, ["unavailable"])
        self.assertNotIn(60.0, sleeps)

    def test_resume_only_matches_same_device_smoke_spp_and_exe(self):
        import bevel_gate

        job = {"tag": "pinhole__stock", "device": "CPU", "res_div": 12, "spp": 8, "exe_sha256": "aa",
               "isolated_user": True}
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results.jsonl"
            results.write_text(json.dumps({**job, "ok": True}) + "\n", encoding="utf-8")
            done = bevel_gate._read_done(results)
        self.assertIn(bevel_gate.run_key(job), done["pinhole__stock"])
        for change in ({"device": "CUDA"}, {"res_div": None}, {"spp": 16}, {"exe_sha256": "bb"},
                       {"isolated_user": False}):
            self.assertNotIn(bevel_gate.run_key({**job, **change}), done["pinhole__stock"])

    def _exe_args(self, tmp: Path, stock: str, bevel: str):
        import bevel_gate

        return bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CPU", "--stock", stock, "--bevel", bevel,
             "--out", str(tmp / "out"), "--configs", "stock", "--scenes", "pinhole"])

    def test_rebuilt_exe_at_same_path_is_not_skipped(self):
        import bevel_gate
        import bevel_gate_scenes as S

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "stock.exe").write_bytes(b"stock build 1")
            (tmp / "bevel.exe").write_bytes(b"bevel build 1")
            args = self._exe_args(tmp, str(tmp / "stock.exe"), str(tmp / "bevel.exe"))
            job = bevel_gate.plan_jobs(args, [S.PROCEDURAL["pinhole"]], bevel_gate.exe_hashes(args))[0]
            results = tmp / "results.jsonl"
            results.write_text(json.dumps({**job, "ok": True}) + "\n", encoding="utf-8")
            self.assertIn(bevel_gate.run_key(job), bevel_gate._read_done(results)[job["tag"]])

            (tmp / "stock.exe").write_bytes(b"stock build 2")
            job2 = bevel_gate.plan_jobs(args, [S.PROCEDURAL["pinhole"]], bevel_gate.exe_hashes(args))[0]
            self.assertEqual(job2["exe"], job["exe"])
            self.assertNotEqual(job2["exe_sha256"], job["exe_sha256"])
            self.assertNotIn(bevel_gate.run_key(job2), bevel_gate._read_done(results)[job["tag"]])

    def test_run_refuses_same_stock_and_bevel(self):
        import bevel_gate

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.exe").write_bytes(b"same bytes")
            (tmp / "b.exe").write_bytes(b"same bytes")
            for stock, bevel in ((tmp / "a.exe", tmp / "a.exe"), (tmp / "a.exe", tmp / "b.exe"),
                                 (tmp / "a.exe", tmp / "missing.exe")):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    rc = bevel_gate.run(self._exe_args(tmp, str(stock), str(bevel)))
                self.assertEqual(rc, 2, err.getvalue())
                self.assertFalse((tmp / "out" / "results.jsonl").exists())

    # Item 8: isolation derived from the env actually passed.
    def test_is_isolated_checks_the_env(self):
        import bevel_gate

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            env = bevel_gate.child_env(out, {"PATH": "x"})
            self.assertTrue(bevel_gate.is_isolated(env, out))
            missing = {k: v for k, v in env.items() if k != "BLENDER_USER_DATAFILES"}
            self.assertFalse(bevel_gate.is_isolated(missing, out))
            self.assertFalse(bevel_gate.is_isolated({**env, "BLENDER_USER_SCRIPTS": tmp}, out))
            self.assertFalse(bevel_gate.is_isolated({"PATH": "x"}, out))

    # Item 10: a summary that belongs to another render is dropped.
    def test_parse_log_drops_mischunked_no_sync(self):
        import bevel_gate

        log = "\n".join([
            "GATE_RENDER_BEGIN 0",
            "Render time (without synchronization): 2.9",
            "GATE_RENDER_END 0 3.2000",
            "GATE_RENDER_BEGIN 1",
            "GATE_RENDER_END 1 0.0500",
            "Render time (without synchronization): 2.8",
            "GATE_JSON {}",
        ])
        renders = bevel_gate.parse_log(log)
        self.assertEqual([r["no_sync"] for r in renders], [2.9, None])
        self.assertEqual([r["wall"] for r in renders], [3.2, 0.05])

    def test_parse_log_path_trace_sums_tiles(self):
        import bevel_gate

        log = "\n".join([
            "GATE_RENDER_BEGIN 0",
            "Rendered 1 samples in 0.25 seconds (0.25 seconds per sample), occupancy: 0.19",
            "Rendered 127 samples in 22.75 seconds (0.179 seconds per sample), occupancy: 0.56",
            "Rendered 1 samples in 0.2 seconds (0.2 seconds per sample), occupancy: 0.17",
            "Rendered 127 samples in 17.8 seconds (0.140 seconds per sample), occupancy: 0.58",
            "  Path Tracing             18.000000             0.140625",
            "Rendered 128 samples in 18.4 seconds",
            "GATE_RENDER_END 0 45.0000",
        ])
        (r,) = bevel_gate.parse_log(log)
        self.assertAlmostEqual(r["path_trace"], 41.0, places=6)
        self.assertEqual(r["path_trace_stats"], 18.0)
        self.assertEqual(r["path_trace_works"], 4)
        (r,) = bevel_gate.parse_log("GATE_RENDER_BEGIN 0\n  Path Tracing   3.5   0.1\nGATE_RENDER_END 0 4.0")
        self.assertEqual((r["path_trace"], r["path_trace_works"]), (3.5, 0))

    def test_parse_feat_debug_bevel_and_select_omm_specs(self):
        import bevel_gate

        parsed = bevel_gate.parse_feat("feat:bevel_omm=true,debug_bevel_cutout_block_shift=1")
        self.assertEqual(parsed, {"bevel_omm": True, "debug_bevel_cutout_block_shift": 1})
        with tempfile.TemporaryDirectory() as td:
            specs = bevel_gate.select_specs("main", Path(td) / "missing.json", "omm_canopy,omm_edges@256")
        self.assertEqual([s.name for s in specs], ["omm_canopy", "omm_edges@256"])
        self.assertEqual((specs[1].builder_kwargs["res_x"], specs[1].builder_kwargs["res_y"]), (256, 256))

    # Item 7: alloff leaves no bevel_* switch on.
    def test_alloff_plan(self):
        import bevel_gate_bench as B

        props = [
            {"identifier": "bevel_mode", "type": "ENUM", "enum_items": ["STOCK", "BEVEL"], "default": "BEVEL",
             "value": "BEVEL"},
            {"identifier": "bevel_a", "type": "BOOLEAN", "default": True, "value": True},
            {"identifier": "bevel_arr", "type": "BOOLEAN", "is_array": True, "array_length": 3,
             "default": [True, False, True], "value": [True, False, True]},
            {"identifier": "bevel_firefly", "type": "ENUM", "enum_items": ["OFF", "ON"], "default": "ON",
             "value": "ON"},
            {"identifier": "bevel_radius", "type": "INT", "default": 2, "value": 2},
            {"identifier": "bevel_dist", "type": "FLOAT", "default": 0.15, "value": 0.15},
        ]
        assign, errors = B.alloff_plan(props)
        self.assertEqual(assign, {"bevel_a": False, "bevel_arr": [False, False, False], "bevel_firefly": "OFF"})
        self.assertEqual(errors, [])
        for extra in (
            {"identifier": "bevel_radius2", "type": "INT", "default": 2, "value": 3},
            {"identifier": "bevel_dist2", "type": "FLOAT", "default": 0.15, "value": 0.2},
            {"identifier": "bevel_name", "type": "STRING", "default": "", "value": "x"},
            {"identifier": "bevel_obj", "type": "POINTER", "default": None, "value": "Object"},
            {"identifier": "bevel_temporal", "type": "ENUM", "enum_items": ["AUTO", "ALWAYS"],
             "default": "AUTO", "value": "ALWAYS"},
        ):
            _, errors = B.alloff_plan(props + [extra])
            self.assertEqual(len(errors), 1, extra)
            self.assertIn(extra["identifier"], errors[0])

    # Build hash & runner checks ----------------------------------------------------------------

    def test_build_hash_covers_addon_and_kernels(self):
        import bevel_gate

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            exe = tmp / "bevel.exe"
            exe.write_bytes(b"bevel exe")
            addon = tmp / "5.3" / "scripts" / "addons_core" / "cycles"
            (addon / "lib").mkdir(parents=True)
            (addon / "__init__.py").write_text("# add-on\n", encoding="utf-8")
            kernel = addon / "lib" / "kernel.ptx.zst"
            kernel.write_bytes(b"\x00kernel bytes")
            self.assertEqual(bevel_gate.cycles_addon_dir(exe), addon)
            h1 = bevel_gate.build_hash(exe)
            self.assertNotEqual(h1, bevel_gate.file_sha256(exe))

            kernel.write_bytes(b"\x01kernel bytes")
            h2 = bevel_gate.build_hash(exe)
            self.assertNotEqual(h1, h2)

            (addon / "__init__.py").write_text("# add-on edited\n", encoding="utf-8")
            h3 = bevel_gate.build_hash(exe)
            self.assertNotEqual(h2, h3)

            # Bytecode Blender writes into the install at runtime does not change the build.
            (addon / "__pycache__").mkdir()
            (addon / "__pycache__" / "__init__.cpython-313.pyc").write_bytes(b"pyc")
            self.assertEqual(bevel_gate.build_hash(exe), h3)

            # Hashed once per executable per run; jobs carry the build hash.
            stock = tmp / "stock.exe"
            stock.write_bytes(b"stock exe")
            args = self._exe_args(tmp, str(stock), str(exe))
            hashes = bevel_gate.exe_hashes(args)
            self.assertEqual(hashes[str(exe)], h3)
            import bevel_gate_scenes as S
            job = bevel_gate.plan_jobs(args, [S.PROCEDURAL["pinhole"]], hashes)[0]
            self.assertEqual(job["build_hash"], hashes[str(stock)])
            self.assertEqual(job["exe_sha256"], bevel_gate.file_sha256(stock))

    def test_run_key_includes_threads(self):
        import bevel_gate

        job = {"tag": "pinhole__stock", "device": "CPU", "res_div": None, "spp": 64, "exe_sha256": "aa",
               "build_hash": "bh", "isolated_user": True}
        self.assertNotEqual(bevel_gate.run_key({**job, "threads": 1}), bevel_gate.run_key({**job, "threads": 16}))
        self.assertNotEqual(bevel_gate.run_key(job), bevel_gate.run_key({**job, "build_hash": "other"}))

    def test_alloff_checks_something(self):
        import bevel_gate_bench as B

        self.assertEqual(B.alloff_checked({"bevel_a": False, "bevel_b": "OFF"}, ["bevel_a", "bevel_b"]),
                         {"bevel_switches_checked": ["bevel_a", "bevel_b"]})
        with self.assertRaises(RuntimeError):
            B.alloff_checked({}, ["bevel_a"])
        self.assertEqual(B.alloff_checked({}, []),
                         {"bevel_switches_checked": [], "bevel_switches_note": "no switches"})

        # Through _apply_config: the proof fields land in `checks` (the bench record).
        c = _FakeCycles(bevel_mode=("ENUM", "BEVEL"), bevel_a=("BOOLEAN", True))
        checks: dict = {}
        state = B._apply_config(c, "alloff", registry=lambda: ["bevel_a"], checks=checks)
        self.assertEqual(checks, {"bevel_switches_checked": ["bevel_a"]})
        self.assertEqual(state, {"bevel_mode": "BEVEL", "bevel_a": False})

        c = _FakeCycles(bevel_mode=("ENUM", "BEVEL"))
        checks = {}
        B._apply_config(c, "alloff", registry=lambda: [], checks=checks)
        self.assertEqual(checks["bevel_switches_note"], "no switches")
        with self.assertRaises(RuntimeError):
            B._apply_config(_FakeCycles(bevel_mode=("ENUM", "BEVEL")), "alloff", registry=lambda: ["bevel_x"])

    def test_feat_config_parse(self):
        import bevel_gate
        import bevel_gate_bench as B
        import bevel_gate_scenes as S

        self.assertEqual(bevel_gate.split_configs("stock,feat:bevel_adaptive_budget=True,alloff"),
                         ["stock", "feat:bevel_adaptive_budget=True", "alloff"])
        self.assertEqual(bevel_gate.split_configs("feat:bevel_a=True,bevel_b=0.5,defaults"),
                         ["feat:bevel_a=True,bevel_b=0.5", "defaults"])
        self.assertEqual(bevel_gate.parse_feat("feat:bevel_a=True,bevel_b=0.5,bevel_c=3,bevel_d=FAST"),
                         {"bevel_a": True, "bevel_b": 0.5, "bevel_c": 3, "bevel_d": "FAST"})
        self.assertEqual(bevel_gate.config_tag("feat:bevel_adaptive_budget=True"), "feat_bevel_adaptive_budget")
        self.assertNotEqual(bevel_gate.config_tag("feat:bevel_b=0.5"), bevel_gate.config_tag("feat:bevel_b=0.7"))
        for bad in ("feat:", "feat:bevel_a", "feat:bevel_a=1,bevel_a=2", "feat:mode=1"):
            with self.assertRaises(ValueError, msg=bad):
                bevel_gate.parse_feat(bad)

        args = bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CPU", "--stock", "s", "--bevel", "b", "--out", "o",
             "--configs", "stock,feat:bevel_adaptive_budget=True"])
        jobs = bevel_gate.plan_jobs(args, [S.PROCEDURAL["pinhole"]], {"s": "sha-s", "b": "sha-b"})
        feat = jobs[1]
        self.assertEqual((feat["tag"], feat["config"], feat["exe"], feat["feat"]),
                         ("pinhole__feat_bevel_adaptive_budget", "feat_bevel_adaptive_budget", "b",
                          {"bevel_adaptive_budget": True}))
        with tempfile.TemporaryDirectory() as tmp:
            rec = bevel_gate._run_job({**feat, "scene": {**feat["scene"], "blend": "C:/nope/x.blend"}},
                                      Path(tmp), {})
        self.assertEqual(rec["config"], "feat_bevel_adaptive_budget")

        # Bench: Bevel mode, every switch back at its default, then the listed properties.
        c = _FakeCycles(bevel_mode=("ENUM", "BEVEL"), bevel_adaptive_budget=("BOOLEAN", False),
                        bevel_other=("BOOLEAN", True))
        c.bevel_mode = "STOCK"
        c.bevel_other = False
        state = B._apply_config(c, feat["config"], feat=feat["feat"])
        self.assertEqual(state, {"bevel_mode": "BEVEL", "bevel_adaptive_budget": True, "bevel_other": True})
        with self.assertRaises(RuntimeError):
            B._apply_config(_FakeCycles(bevel_mode=("ENUM", "BEVEL")), "feat_x", feat={"bevel_x": True})

    # Denoise runner checks ---------------------------------------------------------------------

    def _run_args(self, *extra):
        import bevel_gate

        return bevel_gate.build_parser().parse_args(
            ["run", "--machine", "main", "--device", "CPU", "--stock", "s", "--bevel", "b", "--out", "o", *extra])

    def test_solo_config_parse(self):
        import bevel_gate
        import bevel_gate_bench as B
        import bevel_gate_scenes as S

        self.assertEqual(bevel_gate.config_tag("solo:bevel_denoise_bump_normal=True"),
                         "solo_bevel_denoise_bump_normal")
        self.assertEqual(bevel_gate.config_tag("solo:bevel_b=0.5"), "solo_bevel_b-0.5")
        self.assertEqual(bevel_gate.split_configs("solo:a=1,b=2,alloff"), ["solo:a=1,b=2", "alloff"])
        self.assertEqual(bevel_gate.split_configs("feat:bevel_a=True,solo:bevel_a=True,bevel_b=2,stock"),
                         ["feat:bevel_a=True", "solo:bevel_a=True,bevel_b=2", "stock"])
        self.assertEqual(bevel_gate.parse_feat("solo:bevel_a=True,bevel_b=0.5"), {"bevel_a": True, "bevel_b": 0.5})
        for bad in ("solo:", "solo:bevel_a", "solo:mode=1"):
            with self.assertRaises(ValueError, msg=bad):
                bevel_gate.parse_feat(bad)

        args = self._run_args("--configs", "stock,solo:bevel_denoise_bump_normal=True")
        jobs = bevel_gate.plan_jobs(args, [S.PROCEDURAL["pinhole"]], {"s": "sha-s", "b": "sha-b"})
        solo = jobs[1]
        self.assertEqual((solo["tag"], solo["config"], solo["exe"], solo["feat"]),
                         ("pinhole__solo_bevel_denoise_bump_normal", "solo_bevel_denoise_bump_normal", "b",
                          {"bevel_denoise_bump_normal": True}))

        # Bench: Bevel mode, every alloff assignment, then the listed properties ("alone").
        c = _FakeCycles(bevel_mode=("ENUM", "BEVEL"), bevel_a=("BOOLEAN", True),
                        bevel_denoise_bump_normal=("BOOLEAN", False))
        c.bevel_mode = "STOCK"
        state = B._apply_config(c, solo["config"], feat=solo["feat"])
        self.assertEqual(state, {"bevel_mode": "BEVEL", "bevel_a": False, "bevel_denoise_bump_normal": True})
        with self.assertRaises(RuntimeError):
            B._apply_config(_FakeCycles(bevel_mode=("ENUM", "BEVEL"), bevel_a=("BOOLEAN", True)),
                            "solo_bevel_x", feat={"bevel_x": True})
        with self.assertRaises(ValueError):
            B._apply_config(_FakeCycles(bevel_mode=("ENUM", "BEVEL")), "solo_bevel_x", feat=None)

    def test_denoise_override_jobs(self):
        from types import SimpleNamespace

        import bevel_gate
        import bevel_gate_bench as B
        import bevel_gate_scenes as S

        hashes = {"s": "sha-s", "b": "sha-b"}
        self.assertEqual(self._run_args().denoise, "scene")
        oidn = bevel_gate.plan_jobs(self._run_args("--denoise", "oidn", "--reference"), [S.PROCEDURAL["alu"]], hashes)
        scene = bevel_gate.plan_jobs(self._run_args("--denoise", "scene", "--reference"), [S.PROCEDURAL["alu"]], hashes)
        for job in oidn:
            if job["config"] == "ref":
                self.assertIs(job["denoise"], False)
            else:
                self.assertEqual(job["denoise"], "oidn", job["tag"])
        for a, b in zip(oidn, scene):
            self.assertEqual(a["tag"], b["tag"])
            if a["config"] != "ref":
                self.assertNotEqual(bevel_gate.run_key(a), bevel_gate.run_key(b), a["tag"])
                self.assertIsNone(b["denoise"])
        # The record carries the mode, so resume sees it.
        job = oidn[0]
        with tempfile.TemporaryDirectory() as tmp:
            rec = bevel_gate._run_job({**job, "scene": {**job["scene"], "blend": "C:/nope/x.blend"}}, Path(tmp), {})
        self.assertEqual(rec["denoise"], "oidn")
        self.assertEqual(bevel_gate.run_key(rec), bevel_gate.run_key(job))

        fake = SimpleNamespace(cycles=SimpleNamespace(use_denoising=False, denoiser="OPTIX"),
                               view_layers=[SimpleNamespace(cycles=SimpleNamespace(use_denoising=False)),
                                            SimpleNamespace(cycles=SimpleNamespace(use_denoising=False))])
        B._apply_denoise(fake, "oidn")
        c = fake.cycles
        self.assertEqual((c.use_denoising, c.denoiser, c.denoising_input_passes, c.denoising_prefilter,
                          c.denoising_quality),
                         (True, "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL", "ACCURATE", "HIGH"))
        self.assertTrue(all(vl.cycles.use_denoising for vl in fake.view_layers))
        fake = SimpleNamespace(cycles=SimpleNamespace(use_denoising=True, denoiser="OPTIX"), view_layers=[])
        B._apply_denoise(fake, None)
        self.assertEqual((fake.cycles.use_denoising, fake.cycles.denoiser), (True, "OPTIX"))
        B._apply_denoise(fake, False)
        self.assertEqual((fake.cycles.use_denoising, fake.cycles.denoiser), (False, "OPTIX"))

    def test_block2_scene_specs(self):
        import bevel_gate_scenes as S

        cp = S.PROCEDURAL["chrome_pattern"]
        self.assertEqual((cp.builder, cp.spp, cp.ref_spp), ("build_chrome_pattern", 64, 4096))
        self.assertEqual((cp.builder_kwargs["res_x"], cp.builder_kwargs["res_y"]), (1920, 1080))
        self.assertIs(cp.builder_kwargs["use_denoising"], True)
        dof = S.PROCEDURAL["alu_dof"]
        self.assertEqual(dof.builder, "build_alu")
        self.assertEqual(dof.builder_kwargs["dof_fstop"], 2.0)
        self.assertIs(dof.builder_kwargs["use_denoising"], True)


class _FakeEnumItem:
    def __init__(self, identifier):
        self.identifier = identifier


class _FakeProp:
    def __init__(self, identifier, kind, default):
        self.identifier, self.type, self.default = identifier, kind, default
        self.is_array, self.array_length, self.is_enum_flag = False, 0, False
        self.enum_items = [_FakeEnumItem(i) for i in ("STOCK", "BEVEL")] if kind == "ENUM" else []


class _FakeRNA:
    def __init__(self, props):
        self.properties = props


class _FakeCycles:
    """Minimal scene.cycles stand-in: `name=(type, default)` RNA properties with set/unset."""

    def __init__(self, **props):
        object.__setattr__(self, "_props", {k: _FakeProp(k, kind, d) for k, (kind, d) in props.items()})
        object.__setattr__(self, "_set", {})
        object.__setattr__(self, "bl_rna", _FakeRNA(list(self._props.values())))

    def __getattr__(self, name):
        if name in self._props:
            return self._set.get(name, self._props[name].default)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        self._set[name] = value

    def is_property_set(self, name):
        return name in self._set

    def property_unset(self, name):
        self._set.pop(name, None)


def main():
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
