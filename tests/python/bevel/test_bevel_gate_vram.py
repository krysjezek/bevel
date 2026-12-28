# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for the Block 9 VRAM and reliability gate (`bevel_gate_vram.py`, BEVEL: BV-B9-0):
the Cycles log parser, VRAM-per-frame alignment, growth / slope / recovery, the R1/R3/R4 verdicts,
the nvidia-smi sampler's parser, the bench's live frame markers and the hog child's command line.
Plain Python (no Blender, no renders, no GPU): synthetic logs and CSVs."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_BEVEL_DIR = str(Path(__file__).resolve().parent)
if _BEVEL_DIR not in sys.path:
    sys.path.insert(0, _BEVEL_DIR)

import bevel_gate_anim_bench as BENCH
import bevel_gate_verdict as V
import bevel_gate_vram as GV
import bevel_vram_hog as HOG
import bevel_vram_sampler as SMP

MiB = 1 << 20

LOG = "\n".join([
    "00:01.0  cycles | Bevel: denoiser created (#1)",
    "00:01.1  cycles | Bevel path pool: concurrent states 1622016 -> 6488064 (factor 4, ...)",
    "00:02.0  cycles | Move memory from device to host: full_image_byte4_015",
    "00:02.1  cycles | Buffer allocate: full_image_byte4_016, 67,108,864 bytes. (64.00M) in host memory",
    "00:02.2  cycles | Buffer allocate: render_buffers, 8 bytes. (8B) in device memory",
    "00:03.0  cycles | Bevel VRAM reclaim: promoted 1600 MiB in 25 allocations",
    "00:03.5  cycles | Bevel VRAM reclaim: promoted 64 MiB in 1 allocations",
    "00:04.0  cycles | Bevel VRAM reclaim: spill after a promotion (host-mapped 0 -> 64 MiB), reclaim "
    "disabled for this session",
    "00:04.1  cycles | Bevel path pool: concurrent states 1622016 -> 5177344 (factor 4, ...)",
    "00:05.0  cycles | Bevel arbiter: parked idle F12 session (freed 5494 MiB of device memory: ...)",
    "00:05.1  cycles | Bevel arbiter: resumed parked F12 session (scene re-uploads this frame)",
    "Error: System is out of GPU memory",
    "|   Denoiser      0.097112   0.097112",
])


def frame_log(frames: list[tuple[int, str]]) -> str:
    """A log with the bench's live markers around each frame's lines."""
    out = []
    t = 1000.0
    for frame, body in frames:
        out.append(BENCH.frame_marker("render_pre", frame, t))
        out.append(body)
        t += 10.0
        out.append(BENCH.frame_marker("render_post", frame, t))
        t += 1.0
    return "\n".join(out)


class ParseTest(unittest.TestCase):
    def test_parse_cycles_log_counts(self):
        p = GV.parse_cycles_log(LOG)
        self.assertEqual(p["denoiser_created"], 1)
        self.assertEqual(p["reclaim_promoted_bytes"], (1600 + 64) * MiB)
        self.assertEqual(p["reclaim_promotions"], 2)
        self.assertEqual(p["spill_events"], 2)  # the move and the host-memory allocation
        self.assertEqual(p["alloc_failures"], 1)
        self.assertTrue(p["latch_disabled"])
        self.assertEqual(p["latch_disabled_count"], 1)
        self.assertEqual(p["pool_states"], [(1622016, 6488064), (1622016, 5177344)])
        self.assertEqual(p["parked"], 1)
        self.assertEqual(p["resumed"], 1)
        self.assertEqual(p["denoiser_phase"], [0.097112])
        empty = GV.parse_cycles_log("")
        self.assertEqual((empty["denoiser_created"], empty["spill_events"], empty["alloc_failures"]),
                         (0, 0, 0))
        self.assertFalse(empty["latch_disabled"])

    def test_parse_per_frame(self):
        text = frame_log([(364, "Move memory from device to host: x"),
                          (365, "Bevel VRAM reclaim: promoted 64 MiB in 1 allocations"),
                          (366, "")])
        per = GV.parse_cycles_log_per_frame(text)
        self.assertEqual(sorted(per), [364, 365, 366])
        self.assertEqual(per[364]["spill_events"], 1)
        self.assertEqual(per[365]["reclaim_promotions"], 1)
        self.assertEqual(per[366]["spill_events"], 0)
        times = GV.frame_times_from_log(text)
        self.assertEqual([t["frame"] for t in times], [364, 365, 366])
        self.assertAlmostEqual(times[0]["pre"], 1000.0)
        self.assertAlmostEqual(times[0]["post"], 1010.0)
        self.assertAlmostEqual(times[1]["seconds"], 10.0)

    def test_bench_frame_marker(self):
        line = BENCH.frame_marker("render_post", 12, 1797069360.541)
        self.assertEqual(GV.parse_frame_marker(line), ("render_post", 12, 1797069360.541))
        self.assertIsNone(GV.parse_frame_marker("Fra:12 Mem:..."))


class SamplerTest(unittest.TestCase):
    def test_sampler_parse_line(self):
        s = SMP.parse_line("2026/12/12 10:00:00.250, 5405, 10240, 34")
        self.assertEqual((s["used_mb"], s["total_mb"], s["util"]), (5405, 10240, 34))
        s2 = SMP.parse_line("2026/12/12 10:00:01.250, 5406, 10240, 35")
        self.assertAlmostEqual(s2["t"] - s["t"], 1.0, places=3)
        self.assertIsNone(SMP.parse_line("garbage"))
        self.assertIsNone(SMP.parse_line(""))
        cmd = SMP.command(100)
        self.assertEqual(cmd[0], "nvidia-smi")
        self.assertIn("-lms", cmd)
        self.assertIn("100", cmd)

    def test_sampler_read_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.csv"
            p.write_text("2026/12/12 10:00:00.000, 100, 10240, 0\nbad line\n"
                         "2026/12/12 10:00:00.100, 200, 10240, 50\n", encoding="utf-8")
            rows = SMP.read_csv(p)
            self.assertEqual([r["used_mb"] for r in rows], [100, 200])


class VramTest(unittest.TestCase):
    def samples(self):
        # 0.1 s samples from t=0 to t=40: frame k (0-based) runs [10k + 1, 10k + 9]; the VRAM is
        # 1000 + 100 k + (500 during the frame).
        out = []
        for i in range(401):
            t = i * 0.1
            k = int(t // 10)
            inside = (t % 10) >= 1.0 and (t % 10) <= 9.0
            out.append({"t": t, "used_mb": 1000 + 100 * k + (500 if inside else 0)})
        return out

    def test_vram_per_frame_alignment(self):
        times = [{"frame": 10 + k, "pre": 10 * k + 1.0, "post": 10 * k + 9.0} for k in range(3)]
        rows = GV.vram_per_frame(self.samples(), times)
        self.assertEqual([r["frame"] for r in rows], [10, 11, 12])
        self.assertEqual([r["peak_mb"] for r in rows], [1500, 1600, 1700])
        # "after": the first sample at or after render_post (t = post is still inside the frame).
        self.assertEqual([r["after_mb"] for r in rows], [1500, 1600, 1700])
        later = [{"frame": 10, "pre": 1.0, "post": 9.05}]  # first sample after: t = 9.1 (between frames)
        self.assertEqual(GV.vram_per_frame(self.samples(), later)[0]["after_mb"], 1000)
        # No sample after the end: None.
        rows2 = GV.vram_per_frame(self.samples(), [{"frame": 99, "pre": 50.0, "post": 60.0}])
        self.assertIsNone(rows2[0]["after_mb"])
        self.assertIsNone(rows2[0]["peak_mb"])

    def test_baseline_growth_and_slope(self):
        rows = [{"frame": i, "after_mb": a, "peak_mb": 0} for i, a in
                enumerate([900, 1000, 1010, 1020, 1030, 5])]  # the last frame's "after" is teardown
        self.assertAlmostEqual(GV.baseline_growth(rows), 0.03)
        flat = [{"frame": i, "after_mb": 1000, "peak_mb": 0} for i in range(5)]
        self.assertEqual(GV.baseline_growth(flat), 0.0)
        self.assertIsNone(GV.baseline_growth(flat[:2]))
        self.assertAlmostEqual(GV.time_slope([10.0] * 6), 0.0)
        # +0.1 s per frame at a 10.3 s median: 1 s per 10 frames, as a fraction of the median.
        self.assertAlmostEqual(GV.time_slope([10.0 + 0.1 * i for i in range(7)]), 1.0 / 10.3,
                               places=6)
        self.assertIsNone(GV.time_slope([10.0]))

    def test_recovered_true_false(self):
        pre = 10.0
        ok = [10.0, 10.1, 15.0, 15.0, 10.2, 10.1, 10.0]  # hog frames 2-3, back at frame 4
        self.assertTrue(GV.recovered(ok, hog_end_frame=3, pre_median=pre))
        late = [10.0, 10.1, 15.0, 15.0, 15.0, 15.0, 10.0]  # back only 3 frames after
        self.assertFalse(GV.recovered(late, hog_end_frame=3, pre_median=pre, within=2))
        ratchet = [10.0, 10.1, 15.0, 15.0, 14.6, 14.6, 14.6]  # stock E2: never back
        self.assertFalse(GV.recovered(ratchet, hog_end_frame=3, pre_median=pre))
        relapse = [10.0, 10.1, 15.0, 15.0, 10.1, 13.0, 10.0]  # back, then slow again
        self.assertFalse(GV.recovered(relapse, hog_end_frame=3, pre_median=pre))
        self.assertFalse(GV.recovered(ok[:4], hog_end_frame=3, pre_median=pre))  # no frame after


class VerdictTest(unittest.TestCase):
    def test_r1_r3_r4_verdicts(self):
        rows = [{"frame": i, "after_mb": 5400 + (i % 2) * 20, "peak_mb": 8400} for i in range(10)]
        times = [40.0] * 10
        log = GV.parse_cycles_log("Bevel: denoiser created (#1)")
        ok, why = V.r1_ok(rows, times, log)
        self.assertTrue(ok, why)
        grow = [{"frame": i, "after_mb": 5000 + 100 * i, "peak_mb": 8400} for i in range(10)]
        self.assertFalse(V.r1_ok(grow, times, log)[0])
        slow = [40.0 + 0.5 * i for i in range(10)]
        self.assertFalse(V.r1_ok(rows, slow, log)[0])
        self.assertFalse(V.r1_ok(rows, times, GV.parse_cycles_log("System is out of GPU memory"))[0])

        times3 = [40.0, 40.2, 60.0, 61.0, 60.0, 41.0, 40.1, 40.0]
        per = {f: GV.parse_cycles_log("") for f in range(8)}
        per[5] = GV.parse_cycles_log("Bevel VRAM reclaim: promoted 1600 MiB in 25 allocations")
        ok, why = V.r3_ok(times3, hog_end_frame=4, pre_median=40.1, log=GV.parse_cycles_log(""),
                          per_frame=per)
        self.assertTrue(ok, why)
        per[7] = GV.parse_cycles_log("Bevel VRAM reclaim: promoted 64 MiB in 1 allocations")
        self.assertFalse(V.r3_ok(times3, 4, 40.1, GV.parse_cycles_log(""), per)[0],
                         "two reclaim cycles after the hog exits")
        per.pop(7)
        twice = GV.parse_cycles_log("reclaim disabled for this session\nreclaim disabled for this session")
        self.assertFalse(V.r3_ok(times3, 4, 40.1, twice, per)[0])
        never = [40.0, 40.2, 60.0, 61.0, 60.0, 59.0, 59.0, 59.0]
        self.assertFalse(V.r3_ok(never, 4, 40.1, GV.parse_cycles_log(""), per)[0])

        rows4 = [{"frame": i, "after_mb": 5400, "peak_mb": 9000} for i in range(10)]
        ok, why = V.r4_ok(GV.parse_cycles_log("Bevel: denoiser created (#1)"), rows4, total_mb=10240)
        self.assertTrue(ok, why)
        self.assertFalse(V.r4_ok(GV.parse_cycles_log("Bevel: denoiser created (#1)\n"
                                                     "Bevel: denoiser created (#2)"), rows4, 10240)[0])
        high = [{"frame": 0, "after_mb": 5400, "peak_mb": 9900}]
        self.assertFalse(V.r4_ok(GV.parse_cycles_log("Bevel: denoiser created (#1)"), high, 10240)[0])


class ReviewFixTest(unittest.TestCase):
    """Regression checks for VRAM slope, hog detection, marker parsing, and coverage."""

    def test_h1_r1_slope_ignores_cold_frame(self):
        # A cold 80 s first frame, then 14 frames slowing by 1 % per frame (10 % per 10 frames).
        times = [80.0] + [40.0 * (1.0 + 0.01 * i) for i in range(14)]
        rows = [{"frame": i, "after_mb": 5400, "peak_mb": 8400} for i in range(15)]
        ok, why = V.r1_ok(rows, times, GV.parse_cycles_log(""))
        self.assertFalse(ok, "a cold first frame hid a slowdown")
        self.assertTrue(any("frame time grows" in w for w in why), why)
        # Flat after the cold frame: passes.
        self.assertTrue(V.r1_ok(rows, [80.0] + [40.0] * 14, GV.parse_cycles_log(""))[0])

    def test_h2_hog_effective(self):
        samples = ([{"t": float(t), "used_mb": 5000} for t in range(0, 20)] +
                   [{"t": float(t), "used_mb": 8000} for t in range(20, 40)] +
                   [{"t": float(t), "used_mb": 5000} for t in range(40, 60)])
        events = [["hog_start", 15.0], ["hog_kill", 40.0]]
        ok, why = GV.hog_effective(events, hog_ready_t=19.0, samples=samples, pre=(0.0, 15.0),
                                   during=(15.0, 40.0), hog_mb=3072)
        self.assertTrue(ok, why)
        self.assertFalse(GV.hog_effective([], 19.0, samples, (0.0, 15.0), (15.0, 40.0), 3072)[0],
                         "no hog_start")
        self.assertFalse(GV.hog_effective(events, None, samples, (0.0, 15.0), (15.0, 40.0), 3072)[0],
                         "no HOG_READY")
        self.assertFalse(GV.hog_effective(events, 45.0, samples, (0.0, 15.0), (15.0, 40.0), 3072)[0],
                         "HOG_READY after the hog window")
        flat = [{"t": float(t), "used_mb": 5000} for t in range(60)]
        self.assertFalse(GV.hog_effective(events, 19.0, flat, (0.0, 15.0), (15.0, 40.0), 3072)[0],
                         "VRAM did not rise")

    def test_h2_r3_invalid_without_hog(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            log = d / "job.log"
            log.write_text(frame_log([(1, ""), (2, ""), (3, ""), (4, ""), (5, ""), (6, "")]), encoding="utf-8")
            rec = {"tag": "t", "config": "c", "ok": True, "log": str(log), "gpu_csv": str(d / "none.csv"),
                   "verdict": "r3", "hog_frames": [3, 4], "hog_mb": 3072, "hog_events": []}
            item = GV.analyze_record(rec)
            self.assertFalse(item["pass"])
            self.assertTrue(any("INVALID" in w for w in item["why"]), item["why"])

    def test_h3_cuda_and_optix_errors(self):
        p = GV.parse_cycles_log("CUDA error: Out of memory in cuMemAlloc_v2(&device_pointer, size)\n"
                                "OPTIX_ERROR_LAUNCH_FAILURE in optixLaunch")
        self.assertEqual(p["alloc_failures"], 1)
        self.assertEqual(p["fatal_errors"], 2)
        self.assertFalse(GV.run_ok(0, "ANIM_JSON {}\nOPTIX_ERROR_LAUNCH_FAILURE"))
        self.assertFalse(GV.run_ok(0, "Error: System is out of GPU memory"))
        self.assertTrue(GV.run_ok(0, "Bevel: denoiser created (#1)"))
        self.assertFalse(GV.run_ok(1, ""))
        rows = [{"frame": i, "after_mb": 5400, "peak_mb": 8400} for i in range(6)]
        self.assertFalse(V.r1_ok(rows, [40.0] * 6, p)[0])

    def test_m1_scan_markers_partial_and_midline(self):
        a = BENCH.frame_marker("render_pre", 7, 100.0)
        b = BENCH.frame_marker("render_post", 7, 110.0)
        # Split across two reads, and the second printed after other text on the same line.
        found, carry = GV.scan_markers("", "noise\n" + a[:10])
        self.assertEqual(found, [])
        found, carry = GV.scan_markers(carry, a[10:] + "\nI1212 cycles | x" + b + "\n")
        self.assertEqual(found, [("render_pre", 7, 100.0), ("render_post", 7, 110.0)])
        self.assertEqual(carry, "")
        self.assertEqual(GV.parse_frame_marker("stderr prefix " + b), ("render_post", 7, 110.0))
        times = GV.frame_times_from_log("x " + a + "\ny " + b)
        self.assertEqual([t["frame"] for t in times], [7])

    def test_m2_sample_coverage(self):
        times = [{"frame": i, "pre": 10.0 * i, "post": 10.0 * i + 9.0} for i in range(10)]
        full = [{"t": 0.5 * i, "used_mb": 5000} for i in range(200)]
        cov = GV.sample_coverage(full, times)
        self.assertTrue(cov["ok"], cov)
        sparse = [{"t": 2.0, "used_mb": 5000}, {"t": 95.0, "used_mb": 5000}]
        cov2 = GV.sample_coverage(sparse, times)
        self.assertFalse(cov2["ok"])
        self.assertLess(cov2["frames_with_peak"], 0.8)
        died = [s for s in full if s["t"] < 40.0]  # the sampler died at t = 40
        self.assertFalse(GV.sample_coverage(died, times)["ok"])
        self.assertFalse(GV.sample_coverage([], times)["ok"])

    def test_m2_r4_invalid_with_one_sample(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            log = d / "job.log"
            log.write_text("Bevel: denoiser created (#1)\n" +
                           frame_log([(f, "") for f in range(1, 11)]), encoding="utf-8")
            csv = d / "job.gpu.csv"
            csv.write_text("2026/12/12 10:00:00.000, 9000, 10240, 90\n", encoding="utf-8")
            rec = {"tag": "t", "config": "c", "ok": True, "log": str(log), "gpu_csv": str(csv),
                   "verdict": "r4", "hog_events": []}
            item = GV.analyze_record(rec)
            self.assertFalse(item["pass"])
            self.assertTrue(any("INVALID" in w for w in item["why"]), item["why"])

    def test_m3_hog_lifetime(self):
        args = HOG.parse_args(["--mb", "100", "--parent-pid", "1234", "--max-minutes", "70"])
        self.assertEqual((args["parent_pid"], args["max_minutes"]), (1234, 70.0))
        self.assertEqual(HOG.parse_args([])["max_minutes"], HOG.MAX_MINUTES)
        self.assertFalse(HOG.should_exit(now=100.0, start=0.0, max_minutes=70.0, parent_alive=True))
        self.assertTrue(HOG.should_exit(now=100.0, start=0.0, max_minutes=70.0, parent_alive=False))
        self.assertTrue(HOG.should_exit(now=70 * 60 + 1.0, start=0.0, max_minutes=70.0,
                                        parent_alive=True))
        cmd = HOG.command("bevel.exe", 100, "OPTIX", "hog.py", parent_pid=42)
        self.assertEqual(cmd[cmd.index("--parent-pid") + 1], "42")
        import os
        self.assertTrue(HOG.process_alive(os.getpid()))
        self.assertFalse(HOG.process_alive(0x7FFFFFF0))

    def test_m4_compare_uses_shared_threshold(self):
        self.assertTrue(GV.frame_within_floor(psnr=70.0, floor=75.0))   # 75 - 6 = 69
        self.assertFalse(GV.frame_within_floor(psnr=68.0, floor=75.0))
        self.assertTrue(GV.frame_within_floor(psnr=74.0, floor=float("inf")))  # cap 74
        self.assertFalse(GV.frame_within_floor(psnr=73.0, floor=float("inf")))
        self.assertIsNone(GV.frame_within_floor(psnr=73.0, floor=None))

    def test_low_items(self):
        # L1: one GPU.
        self.assertIn("-i", SMP.command(100, gpu_index=0))
        # L2: an unsupported utilization keeps the memory sample.
        s = SMP.parse_line("2026/12/12 10:00:00.250, 5405, 10240, [Not Supported]")
        self.assertEqual((s["used_mb"], s["util"]), (5405, None))
        # L3: the pre-hog median skips the cold first frame when there are other pre-hog frames.
        self.assertEqual(GV.pre_hog_median([80.0, 40.0, 41.0, 60.0], hog_start_index=3), 40.5)
        self.assertEqual(GV.pre_hog_median([80.0, 60.0], hog_start_index=1), 80.0)
        self.assertIsNone(GV.pre_hog_median([60.0], hog_start_index=0))
        # L4: the re-size lines count as pool states.
        p = GV.parse_cycles_log(
            "Bevel path pool: re-sizing under VRAM pressure between chunks, concurrent states 6 -> 5 (x)\n"
            "Bevel path pool: re-sizing at render reset, concurrent states 5 -> 6")
        self.assertEqual(p["pool_states"], [(6, 5), (5, 6)])

    def test_denoiser_created_zero_fails_r4(self):
        rows = [{"frame": i, "after_mb": 5400, "peak_mb": 9000} for i in range(10)]
        self.assertFalse(V.r4_ok(GV.parse_cycles_log(""), rows, 10240)[0])


class ReReviewTest(unittest.TestCase):
    """Regression checks for hog exit, warm-up frames, report slope, and watchdog lifetimes."""

    def hog_samples(self, held_mb: int, spikes: bool = False):
        # Pre-hog 0-15 s at 5000 MiB; the hog window 15-40 s holds `held_mb` more; optional
        # 0.3 s denoise spikes of +1600 MiB every 5 s.
        out = []
        for i in range(600):
            t = i * 0.1
            used = 5000 + (held_mb if 15.0 <= t <= 40.0 else 0)
            if spikes and (t % 5.0) < 0.3:
                used += 1600
            out.append({"t": t, "used_mb": used})
        return out

    def test_ha_hog_holds_no_vram_but_spikes(self):
        ok, why = GV.hog_effective([["hog_start", 15.0], ["hog_kill", 40.0]], 19.0,
                                   self.hog_samples(0, spikes=True), (0.0, 15.0), (15.0, 40.0), 3072,
                                   ready_deadline=35.0)
        self.assertFalse(ok, "denoise spikes passed for a hog that holds nothing")
        ok, _ = GV.hog_effective([["hog_start", 15.0], ["hog_kill", 40.0]], 19.0,
                                 self.hog_samples(3000, spikes=True), (0.0, 15.0), (15.0, 40.0), 3072,
                                 ready_deadline=35.0)
        self.assertTrue(ok)

    def test_ha_ready_after_last_hog_frame_started(self):
        ok, why = GV.hog_effective([["hog_start", 15.0], ["hog_kill", 40.0]], 39.5,
                                   self.hog_samples(3000), (0.0, 15.0), (15.0, 40.0), 3072,
                                   ready_deadline=35.0)
        self.assertFalse(ok, "HOG_READY 0.5 s before the kill passed")

    def test_ha_hog_exited_early(self):
        events = [["hog_start", 15.0], ["hog_exited_early", 20.0], ["hog_kill", 40.0]]
        ok, why = GV.hog_effective(events, 19.0, self.hog_samples(3000), (0.0, 15.0), (15.0, 40.0),
                                   3072, ready_deadline=35.0)
        self.assertFalse(ok, "a hog that died before its kill passed")

    def test_hb_real_clog_error_lines(self):
        for line in ("00:02.123  cycles           | ERROR Illegal address in cuCtxSynchronize() "
                     "(intern/cycles/device/cuda/queue.cpp:117)",
                     "00:02.123  cycles           | ERROR Launch failed in cuCtxSynchronize()",
                     "00:05.001  cycles           | FATAL Unhandled device error",
                     "00:03.000  cycles           | ERROR OIDN error: out of memory",
                     "Error: Out of memory"):
            with self.subTest(line=line):
                self.assertFalse(GV.run_ok(0, "Bevel: denoiser created (#1)\n" + line))
                self.assertGreaterEqual(GV.parse_cycles_log(line)["fatal_errors"], 1)
        # Info and warning lines are not fatal.
        self.assertTrue(GV.run_ok(0, "00:01.0  cycles           | WARNING Something odd\n"
                                     "00:01.1  cycles           | Bevel path pool: concurrent states 1 -> 2"))

    def test_hb_black_or_nan_frames(self):
        import numpy as np
        good = np.full((4, 4, 4), 0.3, dtype=np.float32)
        black = np.zeros((4, 4, 4), dtype=np.float32)
        black[..., 3] = 1.0
        nan = good.copy()
        nan[1, 2, 0] = np.nan
        self.assertIsNone(GV.frame_problem(good))
        self.assertEqual(GV.frame_problem(black), "black")
        self.assertEqual(GV.frame_problem(nan), "nan")
        # A black frame is fine where the reference frame is black too.
        self.assertIsNone(GV.frame_problem(black, ref=black))
        self.assertEqual(GV.frame_problem(nan, ref=black), "nan")

    def test_warmup_second_slow_frame(self):
        times = [80.0, 60.0] + [40.0 * (1.0 + 0.01 * i) for i in range(13)]
        self.assertEqual(V.steady_start(times), 2)
        rows = [{"frame": i, "after_mb": 5400, "peak_mb": 8400} for i in range(15)]
        ok, why = V.r1_ok(rows, times, GV.parse_cycles_log(""))
        self.assertFalse(ok, "a second slow warm-up frame hid a slowdown")
        self.assertTrue(V.r1_ok(rows, [80.0, 60.0] + [40.0] * 13, GV.parse_cycles_log(""))[0])
        self.assertEqual(V.steady_start([40.0] * 6), 0)
        # The reported slope is the verdict's.
        self.assertAlmostEqual(V.r1_slope(times), V.time_slope(times[2:]))

    def test_hog_lifetime_from_start(self):
        import os
        created = HOG.process_creation_time(os.getpid())
        self.assertIsNotNone(created)
        self.assertTrue(HOG.parent_alive(os.getpid(), created))
        self.assertFalse(HOG.parent_alive(os.getpid(), created + 1000.0), "a reused PID counts as gone")
        cmd = HOG.command("bevel.exe", 100, "OPTIX", "hog.py", parent_pid=42, parent_created=12.5)
        self.assertEqual(cmd[cmd.index("--parent-created") + 1], "12.5")
        self.assertEqual(HOG.parse_args(["--parent-created", "12.5"])["parent_created"], 12.5)

    def test_sampler_watchdog_command(self):
        cmd = SMP.watchdog_command("C:/py/python.exe", "s.csv", 100, 0, parent_pid=7, max_minutes=70.0)
        self.assertIn("--watch", cmd)
        self.assertEqual(cmd[cmd.index("--parent-pid") + 1], "7")
        self.assertEqual(cmd[cmd.index("--max-minutes") + 1], "70.0")
        self.assertEqual(SMP.parse_watch_args(cmd[cmd.index("--watch"):])["csv"], "s.csv")


class Harness3Test(unittest.TestCase):
    """Robust slope, error filtering, and bad-frame verdict checks."""

    def test_robust_slope_second_warmup_frame(self):
        times = [80.0, 46.0] + [40.0 * (1.0 + 0.001 * i) for i in range(28)]
        rows = [{"frame": i, "after_mb": 5400, "peak_mb": 8400} for i in range(len(times))]
        ok, why = V.r1_ok(rows, times, GV.parse_cycles_log(""))
        self.assertFalse(ok, f"a 46 s second frame hid a +1 %-per-10-frames slowdown: {why}")
        self.assertGreater(V.r1_slope(times), V.R1_SLOPE_MAX)
        flat = [80.0, 46.0] + [40.0] * 28
        self.assertTrue(V.r1_ok(rows, flat, GV.parse_cycles_log(""))[0])
        # Theil-Sen: one outlier frame does not tilt the trend.
        spike = [40.0] * 10 + [400.0] + [40.0] * 10
        self.assertAlmostEqual(V.theil_sen_slope(spike), 0.0)

    def test_error_lines_only_from_cycles_and_render(self):
        self.assertFalse(GV.run_ok(0, "00:02.1  cycles           | ERROR Illegal address in cuCtxSynchronize()"))
        self.assertFalse(GV.run_ok(0, "00:02.1  render           | ERROR Failed to write the frame"))
        self.assertFalse(GV.run_ok(0, "00:02.1  cycles           | FATAL device lost"))
        # Benign loggers: an add-on or the image editor reporting an error is not a render failure.
        self.assertTrue(GV.run_ok(0, "00:00.4  bke.addon        | ERROR Add-on not found: 'x'"))
        self.assertTrue(GV.run_ok(0, "00:00.4  image            | ERROR Cannot read thumbnail"))

    def test_hog_single_frame_deadline(self):
        times = [{"frame": f, "pre": 10.0 * i, "post": 10.0 * i + 9.0} for i, f in enumerate(range(1, 7))]
        self.assertEqual(GV.hog_ready_deadline(times, start=3, end=3), times[3]["post"])
        self.assertEqual(GV.hog_ready_deadline(times, start=2, end=4), times[4]["pre"])

    def test_bad_frames_fail_without_a_verdict(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "logs").mkdir()
            log = d / "logs" / "t.log"
            log.write_text(frame_log([(1, ""), (2, "")]), encoding="utf-8")
            fdir = d / "frames" / "t"
            fdir.mkdir(parents=True)
            np.save(fdir / "0001.npy", np.zeros((4, 4, 4), dtype=np.float32))
            rec = {"tag": "t", "config": "c", "ok": True, "log": str(log), "gpu_csv": "", "verdict": "none",
                   "hog_events": []}
            item = GV.analyze_record(rec, read=lambda path: np.load(path))
            self.assertIs(item["pass"], False)
            self.assertEqual(item["bad_frames"], {1: "black"})

    def test_sampler_clears_stale_stop_file(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "s.csv"
            stale = Path(str(csv) + ".stop")
            stale.write_text("stop", encoding="utf-8")
            SMP.clear_stop_file(csv)
            self.assertFalse(stale.exists())


class HogTest(unittest.TestCase):
    def test_hog_child_args(self):
        cmd = HOG.command("C:/b/bevel.exe", mb=3000, device="OPTIX", script="C:/t/bevel_vram_hog.py")
        self.assertEqual(cmd[0], "C:/b/bevel.exe")
        self.assertIn("-b", cmd)
        self.assertIn("--factory-startup", cmd)
        self.assertEqual(cmd[cmd.index("--python") + 1], "C:/t/bevel_vram_hog.py")
        tail = cmd[cmd.index("--") + 1:]
        self.assertEqual(tail, ["--mb", "3000", "--device", "OPTIX"])
        self.assertEqual(HOG.parse_args(tail), {"mb": 3000, "device": "OPTIX", "parent_pid": None,
                                                "max_minutes": HOG.MAX_MINUTES, "parent_created": None})
        # Image count: 6144x6144 byte4 = 144 MiB each, at least one.
        self.assertEqual(HOG.image_count(3000), round(3000 / 144))
        self.assertEqual(HOG.image_count(1), 1)
        self.assertEqual(HOG.parse_ready("HOG_READY 2880 t=12.5"), 2880)
        self.assertIsNone(HOG.parse_ready("HOG_BUILT images=20"))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    unittest.main(argv=[sys.argv[0]] + argv, exit=True)


if __name__ == "__main__":
    main()
