# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Pure-Python verdict functions for the Bevel benchmark gate (no Blender import)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import statistics
from typing import Sequence

TIME_TOL_FLOOR = 0.02
NOISY_CV = 0.03
MIN_RENDER_SEC = 2.0
REPEAT_NOISY = 0.03
IDENTITY_MARGIN_DB = 6.0
IDENTITY_CAP_DB = 74.0
ENERGY_TOL = 0.01
ENERGY_TOL_VS_STOCK = 0.005
LOOK_TOL = 0.01
EFF_TARGET_MIN = 1.0
EFF_OTHER_MIN = 0.97
DETAIL_TARGET_MAX = 0.95
DETAIL_OTHER_MAX = 1.02


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOISY = "NOISY"
    BUSY = "BUSY"
    SKIPPED = "SKIPPED"


@dataclass(frozen=True)
class TimingStats:
    n: int
    min: float
    median: float
    cv: float


def timing_stats(warm_times: Sequence[float]) -> TimingStats:
    """Summarize warm render times; cv is population std / mean."""
    if len(warm_times) < 2:
        raise ValueError("timing_stats needs at least 2 samples")
    mean = statistics.fmean(warm_times)
    cv = statistics.pstdev(warm_times) / mean if mean else 0.0
    return TimingStats(
        n=len(warm_times),
        min=min(warm_times),
        median=statistics.median(warm_times),
        cv=cv,
    )


def time_tolerance(stock: TimingStats) -> float:
    return max(TIME_TOL_FLOOR, 2 * stock.cv)


def repeat_ratio(stock: TimingStats, repeat: TimingStats) -> float:
    """Between-process timing noise: |repeat.min / stock.min - 1| for two stock processes."""
    return abs(repeat.min / stock.min - 1)


def time_tolerance_with_repeat(stock: TimingStats, repeat: TimingStats | None) -> float:
    """max(2 %, 2 cv, between-process repeat ratio) when a usable stock_repeat exists."""
    tol = time_tolerance(stock)
    return tol if repeat is None else max(tol, repeat_ratio(stock, repeat))


def is_noisy(stock: TimingStats) -> bool:
    return stock.cv > NOISY_CV or stock.median < MIN_RENDER_SEC


def identity_threshold_db(repeat_psnr_db: float) -> float:
    if math.isinf(repeat_psnr_db):
        return IDENTITY_CAP_DB
    return min(repeat_psnr_db - IDENTITY_MARGIN_DB, IDENTITY_CAP_DB)


def identity_ok(device: str, max_abs: float, psnr_db: float, repeat_psnr_db: float | None) -> bool:
    if device.upper() == "CPU":
        return max_abs == 0.0
    if repeat_psnr_db is None:
        raise ValueError("GPU identity check needs repeat_psnr_db")
    return psnr_db >= identity_threshold_db(repeat_psnr_db)


def look_ok(mean_ratio: float) -> bool:
    """Production CPU look check: config mean luminance within 1 % of stock's."""
    return abs(mean_ratio - 1) <= LOOK_TOL


def tax_ok(cfg: TimingStats, stock: TimingStats, tolerance: float | None = None) -> bool:
    tol = time_tolerance(stock) if tolerance is None else tolerance
    return cfg.min <= stock.min * (1 + tol)


def energy_ok(mean_ratio: float, biased: bool) -> bool:
    if biased:
        return True
    return abs(mean_ratio - 1) <= ENERGY_TOL


def energy_rule(mean_ratio: float, stock_mean_ratio: float | None) -> str | None:
    """Which energy rule `mean_ratio` (vs the converged ref) passes: "absolute" (within ENERGY_TOL of
    the ref) or "stock-relative" (within ENERGY_TOL_VS_STOCK of the same scene's stock row, for a ref
    that is itself not converged); None when it passes neither. Without a stock row: absolute only."""
    if energy_ok(mean_ratio, False):
        return "absolute"
    if stock_mean_ratio is not None and abs(mean_ratio - stock_mean_ratio) <= ENERGY_TOL_VS_STOCK:
        return "stock-relative"
    return None


def efficiency(relmse_stock: float, t_stock: float, relmse_cfg: float, t_cfg: float) -> float:
    return (relmse_stock * t_stock) / (relmse_cfg * t_cfg)


def efficiency_ok(eff: float, targeted: bool) -> bool:
    return eff > EFF_TARGET_MIN if targeted else eff >= EFF_OTHER_MIN


def detail_ok(e_cfg: float, e_stock: float, targeted: bool) -> bool:
    """Denoised detail (`bevel_metrics.detail_error`, lower is better) vs stock's, inclusive:
    a targeted scene must cut it by 5 % (E_cfg <= 0.95 E_stock), others may lose 2 % at most."""
    return e_cfg <= (DETAIL_TARGET_MAX if targeted else DETAIL_OTHER_MAX) * e_stock


# ==============================================================================
# Sequence (temporal) gate thresholds
# ==============================================================================

TEMPORAL_GAIN_STATIC_MIN = 2.0
TEMPORAL_GAIN_MOVING_MIN = 1.5
TEMPORAL_BIAS_TOL = 0.01
TEMPORAL_BIAS_VS_STOCK_TOL = 0.005
TEMPORAL_BIAS_MIN_FRACTION = 0.005
TEMPORAL_RESIDUAL_GAIN_MIN = 0.03
TEMPORAL_RESIDUAL_GAIN_MIN_GLOSSY = 0.0
TEMPORAL_RESIDUAL_REGIONS = {"all": TEMPORAL_RESIDUAL_GAIN_MIN, "diffuse": TEMPORAL_RESIDUAL_GAIN_MIN,
                             "glossy": TEMPORAL_RESIDUAL_GAIN_MIN_GLOSSY}
TEMPORAL_DETAIL_MAX = 1.02
TEMPORAL_EFF_MIN = 1.0


def temporal_gain_ok(gain: float, static: bool) -> bool:
    """Denoised effective gain (`equivalent_spp / spp`): >= 2.0 on the static shot, >= 1.5 moving."""
    return gain >= (TEMPORAL_GAIN_STATIC_MIN if static else TEMPORAL_GAIN_MOVING_MIN)


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def temporal_bias_ok(bias: dict, fractions: dict, stock_bias: dict | None = None
                     ) -> tuple[bool, list[str], dict[str, str]]:
    """Every region holding >= 0.5 % of the pixels passes one of two rules:
    `absolute` |bias_test| <= 1 %, or `vs_stock` |bias_test| <= |bias_stock| + 0.5 % (one-sided: the
    test may not be more biased than per-frame stock plus 0.5 %; being closer to the reference
    than stock never fails).

    Returns (ok, failing regions, {region: "absolute" | "vs_stock" | "fail" | "not judged"});
    a nan bias on a judged region fails."""
    bad, rules = [], {}
    for region, b in bias.items():
        if fractions.get(region, 0.0) < TEMPORAL_BIAS_MIN_FRACTION:
            rules[region] = "not judged"
            continue
        s = (stock_bias or {}).get(region)
        if _finite(b) and abs(b) <= TEMPORAL_BIAS_TOL:
            rules[region] = "absolute"
        elif _finite(b) and _finite(s) and abs(b) <= abs(s) + TEMPORAL_BIAS_VS_STOCK_TOL:
            rules[region] = "vs_stock"
        else:
            rules[region] = "fail"
            bad.append(region)
    return not bad, bad, rules


def temporal_residual_gain(excess_stock: float, excess_test: float, raw_stock: float) -> float | None:
    """Normalised residual improvement `(excess_stock - excess_test) / residual_stock_raw`, where
    `residual_stock_raw` is per-frame stock's un-subtracted warped residual in the region. None when
    the raw residual is <= 0 or non-finite (no scale to normalise by)."""
    if not _finite(raw_stock) or raw_stock <= 0.0:
        return None
    return (excess_stock - excess_test) / raw_stock


def temporal_residual_ok(test_excess: dict, stock_excess: dict, stock_raw: dict
                         ) -> tuple[str, list[str], dict[str, float | None]]:
    """Residual verdict on the normalised gain: >= 0.03 on `diffuse` and `all`, >= 0.0 on `glossy`.

    A region whose excess residuals are missing or nan on either side is absent (e.g. no glossy
    pixels) and not judged. A present region whose stock raw residual is <= 0 or non-finite cannot
    be judged: the verdict is SKIPPED (unless another region FAILs). Returns (verdict, failing or
    unjudgeable regions with reasons, {region: gain_r or None})."""
    bad, skipped, gains = [], [], {}
    for region, need in TEMPORAL_RESIDUAL_REGIONS.items():
        t, s = test_excess.get(region), stock_excess.get(region)
        if not (_finite(t) and _finite(s)):
            continue
        g = temporal_residual_gain(s, t, stock_raw.get(region))
        gains[region] = g
        if g is None:
            skipped.append(f"{region}: stock raw residual {stock_raw.get(region)!r} not > 0")
        elif g < need:
            bad.append(region)
    if bad:
        return "FAIL", bad, gains
    if skipped:
        return "SKIPPED", skipped, gains
    return "PASS", [], gains


def temporal_detail_ok(e_test: float, e_stock: float) -> bool:
    """Moving shot: detail_error <= 1.02 x per-frame stock's."""
    return e_test <= TEMPORAL_DETAIL_MAX * e_stock


def stock_time_at(spp: float, times: dict) -> float:
    """Per-frame stock time at `spp`, linear in spp through the ladder's `{spp: seconds}` (end
    segments extended; a one-point ladder scales proportionally)."""
    pts = sorted((float(s), float(t)) for s, t in times.items())
    if not pts:
        raise ValueError("empty time ladder")
    if len(pts) == 1:
        s0, t0 = pts[0]
        return t0 * spp / s0
    if spp <= pts[0][0]:
        (s0, t0), (s1, t1) = pts[0], pts[1]
    elif spp >= pts[-1][0]:
        (s0, t0), (s1, t1) = pts[-2], pts[-1]
    else:
        i = next(i for i in range(1, len(pts)) if spp <= pts[i][0])
        (s0, t0), (s1, t1) = pts[i - 1], pts[i]
    return t0 + (spp - s0) * (t1 - t0) / (s1 - s0)


def temporal_efficiency(t_stock_equiv: float, t_temporal_total: float) -> float:
    """Stock time per frame at the equivalent spp / temporal time per frame (bake + replay)."""
    return t_stock_equiv / t_temporal_total


def temporal_efficiency_ok(eff: float) -> bool:
    return eff > TEMPORAL_EFF_MIN


# Tolerance bounds when comparing STABLE mode against a reference implementation.
STABLE_GAIN_FRAC = 0.95
STABLE_GAIN_R_SLACK = 0.03
STABLE_BIAS_DIFF_MAX = 0.005
STABLE_DETAIL_FRAC = 1.01


def stable_matches_tstable(m_stable: dict, m_tstable: dict) -> tuple[bool, list[str]]:
    """Check whether Bevel's STABLE mode matches a reference output. Metrics dicts carry `gain`, `gain_r`
    ({region: normalised residual gain}), `bias` ({region: bias}), `fractions` (judged regions:
    >= 0.5 % of pixels; all when absent) and `detail`. Returns (ok, reasons for failing).

    gain >= 0.95 x tstable's; `diffuse` and `all` gain_r >= tstable's - 0.03; every judged region's
    |bias_stable - bias_tstable| <= 0.005; detail <= 1.01 x tstable's (when both are known)."""
    why = []
    gs, gt = m_stable.get("gain"), m_tstable.get("gain")
    if not (_finite(gs) and _finite(gt)):
        why.append(f"gain not finite ({gs!r} vs {gt!r})")
    elif gs < STABLE_GAIN_FRAC * gt:
        why.append(f"gain {gs:.4g} < {STABLE_GAIN_FRAC} x {gt:.4g}")
    rs, rt = m_stable.get("gain_r") or {}, m_tstable.get("gain_r") or {}
    for region in ("diffuse", "all"):
        a, b = rs.get(region), rt.get(region)
        if not (_finite(a) and _finite(b)):
            why.append(f"gain_r {region} not finite ({a!r} vs {b!r})")
        elif a < b - STABLE_GAIN_R_SLACK:
            why.append(f"gain_r {region} {a:.4g} < {b:.4g} - {STABLE_GAIN_R_SLACK}")
    fr = m_tstable.get("fractions") or {}
    bs, bt = m_stable.get("bias") or {}, m_tstable.get("bias") or {}
    for region in sorted(set(bs) | set(bt)):
        if fr and fr.get(region, 0.0) < TEMPORAL_BIAS_MIN_FRACTION:
            continue
        a, b = bs.get(region), bt.get(region)
        if not (_finite(a) and _finite(b)):
            why.append(f"bias {region} not finite ({a!r} vs {b!r})")
        elif abs(a - b) > STABLE_BIAS_DIFF_MAX:
            why.append(f"bias {region} differs by {abs(a - b):.4f} > {STABLE_BIAS_DIFF_MAX}")
    ds, dt = m_stable.get("detail"), m_tstable.get("detail")
    if _finite(ds) and _finite(dt) and ds > STABLE_DETAIL_FRAC * dt:
        why.append(f"detail {ds:.4g} > {STABLE_DETAIL_FRAC} x {dt:.4g}")
    return not why, why


# BEVEL: BV-B5-0 begin
def anim_time_ok(t_cfg: float | None, t_ref: float | None, tol: float) -> bool:
    """Animation wall time (seconds per output frame) of a config within `tol` of its reference
    (Block 5 "no tax when off" and "must not be slower"); a missing time is never ok."""
    if t_cfg is None or t_ref is None or not (t_cfg == t_cfg and t_ref == t_ref) or t_ref <= 0:
        return False
    return t_cfg <= t_ref * (1.0 + tol)
# BEVEL: BV-B5-0 end


# BEVEL: BV-B9-0 begin
# ------------------------------------------------------------------------------
# Block 9 VRAM and reliability verdicts (R1 / R3 / R4). Frame rows come from
# `bevel_gate_vram.vram_per_frame` ({frame, after_mb, peak_mb}); `log` from
# `bevel_gate_vram.parse_cycles_log`; frame times are seconds per frame in frame order.
# ------------------------------------------------------------------------------

R1_GROWTH_MAX = 0.02      # VRAM after each frame, frame 2 to the second-to-last
R1_SLOPE_MAX = 0.005      # frame-time slope per 10 frames, as a fraction of the median
R3_RECOVERY_TOL = 0.03    # frames after the hog within 3 % of the pre-hog median...
R3_RECOVERY_WITHIN = 2    # ...from at most 2 frames after it left
R4_PEAK_MARGIN_MB = 512   # peak <= total - 512 MiB


def baseline_growth(rows: Sequence[dict]) -> float | None:
    """(after[last] - after[2]) / after[2] over the frames' "VRAM after" values, from the second
    frame (the first carries the first-frame allocations) to the second-to-last (the last one's
    "after" sample lands in the process teardown). None with fewer than 4 frames."""
    vals = [r.get("after_mb") for r in rows]
    if len(vals) < 4:
        return None
    first, last = vals[1], vals[-2]
    if not first or last is None:
        return None
    return (last - first) / first


def time_slope(frame_times: Sequence[float]) -> float | None:
    """Least-squares slope of the frame times, per 10 frames, as a fraction of their median."""
    n = len(frame_times)
    if n < 2:
        return None
    xs = range(n)
    mx = (n - 1) / 2.0
    my = sum(frame_times) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, frame_times)) / sxx
    med = statistics.median(frame_times)
    return (slope * 10.0) / med if med > 0 else None


def recovered(frame_times: Sequence[float], hog_end_frame: int, pre_median: float,
              tol: float = R3_RECOVERY_TOL, within: int = R3_RECOVERY_WITHIN) -> bool:
    """After the hog left (`hog_end_frame`: index of the last frame it was alive in), the frame time
    is back within `tol` of `pre_median` no later than `within` frames after it, and stays there."""
    after = list(frame_times[hog_end_frame + 1:])
    if not after:
        return False
    limit = pre_median * (1.0 + tol)
    back = next((i for i, t in enumerate(after) if t <= limit), None)
    if back is None or back >= within:
        return False
    return all(t <= limit for t in after[back:])


R1_WARMUP_FACTOR = 1.2  # a leading frame slower than 1.2x the median of the last half is warm-up


def steady_start(frame_times: Sequence[float]) -> int:
    """Index of the first steady frame: leading frames slower than `R1_WARMUP_FACTOR` x the median of
    the last half are warm-up (cold sync, kernels, first allocations, or a second slow frame),
    at most the first third."""
    n = len(frame_times)
    if n < 3:
        return 0
    ref = statistics.median(frame_times[n // 2:])
    start = 0
    while start < n // 3 and frame_times[start] > R1_WARMUP_FACTOR * ref:
        start += 1
    return start


def theil_sen_slope(values: Sequence[float]) -> float | None:
    """Median of the pairwise slopes (per frame), so a single slow frame does not tilt it."""
    n = len(values)
    if n < 2:
        return None
    slopes = [(values[j] - values[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    return statistics.median(slopes)


def r1_slope(frame_times: Sequence[float]) -> float | None:
    """The trend R1 judges (and reports): Theil-Sen from the first steady frame, per 10 frames, as a
    fraction of the median."""
    steady = list(frame_times)[steady_start(frame_times):]
    slope = theil_sen_slope(steady)
    if slope is None:
        return None
    med = statistics.median(steady)
    return (slope * 10.0) / med if med > 0 else None


def r1_ok(rows: Sequence[dict], frame_times: Sequence[float], log: dict) -> tuple[bool, list[str]]:
    """R1 (long Persistent Data sequence): no VRAM growth, no slowdown, no allocation failure or
    fatal error. The first frame is cold (sync, kernels, first allocations) and is left out of the
    slope as of the growth (a cold first frame can mask a gradual per-frame slowdown)."""
    why = []
    growth = baseline_growth(rows)
    if growth is None:
        why.append("VRAM growth: not enough frames with a VRAM sample")
    elif growth > R1_GROWTH_MAX:
        why.append(f"VRAM grows {growth:.1%} > {R1_GROWTH_MAX:.0%}")
    slope = r1_slope(frame_times)
    if slope is None:
        why.append("frame-time slope: not enough frames")
    elif slope > R1_SLOPE_MAX:
        why.append(f"frame time grows {slope:.2%} per 10 frames > {R1_SLOPE_MAX:.1%}")
    if log.get("alloc_failures"):
        why.append(f"{log['alloc_failures']} allocation failure(s)")
    if log.get("fatal_errors"):
        why.append(f"{log['fatal_errors']} fatal error line(s)")
    return not why, why


def r3_ok(frame_times: Sequence[float], hog_end_frame: int, pre_median: float, log: dict,
          per_frame: dict) -> tuple[bool, list[str]]:
    """R3 (second process takes VRAM mid-sequence): no allocation failure, the frame time recovers
    after the hog left, the reclaim latch disabled at most once, and at most one frame after the hog
    left promotes (one reclaim cycle). `per_frame` maps frame index -> `parse_cycles_log` of it."""
    why = []
    if log.get("alloc_failures"):
        why.append(f"{log['alloc_failures']} allocation failure(s)")
    if log.get("fatal_errors"):
        why.append(f"{log['fatal_errors']} fatal error line(s)")
    if not recovered(frame_times, hog_end_frame, pre_median):
        why.append("frame time did not recover within "
                   f"{R3_RECOVERY_WITHIN} frames to {R3_RECOVERY_TOL:.0%} of the pre-hog median")
    if log.get("latch_disabled_count", 0) > 1:
        why.append(f"reclaim latch disabled {log['latch_disabled_count']} times")
    cycles = [i for i, p in per_frame.items() if i > hog_end_frame and p.get("reclaim_promotions")]
    if len(cycles) > 1:
        why.append(f"reclaim promoted in {len(cycles)} frames after the hog left: {sorted(cycles)}")
    return not why, why


def r4_ok(log: dict, rows: Sequence[dict], total_mb: int) -> tuple[bool, list[str]]:
    """R4 (OIDN GPU sequence): the denoiser is created once, and the peak VRAM leaves 512 MiB."""
    why = []
    if log.get("denoiser_created") != 1:
        why.append(f"denoiser created {log.get('denoiser_created')} times (1 expected)")
    peaks = [r["peak_mb"] for r in rows if r.get("peak_mb") is not None]
    if not peaks:
        why.append("no VRAM peak sampled")
    elif max(peaks) > total_mb - R4_PEAK_MARGIN_MB:
        why.append(f"peak {max(peaks)} MiB > total {total_mb} - {R4_PEAK_MARGIN_MB} MiB")
    return not why, why
# BEVEL: BV-B9-0 end


# BEVEL: BV-B10-0 begin
# ==============================================================================
# Fast Cut-Out Shadows gate thresholds
# ==============================================================================
OMM_SPEED_BARS: dict[tuple[str, str], float] = {
    ("4070", "OPTIX"): 0.15,
    ("3080", "OPTIX"): 0.10,
    ("3080", "CUDA"): 0.066,
    ("main", "CPU"): 0.034,
}
OMM_FOLIAGE_B_PARTIAL = 0.10
OMM_SPEED_INFO_ROWS = {("3080", "OPTIX", "foliage_b"), ("3080", "CUDA", "foliage_b")}
OMM_EQUAL_QUALITY_TOL = 0.03
OMM_LOOK_MEAN_TOL = 0.005
OMM_LOOK_REGION_TOL = 0.02
OMM_GPU_VS_CPU_UNKNOWN_MAX = 1e-5
OMM_VRAM_SLACK_MIB = 16.0


def omm_speedup(t_off: float, t_on: float) -> float:
    """Fraction of time saved: 1 - t_on / t_off (positive = faster)."""
    if not (_finite(t_off) and _finite(t_on) and t_off > 0):
        raise ValueError(f"bad times off={t_off!r} on={t_on!r}")
    return 1.0 - t_on / t_off


def omm_speed_verdict(gpu: str, device: str, scene: str, t_off: float, t_on: float,
                      relmse_off: float | None = None, relmse_on: float | None = None,
                      foliage_a_passed: bool | None = None, force_no_quality: bool = False) -> str:
    """One speed row: PASS when the saving reaches the row's bar at equal quality, FAIL when slower
    or below the bar, PARTIAL for the 4070 foliage_b row between 10 % and 15 % when foliage_a
    passed, INFO for non-gated rows."""
    bar = OMM_SPEED_BARS.get((gpu, device.upper()))
    if bar is None:
        return "SKIPPED"
    if (gpu, device.upper(), "foliage_b") in OMM_SPEED_INFO_ROWS and "foliage_b" in scene.lower():
        return "INFO"
    s = omm_speedup(t_off, t_on)
    if not force_no_quality:
        if relmse_off is None or relmse_on is None:
            return "SKIPPED"
        if not (_finite(relmse_off) and _finite(relmse_on) and relmse_off > 0):
            return "FAIL"
        if relmse_on > relmse_off * (1.0 + OMM_EQUAL_QUALITY_TOL):
            return "FAIL"
    if s >= bar:
        return "PASS"
    if (gpu, device.upper()) == ("4070", "OPTIX") and "foliage_b" in scene.lower() and s >= OMM_FOLIAGE_B_PARTIAL \
            and foliage_a_passed:
        return "PARTIAL"
    return "FAIL"


def omm_look_row(verdicts: Sequence[dict]) -> str:
    """Look identity over scenes / devices (each a `bevel_metrics.look_identity_verdict` result)."""
    if not verdicts:
        return "SKIPPED"
    vs = [v["verdict"] for v in verdicts]
    if "FAIL" in vs:
        return "FAIL"
    if "INVALID" in vs:
        return "INVALID"
    return "PASS"


def omm_bake_row(violations: int, transparent_opaque_flips: int, known_unknown_diffs: int,
                 total_blocks: int) -> str:
    """Bake verify: 0 violations on the device; GPU vs CPU only known <-> UNKNOWN differences, on at
    most 1e-5 of the blocks; any TRANSPARENT <-> OPAQUE conflict fails."""
    if total_blocks <= 0:
        return "SKIPPED"
    ok = (violations == 0 and transparent_opaque_flips == 0
          and known_unknown_diffs <= OMM_GPU_VS_CPU_UNKNOWN_MAX * total_blocks)
    return "PASS" if ok else "FAIL"


def omm_vram_row(peak_on_mib: float, peak_off_mib: float, resident_mib: float, gas_growth_mib: float,
                 spilled: bool, untiled_changed: bool) -> str:
    """peak(on) - peak(off) <= resident + GAS growth + 16 MiB, no host spill, untiled unchanged."""
    ok = (peak_on_mib - peak_off_mib <= resident_mib + gas_growth_mib + OMM_VRAM_SLACK_MIB
          and not spilled and not untiled_changed)
    return "PASS" if ok else "FAIL"


def omm_overall(rows: dict[str, str], approved_partial: bool = False) -> str:
    """Combine the rows: any FAIL -> FAIL; any INVALID or SKIPPED -> INCOMPLETE; PARTIAL -> PARTIAL
    unless approved; else PASS. INFO rows are reported only."""
    rows = {k: v for k, v in rows.items() if v != "INFO"}
    vals = list(rows.values())
    if "FAIL" in vals:
        return "FAIL"
    if "INVALID" in vals or "SKIPPED" in vals:
        return "INCOMPLETE"
    partial = [k for k, v in rows.items() if v == "PARTIAL"]
    if any("foliage_b" not in k.lower() for k in partial):
        return "FAIL"
    if partial and not approved_partial:
        return "PARTIAL"
    return "PASS"
# BEVEL: BV-B10-0 end
