# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Block 9 VRAM and reliability gate (BEVEL: BV-B9-0): orchestrator for R1-R6 and the VRAM rows.

Run with Blender's bundled Python (`analyze` reads the output frames through OpenImageIO):

    python bevel_gate_vram.py run --machine render --device OPTIX --bevel <bevel.exe> --out <dir> \\
        --shots seq_a --configs defaults,feat:bevel_pipe_vram_hygiene=1 --format png16 --keep \\
        [--verdict r1|r3|r4|none] [--hog-frames 14 21 --hog-mb 3072] [--log-level debug]
    python bevel_gate_vram.py analyze --out <dir> [--compare "<cfg>~<ref>[~<ref_repeat>]" ...]

`run` plans scene x config jobs with the animation gate's grammar (`bevel_gate_anim.select_items` /
`plan_jobs`: `stock`, `bstock`, `alloff`, `defaults`, `feat:` / `solo:` property configs, shots from
`gate_scenes.local.json`) and renders each in a fresh isolated Blender process through
`bevel_gate_anim_bench.py` (a real `render(animation=True)`), with:
- `--debug-cycles --log-level <level>` (debug by default: Cycles' host-memory spill lines are debug),
  the whole log kept in `logs/<tag>.log`
- the `nvidia-smi` sampler (`bevel_vram_sampler.py`, 100 ms) in `logs/<tag>.gpu.csv`
- the bench's live frame markers (`GATE_FRAME render_pre|render_post <frame> <epoch>`), which align
  frames with the samples and drive the optional second-process hog (`bevel_vram_hog.py`): started
  when frame A begins, killed when frame B ends (`--hog-frames A B`, `--hog-mb`)
- `--max-minutes` (default 58): the job is killed past it (secondary GPU node rule: no run over an hour)

`analyze` parses each job: per-frame times, VRAM after/peak per frame (`vram_per_frame`), the Cycles
log (`parse_cycles_log`, per frame too) and the job's verdict (`bevel_gate_verdict.r1_ok` / `r3_ok` /
`r4_ok`). A verdict is INVALID (never PASS) when the VRAM samples do not cover the frames
(`sample_coverage`) or, for R3, when the hog did not start, never reported HOG_READY in its window
or the VRAM did not rise by half its size (`hog_effective`). A run with a fatal error line (allocation
failure, CUDA error, OPTIX_ERROR, a Blender "Error:" report) fails even with exit code 0 (`run_ok`).
`--compare cfg~ref[~ref2]` (`~`: configs contain `:`) scores every common frame by PSNR against the
reference config's frames (kept with `--keep`); with `ref2` (a repeat of the reference) the frame must
reach the gate's shared identity threshold for that repeat floor (`bevel_gate_verdict.
identity_threshold_db`: floor - 6 dB, capped at 74 dB). Writes `vram_report.json` / `.md`; exit 0 when
every judged item passes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bevel_gate as G
import bevel_gate_anim as A
import bevel_gate_verdict as V
import bevel_vram_hog as HOG
import bevel_vram_sampler as SMP

# Re-exported pure statistics (defined with the verdicts).
baseline_growth = V.baseline_growth
time_slope = V.time_slope
recovered = V.recovered

MiB = 1 << 20
COVERAGE_MIN = 0.8        # frames with a VRAM sample inside them
COVERAGE_MAX_GAP_S = 2.0  # the sampler stayed alive (100 ms polls)
HOG_RISE_MIN = 0.5        # the VRAM rose by at least half the hog's size while it was up

# Searched anywhere in a line since stdout and stderr share the log and a marker can land after
# another stream's partial line.
RE_MARKER = re.compile(r"GATE_FRAME (render_pre|render_post) (-?\d+) ([0-9]+\.[0-9]+)")
RE_CREATED = re.compile(r"Bevel: denoiser created \(#\d+\)")
RE_PROMOTED = re.compile(r"Bevel VRAM reclaim: promoted (\d+) MiB")
RE_LATCH = re.compile(r"reclaim disabled for this session")
RE_SPILL = re.compile(r"Move memory from device to host: |Buffer allocate: .* in host memory")
RE_ALLOC_FAIL = re.compile(r"System is out of GPU|failed, out of device|CUDA_ERROR_OUT_OF_MEMORY|"
                           r"Out of GPU memory|Out of memory in cu")
# Fatal: allocation failures, CUDA / OptiX errors, CLOG ERROR / FATAL lines (`cycles | ERROR Illegal
# address in cuCtxSynchronize()`), OIDN errors, host out of memory and Blender's error reports.
# CLOG ERROR / FATAL only from the render loggers (`cycles`, `render*`): an add-on or the image
# editor reporting an error is not a render failure.
RE_FATAL = re.compile(RE_ALLOC_FAIL.pattern + r"|CUDA error|OPTIX_ERROR|OIDN error|\bOut of memory\b|"
                      r"^\S+\s+(?:cycles|render)\S*\s+\| (?:ERROR|FATAL) |^Error: ", re.MULTILINE)
RE_POOL = re.compile(r"Bevel path pool: (?:re-sizing [^,]*, )?concurrent states (\d+) -> (\d+)")
RE_HOG_READY = re.compile(r"HOG_READY (\d+) t=([0-9.]+)")
RE_PARKED = re.compile(r"Bevel arbiter: parked idle F12 session")
RE_RESUMED = re.compile(r"Bevel arbiter: resumed parked F12 session")
RE_DENOISER_PHASE = re.compile(r"\|\s+Denoiser\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$", re.MULTILINE)


# ==============================================================================
# pure functions (unit tested)
# ==============================================================================

def parse_frame_marker(line: str) -> tuple[str, int, float] | None:
    m = RE_MARKER.search(line)
    return (m.group(1), int(m.group(2)), float(m.group(3))) if m else None


def scan_markers(carry: str, new_text: str) -> tuple[list[tuple[str, int, float]], str]:
    """Markers in the complete lines of `carry + new_text`; the trailing partial line is carried to
    the next read so a marker split across two reads is never lost."""
    text = carry + new_text
    cut = text.rfind("\n")
    if cut < 0:
        return [], text
    found = [(m.group(1), int(m.group(2)), float(m.group(3))) for m in RE_MARKER.finditer(text[:cut])]
    return found, text[cut + 1:]


def run_ok(rc: int, text: str) -> bool:
    """Exit code 0 and no fatal line in the log."""
    return rc == 0 and RE_FATAL.search(text) is None


def parse_cycles_log(text: str) -> dict:
    """Counts of the Block 9 lines in a Cycles log (`--debug-cycles --log-level debug`)."""
    promoted = [int(m) for m in RE_PROMOTED.findall(text)]
    latch = len(RE_LATCH.findall(text))
    return {
        "denoiser_created": len(RE_CREATED.findall(text)),
        "reclaim_promoted_bytes": sum(promoted) * MiB,
        "reclaim_promotions": len(promoted),
        "spill_events": len(RE_SPILL.findall(text)),
        "alloc_failures": len(RE_ALLOC_FAIL.findall(text)),
        "fatal_errors": sum(1 for line in text.splitlines() if RE_FATAL.search(line)),
        "latch_disabled": latch > 0,
        "latch_disabled_count": latch,
        "pool_states": [(int(a), int(b)) for a, b in RE_POOL.findall(text)],
        "parked": len(RE_PARKED.findall(text)),
        "resumed": len(RE_RESUMED.findall(text)),
        "denoiser_phase": [float(m.group(1)) for m in RE_DENOISER_PHASE.finditer(text)],
    }


def _frame_segments(text: str) -> dict[int, list[str]]:
    """Log lines per frame: from its render_pre marker to the next frame's render_pre (the frame's
    own render, its post-processing and the inter-frame work belong to it)."""
    segs: dict[int, list[str]] = {}
    cur: int | None = None
    for line in text.splitlines():
        mk = parse_frame_marker(line)
        if mk and mk[0] == "render_pre":
            cur = mk[1]
            segs.setdefault(cur, [])
            line = line[:RE_MARKER.search(line).start()]  # the text before a mid-line marker
        if cur is not None and line:
            segs[cur].append(line)
    return segs


def parse_cycles_log_per_frame(text: str) -> dict[int, dict]:
    return {f: parse_cycles_log("\n".join(lines)) for f, lines in _frame_segments(text).items()}


def frame_times_from_log(text: str) -> list[dict]:
    """[{frame, pre, post, seconds}] in frame order, from the live markers (last pre/post of each)."""
    pre: dict[int, float] = {}
    post: dict[int, float] = {}
    order: list[int] = []
    for m in RE_MARKER.finditer(text):
        ev, frame, t = m.group(1), int(m.group(2)), float(m.group(3))
        if frame not in order:
            order.append(frame)
        (pre if ev == "render_pre" else post)[frame] = t
    out = []
    for f in order:
        if f in pre and f in post:
            out.append({"frame": f, "pre": pre[f], "post": post[f], "seconds": post[f] - pre[f]})
    return out


def vram_per_frame(samples: list[dict], frame_times: list[dict]) -> list[dict]:
    """Per frame: `after_mb` = the first sample at or after render_post, `peak_mb` = the highest
    sample between render_pre and render_post (None without samples there)."""
    rows = []
    for ft in frame_times:
        inside = [s["used_mb"] for s in samples if ft["pre"] <= s["t"] <= ft["post"]]
        after = next((s["used_mb"] for s in samples if s["t"] >= ft["post"]), None)
        rows.append({"frame": ft["frame"], "after_mb": after,
                     "peak_mb": max(inside) if inside else None})
    return rows


def sample_coverage(samples: list[dict], frame_times: list[dict]) -> dict:
    """Whether the VRAM samples can judge the frames: a sample inside at least
    `COVERAGE_MIN` of the frames, the sampler alive from the first frame's start to the last frame's
    end (no gap over `COVERAGE_MAX_GAP_S`). The peak of a frame is a 100 ms poll: shorter spikes (an
    OIDN filter) can fall between two samples."""
    if not frame_times:
        return {"ok": False, "frames_with_peak": 0.0, "max_gap_s": None, "why": "no frames"}
    t0, t1 = frame_times[0]["pre"], frame_times[-1]["post"]
    ts = sorted(s["t"] for s in samples)
    with_peak = sum(1 for ft in frame_times if any(ft["pre"] <= t <= ft["post"] for t in ts))
    frac = with_peak / len(frame_times)
    inside = [t for t in ts if t0 <= t <= t1]
    edges = [t0] + inside + [t1]
    gap = max(b - a for a, b in zip(edges, edges[1:])) if ts else None
    alive = bool(ts) and ts[0] <= t0 + COVERAGE_MAX_GAP_S and ts[-1] >= t1
    ok = frac >= COVERAGE_MIN and gap is not None and gap <= COVERAGE_MAX_GAP_S and alive
    why = "" if ok else (f"{frac:.0%} of frames sampled, largest gap {gap} s, sampler "
                         f"{'alive' if alive else 'not alive over the frames'}")
    return {"ok": ok, "frames_with_peak": frac, "max_gap_s": gap, "why": why}


def hog_ready_time(text: str) -> float | None:
    m = RE_HOG_READY.search(text)
    return float(m.group(2)) if m else None


def hog_effective(events: list, hog_ready_t: float | None, samples: list[dict],
                  pre: tuple[float, float], during: tuple[float, float], hog_mb: int,
                  ready_deadline: float | None = None) -> tuple[bool, list[str]]:
    """Verify the hog actually took VRAM: it started, reported HOG_READY no later
    than `ready_deadline` (the start of the hog's last frame), was still running when the orchestrator
    killed it, and the median VRAM between HOG_READY and the kill (not the maximum: denoise spikes)
    stood at least half its size over the pre-hog median."""
    why = []
    events = events or []
    if not any(e[0] == "hog_start" for e in events):
        why.append("the hog never started")
    if any(e[0] == "hog_exited_early" for e in events):
        why.append("the hog had exited before the orchestrator killed it")
    deadline = during[1] if ready_deadline is None else ready_deadline
    if hog_ready_t is None:
        why.append("no HOG_READY from the hog")
    elif hog_ready_t > deadline:
        why.append(f"HOG_READY at {hog_ready_t:.1f} after the hog's last frame began ({deadline:.1f})")
    base = [s["used_mb"] for s in samples if pre[0] <= s["t"] <= pre[1]]
    held = [s["used_mb"] for s in samples
            if hog_ready_t is not None and hog_ready_t <= s["t"] <= during[1]]
    if not base or not held:
        why.append("no VRAM samples before or during the hog")
    else:
        rise = statistics.median(held) - statistics.median(base)
        if rise < HOG_RISE_MIN * hog_mb:
            why.append(f"VRAM held {rise:.0f} MiB over the pre-hog median (median while the hog ran) "
                       f"< {HOG_RISE_MIN:.0%} of the hog's {hog_mb} MiB")
    return not why, why


def hog_ready_deadline(times: list[dict], start: int, end: int) -> float:
    """By when HOG_READY must have arrived: the start of the hog's last frame, or for a one-frame hog
    window (`--hog-frames A A`) that frame's end."""
    return times[end]["post"] if start == end else times[end]["pre"]


def frame_problem(img, ref=None) -> str | None:
    """"nan" for a frame with a NaN, "black" for an all-black frame (RGB) unless the reference frame
    is black too, else None (after a device error, frames can render fast and black)."""
    import numpy as np
    if np.isnan(img).any():
        return "nan"
    if float(np.max(img[..., :3])) <= 0.0:
        if ref is not None and float(np.max(ref[..., :3])) <= 0.0:
            return None
        return "black"
    return None


def pre_hog_median(seconds: list[float], hog_start_index: int) -> float | None:
    """Median frame time before the hog, without the cold first frame when there are others."""
    pre = list(seconds[:hog_start_index])
    if len(pre) >= 2:
        pre = pre[1:]
    return statistics.median(pre) if pre else None


def frame_within_floor(psnr: float, floor: float | None) -> bool | None:
    """The gate's shared identity rule against a repeat floor."""
    if floor is None:
        return None
    return psnr >= V.identity_threshold_db(floor)


# ==============================================================================
# run
# ==============================================================================

def _read_new(log_path: Path, pos: int) -> tuple[int, str]:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(pos)
            chunk = f.read()
            return f.tell(), chunk
    except OSError:
        return pos, ""


def _kill(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.kill()
    if proc is not None:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass


def _run_job(job: dict, out: Path, env: dict, args) -> dict:
    tag, spec = job["tag"], job["scene"]
    rec = {"tag": tag, "scene": spec["name"], "config": job["config"], "verdict": args.verdict,
           "hog_frames": args.hog_frames, "hog_mb": args.hog_mb, "log_level": args.log_level}
    rec.update({k: job.get(k) for k in ("exe", "device", "res_div", "spp", "seed", "reduced", "threads",
                                         "denoise", "frames", "format", "feat", "isolated_user")})
    if spec.get("blend") and not Path(spec["blend"]).exists():
        return {**rec, "ok": False, "status": "SKIPPED", "reason": f"blend not on disk: {spec['blend']}"}
    gpu = job["device"] != "CPU"
    if gpu:
        idle, rec["gpu_util_samples"] = G.wait_gpu_idle(threshold=job["busy_threshold"])
        if not idle:
            return {**rec, "ok": False, "status": "BUSY", "reason": "GPU busy or utilization unavailable"}
    rec["exe_sha256"], rec["build_hash"] = G.current_build(job["exe"])
    frames_dir = out / "frames" / tag
    job["out_dir"] = str(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for p in frames_dir.iterdir():
        p.unlink()
    job_path = out / "jobs" / f"{tag}.json"
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
    cmd = [job["exe"], "-b"]
    cmd += ["--disable-autoexec", spec["blend"]] if spec.get("blend") else ["--factory-startup"]
    if job.get("threads"):
        cmd += ["-t", str(job["threads"])]
    cmd += ["--debug-cycles", "--log-level", args.log_level,
            "-P", str(_HERE / "bevel_gate_anim_bench.py"), "--", "--job", str(job_path)]
    if job.get("keep"):
        cmd.append("--keep")
    log_path = out / "logs" / f"{tag}.log"
    csv_path = out / "logs" / f"{tag}.gpu.csv"
    hog_log = out / "logs" / f"{tag}.hog.log"
    rec.update(log=str(log_path), gpu_csv=str(csv_path), hog_log=str(hog_log), cmd=cmd)
    proc = None
    hog = None
    hog_file = None
    hog_events: list[list] = []
    t0 = time.time()
    rc = None
    sampler = SMP.Sampler(csv_path).start() if gpu else None
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            pos, carry = 0, ""
            want = ("render_pre", args.hog_frames[0]) if args.hog_frames else None
            while proc.poll() is None:
                time.sleep(0.5)
                pos, chunk = _read_new(log_path, pos)
                found, carry = scan_markers(carry, chunk)
                for ev, frame, _t in found:
                    if want is None or (ev, frame) != want:
                        continue
                    if hog is None:
                        hog_cmd = HOG.command(job["exe"], args.hog_mb, job["device"],
                                              str(_HERE / "bevel_vram_hog.py"), parent_pid=os.getpid(),
                                              parent_created=HOG.process_creation_time(os.getpid()))
                        hog_file = open(hog_log, "w", encoding="utf-8", errors="replace")
                        hog = subprocess.Popen(hog_cmd, stdout=hog_file, stderr=subprocess.STDOUT, env=env)
                        hog_events.append(["hog_start", time.time()])
                        want = ("render_post", args.hog_frames[1])
                    else:
                        if hog.poll() is not None:  # Exited early on its own.
                            hog_events.append(["hog_exited_early", time.time(), hog.returncode])
                        _kill(hog)
                        hog_events.append(["hog_kill", time.time()])
                        want = None
                if time.time() - t0 > args.max_minutes * 60:
                    rec["killed"] = f"over {args.max_minutes} min"
                    break
    finally:
        # Never leave the render or the hog running.
        if proc is not None:
            if proc.poll() is None:
                _kill(proc)
            rc = proc.returncode
        if hog is not None and hog.poll() is None:
            _kill(hog)
            hog_events.append(["hog_kill_end", time.time()])
        if hog_file is not None:
            hog_file.close()
        if sampler is not None:
            sampler.stop()
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = A.RE_ANIM.search(text)
    rec.update(rc=rc, proc_wall=round(time.time() - t0, 2), hog_events=hog_events)
    if m:
        bench = json.loads(m.group(1))
        rec["bench"] = {k: bench.get(k) for k in ("frames", "ext", "device", "git_build_hash", "res", "spp",
                                                   "denoise", "bevel", "wall", "files")}
    rec["errors"] = [ln for ln in text.splitlines() if G.RE_ERROR.search(ln)][:12]
    rec["ok"] = bool(m) and run_ok(rc, text) and "killed" not in rec
    if not rec["ok"]:
        rec["status"] = "FAILED"
    return rec


def run(args) -> int:
    try:
        items = A.select_items(args)
        exes = [e for e in (args.stock, args.bevel) if e]
        hashes = {e: G.current_build(e)[1] for e in exes}
        jobs = A.plan_jobs(args, items, hashes)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    for sub in ("jobs", "logs", "frames"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    ok, msg = A.T.check_disk(out, A.estimate_bytes(jobs))
    print(msg, flush=True)
    if not ok:
        print("refusing to run: not enough free disk", file=sys.stderr)
        return 2
    results = out / "results.jsonl"
    env = G.child_env(out)
    isolated = G.is_isolated(env, out)
    for idx, job in enumerate(jobs):
        job["sys_path"] = [str(_HERE)]
        job["isolated_user"] = isolated
        job["keep"] = True  # analyze checks every frame for black / NaN
        print(f"[{idx + 1}/{len(jobs)}] {job['tag']} ...", flush=True)
        rec = _run_job(job, out, env, args)
        G._append(results, rec)
        print(f"    ok={rec['ok']} status={rec.get('status', '-')} rc={rec.get('rc')} "
              f"wall={rec.get('proc_wall')} hog={rec.get('hog_events')}", flush=True)
        for e in ([] if rec["ok"] else rec.get("errors", [])[:6]):
            print("    ! " + e[:200], flush=True)
    print("GATE_RUN_DONE", flush=True)
    return 0


# ==============================================================================
# analyze
# ==============================================================================

def analyze_record(rec: dict, read=None) -> dict:
    text = Path(rec["log"]).read_text(encoding="utf-8", errors="replace") if Path(rec["log"]).exists() else ""
    samples = SMP.read_csv(rec.get("gpu_csv") or "")
    times = frame_times_from_log(text)
    rows = vram_per_frame(samples, times) if samples else []
    log = parse_cycles_log(text)
    per = parse_cycles_log_per_frame(text)
    secs = [t["seconds"] for t in times]
    total_mb = samples[0]["total_mb"] if samples else None
    item = {"tag": rec["tag"], "config": rec["config"], "ok_run": rec.get("ok"), "frames": [t["frame"] for t in times],
            "seconds": [round(s, 3) for s in secs], "vram": rows, "total_mb": total_mb,
            "growth": baseline_growth(rows) if rows else None, "slope": V.r1_slope(secs),
            "steady_start": V.steady_start(secs),
            "log": {k: v for k, v in log.items() if k != "denoiser_phase"},
            "denoiser_phase_median": statistics.median(log["denoiser_phase"]) if log["denoiser_phase"] else None,
            "peak_mb": max((r["peak_mb"] for r in rows if r["peak_mb"] is not None), default=None),
            "hog_events": rec.get("hog_events")}
    verdict = rec.get("verdict") or "none"
    coverage = sample_coverage(samples, times)
    item["coverage"] = coverage
    invalid = [] if coverage["ok"] else [f"INVALID: VRAM samples do not cover the frames ({coverage['why']})"]
    if verdict == "r1":
        item["pass"], item["why"] = V.r1_ok(rows, secs, log)
    elif verdict == "r3":
        hf = rec.get("hog_frames") or [None, None]
        frames = item["frames"]
        events = rec.get("hog_events") or []
        hog_log = Path(rec.get("hog_log") or "")
        ready = hog_ready_time(hog_log.read_text(encoding="utf-8", errors="replace")) \
            if hog_log.is_file() else None
        item["hog_ready_t"] = ready
        if hf[0] in frames and hf[1] in frames:
            start, end = frames.index(hf[0]), frames.index(hf[1])
            pre = pre_hog_median(secs, start)
            per_idx = {i: per.get(f, parse_cycles_log("")) for i, f in enumerate(frames)}
            t_start = next((e[1] for e in events if e[0] == "hog_start"), times[start]["pre"])
            t_kill = next((e[1] for e in events if e[0].startswith("hog_kill")), times[end]["post"])
            hog_ok, hog_why = hog_effective(events, ready, samples, (times[0]["pre"], t_start),
                                            (t_start, t_kill), int(rec.get("hog_mb") or 0),
                                            ready_deadline=hog_ready_deadline(times, start, end))
            if not hog_ok:
                invalid += [f"INVALID: {w}" for w in hog_why]
            if pre is None:
                item["pass"], item["why"] = False, ["no frame before the hog"]
            else:
                item["pass"], item["why"] = V.r3_ok(secs, end, pre, log, per_idx)
            item["pre_hog_median"] = pre
        else:
            item["pass"], item["why"] = False, [f"hog frames {hf} not rendered"]
            if not events:
                invalid.append("INVALID: the hog never started")
    elif verdict == "r4":
        item["pass"], item["why"] = (V.r4_ok(log, rows, total_mb) if total_mb else
                                     (False, ["no VRAM samples"]))
    if verdict in ("r1", "r3", "r4") and invalid:
        item["pass"], item["why"] = False, invalid + list(item.get("why") or [])
    # No frame may be all black or hold a NaN, regardless of other checks. `run` always keeps frames.
    bad = frame_problems(Path(rec["log"]).parent.parent, rec["tag"], read)
    item["bad_frames"] = bad
    if bad:
        item["pass"] = False
        item["why"] = list(item.get("why") or []) + [f"bad frames: {bad}"]
    if not rec.get("ok"):
        item["pass"], item["why"] = False, [f"run failed: {rec.get('status')} rc={rec.get('rc')}"]
    return item


def _frames_of(out: Path, tag: str) -> dict[int, Path]:
    d = out / "frames" / tag
    if not d.exists():
        return {}
    return {int(p.stem): p for p in d.iterdir() if p.stem.isdigit()}


def frame_problems(out: Path, tag: str, read=None) -> dict[int, str]:
    """{frame: "black" | "nan"} over the kept frames of `tag` (none kept: empty)."""
    frames = _frames_of(out, tag)
    if not frames:
        return {}
    if read is None:
        import bevel_metrics as M
        read = M.read_rgba
    bad = {}
    for f, path in sorted(frames.items()):
        problem = frame_problem(read(path))
        if problem:
            bad[f] = problem
    return bad


def compare(out: Path, cfg_tag: str, ref_tag: str, ref2_tag: str | None) -> dict:
    import bevel_metrics as M
    a, r = _frames_of(out, cfg_tag), _frames_of(out, ref_tag)
    r2 = _frames_of(out, ref2_tag) if ref2_tag else {}
    common = sorted(set(a) & set(r))
    floors = {f: M.psnr(M.read_rgba(r[f]), M.read_rgba(r2[f])) for f in common if f in r2}
    floor_all = min(floors.values()) if floors else None
    rows = []
    ok = bool(common)
    for f in common:
        img_a, img_r = M.read_rgba(a[f]), M.read_rgba(r[f])
        psnr = M.psnr(img_a, img_r)
        floor = floors.get(f, floor_all)
        passed = frame_within_floor(psnr, floor)
        problem = frame_problem(img_a, ref=img_r)
        if problem:
            passed = False
            ok = False
        ok = ok and passed is not False
        rows.append({"frame": f, "psnr": psnr, "floor": floor, "pass": passed, "problem": problem})
    bad = any(x["problem"] for x in rows)
    return {"cfg": cfg_tag, "ref": ref_tag, "ref2": ref2_tag, "frames": rows,
            "pass": False if bad else (ok if floors else None),
            "min_psnr": min((x["psnr"] for x in rows), default=None)}


def _tag_for(recs: list[dict], config: str) -> str | None:
    tag = G.config_tag(config) if config.startswith(G.PROP_CONFIGS) else config
    hits = [r["tag"] for r in recs if r["tag"].endswith("__" + tag) or r["config"] == config]
    return hits[-1] if hits else None


def report_md(report: dict) -> str:
    lines = ["# Block 9 VRAM gate report", ""]
    for it in report["items"]:
        lines.append(f"## {it['tag']}: {('PASS' if it.get('pass') else 'FAIL') if 'pass' in it else '-'}")
        lines.append(f"- frames {it['frames'][:1]}..{it['frames'][-1:]} ({len(it['frames'])}), "
                     f"seconds median {statistics.median(it['seconds']) if it['seconds'] else None}")
        lines.append(f"- VRAM growth {it['growth']}, slope {it['slope']}, peak {it['peak_mb']} MiB of "
                     f"{it['total_mb']}")
        lines.append(f"- log {json.dumps(it['log'])}")
        for w in it.get("why", []):
            lines.append(f"  - {w}")
        lines.append("")
    for c in report["comparisons"]:
        lines.append(f"## compare {c['cfg']} vs {c['ref']} (floor {c['ref2']}): pass {c['pass']}, "
                     f"min PSNR {c['min_psnr']}")
    return "\n".join(lines) + "\n"


def analyze(args) -> int:
    out = Path(args.out)
    recs = [json.loads(ln) for ln in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    latest: dict[str, dict] = {}
    for r in recs:
        latest[r["tag"]] = r
    items = [analyze_record(r) for r in latest.values()]
    comps = []
    for spec in args.compare:
        parts = spec.split("~")
        tags = [_tag_for(list(latest.values()), p) for p in parts]
        if None in tags[:2]:
            comps.append({"cfg": parts[0], "ref": parts[1], "ref2": None, "frames": [], "pass": False,
                          "min_psnr": None, "error": f"config not found: {spec}"})
            continue
        comps.append(compare(out, tags[0], tags[1], tags[2] if len(tags) > 2 else None))
    report = {"items": items, "comparisons": comps}
    (out / "vram_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (out / "vram_report.md").write_text(report_md(report), encoding="utf-8")
    judged = [it["pass"] for it in items if "pass" in it] + [c["pass"] for c in comps if c["pass"] is not None]
    print(f"VRAM_GATE {'PASS' if judged and all(judged) else 'FAIL' if judged else 'NO VERDICT'}", flush=True)
    return 0 if judged and all(judged) else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="render sequences x configs with VRAM sampling")
    r.add_argument("--machine", choices=("main", "render"), required=True)
    r.add_argument("--device", choices=("OPTIX", "CUDA", "CPU"), required=True)
    r.add_argument("--stock", default=None)
    r.add_argument("--bevel", default=None)
    r.add_argument("--out", required=True)
    r.add_argument("--configs", default="defaults")
    r.add_argument("--scenes", default="")
    r.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"), default=None)
    r.add_argument("--shots", default="")
    r.add_argument("--scenes-json", default=str(_HERE / "gate_scenes.local.json"))
    r.add_argument("--format", choices=A.FORMATS, default="png16")
    r.add_argument("--denoise", choices=("scene", "oidn"), default="scene")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--res-div", type=G._positive_int, default=None)
    r.add_argument("--spp", type=G._positive_int, default=None)
    r.add_argument("--keep", action="store_true", help="(always on: analyze checks every frame)")
    r.add_argument("--verify-dir", default=None)
    r.add_argument("--busy-threshold", type=G._percent, default=G.BUSY_UTIL)
    r.add_argument("--verdict", choices=("r1", "r3", "r4", "none"), default="none")
    r.add_argument("--hog-frames", type=int, nargs=2, metavar=("START_FRAME", "END_FRAME"), default=None,
                   help="start the hog when START_FRAME begins, kill it when END_FRAME ends")
    r.add_argument("--hog-mb", type=int, default=3072)
    r.add_argument("--log-level", default="debug")
    r.add_argument("--max-minutes", type=float, default=58.0)
    a = sub.add_parser("analyze", help="write vram_report.{json,md}; exit 0 when every judged item passes")
    a.add_argument("--out", required=True)
    a.add_argument("--compare", action="append", default=[], help="cfg~ref[~ref_repeat] (repeatable)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args) if args.cmd == "run" else analyze(args)


if __name__ == "__main__":
    sys.exit(main())
