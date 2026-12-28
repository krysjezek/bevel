# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Bevel sequence gate (Block 3 temporal denoising): shots, renders, methods, analysis, report.

Run with Blender's bundled Python (`analyze` reads EXRs through OpenImageIO), e.g.
`<build>/bin/5.3/python/bin/python.exe`:

    python bevel_gate_temporal.py render --machine main --device CPU --shots temporal_dolly \
        --configs stock,ref --reference --stock <blender.exe> --out <dir>
    python bevel_gate_temporal.py analyze --shots temporal_dolly --device CPU --out <dir>

Shots: `bevel_gate_scenes.PROCEDURAL_SHOTS` (`temporal_dolly`, CPU tests and smoke) plus the
`shots` block of the uncommitted `gate_scenes.local.json` (see `gate_scenes.example.json`).
Results live under `<out>/temporal/<run>/` (`--run`, default `<machine>-<device>`) on the machine
that rendered: `jobs/`, `logs/`, `exr/<tag>/<frame>.exr`, `results.jsonl`, and after `analyze`
`report.json`, `report.md` and 8-bit PNG crops in `crops/`. `analyze` deletes the shot's EXRs
afterwards (`--purge-exr`, default on; `--no-purge-exr` keeps them).

Configs (tags `<shot>__<config>`):
- `stock`: stock binary, per frame, frames a-halo..b+halo (scored a..b; the halo gives sliding-window
  methods full windows), animated seed, OIDN (albedo + normal, accurate prefilter, high
  quality), the shot's spp.
- `ref`: stock binary, a..b, `ref_spp`, seed `REF_SEED`, no denoising, no adaptive sampling
  (`--reference` adds it).
- `temporal_stable` / `temporal_accum` / `temporal_both` (`TEMPORAL_CONFIGS`): Bevel binary, frames
  a-halo..b+halo through the Block 3 operator `bpy.ops.bevel.render_temporal_animation` (defined
  by a later task: until it exists the bench fails with a clear error); each sets `bevel_temporal`
  and `bevel_temporal_mode` (STABLE / ACCUMULATE / BOTH; the bench errors if the build's enum lacks
  the mode) with every other switch off (the still gate's `solo:`). `<name>_feat` = the same on top
  of the earlier blocks' defaults (`feat:`). Mode BOTH (BV-B3-10, one fused replay) bakes the
  same frames as the other modes: its STABLE window over the scored frames is full, and the
  accumulated views at the bake's ends get the shorter accumulate window a user's range gets.
- `cref` (`--clean-ref-spp N`, moving shots only): the `ref` settings at N spp on the ladder frames
  (`--ladder-at` picks them). `analyze` then scores detail error (the detail verdict) and a clean
  gain against it, because a 1024-spp reference's own noise swamps the detail differences.
- `ref` is rendered with an animated seed (`REF_SEED`, independent noise per frame). On a `lock:`
  shot `analyze` also averages the scored reference frames into a clean reference (valid when no
  frame's mean drifts more than 0.5 %), scores everything against both and judges against the
  clean one when valid (`ref: "clean" | "per_frame"` in the report).
- `--ladder 32,64,...`: `stock_l<spp>` on `--ladder-frames` evenly spaced scored frames (the
  per-frame stock ladder for equivalent spp and stock time).
- `--seeds N`: `<config>_s<k>` (seed `SEED + k - 1`) for stock and temporal configs (seed flicker).
- `methods`: optional external numpy comparison methods write `<shot>__<method>` frames.

Timing: the temporal wall is the whole operator call (bake + replay) divided by the scored frames;
per-frame stock excludes Blender startup and its first (warm-up) frame, so the comparison is
slightly unfavourable to temporal.

Resume skips a job only when an ok record has the same run key (the still gate's key plus frames,
seed, camera lock, config and shot spec) and its EXRs are still on disk. Before rendering, the free
space on the output drive must cover the estimate + 2 GB.

Verdicts (`analyze`): denoised effective gain
(`equivalent_spp / spp`) >= 2.0 static / >= 1.5 moving; every region with >= 0.5 % of pixels within
1 % of the reference or within 0.5 % more than per-frame stock's own |bias|; normalised residual gain
`(excess_stock - excess_test) / raw_stock` >= 0.03 on `diffuse` and `all`, >= 0.0 on
`glossy`; detail_error <= 1.02 x stock on the moving shot; efficiency
`t_stock(equivalent_spp) / t_temporal` > 1.0. Exit code 0 unless a judged config FAILs or is
INCOMPLETE (1); shots without judged configs (stock + ref smoke) report information only.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bevel_gate as G
from bevel_gate import child_env, current_build, gpu_after, gpu_utilization, is_isolated, parse_log, wait_gpu_idle
import bevel_gate_scenes as S
import bevel_gate_verdict as V

CLEAN_REF = "cref"  # moving shot: clean high-spp reference on the ladder frames (`--clean-ref-spp`)
STOCK_FAMILY = ("stock", "ref", CLEAN_REF)
# BEVEL: BV-B5-7 -- base configs set the overlap switch off explicitly since it defaults on in
# Bevel mode, and `_feat` configs render on top of the defaults.
TEMPORAL_CONFIGS = {
    "temporal_stable": {"bevel_temporal": True, "bevel_temporal_mode": "STABLE", "bevel_temporal_overlap": False},
    "temporal_accum": {"bevel_temporal": True, "bevel_temporal_mode": "ACCUMULATE", "bevel_temporal_overlap": False},
    "temporal_both": {"bevel_temporal": True, "bevel_temporal_mode": "BOTH", "bevel_temporal_overlap": False},
}
# BEVEL: BV-B5-7 begin -- overlap switch on top of each temporal mode.
TEMPORAL_CONFIGS.update({
    f"{n}_overlap": {**props, "bevel_temporal_overlap": True} for n, props in list(TEMPORAL_CONFIGS.items())
})
# BEVEL: BV-B5-7 end
# BEVEL: BV-B9-0 begin -- Block 9 R5: BOTH with Parts 2-3 on, Part 1 (VRAM hygiene) off / on.
TEMPORAL_CONFIGS.update({
    "temporal_both_b9off": {**TEMPORAL_CONFIGS["temporal_both"], "bevel_pipe_auto_evict": True,
                            "bevel_pipe_image_dedupe": True, "bevel_pipe_vram_hygiene": False},
    "temporal_both_b9on": {**TEMPORAL_CONFIGS["temporal_both"], "bevel_pipe_auto_evict": True,
                           "bevel_pipe_image_dedupe": True, "bevel_pipe_vram_hygiene": True},
})
# BEVEL: BV-B9-0 end
FEAT_SUFFIX = "_feat"
TEMPORAL_NAMES = (*TEMPORAL_CONFIGS, *(f"{n}{FEAT_SUFFIX}" for n in TEMPORAL_CONFIGS))
BASE_CONFIGS = ("stock", "ref", *TEMPORAL_NAMES)
DEFAULT_LADDER = "64,128,256"
MAX_THREADS = 16
CLEAN_REF_DRIFT_MAX = 0.005
RE_SEED_SUFFIX = re.compile(r"_s(\d+)$")
RE_LADDER = re.compile(r"^stock_l(\d+)$")
BYTES_PER_PX = 128  # multilayer half EXR, ~48 channels + float depth, before zip (conservative)
DISK_MARGIN = 2 * 1024 ** 3
DEFAULT_PRODUCTION_RES = (3840, 2160)  # production shot without a `res` entry (unknown without Blender)
GB = 1024 ** 3


# ==============================================================================
# plan
# ==============================================================================

def temporal_config(name: str) -> tuple[dict, str]:
    """(bevel properties, gate config) of a temporal config name: `<mode>` = the feature alone
    (`solo_bevel_temporal`), `<mode>_feat` = on top of the earlier blocks' defaults."""
    base = name[:-len(FEAT_SUFFIX)] if name.endswith(FEAT_SUFFIX) else name
    if base not in TEMPORAL_CONFIGS:
        raise ValueError(f"not a temporal config: {name!r}")
    return dict(TEMPORAL_CONFIGS[base]), ("feat_bevel_temporal" if base != name else "solo_bevel_temporal")


def job_timeout(job: dict) -> float:
    """Reference jobs (`ref`, `cref`) may run 4 h; every other job (temporal included) is capped at
    60 min."""
    return G.REF_TIMEOUT if job["config"] in ("ref", CLEAN_REF) else G.JOB_TIMEOUT


def _shot_dict(shot: S.ShotSpec) -> dict:
    return json.loads(json.dumps(asdict(shot)))


def _shot_sig(shot: dict) -> str:
    return hashlib.sha1(json.dumps(shot, sort_keys=True).encode()).hexdigest()[:12]


def ladder_frames(a: int, b: int, n: int) -> list[int]:
    """`n` evenly spaced frames of a..b (ends included, floor spacing, deduplicated)."""
    if n <= 1 or a == b:
        return [a + (b - a) // 2]
    return sorted({a + (i * (b - a)) // (n - 1) for i in range(n)})


# BEVEL: BV-B5-0 begin
def end_frames(first: int, last: int, radius: int, both: bool) -> set[int]:
    """Frames of first..last whose temporal window is cut by the sequence ends: the first and last
    `radius` frames, or `2 * radius` each when `both` (BOTH mode's STABLE pass looks R frames further
    out than its accumulation). Overlapping ends (short sequences) collapse into one set."""
    if radius < 0:
        raise ValueError("radius must be >= 0")
    width = int(radius) * (2 if both else 1)
    first, last = int(first), int(last)
    return {f for f in range(first, last + 1) if f < first + width or f > last - width}


def _runs(frames: list[int]) -> list[list[int]]:
    """Consecutive-frame runs of a sorted frame list."""
    out: list[list[int]] = []
    for f in sorted(frames):
        if out and f == out[-1][-1] + 1:
            out[-1].append(f)
        else:
            out.append([f])
    return out


def _wmean(pairs: list[tuple[float, int]]) -> float:
    """Weighted mean of (value, weight), ignoring nan values; nan when nothing is left."""
    num = sum(v * w for v, w in pairs if v == v)
    den = sum(w for v, w in pairs if v == v)
    return num / den if den else math.nan


def split_metrics(frames: list[int], tests: dict, noisy: dict, refs: dict, masks: dict, vecs: dict) -> dict:
    """Every sequence metric of one frame subset: mean relMSE (combined and noisy), region bias,
    detail error and the warped temporal residual (raw and excess over the reference's own),
    the residual pooled over the subset's runs of consecutive frames. Keys are None / empty when
    the subset has too few frames for a metric."""
    import numpy as np
    import bevel_metrics as M

    frames = sorted(frames)
    out: dict = {"frames": frames, "relmse_mean": None, "noisy_relmse_mean": None, "bias": None,
                 "detail": None, "residual": None, "excess": None}
    if not frames:
        return out
    out["relmse_mean"] = float(np.mean([M.relmse_trim(tests[f], refs[f]) for f in frames]))
    if all(f in noisy for f in frames):
        out["noisy_relmse_mean"] = float(np.mean([M.relmse_trim(noisy[f], refs[f]) for f in frames]))
    out["bias"] = M.region_bias([tests[f] for f in frames], [refs[f] for f in frames],
                                [masks[f] for f in frames])
    out["detail"] = M.sequence_detail([tests[f] for f in frames], [refs[f] for f in frames])
    resid: dict[str, list] = {}
    excess: dict[str, list] = {}
    for run in _runs(frames):
        if len(run) < 2:
            continue
        raw = M.temporal_residual([tests[f] for f in run], [vecs[f] for f in run], [masks[f] for f in run])
        base = M.temporal_residual([refs[f] for f in run], [vecs[f] for f in run], [masks[f] for f in run])
        for k, v in raw.items():
            resid.setdefault(k, []).append((v, len(run) - 1))
            excess.setdefault(k, []).append((v - base[k], len(run) - 1))
    if resid:
        out["residual"] = {k: _wmean(v) for k, v in resid.items()}
        out["excess"] = {k: _wmean(v) for k, v in excess.items()}
    return out
# BEVEL: BV-B5-0 end


def _configs(args) -> list[str]:
    cfgs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in cfgs if c not in BASE_CONFIGS]
    if unknown:
        raise ValueError(f"unknown config(s) {', '.join(unknown)} (known: {', '.join(BASE_CONFIGS)})")
    if getattr(args, "reference", False) and "ref" not in cfgs:
        cfgs.append("ref")
    return list(dict.fromkeys(cfgs))


def plan_jobs(args, shots: list[S.ShotSpec], hashes: dict) -> list[dict]:
    """One job per (shot, config): frames, seed, spp, denoise, executable and shot spec."""
    cfgs = _configs(args)
    if any(c in TEMPORAL_NAMES for c in cfgs) and not args.bevel:
        raise ValueError("temporal configs need --bevel")
    ladder = [int(s) for s in str(getattr(args, "ladder", "") or "").split(",") if s.strip()]
    ladder_at = [int(s) for s in str(getattr(args, "ladder_at", "") or "").split(",") if s.strip()]
    clean_ref_spp = getattr(args, "clean_ref_spp", None)
    seeds = int(getattr(args, "seeds", 1) or 1)
    radius = getattr(args, "radius", None)
    ref_spp = getattr(args, "ref_spp", None)
    jobs = []
    for shot in shots:
        a, b = shot.frames
        if radius is not None and shot.halo < int(radius):
            raise ValueError(f"shot {shot.name!r}: halo {shot.halo} < temporal radius {radius}; "
                             f"the window would reach outside the rendered frames")
        if any(not a <= f <= b for f in ladder_at):
            raise ValueError(f"shot {shot.name!r}: --ladder-at frames {ladder_at} are not all inside {a}..{b}")
        scored = list(range(a, b + 1))
        # Per-frame stock renders the halo too, so sliding-window methods run on it get full windows.
        with_halo = list(range(a - shot.halo, b + shot.halo + 1))
        sd = _shot_dict(shot)
        base = {
            "device": args.device, "shot": sd, "scored": scored, "camera_lock": S.lock_frame(shot.camera),
            "animated_seed": True, "adaptive": None, "res_div": None,
            "threads": G.CPU_THREADS if args.device == "CPU" else None,
            "busy_threshold": args.busy_threshold if args.device != "CPU" else None,
            "isolated_user": False,
            "radius": None if radius is None else int(radius),
        }

        def add(config, exe, **kw):
            job = {**copy.deepcopy(base), "tag": f"{shot.name}__{config}", "config": config,
                   **G._exe_ids(exe, hashes), **kw}
            jobs.append(job)

        for cfg in cfgs:
            for k in range(1, (seeds if cfg != "ref" else 1) + 1):
                name = cfg if k == 1 else f"{cfg}_s{k}"
                seed = G.SEED + k - 1
                if cfg == "stock":
                    add(name, args.stock, frames=with_halo, spp=shot.spp, seed=seed, denoise="oidn",
                        bevel_config="stock")
                elif cfg == "ref":
                    add(name, args.stock, frames=scored, spp=int(ref_spp or shot.ref_spp), seed=G.REF_SEED, denoise=False,
                        adaptive=False, bevel_config="ref")
                else:
                    props, bevel_config = temporal_config(cfg)
                    # Every mode, BOTH included (BV-B3-10), bakes R <= halo frames on each side
                    # of the scored range, so the halo holds the whole bake.
                    add(name, args.bevel, frames=with_halo, spp=shot.spp,
                        seed=seed, denoise="oidn", bevel_config=bevel_config, feat=props, temporal=True)
        lf = sorted(set(ladder_at)) or ladder_frames(a, b, int(getattr(args, "ladder_frames", 3) or 3))
        for spp in ladder:
            add(f"stock_l{spp}", args.stock, frames=lf, spp=spp, seed=G.SEED, denoise="oidn",
                bevel_config="stock")
        if clean_ref_spp and S.lock_frame(shot.camera) is None:
            # Moving shot: a clean high-spp reference on the ladder frames (the static shot's clean
            # reference is the mean of its reference frames).
            add(CLEAN_REF, args.stock, frames=lf, spp=int(clean_ref_spp), seed=G.REF_SEED, denoise=False,
                adaptive=False, bevel_config="ref")
    return jobs


def run_key(rec: dict) -> tuple:
    """The still gate's run key plus what a sequence result also depends on."""
    shot = rec.get("shot") or {}
    return (*G.run_key(rec), tuple(rec.get("frames") or ()), rec.get("seed"), rec.get("camera_lock"),
            rec.get("bevel_config"), _shot_sig(shot) if shot else None)


def _job_pixels(job: dict) -> int:
    shot = job["shot"]
    kw = shot.get("builder_kwargs") or {}
    if "res_x" in kw and "res_y" in kw:
        w, h = int(kw["res_x"]), int(kw["res_y"])
    elif shot.get("res"):
        w, h = (int(v) for v in shot["res"])
    else:
        w, h = DEFAULT_PRODUCTION_RES
    pct = (shot.get("pct") or 100) / 100.0
    fx = fy = 1.0
    if shot.get("border"):
        x0, y0, x1, y1 = shot["border"]
        fx, fy = x1 - x0, y1 - y0
    return int(round(w * pct * fx)) * int(round(h * pct * fy))


def estimate_bytes(jobs: list[dict]) -> int:
    """Upper estimate of the EXR bytes the jobs write (frames x crop pixels x BYTES_PER_PX)."""
    return sum(len(j["frames"]) * _job_pixels(j) * BYTES_PER_PX for j in jobs)


def check_disk(path: Path, need: int) -> tuple[bool, str]:
    """(ok, message): ok when the drive holding `path` has >= need + 2 GB free."""
    p = Path(path).resolve()
    while not p.exists() and p.parent != p:
        p = p.parent
    free = shutil.disk_usage(str(p)).free
    msg = (f"free {free / GB:.2f} GB on {p.anchor or p}, estimate {need / GB:.2f} GB + "
           f"{DISK_MARGIN / GB:.0f} GB margin")
    return free >= need + DISK_MARGIN, msg


# ==============================================================================
# render
# ==============================================================================

def run_dir(args) -> Path:
    return Path(args.out) / "temporal" / (args.run or f"{args.machine}-{args.device}".lower())


def _exr_dir(rd: Path, tag: str) -> Path:
    return rd / "exr" / tag


def _exrs_present(rd: Path, rec: dict) -> bool:
    return all((_exr_dir(rd, rec["tag"]) / f"{f:04d}.exr").exists() for f in rec.get("scored_out") or ())


def _read_done(rd: Path) -> dict[str, set]:
    """tag -> run keys of ok records whose EXRs are still on disk."""
    done: dict[str, set] = {}
    results = rd / "results.jsonl"
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ok") and "tag" in rec and _exrs_present(rd, rec):
                done.setdefault(rec["tag"], set()).add(run_key(rec))
    return done


def _out_frames(job: dict) -> list[int]:
    """Frames whose EXR the job leaves: the scored range for temporal jobs, else every frame."""
    return list(job["scored"]) if job.get("temporal") else list(job["frames"])


def _run_job(job: dict, rd: Path, env: dict, read=gpu_utilization) -> dict:
    """Render one job in a fresh, isolated Blender process (still gate's GPU-idle wait and
    build re-hash); returns its results.jsonl record."""
    tag, shot = job["tag"], job["shot"]
    rec = {k: job.get(k) for k in ("tag", "config", "bevel_config", "exe", "exe_sha256", "build_hash", "device",
                                   "res_div", "spp", "seed", "threads", "denoise", "frames", "scored",
                                   "camera_lock", "isolated_user", "feat", "temporal", "radius")}
    rec.update(shot=shot, shot_name=shot["name"], scored_out=_out_frames(job))
    if shot.get("blend") and not Path(shot["blend"]).exists():
        return {**rec, "ok": False, "status": "SKIPPED", "reason": f"blend not on disk: {shot['blend']}"}
    gpu = job["device"] != "CPU"
    if gpu:
        rec["busy_threshold"] = job["busy_threshold"]
        idle, rec["gpu_util_samples"] = wait_gpu_idle(threshold=job["busy_threshold"], read=read)
        if not idle:
            unavailable = rec["gpu_util_samples"][-1:] == ["unavailable"]
            return {**rec, "ok": False, "status": "BUSY",
                    "reason": "GPU utilization unavailable" if unavailable else "GPU busy"}
    try:
        sha, bh = current_build(job["exe"])
    except OSError as e:
        return {**rec, "ok": False, "status": "FAILED", "reason": f"cannot hash executable: {e}"}
    if bh != job.get("build_hash"):
        rec["planned_build_hash"] = job.get("build_hash")
    job["exe_sha256"], job["build_hash"] = sha, bh
    rec["exe_sha256"], rec["build_hash"] = sha, bh

    exr_dir = _exr_dir(rd, tag)
    if exr_dir.exists():
        shutil.rmtree(exr_dir)  # never mix frames of two runs
    job_path = rd / "jobs" / f"{tag}.json"
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
    cmd = [job["exe"], "-b"]
    cmd += ["--disable-autoexec", shot["blend"]] if shot.get("blend") else ["--factory-startup"]
    if job.get("threads"):
        cmd += ["-t", str(job["threads"])]
    cmd += ["--debug-cycles"]
    if job.get("cycles_log_level"):  # BEVEL: BV-B9-0 (R5 counts "Bevel: denoiser created", an info line)
        cmd += ["--log-level", job["cycles_log_level"]]
    cmd += ["-P", str(_HERE / "bevel_gate_temporal_bench.py"), "--", "--job", str(job_path)]
    log_path = rd / "logs" / f"{tag}.log"
    timeout = job_timeout(job)
    t0 = time.time()
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode
    except subprocess.TimeoutExpired:
        rc = -999
    if gpu:
        time.sleep(1.0)
        rec.update(gpu_after(read, job["busy_threshold"]))
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"GATE_JSON (\{.*\})", text)
    rec.update(rc=rc, proc_wall=round(time.time() - t0, 2), cmd=cmd)
    if m:
        rec["bench"] = json.loads(m.group(1))
    rec["renders"] = parse_log(text)
    rec["errors"] = [ln for ln in text.splitlines() if G.RE_ERROR.search(ln)][:12]
    rec["ok"] = bool(m) and rc == 0 and _exrs_present(rd, rec)
    if not rec["ok"]:
        rec["status"] = "FAILED"
    return rec


def _select_shots(args) -> list[S.ShotSpec] | str:
    shots = S.shot_set(args.machine, Path(args.scenes_json))
    wanted = [s.strip() for s in args.shots.split(",") if s.strip()]
    by_name = {s.name: s for s in shots}
    missing = [w for w in wanted if w not in by_name]
    if missing:
        return f"unknown shot(s) for machine {args.machine}: {', '.join(missing)}"
    return [by_name[w] for w in wanted]


def render(args) -> int:
    shots = _select_shots(args)
    if isinstance(shots, str):
        print(shots, file=sys.stderr)
        return 2
    try:
        cfgs = _configs(args)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    exes = [args.stock] + ([args.bevel] if any(c in TEMPORAL_NAMES for c in cfgs) and args.bevel else [])
    try:
        hashes = {exe: current_build(exe)[1] for exe in exes}
    except OSError as e:
        print(f"cannot read executable: {e}", file=sys.stderr)
        return 2
    if len(exes) == 2 and (Path(exes[0]).resolve() == Path(exes[1]).resolve() or hashes[exes[0]] == hashes[exes[1]]):
        print("--stock and --bevel are the same executable; refusing to run", file=sys.stderr)
        return 2
    try:
        jobs = plan_jobs(args, shots, hashes)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    rd = run_dir(args)
    done = _read_done(rd)
    todo = [j for j in jobs if run_key(j) not in done.get(j["tag"], ())]
    ok, msg = check_disk(rd, estimate_bytes(todo))
    print(f"disk: {msg}", flush=True)
    if not ok:
        print("not enough free disk for this run; refusing (nothing rendered)", file=sys.stderr)
        return 2
    for sub in ("jobs", "logs", "exr"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    env = child_env(rd)
    isolated = is_isolated(env, rd)
    for job in jobs:
        job["out_dir"] = str(rd / "exr")
        job["sys_path"] = [str(_HERE)]
        job["isolated_user"] = isolated
        job["cycles_log_level"] = getattr(args, "cycles_log_level", None)  # BEVEL: BV-B9-0
    results = rd / "results.jsonl"
    for idx, job in enumerate(jobs):
        if run_key(job) in done.get(job["tag"], ()):
            continue
        print(f"[{idx + 1}/{len(jobs)}] {job['tag']} ({len(job['frames'])} frames, {job['spp']} spp) ...", flush=True)
        rec = _run_job(job, rd, env)
        G._append(results, rec)
        print(f"    ok={rec['ok']} status={rec.get('status', '-')} rc={rec.get('rc')} "
              f"proc_wall={rec.get('proc_wall')}", flush=True)
        for e in ([] if rec["ok"] else rec.get("errors", [])[:6]):
            print("    ! " + e[:200], flush=True)
    print("TEMPORAL_RENDER_DONE", flush=True)
    return 0


# ==============================================================================
# methods (external comparison scripts)
# ==============================================================================

def capped_threads_env(base: dict | None = None, cap: int = MAX_THREADS) -> dict:
    """Environment for method scripts: numpy/OpenMP/BLAS thread counts capped at `cap` (the main
    PC keeps CPU headroom)."""
    env = dict(os.environ if base is None else base)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        try:
            cur = int(env.get(var, ""))
        except ValueError:
            cur = cap
        env[var] = str(max(1, min(cur, cap)))
    return env


def methods(args) -> int:
    """Run external method scripts on rendered shots: for each method, `python -I
    <methods-dir>/<method>.py --run-dir <run> --shot <name> --frames a b --out <run>/exr/<shot>__<method>`.
    The script writes `<frame:04d>.exr` (multilayer: Combined, optionally Noisy Image) for every
    scored frame and may print `METHOD_JSON {"seconds_per_frame": ...}`; the result is recorded
    like a render config, so `analyze` judges it against stock."""
    rd = run_dir(args)
    recs = latest_records(rd)
    results = rd / "results.jsonl"
    rc_all = 0
    env = capped_threads_env()
    method_names = [m.strip() for m in args.methods.split(",") if m.strip()]
    need = 0
    for shot_name in [s.strip() for s in args.shots.split(",") if s.strip()]:
        ref = recs.get(f"{shot_name}__ref")
        if ref is not None:
            need += len(method_names) * len(ref["scored"]) * _job_pixels({"shot": ref["shot"]}) * BYTES_PER_PX
    ok, msg = check_disk(rd, need)
    print(f"disk: {msg}", flush=True)
    if not ok:
        print("not enough free disk for the methods; refusing (nothing run)", file=sys.stderr)
        return 2
    for shot_name in [s.strip() for s in args.shots.split(",") if s.strip()]:
        ref = recs.get(f"{shot_name}__ref")
        if ref is None:
            print(f"{shot_name}: no reference record; render it first", file=sys.stderr)
            return 2
        scored = ref["scored"]
        for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
            script = Path(args.methods_dir) / f"{method}.py"
            tag = f"{shot_name}__{method}"
            out = _exr_dir(rd, tag)
            if out.exists():
                shutil.rmtree(out)  # never mix frames of two runs
            out.mkdir(parents=True, exist_ok=True)
            cmd = [args.python, "-I", str(script), "--run-dir", str(rd), "--shot", shot_name,
                   "--frames", str(scored[0]), str(scored[-1]), "--out", str(out)]
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
            m = re.search(r"METHOD_JSON (\{.*\})", proc.stdout)
            rec = {"tag": tag, "config": method, "method": True, "shot": ref["shot"], "shot_name": shot_name,
                   "frames": scored, "scored": scored, "scored_out": scored,
                   "rc": proc.returncode, "proc_wall": round(time.time() - t0, 2),
                   "bench": json.loads(m.group(1)) if m else {}, "errors": proc.stderr.splitlines()[-12:]}
            stock = recs.get(f"{shot_name}__stock")
            rec["spp"] = stock.get("spp") if stock else None
            rec["ok"] = proc.returncode == 0 and _exrs_present(rd, rec)
            G._append(results, rec)
            print(f"{tag}: ok={rec['ok']}", flush=True)
            rc_all = rc_all or (0 if rec["ok"] else 1)
    return rc_all


# ==============================================================================
# analyze
# ==============================================================================

def latest_records(rd: Path) -> dict[str, dict]:
    """tag -> last ok record."""
    out: dict[str, dict] = {}
    results = rd / "results.jsonl"
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ok") and "tag" in rec:
                out[rec["tag"]] = rec
    return out


def judge_config(m: dict, stock: dict, static: bool) -> dict[str, dict]:
    """Verdict rows for one judged config (temporal or method) against per-frame stock."""
    rows: dict[str, dict] = {}

    def row(name, verdict, value=None, reason="", required=True):
        rows[name] = {"verdict": verdict, "value": value, "reason": reason, "required": required}

    gain = m.get("gain")
    if gain is None or not (gain == gain):
        row("gain", "SKIPPED", gain, "no ladder / equivalent spp")
    else:
        need = V.TEMPORAL_GAIN_STATIC_MIN if static else V.TEMPORAL_GAIN_MOVING_MIN
        row("gain", "PASS" if V.temporal_gain_ok(gain, static) else "FAIL", gain, f">= {need}")
    if m.get("bias") is None:
        row("bias", "SKIPPED", None, "no bias")
    else:
        stock_bias = stock.get("bias") or {}
        ok, bad, rules = V.temporal_bias_ok(m["bias"], m.get("fractions") or {}, stock_bias)
        value = {r: {"bias_test": b, "bias_stock": stock_bias.get(r), "rule": rules.get(r)}
                 for r, b in m["bias"].items()}
        row("bias", "PASS" if ok else "FAIL", value,
            f"|bias| > {V.TEMPORAL_BIAS_TOL} and |bias| > |bias stock| + {V.TEMPORAL_BIAS_VS_STOCK_TOL}: {bad}" if bad else "")
    if m.get("excess") is None or stock.get("excess") is None or stock.get("residual") is None:
        row("residual", "SKIPPED", m.get("excess"), "no stock / test residual")
    else:
        verdict, bad, gains = V.temporal_residual_ok(m["excess"], stock["excess"], stock["residual"])
        value = {r: {"gain_r": g, "excess_test": m["excess"].get(r), "excess_stock": stock["excess"].get(r),
                     "raw_test": (m.get("residual") or {}).get(r), "raw_stock": stock["residual"].get(r)}
                 for r, g in gains.items()}
        reason = ""
        if verdict == "FAIL":
            reason = (f"gain_r below {V.TEMPORAL_RESIDUAL_GAIN_MIN} (diffuse, all) / "
                      f"{V.TEMPORAL_RESIDUAL_GAIN_MIN_GLOSSY} (glossy): {bad}")
        elif verdict == "SKIPPED":
            reason = "; ".join(bad)
        row("residual", verdict, value, reason)
    if static:
        row("detail", "SKIPPED", m.get("detail"), "static shot", required=False)
    elif m.get("detail") is None or stock.get("detail") is None:
        row("detail", "SKIPPED", m.get("detail"), "no detail metric")
    else:
        row("detail", "PASS" if V.temporal_detail_ok(m["detail"], stock["detail"]) else "FAIL", m["detail"],
            f"<= {V.TEMPORAL_DETAIL_MAX} x {stock['detail']:.4g}")
    eff = m.get("efficiency")
    if eff is None or not (eff == eff):
        row("efficiency", "SKIPPED", eff, "no timing / ladder")
    else:
        row("efficiency", "PASS" if V.temporal_efficiency_ok(eff) else "FAIL", eff, "> 1.0")
    return rows


def overall(rows: dict[str, dict]) -> str:
    if any(r["verdict"] == "FAIL" for r in rows.values()):
        return "FAIL"
    if any(r["verdict"] != "PASS" and r.get("required", True) for r in rows.values()):
        return G.INCOMPLETE
    return "PASS"


def _seed_base(config: str) -> tuple[str, int]:
    m = RE_SEED_SUFFIX.search(config)
    return (config[:m.start()], int(m.group(1))) if m else (config, 1)


def _is_judged(config: str) -> bool:
    base, k = _seed_base(config)
    return k == 1 and base not in STOCK_FAMILY and not RE_LADDER.match(base)


def _time_per_frame(rec: dict) -> float | None:
    """Per-frame seconds: temporal = whole operator call / scored frames; per-frame configs = median
    wall of the frames after the first (warm-up), or the only frame."""
    bench = rec.get("bench") or {}
    if rec.get("method"):
        return bench.get("seconds_per_frame")
    walls = [r.get("wall") for r in rec.get("renders") or [] if r.get("wall") is not None]
    if not walls:
        walls = bench.get("wall_times") or []
    if not walls:
        return None
    if rec.get("temporal"):
        return sum(walls) / max(1, len(rec.get("scored") or ()))
    return float(statistics.median(walls[1:] if len(walls) > 1 else walls))


def _gmean(vals: list[float]) -> float:
    """Geometric mean; nan if any value is nan or the set mixes inf with 0 (inf * 0 is undefined),
    inf if any is inf, 0 if any is <= 0."""
    if any(v != v for v in vals):
        return math.nan
    has_inf = any(v == math.inf for v in vals)
    has_zero = any(v <= 0.0 for v in vals)
    if has_inf and has_zero:
        return math.nan
    if has_inf:
        return math.inf
    if has_zero:
        return 0.0
    return float(math.exp(sum(math.log(v) for v in vals) / len(vals)))


def _jsonable(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _write_png(path: Path, rgb) -> None:
    import numpy as np
    import bevel_metrics as M

    oiio = M._require_oiio()
    a = np.clip(np.nan_to_num(np.asarray(rgb)[..., :3], nan=0.0), 0.0, 1.0) ** (1.0 / 2.2)
    a = np.ascontiguousarray((a * 255.0 + 0.5).astype(np.uint8))
    spec = oiio.ImageSpec(a.shape[1], a.shape[0], 3, "uint8")
    out = oiio.ImageOutput.create(str(path))
    if out is None or not out.open(str(path), spec):
        raise ValueError(f"cannot write {path}: {oiio.geterror()}")
    try:
        out.write_image(a)
    finally:
        out.close()


def clean_reference(refs: list) -> tuple:
    """Per-pixel mean of the scored reference frames of a `lock:` shot (independent noise per frame,
    so the mean's error is sigma / sqrt(n)). Returns (mean, {"valid", "drift"}): drift = max over
    frames of |mean(ref_f) / mean(mean image) - 1| (luma over every pixel); valid only when
    drift <= 0.5 % (no real change between frames, e.g. lighting or an animated object)."""
    import numpy as np
    import bevel_metrics as M

    if not refs:
        raise ValueError("clean_reference needs at least one frame")
    stack = np.stack([np.asarray(r, dtype=np.float64) for r in refs])
    mean = stack.mean(axis=0)
    base = float(M.luma709(mean).mean())
    if not base > 0.0:
        return mean.astype(np.float32), {"valid": False, "drift": math.nan}
    drift = max(abs(float(M.luma709(r).mean()) / base - 1.0) for r in stack)
    return mean.astype(np.float32), {"valid": bool(drift <= CLEAN_REF_DRIFT_MAX), "drift": float(drift)}


def _check_frames(shot_name: str, cfg: str, rec: dict, scored: list[int]) -> None:
    """The config must cover the reference's scored frames (ladder configs: a subset of them)."""
    got = list(rec.get("scored") or ())
    want = set(scored)
    if RE_LADDER.match(_seed_base(cfg)[0]):
        extra = sorted(set(got) - want)
        if extra or not got:
            raise ValueError(f"{shot_name}__{cfg}: scored frames {got} are not inside the reference's "
                             f"{scored[0]}..{scored[-1]}: {extra}")
    elif set(got) != want:
        raise ValueError(f"{shot_name}__{cfg}: scored frames {got[:1]}..{got[-1:]} ({len(got)}) differ from "
                         f"the reference's {scored[0]}..{scored[-1]} ({len(scored)}); missing "
                         f"{sorted(want - set(got))[:6]}, extra {sorted(set(got) - want)[:6]}")


def _stable_vs_tstable(rows: dict) -> dict | None:
    """STABLE mode vs an external reference method, when both were judged on this shot."""
    st, ts = rows.get("temporal_stable"), rows.get("tstable")
    if not (st and ts and st.get("verdicts") and ts.get("verdicts")):
        return None

    def metrics(row):
        # A SKIPPED residual verdict carries the excess dict ({region: float}) as its value, not
        # {region: {"gain_r": ...}}: such regions have no gain_r.
        res = row["verdicts"]["residual"]["value"]
        gain_r = {r: g.get("gain_r") for r, g in res.items() if isinstance(g, dict)} if isinstance(res, dict) else {}
        return {"gain": row.get("gain"), "bias": row.get("bias"), "fractions": row.get("fractions"),
                "gain_r": gain_r, "detail": row.get("detail")}

    ok, why = V.stable_matches_tstable(metrics(st), metrics(ts))
    return {"ok": ok, "reasons": why}


def _clean_point_metrics(rows: dict[str, dict], seqs: dict, points: dict) -> None:
    """Moving shot with a clean reference on a few frames (`points`: frame -> image): per config
    `row["clean"]` = relMSE, detail error, equivalent spp and gain against it (the ladder scored
    against the same clean frames). A full-sequence row's verdict detail becomes the clean one;
    the per-frame reference's detail stays as `detail_seq_ref` (its own noise swamps detail)."""
    import bevel_metrics as M

    frames = sorted(points)
    for cfg, row in rows.items():
        comb = seqs[cfg]["comb"]
        if not frames or any(f not in comb for f in frames):
            continue
        row["clean"] = {"frames": frames,
                        "relmse": {f: M.relmse_trim(comb[f], points[f]) for f in frames},
                        "detail": M.sequence_detail([comb[f] for f in frames], [points[f] for f in frames])}
    ladder: dict[int, dict[int, float]] = {}
    for cfg, row in rows.items():
        m = RE_LADDER.match(cfg)
        if (m or cfg == "stock") and "clean" in row:
            spp = int(m.group(1)) if m else int(row["spp"])
            for f, e in row["clean"]["relmse"].items():
                if e > 0:
                    ladder.setdefault(f, {})[spp] = e
    have_ladder = all(len(ladder.get(f, {})) >= 2 for f in frames)
    for cfg, row in rows.items():
        cl = row.get("clean")
        if cl is None:
            continue
        cl["relmse_mean"] = float(sum(cl["relmse"].values()) / len(cl["relmse"]))
        if have_ladder and row.get("spp"):
            eq = [M.equivalent_spp_info(cl["relmse"][f], ladder[f]) for f in frames]
            cl["equivalent_spp"] = _gmean([e["spp"] for e in eq])
            cl["equivalent_flags"] = sorted({e["flag"] for e in eq})
            cl["gain"] = cl["equivalent_spp"] / float(row["spp"])
        if "detail" in row:
            row["detail_seq_ref"] = row["detail"]
            row["detail"] = cl["detail"]
            row["detail_ref"] = "clean_points"


def _score_rows(shot_name: str, scored: list[int], seqs: dict, recs: dict, ref_of: dict, vecs: list,
                mlist: list, masks: dict, fractions: dict, static: bool,
                clean_points: dict | None = None, radius: int | None = None) -> dict[str, dict]:
    """Metrics and verdicts of every config against one reference (`ref_of`: frame -> image).
    `clean_points` (frame -> clean image, a few frames) adds `_clean_point_metrics`."""
    import numpy as np
    import bevel_metrics as M

    refs = [ref_of[f] for f in scored]
    ref_residual = M.temporal_residual(refs, vecs, mlist)
    rows: dict[str, dict] = {}
    for cfg, sq in seqs.items():
        rec = recs[f"{shot_name}__{cfg}"]
        comb, noisy = sq["comb"], sq["noisy"]
        frames = [f for f in scored if f in comb]
        row = {"frames": len(frames), "spp": rec.get("spp"), "time_per_frame": _time_per_frame(rec),
               "relmse": {f: M.relmse_trim(comb[f], ref_of[f]) for f in frames}}
        if noisy:
            row["noisy_relmse"] = {f: M.relmse_trim(noisy[f], ref_of[f]) for f in noisy}
        if frames == scored:  # full-sequence metrics (ladder configs cover a few frames only)
            tests = [comb[f] for f in scored]
            row["bias"] = M.region_bias(tests, refs, mlist)
            row["fractions"] = fractions
            row["residual"] = M.temporal_residual(tests, vecs, mlist)  # raw (un-subtracted)
            row["excess"] = {k: row["residual"][k] - ref_residual[k] for k in row["residual"]}
            row["detail"] = M.sequence_detail(tests, refs)
            if radius is not None and len(scored) >= 2:
                # BEVEL: BV-B5-0 begin
                both = ((rec.get("feat") or {}).get("bevel_temporal_mode") == "BOTH")
                ends = end_frames(scored[0], scored[-1], int(radius), both)
                vd = dict(zip(scored, vecs))
                md = dict(zip(scored, mlist))
                row["split"] = {
                    part: split_metrics(sorted(f for f in scored if (f in ends) == (part == "end")),
                                        comb, noisy, ref_of, md, vd)
                    for part in ("end", "interior")}
                row["split"]["both"] = both
                row["split"]["radius"] = int(radius)
                # BEVEL: BV-B5-0 end
        rows[cfg] = row
    if clean_points:
        _clean_point_metrics(rows, seqs, clean_points)

    # Per-frame stock ladder: {frame: {spp: relmse}} and {spp: seconds per frame}.
    ladder: dict[int, dict[int, float]] = {}
    times: dict[int, float] = {}
    for cfg, row in rows.items():
        m = RE_LADDER.match(cfg)
        if m or cfg == "stock":
            spp = int(m.group(1)) if m else int(row["spp"])
            if row["time_per_frame"] is not None:
                times[spp] = row["time_per_frame"]
            for f, e in row["relmse"].items():
                if e > 0:
                    ladder.setdefault(f, {})[spp] = e
    ladder_frames_ = sorted(f for f, lad in ladder.items() if len(lad) >= 2)

    stock = rows.get("stock") or {}
    for cfg, row in rows.items():
        if ladder_frames_ and row.get("spp"):
            eq = [M.equivalent_spp_info(row["relmse"][f], ladder[f]) for f in ladder_frames_ if f in row["relmse"]]
            if eq:
                row["equivalent_spp"] = _gmean([e["spp"] for e in eq])
                row["equivalent_flags"] = sorted({e["flag"] for e in eq})
                row["gain"] = row["equivalent_spp"] / float(row["spp"])
                if times and row["time_per_frame"] and math.isfinite(row["equivalent_spp"]):
                    row["efficiency"] = V.temporal_efficiency(V.stock_time_at(row["equivalent_spp"], times),
                                                              row["time_per_frame"])
        if cfg != "stock" and seqs.get("stock", {}).get("noisy") and seqs[cfg]["noisy"]:
            common = [f for f in scored if f in seqs["stock"]["noisy"] and f in seqs[cfg]["noisy"]]
            if common:
                row["noisy_gain"] = M.noisy_gain([seqs["stock"]["noisy"][f] for f in common],
                                                 [seqs[cfg]["noisy"][f] for f in common],
                                                 [ref_of[f] for f in common])
        _, k = _seed_base(cfg)
        row["seed_flicker"] = None  # two seeds only mean flicker on a static shot
        if static and k == 1 and f"{cfg}_s2" in seqs:
            other = seqs[f"{cfg}_s2"]["comb"]
            common = [f for f in scored if f in seqs[cfg]["comb"] and f in other]
            if common:
                row["seed_flicker"] = M.seed_flicker([seqs[cfg]["comb"][f] for f in common],
                                                     [other[f] for f in common], [masks[f] for f in common])
        if _is_judged(cfg):
            row["verdicts"] = judge_config(row, stock, static)
            row["verdict"] = overall(row["verdicts"])
        row["relmse_mean"] = float(np.mean(list(row["relmse"].values()))) if row["relmse"] else None
        if "noisy_relmse" in row:
            row["noisy_relmse_mean"] = float(np.mean(list(row["noisy_relmse"].values())))
    cmp = _stable_vs_tstable(rows)
    if cmp is not None:
        rows["temporal_stable"]["stable_vs_tstable"] = cmp
    return rows


def analyze_shot(rd: Path, shot_name: str, recs: dict[str, dict], crops: Path | None,
                 radius: int | None = None) -> dict:
    """Metrics and verdicts for one shot from its rendered EXRs. On a static (`lock:`) shot every
    config is scored against the per-frame reference and the clean (frame-averaged) one; the
    verdict uses the clean one when it is valid (`ref` in the result)."""
    import numpy as np
    import bevel_metrics as M

    ref = recs.get(f"{shot_name}__ref")
    if ref is None:
        return {"shot": shot_name, "verdict": G.INCOMPLETE, "reason": "no reference record"}
    shot = ref["shot"]
    if radius is None:
        radius = ref.get("radius")  # recorded by `render --radius`; None = no end/interior split
    static = S.lock_frame(shot.get("camera", "scene")) is not None
    scored = list(ref["scored"])

    def load(tag, f):
        return M.read_exr_passes(_exr_dir(rd, tag) / f"{f:04d}.exr")

    ref_comb, ref_vec, masks = {}, {}, {}
    for f in scored:
        p = load(f"{shot_name}__ref", f)
        ref_comb[f] = p["Combined"][..., :3]
        ref_vec[f] = M.require_pass(p, "Vector")
        depth = M.require_pass(p, "Depth")[..., 0]
        masks[f] = M.region_masks(ref_comb[f], M.view_share(p), depth)
    fractions = M.region_fractions([masks[f] for f in scored])
    vecs = [ref_vec[f] for f in scored]
    mlist = [masks[f] for f in scored]

    configs = sorted(t.split("__", 1)[1] for t in recs if t.startswith(f"{shot_name}__")
                     and t not in (f"{shot_name}__ref", f"{shot_name}__{CLEAN_REF}"))
    clean_points = None
    cref = recs.get(f"{shot_name}__{CLEAN_REF}")
    if cref is not None and not static:
        clean_points = {f: load(f"{shot_name}__{CLEAN_REF}", f)["Combined"][..., :3]
                        for f in (cref.get("scored_out") or ()) if f in set(scored)}
    seqs: dict[str, dict] = {}
    for cfg in configs:
        rec = recs[f"{shot_name}__{cfg}"]
        _check_frames(shot_name, cfg, rec, scored)
        frames = [f for f in scored if f in set(rec.get("scored_out") or rec.get("frames") or ())]
        comb, noisy = {}, {}
        for f in frames:
            p = load(f"{shot_name}__{cfg}", f)
            comb[f] = p["Combined"][..., :3]
            if "Noisy Image" in p:
                noisy[f] = p["Noisy Image"][..., :3]
        seqs[cfg] = {"comb": comb, "noisy": noisy}

    by_ref = {"per_frame": _score_rows(shot_name, scored, seqs, recs, ref_comb, vecs, mlist, masks,
                                       fractions, static, clean_points, radius)}
    clean_info = None
    if static:
        mean, clean_info = clean_reference([ref_comb[f] for f in scored])
        by_ref["clean"] = _score_rows(shot_name, scored, seqs, recs, {f: mean for f in scored}, vecs, mlist,
                                      masks, fractions, static, None, radius)
    used = "clean" if clean_info and clean_info["valid"] else "per_frame"
    rows = by_ref[used]

    if crops is not None:
        crops.mkdir(parents=True, exist_ok=True)
        mid = scored[len(scored) // 2]
        _write_png(crops / f"{shot_name}__ref__{mid:04d}.png", ref_comb[mid])
        for cfg, sq in seqs.items():
            if mid in sq["comb"]:
                _write_png(crops / f"{shot_name}__{cfg}__{mid:04d}.png", sq["comb"][mid])

    judged = [r["verdict"] for r in rows.values() if "verdict" in r]
    verdict = ("FAIL" if "FAIL" in judged else G.INCOMPLETE if G.INCOMPLETE in judged
               else "PASS" if judged else "INFO")
    out = {"shot": shot_name, "static": static, "frames": scored, "camera": shot.get("camera"),
           "ref": used, "reference": clean_info, "radius": radius, "fractions": fractions, "configs": rows, "verdict": verdict,
           "clean_points": sorted(clean_points) if clean_points else None}
    if len(by_ref) > 1:
        out["configs_by_ref"] = {k: v for k, v in by_ref.items() if k != used}
    return out


def _fmt(x, spec=".4g"):
    if x is None:
        return "-"
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return format(x, spec)


def report_md(report: dict) -> str:
    lines = ["# Bevel sequence gate (Block 3 temporal)", "",
             f"Run: `{report['run_dir']}`  device: {report['device']}  overall: **{report['verdict']}**", "",
             "Verdicts: gain >= 2.0 static / 1.5 moving; region bias"
             " |bias| <= 1 % or |bias| <= |bias stock| + 0.5 %; residual gain_r = (excess_stock - excess_test)"
             " / raw_stock >= 0.03 (diffuse, all), >= 0.0 (glossy); detail <= 1.02 x stock (moving);"
             " efficiency > 1.0. Raw = warped residual of the sequence itself, excess = raw - reference's"
             " raw (8-bit levels). Detail is an error (lower is better), against the clean reference"
             " when there is one (`cref` frames on a moving shot); gain clean = equivalent spp / spp"
             " against those clean frames.", ""]
    regions = ("all", "diffuse", "glossy", "highlight", "silhouette")
    for s in report["shots"]:
        lines += [f"## {s['shot']}: {s['verdict']}", ""]
        if "configs" not in s:
            lines += [f"{s.get('reason', '')}", ""]
            continue
        ref_info = s.get("reference")
        if ref_info:
            lines.append(f"Reference used: **{s['ref']}** (clean valid {ref_info['valid']}, max frame drift "
                         f"{ref_info['drift']:.4f}); the other reference's rows are in report.json.")
        lines.append(f"Frames {s['frames'][0]}..{s['frames'][-1]}, camera {s['camera']}, region fractions: "
                     + ", ".join(f"{k} {v:.3f}" for k, v in s["fractions"].items()))
        if s.get("clean_points"):
            lines.append(f"Clean reference frames (detail, gain clean): {s['clean_points']}")
        lines += ["", "| config | frames | relMSE | eq. spp | gain | gain clean | noisy gain | "
                  + " | ".join(f"bias {r}" for r in regions)
                  + " | raw all | raw diffuse | raw glossy | excess all | excess diffuse | excess glossy"
                  " | detail | s/frame | eff. | verdict |",
                  "|" + "---|" * (17 + len(regions))]
        for cfg, r in s["configs"].items():
            bias = r.get("bias") or {}
            ex = r.get("excess") or {}
            raw = r.get("residual") or {}
            lines.append(
                f"| {cfg} | {r['frames']} | {_fmt(r.get('relmse_mean'), '.5f')} | {_fmt(r.get('equivalent_spp'), '.1f')} | "
                f"{_fmt(r.get('gain'), '.3f')} | {_fmt((r.get('clean') or {}).get('gain'), '.3f')} | "
                f"{_fmt(r.get('noisy_gain'), '.3f')} | "
                + " | ".join(_fmt(bias.get(k), '+.4f') for k in regions)
                + f" | {_fmt(raw.get('all'), '.3f')} | {_fmt(raw.get('diffuse'), '.3f')} | {_fmt(raw.get('glossy'), '.3f')}"
                f" | {_fmt(ex.get('all'), '.3f')} | {_fmt(ex.get('diffuse'), '.3f')} | {_fmt(ex.get('glossy'), '.3f')} | "
                f"{_fmt(r.get('detail'), '.4f')} | {_fmt(r.get('time_per_frame'), '.3f')} | "
                f"{_fmt(r.get('efficiency'), '.3f')} | {r.get('verdict', 'info')} |")
        # BEVEL: BV-B5-0 begin
        split_rows = [(cfg, r["split"]) for cfg, r in s["configs"].items() if r.get("split")]
        if split_rows:
            lines += ["", "End vs interior frames (end = first/last R frames, 2R for BOTH):", "",
                      "| config | part | frames | relMSE | noisy relMSE | bias all | bias diffuse | bias glossy"
                      " | raw all | excess all | detail |", "|" + "---|" * 11]
            for cfg, sp in split_rows:
                for part in ("end", "interior"):
                    m = sp[part]
                    b = m.get("bias") or {}
                    lines.append(
                        f"| {cfg} | {part} | {len(m['frames'])} | {_fmt(m.get('relmse_mean'), '.5f')} | "
                        f"{_fmt(m.get('noisy_relmse_mean'), '.5f')} | {_fmt(b.get('all'), '+.4f')} | "
                        f"{_fmt(b.get('diffuse'), '+.4f')} | {_fmt(b.get('glossy'), '+.4f')} | "
                        f"{_fmt((m.get('residual') or {}).get('all'), '.3f')} | "
                        f"{_fmt((m.get('excess') or {}).get('all'), '.3f')} | {_fmt(m.get('detail'), '.4f')} |")
        # BEVEL: BV-B5-0 end
        judged = [(cfg, r["verdicts"]) for cfg, r in s["configs"].items() if r.get("verdicts")]
        if judged:
            lines += ["", "| config | region | bias test | bias stock | bias rule | gain_r |", "|---|---|---|---|---|---|"]
            for cfg, vd in judged:
                bias_v = vd["bias"]["value"] if isinstance(vd["bias"]["value"], dict) else {}
                res_v = vd["residual"]["value"] if isinstance(vd["residual"]["value"], dict) else {}
                for reg in sorted(set(bias_v) | set(res_v)):
                    b = bias_v.get(reg) or {}
                    g = res_v.get(reg)
                    g = g.get("gain_r") if isinstance(g, dict) else None
                    lines.append(f"| {cfg} | {reg} | {_fmt(b.get('bias_test'), '+.4f')} | "
                                 f"{_fmt(b.get('bias_stock'), '+.4f')} | {b.get('rule', '-')} | {_fmt(g, '+.4f')} |")
        fails = [(cfg, k, v) for cfg, r in s["configs"].items() for k, v in (r.get("verdicts") or {}).items()
                 if v["verdict"] != "PASS"]
        for cfg, r in s["configs"].items():
            cmp = r.get("stable_vs_tstable")
            if cmp:
                lines.append(f"- {cfg} vs tstable: {'MATCH' if cmp['ok'] else 'NO MATCH'} {'; '.join(cmp['reasons'])}")
        if fails:
            lines += ["", "Not passing:"]
            lines += [f"- {cfg} {k}: {v['verdict']} {v['reason']}" for cfg, k, v in fails]
        lines.append("")
    return "\n".join(lines)


def purge_exr(rd: Path, shot_name: str) -> int:
    """Delete the shot's EXR directories; returns how many were removed."""
    n = 0
    for d in (rd / "exr").glob(f"{shot_name}__*"):
        if d.is_dir():
            shutil.rmtree(d)
            n += 1
    return n


def analyze(args) -> int:
    rd = run_dir(args)
    recs = latest_records(rd)
    shots = [s.strip() for s in args.shots.split(",") if s.strip()]
    reports = []
    try:
        for name in shots:
            try:
                reports.append(analyze_shot(rd, name, recs, rd / "crops"))
            except (OSError, ValueError, KeyError) as e:
                reports.append({"shot": name, "verdict": G.INCOMPLETE, "reason": f"{type(e).__name__}: {e}"})
    except Exception:
        # A crash in the analysis never leaves multi-GB EXRs behind. Ctrl-C (KeyboardInterrupt)
        # keeps them, so hours of renders can be analysed again; a failing purge never hides the
        # original exception.
        if args.purge_exr:
            for name in shots:
                try:
                    purge_exr(rd, name)
                except OSError as purge_error:
                    print(f"purge of {name} failed: {purge_error}", file=sys.stderr, flush=True)
        raise
    verdicts = [r["verdict"] for r in reports]
    verdict = ("FAIL" if "FAIL" in verdicts else G.INCOMPLETE if G.INCOMPLETE in verdicts
               else "PASS" if "PASS" in verdicts else "INFO")
    report = {"run_dir": str(rd), "device": args.device, "verdict": verdict, "shots": reports}
    (rd / "report.json").write_text(json.dumps(_jsonable(report), indent=1), encoding="utf-8")
    (rd / "report.md").write_text(report_md(report), encoding="utf-8")
    print(f"report: {rd / 'report.md'} ({verdict})", flush=True)
    if args.purge_exr:
        for name in shots:
            if any(r["shot"] == name and "configs" in r for r in reports):
                print(f"purged {purge_exr(rd, name)} EXR dirs of {name}", flush=True)
    return 1 if verdict in ("FAIL", G.INCOMPLETE) else 0


# ==============================================================================
# CLI
# ==============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--machine", choices=("main", "render"), default="main")
        p.add_argument("--device", choices=("OPTIX", "CUDA", "CPU"), required=True)
        p.add_argument("--shots", required=True, help="comma list of shot names")
        p.add_argument("--out", required=True, help="results go to <out>/temporal/<run>/")
        p.add_argument("--run", default=None, help="run name (default <machine>-<device>)")

    r = sub.add_parser("render", help="render shots x configs")
    common(r)
    r.add_argument("--configs", default="stock", help=f"comma list of {', '.join(BASE_CONFIGS)}")
    r.add_argument("--stock", required=True, help="stock Blender executable")
    r.add_argument("--bevel", default=None, help="Bevel executable (temporal configs)")
    r.add_argument("--ladder", default=DEFAULT_LADDER, help="comma list of stock spp for the per-frame "
                   "ladder (default %(default)s; empty = none, every judged config is then INCOMPLETE)")
    r.add_argument("--ref-spp", type=G._positive_int, default=None, help="override every shot's reference spp")
    r.add_argument("--radius", type=int, default=None,
                   help="temporal radius; refuse shots whose halo is smaller")
    r.add_argument("--ladder-frames", type=G._positive_int, default=3, help="ladder frames per shot")
    r.add_argument("--ladder-at", default="", help="comma list of explicit ladder frames (overrides --ladder-frames)")
    r.add_argument("--clean-ref-spp", type=G._positive_int, default=None,
                   help="moving shots: also render a clean reference (`cref`, no denoise) at this spp on the "
                   "ladder frames; analyze scores detail and a clean gain against it")
    r.add_argument("--seeds", type=G._positive_int, default=1, help="seeds per stock/temporal config")
    r.add_argument("--reference", action="store_true", help="also render the converged reference")
    r.add_argument("--scenes-json", default=str(_HERE / "gate_scenes.local.json"))
    r.add_argument("--busy-threshold", type=G._percent, default=G.BUSY_UTIL)
    r.add_argument("--cycles-log-level", default=None, help="Blender --log-level for the render processes")  # BV-B9-0

    m = sub.add_parser("methods", help="run external comparison method scripts on rendered shots")
    common(m)
    m.add_argument("--methods", required=True, help="comma list (perframe,tstable,proto,...)")
    m.add_argument("--methods-dir", required=True, help="directory holding <method>.py scripts")
    m.add_argument("--python", default=sys.executable, help="interpreter for the method scripts")

    a = sub.add_parser("analyze", help="write report.{json,md} and crops; exit 0 unless FAIL/INCOMPLETE")
    common(a)
    a.add_argument("--purge-exr", action=argparse.BooleanOptionalAction, default=True,
                   help="delete the analysed shots' EXRs afterwards (default on)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "render":
        return render(args)
    if args.cmd == "methods":
        return methods(args)
    return analyze(args)


if __name__ == "__main__":
    sys.exit(main())
