# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Bevel benchmark gate: orchestrator (`run`); `analyze` lives in `bevel_gate_analyze.py`.

Run both subcommands with Blender's bundled Python (no `bpy` needed, but `analyze` reads EXRs
through OpenImageIO, which only the bundled Python ships), e.g.
`<build>/bin/5.3/python/bin/python.exe`:

    python bevel_gate.py run --machine main --device CPU --stock <blender.exe> --bevel <bevel.exe> --out <dir>
    python bevel_gate.py analyze --out <dir> --device CPU --required pinhole,cornell

`run` renders every scene/config pair in a fresh process (`bevel_gate_bench.py`) with an isolated,
empty Blender user environment, appends one JSON line per job to `<out>/results.jsonl` and resumes
by skipping a tag only when an ok record has the same run key (device, reduction, spp, threads,
SHA-256 of the executable, build hash, isolation, denoise mode). The build hash is SHA-256 over the executable
plus every file of its Cycles add-on (`<exe dir>/<version>/scripts/addons_core/cycles/`, kernels
in `lib/` included). `analyze` compares Bevel configs against stock, judges `feat:` / `solo:` configs against
the converged reference (`--reference`) and writes `gate_report.json` / `gate_report.md`; exit code
0 = PASS, 2 = PASS_WITH_NOISY, 1 = anything else.

Feature configs: `feat:<prop>=<value>[,<prop>=<value>]` renders the Bevel build in Bevel mode with
every switch at its default, then the listed `scene.cycles.bevel_*` properties set; records are
tagged `<scene>__feat_<slug>` ("on top of earlier blocks at their defaults"). `solo:` takes the same
syntax but renders the feature alone: every switch as in `alloff`, then the listed properties
(tag `<scene>__solo_<slug>`). `analyze --targets bevel_a=s1+s2,bevel_b=s3` names the scenes each
feature targets (keyed by `bevel_*` property or by `feat_*` / `solo_*` tag; efficiency must exceed
1.0 there and reach 0.97 elsewhere; on denoised scenes the denoised detail error must drop to
<= 0.95 x control there and stay <= 1.02 x control elsewhere); plain `--targets s1,s2` targets every
feature. Tax is judged against `bstock`; `feat:` efficiency/detail against `defaults` and `solo:`
efficiency/detail against `alloff` (same Bevel build); values against the stock binary are
information only.

`run --denoise oidn` makes every non-`ref` job denoise with OIDN (albedo + normal, accurate
prefilter, high quality) whatever the scene sets; `ref` stays undenoised. The mode is part of the
run key, so `scene` (default: each scene's own settings) and `oidn` results never resume each other.

Reduced runs (`--smoke` = resolution / 12 and 8 spp, or `--res-div N` / `--spp N`) are allowed for
identity but never give a timing verdict. Standard CPU identity recipe (CPU renders are bit-exact):

    run --device CPU --smoke                                   (all procedural scenes)
    run --device CPU --scenes interior_a,interior_b --res-div 4 --spp 16   (production scenes, same --out)
    analyze --device CPU --required <those scenes>             -> PASS_WITH_NOISY when identity holds

On CPU, production scenes also render a UV-stripped copy (`<scene>_nouv__<config>`, always at
1 thread, strict `max_abs == 0`, also required; its stock_repeat spread is informational); the
unmodified production scene gets the look check (mean_ratio within 1 % of stock), because Blender's
evaluated UVs are not bit-repeatable across processes.

Timing verdicts need full-size GPU (or CPU) runs; `--min-stock-sec S` first probes each procedural
scene and doubles its spp (up to x8) until the warm stock render takes at least S seconds.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Callable, Mapping

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bevel_gate_scenes as S

DEFAULT_CONFIGS = "stock,stock_repeat,bstock,alloff,defaults"
COMPARED = ("bstock", "alloff", "defaults")
STOCK_CONFIGS = ("stock", "stock_repeat", "ref")
# Production scenes on CPU also run these configs UV-stripped (`<scene>_nouv__<config>`): Blender's
# evaluated mesh UVs differ between processes by last bits, so stock is not bit-repeatable with UVs.
# They always render single-threaded: multi-threaded CPU renders are not bit-repeatable either.
# `stock_repeat` is the built-in control (its spread vs stock is informational only).
NOUV_CONFIGS = ("stock", "stock_repeat", "bstock", "alloff", "defaults")
NOUV_THREADS = 1
SEED = 7
REF_SEED = 1234
CPU_THREADS = 16
JOB_TIMEOUT = 3600.0
REF_TIMEOUT = 4 * 3600.0
SMOKE_DIV = 12
SMOKE_SPP = 8
MAX_SPP_SCALE = 8
BUSY_UTIL = 10.0
SETTLE_WAIT = 3.0
QUICK_WAIT = 5.0
QUICK_RESAMPLES = 6
BUSY_WAIT = 60.0
BUSY_RETRIES = 10
USER_DIR_VARS = {
    "BLENDER_USER_CONFIG": "config",
    "BLENDER_USER_SCRIPTS": "scripts",
    "BLENDER_USER_EXTENSIONS": "extensions",
    "BLENDER_USER_DATAFILES": "datafiles",
}
PASS_WITH_NOISY = "PASS_WITH_NOISY"
INCOMPLETE = "INCOMPLETE"

# Regexes for Cycles' --debug-cycles timing summary.
RE_PT = re.compile(r"Path Tracing\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)")
# BEVEL: gate harness: one path-trace work of the render scheduler (--debug-cycles), one per tile
# and chunk. Cycles' summary ("Path Tracing" above) covers only the last tile of a tiled render.
RE_PT_WORK = re.compile(r"Rendered \d+ samples in ([0-9.eE+-]+) seconds \(")
RE_AF = re.compile(r"Adaptive Filter\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)")
RE_DN = re.compile(r"Denoiser\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)")
RE_TOTAL = re.compile(r"Total render time:\s*([0-9.eE+-]+)")
RE_NOSYNC = re.compile(r"Render time \(without synchronization\):\s*([0-9.eE+-]+)")
RE_SYNC = re.compile(r"Total time spent synchronizing data:\s*([0-9.eE+-]+)")
RE_MINS = re.compile(r"Min Samples:\s*(\d+)")
RE_MEMLINE = re.compile(r"Mem:\s*([0-9.]+)([MG]).*?Peak:?\s*([0-9.]+)([MG])")
RE_END = re.compile(r"GATE_RENDER_END \d+ ([0-9.eE+-]+)")
RE_ERROR = re.compile(r"(?i)\b(error|out of memory|failed|exception|traceback)\b")


# ==============================================================================
# run
# ==============================================================================

def parse_log(text: str) -> list[dict]:
    """Per-render timings from a child log, split on GATE_RENDER_BEGIN markers.

    A `no_sync` larger than that render's own GATE_RENDER_END wall time cannot belong to it
    (a summary flushed into the wrong chunk) and is dropped.
    """
    renders = []
    for chunk in re.split(r"GATE_RENDER_BEGIN \d+", text)[1:]:
        body = chunk.split("GATE_RENDER_END")[0]

        def last(rx):
            m = rx.findall(chunk)  # The summary can flush slightly after the END marker.
            return m[-1] if m else None

        pt, af, dn = last(RE_PT), last(RE_AF), last(RE_DN)
        works = [float(x) for x in RE_PT_WORK.findall(body)]
        total, nosync, mins = last(RE_TOTAL), last(RE_NOSYNC), last(RE_MINS)
        end = RE_END.search(chunk)
        wall = float(end.group(1)) if end else None
        sync = RE_SYNC.findall(chunk)
        no_sync = float(nosync) if nosync else None
        if no_sync is not None and wall is not None and no_sync > wall:
            no_sync = None
        entry = {
            "path_trace": round(sum(works), 6) if works else (float(pt[0]) if pt else None),
            "path_trace_stats": float(pt[0]) if pt else None,
            "path_trace_works": len(works),
            "adaptive_filter": float(af[0]) if af else None,
            "denoise": float(dn[0]) if dn else None,
            "total": float(total) if total else None,
            "no_sync": no_sync,
            "wall": wall,
            "sync": round(sum(float(x) for x in sync), 4) if sync else None,
            "min_samples": int(mins) if mins else None,
        }
        mem = RE_MEMLINE.findall(body)
        if mem:
            _, _, peak, unit = mem[-1]
            entry["peak_mem_mb"] = round(float(peak) * (1024.0 if unit == "G" else 1.0), 1)
        renders.append(entry)
    return renders


PROP_CONFIGS = ("feat:", "solo:")  # `<prefix><prop>=<value>[,...]` configs -> tags feat_* / solo_*


def split_configs(text: str) -> list[str]:
    """Split a comma list, keeping commas inside `feature:{...}` JSON and the `<prop>=<value>`
    items that continue a `feat:` / `solo:` config (`feat:a=1,b=2,alloff` -> `feat:a=1,b=2`, `alloff`)."""
    out, cur, depth = [], "", 0
    for ch in text:
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        depth += (ch == "{") - (ch == "}")
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    merged: list[str] = []
    for item in out:
        if merged and merged[-1].startswith(PROP_CONFIGS) and "=" in item and ":" not in item:
            merged[-1] += "," + item
        else:
            merged.append(item)
    return merged


# BEVEL: BV-B10-0: `debug_bevel_*` properties (e.g. `debug_bevel_cutout_block_shift=1`) are accepted
# too, so a gate config can override debug/benchmark parameters.
RE_FEAT_PROP = re.compile(r"(?:debug_)?bevel_[A-Za-z0-9_]+")


def _feat_value(text: str):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text.strip("'\"")


def parse_feat(config: str) -> dict:
    """`feat:` / `solo:<prop>=<value>[,<prop>=<value>]` -> {prop: value} (True/False, int, float or
    enum string)."""
    prefix = next((p for p in PROP_CONFIGS if config.startswith(p)), "")
    body = config[len(prefix):]
    props: dict = {}
    for item in (i.strip() for i in body.split(",")):
        name, sep, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not value or not RE_FEAT_PROP.fullmatch(name):
            raise ValueError(f"bad {prefix or 'feat:'} item {item!r} in {config!r} (want [debug_]bevel_<prop>=<value>)")
        if name in props:
            raise ValueError(f"{name} given twice in {config!r}")
        props[name] = _feat_value(value)
    return props


def _feat_slug(props: Mapping) -> str:
    """`a=True` -> `a`; other values join the name (`b-0.5`); several props join with `+`."""
    parts = []
    for name, value in props.items():
        parts.append(name if value is True else re.sub(r"[^A-Za-z0-9_.-]", "-", f"{name}-{value}"))
    return "+".join(parts)


def config_tag(config: str) -> str:
    if config.startswith("feature:"):
        canon = json.dumps(json.loads(config[len("feature:"):]), sort_keys=True)
        return "feature-" + hashlib.sha1(canon.encode()).hexdigest()[:8]
    for prefix in PROP_CONFIGS:  # feat:... -> feat_<slug>, solo:... -> solo_<slug>
        if config.startswith(prefix):
            return prefix[:-1] + "_" + _feat_slug(parse_feat(config))
    return config


def gpu_utilization() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.split()
        return max(float(x) for x in out)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wait_gpu_idle(sleep=time.sleep, read=gpu_utilization, log=print,
                  threshold: float = BUSY_UTIL) -> tuple[bool, list]:
    """(idle, samples): idle once the mean of three 1-s-apart utilization samples is <= `threshold` %.

    Waits 3 s first (lets the previous job's clock-down tail pass), re-samples every 5 s up to 6
    times, then falls back to 60 s waits, `BUSY_RETRIES` times. Fails closed: if any reading is
    unavailable the GPU is not idle. `samples` holds each three-reading sample, or "unavailable".
    """
    history: list = []
    sleep(SETTLE_WAIT)
    for attempt in range(BUSY_RETRIES + 1):
        for quick in range(QUICK_RESAMPLES + 1):
            samples = []
            for i in range(3):
                if i:
                    sleep(1.0)
                samples.append(read())
            if any(u is None for u in samples):
                history.append("unavailable")
                return False, history
            history.append(samples)
            if statistics.fmean(samples) <= threshold:
                return True, history
            if quick < QUICK_RESAMPLES:
                sleep(QUICK_WAIT)
        if attempt < BUSY_RETRIES:
            log(f"    GPU busy ({statistics.fmean(samples):.0f} %), waiting {BUSY_WAIT:.0f} s")
            sleep(BUSY_WAIT)
    return False, history


def gpu_after(read, threshold: float) -> dict:
    """One utilization sample after a GPU job; unavailable or above threshold -> busy_after."""
    u = read()
    return {"util_after": u, "busy_after": u is None or u > threshold}


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cycles_addon_dir(exe: str | Path) -> Path | None:
    """`<exe dir>/<version>/scripts/addons_core/cycles/` (add-on Python plus `lib/` kernels)."""
    root = Path(exe).resolve().parent
    found = sorted(p for p in root.glob("*/scripts/addons_core/cycles") if p.is_dir())
    return found[-1] if found else None


def build_hash(exe: str | Path) -> str:
    """SHA-256 over the executable plus every file under its Cycles add-on dir (kernels included).

    `__pycache__` / `*.pyc` are skipped: Blender writes bytecode into the install at runtime, so
    they would change the hash between runs of the same build. An install without the add-on
    dir hashes the executable plus a marker (raises OSError if the executable is missing).
    """
    h = hashlib.sha256()
    h.update(b"exe\0" + file_sha256(exe).encode())
    addon = cycles_addon_dir(exe)
    if addon is None:
        h.update(b"\0no cycles add-on dir")
        return h.hexdigest()
    for path in sorted(addon.rglob("*"), key=lambda p: p.relative_to(addon).as_posix()):
        rel = path.relative_to(addon)
        if not path.is_file() or "__pycache__" in rel.parts or path.suffix == ".pyc":
            continue
        h.update(b"\0" + rel.as_posix().encode() + b"\0" + file_sha256(path).encode())
    return h.hexdigest()


_BUILD_CACHE: dict[str, tuple] = {}  # resolved exe -> (signature, hashed_at_ns, exe_sha256, build_hash)
RACY_NS = 2_000_000_000  # files modified this close to the hash time are re-hashed (mtime granularity)


def _install_signature(exe: str | Path) -> tuple:
    """(path, size, mtime_ns) of the executable and of every file `build_hash` covers."""
    p = Path(exe).resolve()
    st = p.stat()
    items = [("", st.st_size, st.st_mtime_ns)]
    addon = cycles_addon_dir(p)
    if addon is not None:
        for path in addon.rglob("*"):
            rel = path.relative_to(addon)
            if "__pycache__" in rel.parts or path.suffix == ".pyc" or not path.is_file():
                continue
            fst = path.stat()
            items.append((rel.as_posix(), fst.st_size, fst.st_mtime_ns))
    return (str(p), tuple(sorted(items)))


def current_build(exe: str | Path) -> tuple[str, str]:
    """(exe_sha256, build_hash) of the install as it is on disk now.

    Cached by the install's file signature (sizes and mtimes), so calling it before every job is
    cheap while a rebuild (new exe or kernels) is re-hashed. As in git's racy-clean rule, the cache
    is only trusted when every file was already older than RACY_NS when it was hashed, so a
    same-size rewrite within one mtime tick is never missed. Raises OSError if the exe is missing.
    """
    sig = _install_signature(exe)
    hit = _BUILD_CACHE.get(sig[0])
    if hit and hit[0] == sig and max(m for _, _, m in sig[1]) < hit[1] - RACY_NS:
        return hit[2], hit[3]
    hashed_at = time.time_ns()
    sha, bh = file_sha256(exe), build_hash(exe)
    _BUILD_CACHE[sig[0]] = (sig, hashed_at, sha, bh)
    return sha, bh


def exe_hashes(args) -> dict[str, str]:
    """Build hash (`build_hash`) of the stock and Bevel installs at plan time (raises OSError if
    an executable is missing). `_run_job` re-checks the install right before each launch."""
    return {exe: current_build(exe)[1] for exe in (args.stock, args.bevel)}


def child_env(out: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """`base` (default: this process's environment) with Blender's user dirs pointed at fresh,
    empty directories under `<out>/isolated_user/`, so no user add-ons, preferences, extensions
    or datafiles reach a render. The directory is wiped and recreated on every call (once per run).
    """
    root = Path(out) / "isolated_user"
    if root.exists():
        shutil.rmtree(root)
    env = dict(os.environ if base is None else base)
    for var, sub in USER_DIR_VARS.items():
        d = root / sub
        d.mkdir(parents=True)
        env[var] = str(d)
    return env


def is_isolated(env: Mapping[str, str], out: Path) -> bool:
    """True only if all four BLENDER_USER_* variables point at their `<out>/isolated_user/` dirs."""
    root = (Path(out) / "isolated_user").resolve()
    for var, sub in USER_DIR_VARS.items():
        value = env.get(var)
        if not value or Path(value).resolve() != root / sub:
            return False
    return True


def denoise_mode(rec: dict) -> str:
    """`oidn` for a `run --denoise oidn` job/record, else `scene` (the scene's own denoise settings;
    the never-denoised `ref` is `scene` in both modes, so one reference serves both)."""
    return "oidn" if rec.get("denoise") == "oidn" else "scene"


def run_key(rec: dict) -> tuple:
    """What a result depends on besides the tag: device, reduction, spp, threads, binary bytes,
    build (executable + Cycles add-on and kernels), isolation, denoise mode."""
    return (str(rec.get("device") or "").upper(), rec.get("res_div"), rec.get("spp"), rec.get("threads"),
            rec.get("exe_sha256"), rec.get("build_hash"), bool(rec.get("isolated_user")), denoise_mode(rec))


def _read_done(results: Path) -> dict[str, set[tuple]]:
    """tag -> run keys of its ok records (resume skips a job only when its key matches)."""
    done: dict[str, set[tuple]] = {}
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ok") and "tag" in rec:
                done.setdefault(rec["tag"], set()).add(run_key(rec))
    return done


def _append(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _exe_ids(exe: str, hashes: Mapping[str, str]) -> dict:
    """`exe_sha256` (executable bytes) and `build_hash` (`hashes`: executable + Cycles add-on)."""
    try:
        sha = current_build(exe)[0]
    except OSError:
        sha = hashes.get(exe)  # unit tests plan jobs for made-up paths with made-up hashes
    return {"exe": exe, "exe_sha256": sha, "build_hash": hashes.get(exe)}


def plan_jobs(args, specs: list[S.SceneSpec], hashes: Mapping[str, str]) -> list[dict]:
    configs = split_configs(args.configs)
    res_div = args.res_div or (SMOKE_DIV if args.smoke else None)
    spp_override = args.spp or (SMOKE_SPP if args.smoke else None)
    reduced = bool(res_div or spp_override)
    jobs = []
    for spec in specs:
        spp = spp_override or spec.spp
        kwargs = dict(spec.builder_kwargs)
        if spec.builder and "samples" in kwargs:
            kwargs["samples"] = spp
        scene = {**asdict(spec), "builder_kwargs": kwargs, "machines": list(spec.machines)}
        base = {
            "device": args.device, "spp": spp, "seed": SEED,
            "denoise": "oidn" if getattr(args, "denoise", "scene") == "oidn" else None,
            "adaptive": None, "repeats": args.repeats,
            "threads": CPU_THREADS if args.device == "CPU" else None,
            "res_div": res_div, "reduced": reduced, "spp_scale": 1,
            "isolated_user": False,  # set by run() from the env actually passed
            "busy_threshold": args.busy_threshold if args.device != "CPU" else None,
        }
        for cfg in configs:
            exe = args.stock if cfg in STOCK_CONFIGS else args.bevel
            job = {**base, "scene": copy.deepcopy(scene), "tag": f"{spec.name}__{config_tag(cfg)}",
                   "config": cfg, **_exe_ids(exe, hashes)}
            if cfg.startswith(PROP_CONFIGS):
                job.update(config=config_tag(cfg), feat=parse_feat(cfg))
            jobs.append(job)
        if args.reference:
            jobs.append({**base, "scene": copy.deepcopy(scene), "tag": f"{spec.name}__ref", "config": "ref",
                         **_exe_ids(args.stock, hashes),
                         "spp": spp_override or spec.ref_spp, "seed": REF_SEED,
                         "ref_spp_reduced": bool(spp_override),
                         "adaptive": False, "denoise": False, "repeats": 1})
        if spec.production and args.device == "CPU":
            # Strict CPU identity runs on a UV-stripped copy (scene "<name>_nouv"); see NOUV_CONFIGS.
            nouv = {**scene, "name": f"{spec.name}_nouv"}
            for cfg in (c for c in configs if c in NOUV_CONFIGS):
                exe = args.stock if cfg in STOCK_CONFIGS else args.bevel
                jobs.append({**base, "scene": copy.deepcopy(nouv), "tag": f"{spec.name}_nouv__{cfg}",
                             "config": cfg, **_exe_ids(exe, hashes), "nouv": True,
                             "threads": NOUV_THREADS})
    return jobs


def apply_spp_scale(job: dict, scale: int) -> None:
    """Multiply a (scale-1) job's spp by `scale` and record it; the reference keeps its spp."""
    if job["config"] != "ref":
        job["spp"] = job["spp"] * scale
        kwargs = job["scene"].get("builder_kwargs") or {}
        if "samples" in kwargs:
            kwargs["samples"] = job["spp"]
    job["spp_scale"] = scale


def probe_spp_scale(render_warm: Callable[[int], float | None], target: float,
                    max_scale: int = MAX_SPP_SCALE) -> int:
    """Smallest power-of-two spp multiplier (<= max_scale) whose warm stock time reaches `target`.

    `render_warm(scale)` returns the warm render time at that multiplier, or None if the probe
    failed (then the current scale is kept; a short scene simply stays tax NOISY).
    """
    scale = 1
    while True:
        t = render_warm(scale)
        if t is None or t >= target or scale >= max_scale:
            return scale
        scale *= 2


def _run_job(job: dict, out: Path, env: dict[str, str], read=gpu_utilization) -> dict:
    tag = job["tag"]
    spec = job["scene"]
    rec = {"tag": tag, "scene": spec["name"], "config": job["config"]}
    rec.update({k: job.get(k) for k in ("exe", "exe_sha256", "build_hash", "device", "res_div", "spp",
                                         "spp_scale", "reduced", "isolated_user", "threads", "denoise")})
    if "ref_spp_reduced" in job:
        rec["ref_spp_reduced"] = job["ref_spp_reduced"]
    if job.get("feat"):
        rec["feat"] = job["feat"]
    rec["production"] = bool(spec.get("production"))
    if job.get("nouv"):
        rec["nouv"] = True
    if spec.get("blend") and not Path(spec["blend"]).exists():
        return {**rec, "ok": False, "status": "SKIPPED", "reason": f"blend not on disk: {spec['blend']}"}
    gpu = job["device"] != "CPU"
    if gpu:
        rec["busy_threshold"] = job["busy_threshold"]
        idle, rec["gpu_util_samples"] = wait_gpu_idle(threshold=job["busy_threshold"], read=read)
        if not idle:
            unavailable = rec["gpu_util_samples"][-1:] == ["unavailable"]
            return {**rec, "ok": False, "status": "BUSY",
                    "reason": "GPU utilization unavailable" if unavailable else "GPU busy"}

    # Re-hash right before the launch so a rebuild during the run shows up as a different build
    # (the analyzer's mixed-builds check) instead of being labelled with the plan-time hash.
    try:
        sha, bh = current_build(job["exe"])
    except OSError as e:
        return {**rec, "ok": False, "status": "FAILED", "reason": f"cannot hash executable: {e}"}
    if bh != job.get("build_hash"):
        rec["planned_build_hash"] = job.get("build_hash")
        print(f"    ! {job['exe']} changed since the run was planned (build hash {bh[:12]})", flush=True)
    job["exe_sha256"], job["build_hash"] = sha, bh
    rec["exe_sha256"], rec["build_hash"] = sha, bh

    job_path = out / "jobs" / f"{tag}.json"
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
    cmd = [job["exe"], "-b"]
    cmd += ["--disable-autoexec", spec["blend"]] if spec.get("blend") else ["--factory-startup"]
    if job.get("threads"):
        cmd += ["-t", str(job["threads"])]
    cmd += ["--debug-cycles", "-P", str(_HERE / "bevel_gate_bench.py"), "--", "--job", str(job_path)]
    log_path = out / "logs" / f"{tag}.log"
    timeout = REF_TIMEOUT if job["config"] == "ref" else JOB_TIMEOUT
    t0 = time.time()
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode
    except subprocess.TimeoutExpired:
        rc = -999
    if gpu:
        time.sleep(1.0)  # let nvidia-smi's averaging window leave our own (finished) render
        rec.update(gpu_after(read, job["busy_threshold"]))
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"GATE_JSON (\{.*\})", text)
    rec.update(rc=rc, proc_wall=round(time.time() - t0, 2), cmd=cmd)
    if m:
        rec["bench"] = json.loads(m.group(1))
        for key in ("bevel_switches_checked", "bevel_switches_note"):  # alloff's proof
            if key in rec["bench"]:
                rec[key] = rec["bench"][key]
    rec["renders"] = parse_log(text)
    rec["errors"] = [ln for ln in text.splitlines() if RE_ERROR.search(ln)][:12]
    rec["ok"] = bool(m) and rc == 0
    if not rec["ok"]:
        rec["status"] = "FAILED"
    return rec


def _warm(rec: dict) -> list[float]:
    return [r["no_sync"] for r in (rec.get("renders") or [])[1:] if r.get("no_sync") is not None]


def _probe_scales(args, specs, jobs, out: Path, env: dict[str, str], stock_sha: str) -> dict[str, int]:
    """spp multiplier per procedural scene (cached in `<out>/probes.jsonl` by run key)."""
    probes = out / "probes.jsonl"
    cached: dict[str, int] = {}
    if probes.exists():
        for line in probes.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "decision" in rec:
                cached[json.dumps(rec["key"])] = int(rec["decision"])
    scales = {}
    for spec in specs:
        if spec.production:
            continue
        template = next((j for j in jobs if j["scene"]["name"] == spec.name and j["config"] != "ref"), None)
        if template is None:
            continue
        key = [spec.name, list(run_key({**template, "exe_sha256": stock_sha, "build_hash": stock_sha})),
               args.min_stock_sec]
        cache_key = json.dumps(key)
        if cache_key in cached:
            scales[spec.name] = cached[cache_key]
            continue

        def render_warm(scale: int, template=template) -> float | None:
            job = copy.deepcopy(template)
            job.pop("feat", None)
            job.update(config="stock", exe=args.stock, repeats=2, tag=f"{spec.name}__probe_x{scale}",
                       out_dir=str(out / "probe_exr"))
            apply_spp_scale(job, scale)
            print(f"    probe {job['tag']} ({job['spp']} spp) ...", flush=True)
            rec = _run_job(job, out, env)
            _append(probes, {"probe": job["tag"], "ok": rec["ok"], "status": rec.get("status"),
                             "renders": rec.get("renders")})
            warm = _warm(rec) if rec["ok"] else []
            return warm[0] if warm else None

        scales[spec.name] = probe_spp_scale(render_warm, args.min_stock_sec)
        _append(probes, {"key": key, "decision": scales[spec.name]})
    return scales


def select_specs(machine: str, scenes_json: Path, scenes: str) -> list[S.SceneSpec]:
    """`--scenes`: "all" = the machine's default set; else the named scenes in order. Block 10 cut-out
    scenes (`S.OMM_PROCEDURAL`) and opt-in production rows are selectable by name only.
    KeyError names unknown scenes."""
    specs = S.scene_set(machine, scenes_json)
    if scenes == "all":
        return specs
    wanted = [s.strip() for s in scenes.split(",") if s.strip()]
    by_name = {s.name: s for s in specs}
    # BEVEL: BV-B10-0 begin
    by_name.update({n: s for n, s in S.OMM_PROCEDURAL.items() if machine in s.machines and n not in by_name})
    for w in wanted:
        spec = S.omm_procedural_spec(w) if "@" in w else None
        if spec is not None and machine in spec.machines:
            by_name.setdefault(w, spec)
    by_name.update({n: s for n, s in S.load_production(scenes_json).items()
                    if s.opt_in and machine in s.machines and n not in by_name})
    # BEVEL: BV-B10-0 end
    missing = [w for w in wanted if w not in by_name]
    if missing:
        raise KeyError(f"unknown scene(s) for machine {machine}: {', '.join(missing)}")
    return [by_name[w] for w in wanted]


def run(args) -> int:
    try:
        hashes = exe_hashes(args)
    except OSError as e:
        print(f"cannot read executable: {e}", file=sys.stderr)
        return 2
    for exe in (args.stock, args.bevel):
        if cycles_addon_dir(exe) is None:
            print(f"warning: no Cycles add-on dir next to {exe}; build hash covers the executable only",
                  file=sys.stderr)
    if Path(args.stock).resolve() == Path(args.bevel).resolve() or hashes[args.stock] == hashes[args.bevel]:
        print("--stock and --bevel are the same executable (same path or same SHA-256); refusing to run",
              file=sys.stderr)
        return 2

    out = Path(args.out)
    try:
        specs = select_specs(args.machine, Path(args.scenes_json), args.scenes)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 2
    for sub in ("jobs", "logs", "exr"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    results = out / "results.jsonl"
    done = _read_done(results)
    jobs = plan_jobs(args, specs, hashes)
    env = child_env(out)
    isolated = is_isolated(env, out)
    for job in jobs:
        job["out_dir"] = str(out / "exr")
        job["sys_path"] = [str(_HERE)]
        job["isolated_user"] = isolated
    if args.min_stock_sec > 0 and not (jobs and jobs[0]["reduced"]):
        scales = _probe_scales(args, specs, jobs, out, env, hashes[args.stock])
        for job in jobs:
            if job["scene"]["name"] in scales:
                apply_spp_scale(job, scales[job["scene"]["name"]])

    for idx, job in enumerate(jobs):
        if run_key(job) in done.get(job["tag"], ()):
            continue
        print(f"[{idx + 1}/{len(jobs)}] {job['tag']} ...", flush=True)
        rec = _run_job(job, out, env)
        _append(results, rec)
        warm = [r.get("no_sync") for r in rec.get("renders", [])[1:]]
        print(f"    ok={rec['ok']} status={rec.get('status', '-')} rc={rec.get('rc')} warm_no_sync={warm}",
              flush=True)
        for e in ([] if rec["ok"] else rec.get("errors", [])[:6]):
            print("    ! " + e[:200], flush=True)
    print("GATE_RUN_DONE", flush=True)
    return 0


# ==============================================================================
# CLI
# ==============================================================================

def _percent(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 100.0:
        raise argparse.ArgumentTypeError(f"{text} is outside 0-100")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} must be >= 1")
    return value


def _non_negative(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} must be >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="render scenes x configs")
    r.add_argument("--machine", choices=("main", "render"), required=True)
    r.add_argument("--device", choices=("OPTIX", "CUDA", "CPU"), required=True)
    r.add_argument("--stock", required=True, help="stock Blender executable")
    r.add_argument("--bevel", required=True, help="Bevel executable")
    r.add_argument("--out", required=True)
    r.add_argument("--configs", default=DEFAULT_CONFIGS,
                   help="comma list of stock,stock_repeat,bstock,alloff,defaults,feature:<json>,"
                        "feat:<prop>=<value>[,<prop>=<value>],solo:<prop>=<value>[,<prop>=<value>]")
    r.add_argument("--denoise", choices=("scene", "oidn"), default="scene",
                   help="scene = each scene's own denoise settings; oidn = every non-ref job denoises with "
                        "OIDN (albedo+normal, accurate prefilter, high quality); ref stays undenoised")
    r.add_argument("--scenes", default="all", help="all or a comma list of scene names")
    r.add_argument("--scenes-json", default=str(_HERE / "gate_scenes.local.json"),
                   help="machine-local production scene map")
    r.add_argument("--reference", action="store_true", help="also render a high-spp stock reference")
    r.add_argument("--repeats", type=int, default=6)
    r.add_argument("--smoke", action="store_true",
                   help=f"resolution / {SMOKE_DIV}, {SMOKE_SPP} spp (all scenes): identity only, never timing")
    r.add_argument("--res-div", type=_positive_int, default=None,
                   help="divide resolution by N (recorded as reduced: identity only, never timing)")
    r.add_argument("--spp", type=_positive_int, default=None,
                   help="override spp (recorded as reduced: identity only, never timing)")
    r.add_argument("--min-stock-sec", type=_non_negative, default=0.0,
                   help="probe procedural scenes and scale spp x2 (up to x8) until the warm stock render "
                        "takes at least this long (0 = off)")
    r.add_argument("--busy-threshold", type=_percent, default=BUSY_UTIL,
                   help="GPU jobs wait while mean utilization is above this percent; above 10 the tax "
                        "verdict is advisory (NOISY)")
    a = sub.add_parser("analyze", help="write gate_report.{json,md}; exit 0 PASS, 2 PASS_WITH_NOISY, 1 other")
    a.add_argument("--out", required=True)
    a.add_argument("--device", choices=("OPTIX", "CUDA", "CPU"), required=True)
    a.add_argument("--required", default="", help="comma list of scenes that must PASS (required for an overall PASS)")
    a.add_argument("--targets", default="",
                   help="feature target scenes (efficiency > 1.0 there, >= 0.97 elsewhere; denoised detail "
                        "error <= 0.95 x control there, <= 1.02 x elsewhere): comma list of "
                        "<prop>=<scene>[+<scene>...] per feature (<prop> = bevel_* property or feat_*/solo_* "
                        "tag); plain <scene> items target every feature")
    a.add_argument("--report-dir", default=None,
                   help="write gate_report.{json,md} here instead of --out")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "run":
        return run(args)
    import bevel_gate_analyze  # imports this module; kept lazy to avoid an import cycle

    return bevel_gate_analyze.main(args)


if __name__ == "__main__":
    sys.exit(main())
