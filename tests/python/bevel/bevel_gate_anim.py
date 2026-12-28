# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Animation-sequence gate (BEVEL: BV-B5-0): orchestrator (`run` / `analyze`) for Block 5.

Proves animation speedups without pixel or handler-order changes. Run with Blender's bundled Python
(no `bpy` needed):

    python bevel_gate_anim.py run --machine main --device CPU --stock <blender.exe> --bevel <bevel.exe> \\
        --out <dir> --scenes product --frames 1 4 --configs stock,bstock [--smoke]
    python bevel_gate_anim.py analyze --out <dir> --device CPU

`run` renders every scene x config in a fresh, isolated Blender process (`bevel_gate_anim_bench.py`,
a real `render(animation=True)`), reusing the still gate's config grammar (`stock`, `stock_repeat`,
`bstock`, `alloff`, `defaults`, `feat:` / `solo:` property configs), build hashes, GPU-idle wait and
isolated user dirs. `--shots seq_a,seq_b` takes the frame range from the `shots` block of
`gate_scenes.local.json` instead of `--frames`. Each result line carries the handler event log, the
SHA-256 of every output frame and the wall time; frames are deleted after hashing unless `--keep`.

`analyze` judges per scene against its `stock` record: per-frame times, handler order
(`handler_order_ok`; `--async-configs` lets those configs start frame N+1 before frame N is
reported), output files byte-identical to stock (`--identical`, default `bstock`) and time within the
repeat-floor tolerance (`--tax-configs`, default `bstock`; never judged on reduced runs). Exit 0 =
PASS, 1 = anything else.

A `feat:` config that turns `bevel_temporal` on must also set `bevel_temporal_mode` (Block 3's default
mode changed to BOTH); the plan refuses it otherwise.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import math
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
from bevel_gate import child_env, current_build, gpu_after, gpu_utilization, is_isolated, wait_gpu_idle
import bevel_gate_scenes as S
import bevel_gate_temporal as T
import bevel_gate_verdict as V

end_frames = T.end_frames  # one definition (the temporal scorer needs it too)
anim_time_ok = V.anim_time_ok
FORMATS = ("exr_ml_half_zip", "png16", "owner")
DEFAULT_CONFIGS = "stock,stock_repeat,bstock"
NO_VERDICT = "NO VERDICT"
BASELINE_CONFIGS = ("stock", "stock_repeat", "bstock")  # judged by default; anything else must be named
RE_ANIM = re.compile(r"ANIM_JSON (\{.*\})")
TIMED_EVENTS = ("render_init", "render_pre", "render_stats", "render_post", "render_write",
                "render_complete", "render_cancel")


# ==============================================================================
# pure checks (unit tested)
# ==============================================================================

def _core(events) -> list[tuple]:
    """Handler events only (the child's trailing `final` size records dropped), as tuples."""
    return [tuple(e) for e in events if e[0] != "final"]


def _finals(events) -> dict[int, int]:
    return {int(e[1]): int(e[3]) for e in events if e[0] == "final"}


def per_frame_times(events) -> dict:
    """Timing of one animation render from its handler log.

    `per_output_frame` = (t_render_complete - t_render_init) / n (n = frames with a render_write, else
    with a render_pre); `steady` = median of the render_pre-to-render_pre deltas, so the first frame
    (scene sync, kernel load) is excluded; None for fewer than 2 frames. `deltas` lists them."""
    ev = _core(events)
    init = next((e[2] for e in ev if e[0] == "render_init"), None)
    done = next((e[2] for e in reversed(ev) if e[0] == "render_complete"), None)
    pre = [e[2] for e in ev if e[0] == "render_pre"]
    written = {e[1] for e in ev if e[0] == "render_write"}
    n = len(written) or len(pre)
    out = {"n": n, "per_output_frame": None, "steady": None, "deltas": []}
    if init is not None and done is not None and n:
        out["per_output_frame"] = (done - init) / n
    out["deltas"] = [b - a for a, b in zip(pre, pre[1:])]
    if out["deltas"]:
        out["steady"] = statistics.median(out["deltas"])
    return out


def handler_order_ok(events, async_allowed: bool) -> tuple[bool, str]:
    """(ok, reason) for the handler contract of an animation render.

    Per frame: the last `render_stats` < `render_post` < `render_write` (stats only where logged);
    frames report in increasing order (post(N) < post(N+1), write(N) < write(N+1)); every write's
    logged file size is > 0 and equals the frame's final size (the `final` record, else the frame's
    other write sizes); `render_complete` comes last, after every frame's write. Without
    `async_allowed`, frame N+1's `render_pre` also comes after frame N's `render_write` (stock's
    serial interleave); with it, `render_pre(N+1)` may precede `render_post(N)`."""
    ev = _core(events)
    if not ev:
        return False, "no events"
    if ev[0][0] != "render_init":
        return False, f"first event is {ev[0][0]!r}, not render_init"
    if any(e[0] == "render_cancel" for e in ev):
        return False, "render_cancel fired"
    completes = [i for i, e in enumerate(ev) if e[0] == "render_complete"]
    if len(completes) != 1 or completes[0] != len(ev) - 1:
        return False, "render_complete is not the single last event"
    finals = _finals(events)
    idx: dict[int, dict[str, list[int]]] = {}
    for i, e in enumerate(ev):
        if e[0] in ("render_pre", "render_stats", "render_post", "render_write"):
            idx.setdefault(int(e[1]), {}).setdefault(e[0], []).append(i)
    frames = sorted(idx)
    if not frames:
        return False, "no frame events"
    have_stats = any("render_stats" in d for d in idx.values())
    for f in frames:
        d = idx[f]
        for name in ("render_pre", "render_post", "render_write"):
            if len(d.get(name, ())) != 1:
                return False, f"frame {f}: {len(d.get(name, ()))} {name} events (expected 1)"
        if have_stats and "render_stats" not in d:
            return False, f"frame {f}: no render_stats"
        if d["render_pre"][0] > d["render_post"][0]:
            return False, f"frame {f}: render_post before render_pre"
        if have_stats and not max(d["render_stats"]) < d["render_post"][0]:
            return False, f"frame {f}: render_stats after render_post"
        if not d["render_post"][0] < d["render_write"][0]:
            return False, f"frame {f}: render_write before render_post"
        if d["render_write"][0] > completes[0]:
            return False, f"frame {f}: render_write after render_complete"
    for f, g in zip(frames, frames[1:]):
        if not idx[f]["render_post"][0] < idx[g]["render_post"][0]:
            return False, f"frames out of order: render_post of frame {g} before frame {f}"
        if not idx[f]["render_write"][0] < idx[g]["render_write"][0]:
            return False, f"frames out of order: render_write of frame {g} before frame {f}"
        if not async_allowed and not idx[f]["render_write"][0] < idx[g]["render_pre"][0]:
            return False, f"render_pre of frame {g} before render_write of frame {f} (serial order required)"
    for f in frames:
        size = ev[idx[f]["render_write"][0]][3]
        final = finals.get(f)
        if size is None or size <= 0:
            return False, f"frame {f}: render_write fired with file size {size} (file not on disk)"
        if final is not None and size != final:
            return False, f"frame {f}: render_write saw {size} bytes, final file has {final}"
    return True, "ok"


def files_identical(a: dict, b: dict) -> tuple[bool, list[int]]:
    """(all frames byte-identical, sorted frames that differ or are missing on one side)."""
    na = {int(k): v for k, v in a.items()}
    nb = {int(k): v for k, v in b.items()}
    bad = sorted(f for f in set(na) | set(nb) if na.get(f) is None or na.get(f) != nb.get(f))
    return not bad, bad


# ==============================================================================
# plan
# ==============================================================================

def _config_list(args) -> list[str]:
    cfgs = G.split_configs(args.configs)
    for cfg in cfgs:
        if cfg.startswith(G.PROP_CONFIGS):
            feat = G.parse_feat(cfg)
            if feat.get("bevel_temporal") and "bevel_temporal_mode" not in feat:
                raise ValueError(f"config {cfg!r} enables bevel_temporal without bevel_temporal_mode; "
                                 f"set the mode explicitly (the default is BOTH since Block 3)")
    return cfgs


def _scene_dict(spec) -> dict:
    d = json.loads(json.dumps(asdict(spec)))
    d["machines"] = list(d.get("machines") or ())
    return d


def select_items(args) -> list[tuple[dict, list[int]]]:
    """(scene dict, [first, last]) per requested scene / shot. Raises ValueError on a bad request."""
    local = Path(args.scenes_json)
    items: list[tuple[dict, list[int]]] = []
    if args.scenes:
        by_name = {s.name: s for s in S.scene_set(args.machine, local)}
        for name in [n.strip() for n in args.scenes.split(",") if n.strip()]:
            spec = by_name.get(name)
            if spec is None:
                raise ValueError(f"unknown scene {name!r} for machine {args.machine}")
            if not args.frames:
                raise ValueError("--scenes needs --frames FIRST LAST")
            spp = args.spp or (G.SMOKE_SPP if args.smoke else spec.spp)
            d = _scene_dict(spec)
            if "samples" in d["builder_kwargs"]:
                d["builder_kwargs"]["samples"] = spp
            items.append((d, [int(args.frames[0]), int(args.frames[1])]))
    if args.shots:
        by_name = {s.name: s for s in S.shot_set(args.machine, local)}
        for name in [n.strip() for n in args.shots.split(",") if n.strip()]:
            shot = by_name.get(name)
            if shot is None:
                raise ValueError(f"unknown shot {name!r} for machine {args.machine}")
            d = _scene_dict(shot)
            d["frames"] = list(shot.frames)
            frames = [int(shot.frames[0]), int(shot.frames[1])]
            if name in S.ANIM_SEQUENCES:
                S.check_anim_sequence(shot)  # seq_a must stay 10-24
                if S.ANIM_SEQUENCES[name][1] is None:
                    # No fixed range: the child resolves (frame_start, frame_start + 14) from the scene.
                    d["frames_from_scene"] = S.ANIM_SEQ_SCENE_FRAMES
                    frames = [0, S.ANIM_SEQ_SCENE_FRAMES - 1]  # placeholder (count, disk estimate)
            items.append((d, frames))
    if not items:
        raise ValueError("give --scenes (with --frames) and/or --shots")
    for _, fr in items:
        if fr[0] > fr[1]:
            raise ValueError(f"frames {fr[0]}..{fr[1]}")
    return items


def plan_jobs(args, items: list[tuple[dict, list[int]]], hashes: dict) -> list[dict]:
    cfgs = _config_list(args)
    res_div = args.res_div or (G.SMOKE_DIV if args.smoke else None)
    spp_override = args.spp or (G.SMOKE_SPP if args.smoke else None)
    jobs = []
    for scene, frames in items:
        spp = spp_override or scene.get("spp") or 32
        for cfg in cfgs:
            exe = args.stock if cfg in G.STOCK_CONFIGS else args.bevel
            if not exe:
                raise ValueError(f"config {cfg!r} needs --bevel")
            job = {
                "tag": f"{scene['name']}__{G.config_tag(cfg)}", "scene": copy.deepcopy(scene), "frames": frames,
                "config": cfg, "device": args.device, "format": args.format, "spp": spp, "seed": G.SEED,
                "denoise": "oidn" if getattr(args, "denoise", "scene") == "oidn" else None,
                "adaptive": None, "threads": G.CPU_THREADS if args.device == "CPU" else None,
                "res_div": res_div, "reduced": bool(res_div or spp_override), "keep": bool(args.keep),
                "isolated_user": False,
                "busy_threshold": args.busy_threshold if args.device != "CPU" else None,
                **G._exe_ids(exe, hashes),
            }
            if cfg.startswith(G.PROP_CONFIGS):
                job.update(config=G.config_tag(cfg), feat=G.parse_feat(cfg))
            if args.verify_dir:
                job["verify_dir"] = str(Path(args.verify_dir) / job["tag"])
            jobs.append(job)
    return jobs


def run_key(rec: dict) -> tuple:
    scene = rec.get("scene")
    n = rec.get("frames_from_scene") or (scene.get("frames_from_scene") if isinstance(scene, dict) else None)
    frames = ("scene", int(n)) if n else tuple(rec.get("frames") or ())  # resolved at run time from the scene
    return (*G.run_key(rec), frames, rec.get("format"), rec.get("seed"))


def estimate_bytes(jobs: list[dict]) -> int:
    """Upper estimate of the largest job's output (frames x pixels x bytes/px); files are deleted after
    hashing but all frames exist until the render ends."""
    best = 0
    for j in jobs:
        n = j["frames"][1] - j["frames"][0] + 1
        px = T._job_pixels({"shot": j["scene"]}) // max(1, int(j.get("res_div") or 1)) ** 2
        best = max(best, n * px * T.BYTES_PER_PX)
    return best


# ==============================================================================
# run
# ==============================================================================

def _read_done(results: Path) -> dict[str, set]:
    done: dict[str, set] = {}
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ok") and "tag" in rec:
                done.setdefault(rec["tag"], set()).add(run_key(rec))
    return done


def _run_job(job: dict, out: Path, env: dict, read=gpu_utilization) -> dict:
    tag, spec = job["tag"], job["scene"]
    rec = {"tag": tag, "scene": spec["name"], "config": job["config"],
           "frames_from_scene": spec.get("frames_from_scene")}
    rec.update({k: job.get(k) for k in ("exe", "exe_sha256", "build_hash", "device", "res_div", "spp", "seed",
                                         "reduced", "isolated_user", "threads", "denoise", "frames", "format",
                                         "feat")})
    if spec.get("blend") and not Path(spec["blend"]).exists():
        return {**rec, "ok": False, "status": "SKIPPED", "reason": f"blend not on disk: {spec['blend']}"}
    gpu = job["device"] != "CPU"
    if gpu:
        rec["busy_threshold"] = job["busy_threshold"]
        idle, rec["gpu_util_samples"] = wait_gpu_idle(threshold=job["busy_threshold"], read=read)
        if not idle:
            return {**rec, "ok": False, "status": "BUSY", "reason": "GPU busy or utilization unavailable"}
    try:
        sha, bh = current_build(job["exe"])
    except OSError as e:
        return {**rec, "ok": False, "status": "FAILED", "reason": f"cannot hash executable: {e}"}
    job["exe_sha256"], job["build_hash"] = sha, bh
    rec["exe_sha256"], rec["build_hash"] = sha, bh

    frames_dir = out / "exr" / tag
    job["out_dir"] = str(frames_dir)
    if frames_dir.exists():
        for p in frames_dir.iterdir():
            p.unlink()
    job_path = out / "jobs" / f"{tag}.json"
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
    cmd = [job["exe"], "-b"]
    cmd += ["--disable-autoexec", spec["blend"]] if spec.get("blend") else ["--factory-startup"]
    if job.get("threads"):
        cmd += ["-t", str(job["threads"])]
    cmd += ["--debug-cycles", "-P", str(_HERE / "bevel_gate_anim_bench.py"), "--", "--job", str(job_path)]
    if job.get("keep"):
        cmd.append("--keep")
    log_path = out / "logs" / f"{tag}.log"
    t0 = time.time()
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=G.JOB_TIMEOUT, env=env).returncode
    except subprocess.TimeoutExpired:
        rc = -999
    if gpu:
        time.sleep(1.0)
        rec.update(gpu_after(read, job["busy_threshold"]))
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = RE_ANIM.search(text)
    rec.update(rc=rc, proc_wall=round(time.time() - t0, 2), cmd=cmd)
    if m:
        rec["bench"] = json.loads(m.group(1))
        if spec.get("frames_from_scene"):
            rec["frames"] = rec["bench"]["frames"]  # the range the child resolved from the scene
    rec["errors"] = [ln for ln in text.splitlines() if G.RE_ERROR.search(ln)][:12]
    rec["ok"] = bool(m) and rc == 0
    if not rec["ok"]:
        rec["status"] = "FAILED"
    return rec


def run(args) -> int:
    try:
        items = select_items(args)
        exes = [e for e in (args.stock, args.bevel) if e]
        hashes = {e: current_build(e)[1] for e in exes}
        if args.bevel and (Path(args.stock).resolve() == Path(args.bevel).resolve()
                           or hashes[args.stock] == hashes[args.bevel]):
            print("--stock and --bevel are the same executable; refusing to run", file=sys.stderr)
            return 2
        jobs = plan_jobs(args, items, hashes)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    for sub in ("jobs", "logs", "exr"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    ok, msg = T.check_disk(out, estimate_bytes(jobs))
    print(msg, flush=True)
    if not ok:
        print("refusing to run: not enough free disk", file=sys.stderr)
        return 2
    results = out / "results.jsonl"
    done = _read_done(results)
    env = child_env(out)
    isolated = is_isolated(env, out)
    for job in jobs:
        job["sys_path"] = [str(_HERE)]
        job["isolated_user"] = isolated
    for idx, job in enumerate(jobs):
        if run_key(job) in done.get(job["tag"], ()):
            continue
        print(f"[{idx + 1}/{len(jobs)}] {job['tag']} ...", flush=True)
        rec = _run_job(job, out, env)
        G._append(results, rec)
        t = per_frame_times((rec.get("bench") or {}).get("events", [])) if rec["ok"] else {}
        print(f"    ok={rec['ok']} status={rec.get('status', '-')} rc={rec.get('rc')} "
              f"per_frame={t.get('per_output_frame')} steady={t.get('steady')}", flush=True)
        for e in ([] if rec["ok"] else rec.get("errors", [])[:6]):
            print("    ! " + e[:200], flush=True)
    print("GATE_RUN_DONE", flush=True)
    return 0


# ==============================================================================
# analyze
# ==============================================================================

def latest_records(out: Path) -> dict[str, dict]:
    recs: dict[str, dict] = {}
    results = Path(out) / "results.jsonl"
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ok") and "tag" in rec and rec.get("bench"):
                recs[rec["tag"]] = rec
    return recs


def _tolerance(stock: dict, repeat: dict | None) -> float:
    """Time tolerance: the still gate's rule on the stock's steady per-frame deltas (2 %, 2 cv, and the
    stock_repeat spread when that run exists)."""
    def stats(rec):
        d = per_frame_times(rec["bench"]["events"])["deltas"]
        return V.timing_stats(d) if len(d) >= 2 else None

    s = stats(stock)
    if s is None:
        return V.TIME_TOL_FLOOR
    r = stats(repeat) if repeat else None
    return V.time_tolerance_with_repeat(s, r)


def analyze_scene(name: str, recs: dict[str, dict], args) -> dict:
    stock = recs.get(f"{name}__stock")
    if stock is None:
        return {"scene": name, "verdict": G.INCOMPLETE, "reason": "no stock record"}
    repeat = recs.get(f"{name}__stock_repeat")
    tol = _tolerance(stock, repeat)
    identical_req = set(args.identical or ())
    tax_req = set(args.tax_configs or ())
    async_cfgs = set(args.async_configs or ())
    rows: dict[str, dict] = {}
    warnings: list[str] = []
    for tag, rec in sorted(recs.items()):
        if not tag.startswith(f"{name}__"):
            continue
        cfg = tag.split("__", 1)[1]
        bench = rec["bench"]
        times = per_frame_times(bench["events"])
        order_ok, order_why = handler_order_ok(bench["events"], cfg in async_cfgs)
        row = {"times": {k: times[k] for k in ("n", "per_output_frame", "steady")}, "wall": bench.get("wall"),
               "order": {"verdict": "PASS" if order_ok else "FAIL", "reason": order_why, "async_allowed": cfg in async_cfgs},
               "rows": {}}
        reduced = bool(rec.get("reduced"))
        if cfg != "stock":
            same, bad = files_identical(bench["files"], stock["bench"]["files"])
            req = cfg in identical_req
            row["files"] = {"verdict": "PASS" if same else ("FAIL" if req else "INFO"), "identical": same,
                            "differing_frames": bad, "required": req}
            if reduced:
                row["time"] = {"verdict": "SKIPPED", "reason": "reduced run: never a timing verdict"}
            else:
                # Both must pass: `steady` (pre-to-pre cadence, misses the last frame's save) and
                # `per_output_frame` (init to complete, includes the async-save drain). A single-frame run has
                # no cadence, so only per_output_frame is judged.
                st = per_frame_times(stock["bench"]["events"])
                checks = {}
                for key in ("steady", "per_output_frame"):
                    if times[key] is None or st[key] is None:
                        continue
                    ok = anim_time_ok(times[key], st[key], tol)
                    checks[key] = {"verdict": "PASS" if ok else "FAIL", "t_cfg": times[key], "t_ref": st[key]}
                if not checks:
                    checks["per_output_frame"] = {"verdict": "FAIL", "t_cfg": times["per_output_frame"],
                                                  "t_ref": st["per_output_frame"]}
                failed = any(c["verdict"] == "FAIL" for c in checks.values())
                row["time"] = {"verdict": "FAIL" if failed and cfg in tax_req else ("INFO" if failed else "PASS"),
                               "checks": checks, "tolerance": tol, "required": cfg in tax_req}
                if not failed:
                    row["time"]["verdict"] = "PASS"
            if cfg not in BASELINE_CONFIGS:
                missing = [n for n, req in (("--identical", cfg in identical_req), ("--tax-configs", cfg in tax_req))
                           if not req]
                if missing:
                    warnings.append(f"WARNING: {name}__{cfg} is not named in {' / '.join(missing)}: its "
                                    f"{'file comparison' if '--identical' in missing else ''}"
                                    f"{' and ' if len(missing) == 2 else ''}"
                                    f"{'time check' if '--tax-configs' in missing else ''} is informational only")
        rows[cfg] = row
    judged = []
    compared = False  # a required comparison against stock (files or time) actually ran
    for r in rows.values():
        judged += [r["order"]["verdict"]] + [r[k]["verdict"] for k in ("files", "time") if k in r]
        compared |= any(k in r and r[k].get("required") and r[k]["verdict"] in ("PASS", "FAIL")
                        for k in ("files", "time"))
    verdict = "FAIL" if "FAIL" in judged else ("PASS" if compared else NO_VERDICT)
    return {"scene": name, "tolerance": tol, "configs": rows, "warnings": warnings, "verdict": verdict}


def report_md(report: dict) -> str:
    lines = [f"# Animation gate: {report['verdict']}", "", f"device {report['device']}", ""]
    for s in report["scenes"]:
        lines.append(f"## {s['scene']}: {s['verdict']}")
        lines += [f"- {w}" for w in s.get("warnings", ())]
        if "reason" in s:
            lines += [s["reason"], ""]
            continue
        lines += ["| config | s/frame | steady | order | files | time |", "|---|---|---|---|---|---|"]
        for cfg, r in s["configs"].items():
            t = r["times"]
            f = r.get("files", {}).get("verdict", "-")
            tm = r.get("time", {}).get("verdict", "-")
            lines.append(f"| {cfg} | {t['per_output_frame']} | {t['steady']} | {r['order']['verdict']} | {f} | {tm} |")
        lines.append("")
    return "\n".join(lines)


def analyze(args) -> int:
    out = Path(args.out)
    recs = latest_records(out)
    names = sorted({t.split("__", 1)[0] for t in recs})
    if not names:
        print("no results", file=sys.stderr)
        return 1
    scenes = [analyze_scene(n, recs, args) for n in names]
    verdicts = [s["verdict"] for s in scenes]
    verdict = ("FAIL" if "FAIL" in verdicts else G.INCOMPLETE if G.INCOMPLETE in verdicts
               else NO_VERDICT if NO_VERDICT in verdicts else "PASS")
    for s_ in scenes:
        for w in s_.get("warnings", ()):
            print(w, flush=True)
    report = {"run_dir": str(out), "device": args.device, "verdict": verdict, "scenes": scenes}
    (out / "anim_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (out / "anim_report.md").write_text(report_md(report), encoding="utf-8")
    print(f"report: {out / 'anim_report.md'} ({verdict})", flush=True)
    return 0 if verdict == "PASS" else 1


# ==============================================================================
# CLI
# ==============================================================================

def _csv(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="render animation sequences x configs")
    r.add_argument("--machine", choices=("main", "render"), required=True)
    r.add_argument("--device", choices=("OPTIX", "CUDA", "CPU"), required=True)
    r.add_argument("--stock", required=True)
    r.add_argument("--bevel", default=None)
    r.add_argument("--out", required=True)
    r.add_argument("--configs", default=DEFAULT_CONFIGS)
    r.add_argument("--scenes", default="", help="comma list of gate scene names (needs --frames)")
    r.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"), default=None)
    r.add_argument("--shots", default="", help="comma list of shots (seq_a, seq_b, ...)")
    r.add_argument("--scenes-json", default=str(_HERE / "gate_scenes.local.json"))
    r.add_argument("--format", choices=FORMATS, default="exr_ml_half_zip")
    r.add_argument("--denoise", choices=("scene", "oidn"), default="scene")
    r.add_argument("--smoke", action="store_true", help=f"resolution / {G.SMOKE_DIV}, {G.SMOKE_SPP} spp: no timing verdict")
    r.add_argument("--res-div", type=G._positive_int, default=None)
    r.add_argument("--spp", type=G._positive_int, default=None)
    r.add_argument("--keep", action="store_true", help="keep the output frames (default: delete after hashing)")
    r.add_argument("--verify-dir", default=None, help="<dir>/<tag>/ of a previous --keep run to compare against")
    r.add_argument("--busy-threshold", type=G._percent, default=G.BUSY_UTIL)
    a = sub.add_parser("analyze", help="write anim_report.{json,md}; exit 0 PASS, 1 otherwise")
    a.add_argument("--out", required=True)
    a.add_argument("--device", choices=("OPTIX", "CUDA", "CPU"), required=True)
    a.add_argument("--async-configs", type=_csv, default=[], help="configs allowed to start frame N+1 before N is reported")
    a.add_argument("--identical", type=_csv, default=["bstock"], help="configs whose files must equal stock's")
    a.add_argument("--tax-configs", type=_csv, default=["bstock"], help="configs that must stay within the time tolerance")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args) if args.cmd == "run" else analyze(args)


if __name__ == "__main__":
    sys.exit(main())
