# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Bevel benchmark gate analyzer (`bevel_gate.py analyze` delegates here).

Reads `<out>/results.jsonl` plus the EXRs written by `bevel_gate.py run`, compares the Bevel
configs against stock (identity) and against a same-build control (tax), judges `feat_*` / `solo_*`
configs against the converged `ref` (energy, efficiency, and on denoised scenes the denoised detail
error) and writes `gate_report.json` / `gate_report.md`.

Controls (the Bevel build's own base speed must not be credited to a switch):
- identity: always the stock binary (`stock`);
- tax: `bstock` (Bevel build, Stock mode) for `alloff` / `defaults`, `stock` for `bstock` itself;
- efficiency and detail of a `feat_*` config: `defaults` (Bevel build at its defaults), i.e. the
  switch's own gain; of a `solo_*` config: `alloff` (it renders on top of alloff, not defaults).
A run without that control falls back to `stock` and says so. The values against the stock
binary are kept in the report as information only.

Feature targets (`--targets`): `<prop|feat/solo tag>=<scene>[+<scene>...]` items target one feature;
plain scene items target every feature (the Block 0/1 form). Every feature needs at least one
target, and records on each of its target scenes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Iterable, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np

import bevel_gate_verdict as V
import bevel_metrics

from bevel_gate import (BUSY_UTIL, COMPARED, INCOMPLETE, PASS_WITH_NOISY, STOCK_CONFIGS, _warm,
                        cycles_addon_dir, run_key)

FEAT_PREFIXES = ("feat_", "solo_")  # feat: on top of earlier blocks, solo: alone
NOT_DENOISED = "not denoised"
MIXED_BUILDS = "mixed Bevel builds across scenes"
NO_TARGETS = "feat configs judged without --targets"
STOCK_FALLBACK_TAX = "no bstock record: tax vs the stock binary (fallback)"
STOCK_FALLBACK_EFF = "no defaults record: efficiency vs the stock binary (fallback)"
STOCK_FALLBACK_SOLO = "no alloff record: efficiency vs the stock binary (fallback)"
REGISTRY_MISSING = ("switch registry (bevel_engine.py) not found next to the Bevel exe, in the tools "
                    "package or in a source tree: defaults judged by strict identity")

_RANK = {V.Verdict.PASS: 0, V.Verdict.NOISY: 1, V.Verdict.SKIPPED: 2, V.Verdict.BUSY: 3, V.Verdict.FAIL: 4}
COMPARABLE_KEYS = {"res_div": None, "spp_scale": 1, "spp": None, "reduced": False, "denoise": None}


def _worst(verdicts) -> V.Verdict:
    return max(verdicts, key=_RANK.__getitem__, default=V.Verdict.SKIPPED)


def _load_results(out: Path, device: str) -> dict[str, dict]:
    """Latest record per tag (a failed retry never hides an ok record from the same run key).

    Records from another device (or with no device) are replaced by a SKIPPED placeholder.
    """
    recs: dict[str, dict] = {}
    path = out / "results.jsonl"
    if not path.exists():
        return recs
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "tag" not in rec:
            continue
        prev = recs.get(rec["tag"])
        if prev is None or rec.get("ok") or not prev.get("ok") or run_key(prev) != run_key(rec):
            recs[rec["tag"]] = rec
    for tag, rec in recs.items():
        rec_dev = str(rec.get("device") or "")
        if rec_dev.upper() != device.upper():
            recs[tag] = {"tag": tag, "scene": rec.get("scene"), "config": rec.get("config"), "ok": False,
                         "status": "SKIPPED", "reason": f"record device {rec_dev or 'unknown'!r} != {device!r}"}
    return recs


def _status(rec: dict | None) -> V.Verdict | None:
    """None when the record is usable, else the verdict that blocks it."""
    if rec is None:
        return V.Verdict.SKIPPED
    if rec.get("ok"):
        return None
    st = rec.get("status")
    if st == "BUSY":
        return V.Verdict.BUSY
    if st == "SKIPPED":
        return V.Verdict.SKIPPED
    return V.Verdict.FAIL


def _bench(rec: dict) -> dict:
    return rec.get("bench") or {}


def _incomparable(a: dict, b: dict) -> str | None:
    for key, default in COMPARABLE_KEYS.items():
        if (a.get(key) or default) != (b.get(key) or default):
            return f"records not comparable ({key} differs)"
    return None


def _pair_block(stock: dict | None, rec: dict | None) -> tuple[V.Verdict, str | None] | None:
    """Why a stock/config pair cannot be judged at all (status, provenance, comparability)."""
    blocked = [v for v in (_status(stock), _status(rec)) if v is not None]
    if blocked:
        return _worst(blocked), None
    sb, rb = _bench(stock), _bench(rec)
    if not sb.get("build_hash") or not rb.get("build_hash"):
        return V.Verdict.SKIPPED, "no build provenance"
    if sb["build_hash"] == rb["build_hash"]:
        return V.Verdict.FAIL, "stock and compared records come from the same build"
    if sb.get("is_bevel_build") is not False:
        return V.Verdict.SKIPPED, "stock record came from a Bevel build"
    if rb.get("is_bevel_build") is not True:
        return V.Verdict.SKIPPED, "compared record is not from a Bevel build"
    reason = _incomparable(stock, rec)
    if reason:
        return V.Verdict.SKIPPED, reason
    return None


def _same_build_block(ctrl: dict | None, rec: dict | None) -> tuple[V.Verdict, str | None] | None:
    """Why a same-build control/config pair (both from one Bevel build) cannot be judged."""
    blocked = [v for v in (_status(ctrl), _status(rec)) if v is not None]
    if blocked:
        return _worst(blocked), None
    cb, rb = _bench(ctrl), _bench(rec)
    if not cb.get("build_hash") or not rb.get("build_hash"):
        return V.Verdict.SKIPPED, "no build provenance"
    if cb["build_hash"] != rb["build_hash"]:
        return V.Verdict.SKIPPED, "control and compared records come from different Bevel builds"
    if cb.get("is_bevel_build") is not True or rb.get("is_bevel_build") is not True:
        return V.Verdict.SKIPPED, "same-build control or compared record is not from a Bevel build"
    reason = _incomparable(ctrl, rec)
    if reason:
        return V.Verdict.SKIPPED, reason
    return None


def _control_block(control: str, ctrl: dict | None, rec: dict | None) -> tuple[V.Verdict, str | None] | None:
    """`_pair_block` against the stock binary, `_same_build_block` against a Bevel-build control."""
    return _pair_block(ctrl, rec) if control in STOCK_CONFIGS else _same_build_block(ctrl, rec)


def tax_control(recs: dict, scene: str, cfg: str) -> tuple[str, str | None]:
    """(control config, fallback note) for the tax of a compared config."""
    if cfg != "bstock" and f"{scene}__bstock" in recs:
        return "bstock", None
    return "stock", None if cfg == "bstock" else STOCK_FALLBACK_TAX


def efficiency_control(recs: dict, scene: str, cfg: str) -> tuple[str, str | None]:
    """(control config, fallback note) for the efficiency and detail of a feature config: a
    `feat_*` config's own gain over the Bevel build at defaults; a `solo_*` config renders on top
    of alloff (every switch off), so its control is `alloff`."""
    control = "alloff" if cfg.startswith("solo_") else "defaults"
    if f"{scene}__{control}" in recs:
        return control, None
    return "stock", STOCK_FALLBACK_SOLO if control == "alloff" else STOCK_FALLBACK_EFF


def _verdict(key: str, verdict: V.Verdict, reason: str | None = None, **extra) -> dict:
    """`{key: verdict}` plus `<key>_reason`, so merged identity and tax entries keep both reasons."""
    out = {key: verdict.value, **extra}
    if reason:
        out[f"{key}_reason"] = reason
    return out


def _repeat_problem(stock: dict | None, repeat: dict | None) -> str | None:
    """Why stock_repeat cannot serve as the between-process floor (None if it can)."""
    if _status(stock) is not None or _status(repeat) is not None:
        return "no stock_repeat for the GPU repeat floor"
    if not (stock.get("isolated_user") and repeat.get("isolated_user")):
        return "stock_repeat not isolated"  # a leaky repeat would loosen the threshold
    sb, rb = _bench(stock), _bench(repeat)
    if (not sb.get("build_hash") or sb.get("build_hash") != rb.get("build_hash")
            or sb.get("is_bevel_build") is not False or rb.get("is_bevel_build") is not False):
        return "stock_repeat not from the stock build"
    return _incomparable(stock, repeat)


def _exr(out: Path, tag: str) -> np.ndarray:
    return bevel_metrics.read_rgba(out / "exr" / f"{tag}.exr")


def _jsonable(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def reference_metrics(test: np.ndarray, ref: np.ndarray) -> dict:
    """mean_ratio and relMSE (plain and top-0.1 %-trimmed) as in the audit analyzer."""
    t = np.nan_to_num(test[..., :3].astype(np.float64), nan=0.0, posinf=1e6, neginf=0.0)
    r = ref[..., :3].astype(np.float64)
    lr = _luma(r)
    err = ((t - r) ** 2).mean(axis=2) / (lr ** 2 + 1e-2)
    flat = np.sort(err.ravel())
    return {
        "mean_ratio": float(_luma(t).mean() / max(lr.mean(), 1e-12)),
        "relmse": float(err.mean()),
        "relmse_trim": float(flat[: max(1, int(flat.size * 0.999))].mean()),
    }


def _identity(out, recs, scene, cfg, device, repeat_psnr, repeat_reason, look=False,
              look_why: str | None = None) -> dict:
    """`look` (unmodified production scene on CPU): PASS when mean_ratio is within 1 % of stock and
    the frame is finite/non-black; the strict max_abs == 0 check runs on the `_nouv` copy instead.
    `look_why` is set when the config itself enables non-stock switches (`defaults`): the look rule
    then applies on any device and the row says so (`identity_rule`)."""
    stock, rec = recs.get(f"{scene}__stock"), recs.get(f"{scene}__{cfg}")
    block = _pair_block(stock, rec)
    if block:
        return _verdict("identity", *block)
    if not (stock.get("isolated_user") and rec.get("isolated_user")):
        return _verdict("identity", V.Verdict.SKIPPED, "not isolated")
    if device.upper() != "CPU" and repeat_psnr is None and not look_why:
        return _verdict("identity", V.Verdict.SKIPPED, repeat_reason)
    try:
        stock_img = _exr(out, f"{scene}__stock")
        try:
            bevel_metrics.assert_finite_nonblack(stock_img, "stock")
        except ValueError:
            return _verdict("identity", V.Verdict.FAIL, "stock frame black or non-finite")
        img = _exr(out, f"{scene}__{cfg}")
        st = bevel_metrics.diff_stats(stock_img, img)
        if look:
            try:
                bevel_metrics.assert_finite_nonblack(img, cfg)
            except ValueError:
                return _verdict("identity", V.Verdict.FAIL, "config frame black or non-finite", diff=st)
            ratio = reference_metrics(img, stock_img)["mean_ratio"]
    except (OSError, ValueError) as e:
        return _verdict("identity", V.Verdict.FAIL, str(e))
    if look:
        return _verdict("identity", V.Verdict.PASS if V.look_ok(ratio) else V.Verdict.FAIL,
                        rule="look", look_mean_ratio=ratio, diff=st,
                        identity_rule=f"look ({look_why})" if look_why else "look")
    psnr = math.inf if st["psnr_db"] is None else st["psnr_db"]
    ok = V.identity_ok(device, st["max_abs"], psnr, repeat_psnr)
    return _verdict("identity", V.Verdict.PASS if ok else V.Verdict.FAIL, diff=st, identity_rule="identity")


def _shared_gpu(*records: dict) -> str | None:
    shared = [r["busy_threshold"] for r in records if (r.get("busy_threshold") or 0) > BUSY_UTIL]
    if shared:
        return f"shared GPU (busy threshold {max(shared):g}%), advisory only"
    if any(r.get("busy_after") for r in records):
        return "GPU shared during render"
    return None


def _min_ratio(a: dict | None, b: dict | None) -> float | None:
    """Warm min of `b` / warm min of `a` (information only); None without 2 warm renders each."""
    if _status(a) is not None or _status(b) is not None:
        return None
    wa, wb = _warm(a), _warm(b)
    if len(wa) < 2 or len(wb) < 2:
        return None
    return min(wb) / min(wa)


def _tax(recs, scene, cfg, process_ratio: float | None) -> dict:
    """Config warm min vs its control's (`tax_control`). `process_ratio` is the stock vs
    stock_repeat between-process ratio (None when not usable): it widens the tolerance, and above
    `V.REPEAT_NOISY` it makes the verdict NOISY."""
    control, note = tax_control(recs, scene, cfg)
    ctrl, rec = recs.get(f"{scene}__{control}"), recs.get(f"{scene}__{cfg}")
    info = {"tax_control": control}
    if note:
        info["tax_control_note"] = note
    if control != "stock":
        info["tax_vs_stock_binary"] = _min_ratio(recs.get(f"{scene}__stock"), rec)  # information only
    block = _control_block(control, ctrl, rec)
    if block:
        return _verdict("tax", *block, **info)
    if any(r.get("nouv") for r in (ctrl, rec)):
        return _verdict("tax", V.Verdict.NOISY, "UV-stripped run: no timing verdict", **info)
    if any(r.get("res_div") or r.get("reduced") for r in (ctrl, rec)):
        return _verdict("tax", V.Verdict.NOISY, "smoke or reduced run: no timing verdict", **info)
    shared = _shared_gpu(ctrl, rec)
    if shared:
        return _verdict("tax", V.Verdict.NOISY, shared, **info)
    ws, wc = _warm(ctrl), _warm(rec)
    if len(ws) < 2 or len(wc) < 2:
        return _verdict("tax", V.Verdict.NOISY, "fewer than 2 warm renders", **info)
    s, c = V.timing_stats(ws), V.timing_stats(wc)
    tol = max(V.time_tolerance(s), process_ratio or 0.0)
    timing = {"control": asdict(s), "config": asdict(c), "tolerance": tol, "repeat_ratio": process_ratio}
    if process_ratio is not None and process_ratio > V.REPEAT_NOISY:
        return _verdict("tax", V.Verdict.NOISY, "stock not repeatable across processes", timing=timing, **info)
    if V.is_noisy(s):
        return _verdict("tax", V.Verdict.NOISY, f"{control} timing noisy", timing=timing, **info)
    return _verdict("tax", V.Verdict.PASS if V.tax_ok(c, s, tol) else V.Verdict.FAIL, timing=timing, **info)


def _stock_denoised(recs: dict, scene: str) -> bool:
    """True when the scene's stock record rendered with `use_denoising` (bench `denoise[0]`)."""
    dn = _bench(recs.get(f"{scene}__stock") or {}).get("denoise")
    return bool(dn) and dn[0] is True


def _reference(out, recs, scene) -> dict | None:
    """Per config: mean_ratio / relMSE vs `ref`, warm median time, and efficiency vs the stock
    binary (`efficiency`, information only; feature verdicts use `efficiency_control`); on a denoised
    scene also the denoised detail error (`bevel_metrics.detail_error` on `detail_mask(ref)`, the same
    mask for every row) as `detail_error` / `detail_corr` / `detail_amp_ratio` (`detail_reason` if not
    computable)."""
    if _status(recs.get(f"{scene}__ref")) is not None:
        return None
    ref = _exr(out, f"{scene}__ref")
    mask, mask_error = None, None
    if _stock_denoised(recs, scene):
        try:
            mask = bevel_metrics.detail_mask(ref[..., :3])
        except ValueError as e:
            mask_error = str(e)
    rows = {}
    for tag, rec in sorted(recs.items()):
        cfg = rec.get("config")
        if rec.get("scene") != scene or cfg in ("ref", "stock_repeat") or not rec.get("ok"):
            continue
        try:
            img = _exr(out, tag)
            m = reference_metrics(img, ref)
        except (OSError, ValueError) as e:
            rows[cfg] = {"error": str(e)}
            continue
        if mask is not None:
            try:
                d = bevel_metrics.detail_error(np.nan_to_num(img[..., :3], nan=0.0, posinf=1e6, neginf=0.0),
                                               ref[..., :3], mask=mask)
                m.update(detail_error=d["detail_error"], detail_corr=d["corr"],
                         detail_amp_ratio=d["amp_ratio"], detail_mask_fraction=d["mask_fraction"])
            except ValueError as e:
                m["detail_reason"] = str(e)
        elif mask_error:
            m["detail_reason"] = mask_error
        warm = _warm(rec)
        m["time"] = statistics.median(warm) if warm else None
        rows[cfg] = m
    base = rows.get("stock", {})
    for cfg, m in rows.items():
        m["efficiency"] = None
        vals = (base.get("relmse_trim"), base.get("time"), m.get("relmse_trim"), m.get("time"))
        if all(v is not None and v > 0 for v in vals):
            m["efficiency"] = V.efficiency(*vals)
    return rows


def _ref_unconverged(ref: dict | None) -> bool:
    """True when `ref` was rendered at an spp override (--smoke / --spp) instead of its ref_spp.
    Records from before `ref_spp_reduced` existed count as unconverged when reduced at all."""
    ref = ref or {}
    if "ref_spp_reduced" in ref:
        return bool(ref["ref_spp_reduced"])
    return bool(ref.get("reduced") or ref.get("res_div"))


def _efficiency_noise(control: str, ctrl: dict, rec: dict, process_ratio: float | None) -> str | None:
    """Why the timings behind efficiency cannot carry a verdict (the tax verdict's guards)."""
    if any(r.get("res_div") or r.get("reduced") for r in (ctrl, rec)):
        return "smoke or reduced run: no timing verdict"
    shared = _shared_gpu(ctrl, rec)
    if shared:
        return shared
    ws, wc = _warm(ctrl), _warm(rec)
    if len(ws) < 2 or len(wc) < 2:
        return "fewer than 2 warm renders"
    if process_ratio is not None and process_ratio > V.REPEAT_NOISY:
        return "stock not repeatable across processes"
    if V.is_noisy(V.timing_stats(ws)):
        return f"{control} timing noisy"
    return None


def _feature(recs, scene, cfg, reference: dict | None, targeted: bool,
             process_ratio: float | None = None) -> dict:
    """`feat_*` / `solo_*` config vs the converged `ref`: energy (mean_ratio within 1 % of the ref, or within 0.5 % of stock's own; `energy_rule` says which),
    efficiency (`V.efficiency` vs `efficiency_control`: > 1.0 on a targeted scene, >= 0.97 elsewhere)
    and, when stock was denoised, detail (`V.detail_ok` vs the same control: detail_error <= 0.95 x
    the control's on a targeted scene, <= 1.02 x elsewhere; SKIPPED "not denoised" otherwise).
    `stock_mean_ratio` / `stock_detail_error` / `efficiency_vs_stock_binary` are informational."""
    stock, rec = recs.get(f"{scene}__stock"), recs.get(f"{scene}__{cfg}")
    control, note = efficiency_control(recs, scene, cfg)
    ctrl = recs.get(f"{scene}__{control}")
    out = {"targeted": targeted, "efficiency_control": control}
    if note:
        out["efficiency_control_note"] = note
    block = _pair_block(stock, rec)  # provenance: a Bevel-build record next to a stock-binary one
    if block:
        return {**out, **_verdict("energy", *block), **_verdict("efficiency", *block),
                **_verdict("detail", *block)}
    if reference is None:
        reason = "no converged reference (run with --reference)"
        return {**out, **_verdict("energy", V.Verdict.SKIPPED, reason),
                **_verdict("efficiency", V.Verdict.SKIPPED, reason),
                **_verdict("detail", V.Verdict.SKIPPED, reason)}
    row, base = reference.get(cfg) or {}, reference.get(control) or {}
    stock_row = reference.get("stock") or {}
    out["stock_mean_ratio"] = stock_row.get("mean_ratio")
    if "error" in row or row.get("mean_ratio") is None:
        out.update(_verdict("energy", V.Verdict.FAIL, row.get("error") or "no reference metrics"))
    else:
        out["mean_ratio"] = row["mean_ratio"]
        if _ref_unconverged(recs.get(f"{scene}__ref")):
            out.update(_verdict("energy", V.Verdict.NOISY, "reference not converged (spp override)"))
        else:
            rule = V.energy_rule(row["mean_ratio"], stock_row.get("mean_ratio"))
            out["energy_rule"] = rule or "none"
            out.update(_verdict("energy", V.Verdict.PASS if rule else V.Verdict.FAIL))
    out["efficiency_vs_stock_binary"] = row.get("efficiency")  # information only
    eff = None
    vals = (base.get("relmse_trim"), base.get("time"), row.get("relmse_trim"), row.get("time"))
    if all(v is not None and v > 0 for v in vals):
        eff = V.efficiency(*vals)
    out["efficiency_value"] = eff
    ctrl_block = None if control in STOCK_CONFIGS else _same_build_block(ctrl, rec)
    if ctrl_block:
        out.update(_verdict("efficiency", *ctrl_block))
        return out
    noise = _efficiency_noise(control, ctrl, rec, process_ratio)
    if noise:
        out.update(_verdict("efficiency", V.Verdict.NOISY, noise))
    elif eff is None:
        out.update(_verdict("efficiency", V.Verdict.SKIPPED,
                            f"no efficiency (needs relMSE and warm times for {control} and config)"
                            if "error" not in base else base["error"]))
    else:
        out.update(_verdict("efficiency", V.Verdict.PASS if V.efficiency_ok(eff, targeted) else V.Verdict.FAIL))
    out.update(_detail(recs, scene, row, base, stock_row, targeted))
    return out


def _detail(recs, scene, row: dict, base: dict, stock_row: dict, targeted: bool) -> dict:
    """The `detail` verdict of one feature row vs its control row `base` (see `_feature`);
    `stock_detail_error` (the stock binary's) is informational."""
    if not _stock_denoised(recs, scene):
        return _verdict("detail", V.Verdict.SKIPPED, NOT_DENOISED)
    e_cfg, e_ctrl = row.get("detail_error"), base.get("detail_error")
    out = {"detail_error": e_cfg, "control_detail_error": e_ctrl,
           "stock_detail_error": stock_row.get("detail_error")}
    if e_cfg is None or e_ctrl is None:
        reason = row.get("error") or row.get("detail_reason") or base.get("error") or base.get("detail_reason")
        return {**out, **_verdict("detail", V.Verdict.SKIPPED, reason or "no detail error")}
    if _ref_unconverged(recs.get(f"{scene}__ref")):
        return {**out, **_verdict("detail", V.Verdict.NOISY, "reference not converged (spp override)")}
    return {**out, **_verdict("detail", V.Verdict.PASS if V.detail_ok(e_cfg, e_ctrl, targeted)
                              else V.Verdict.FAIL)}


def _feature_keys(f: dict) -> tuple[str, ...]:
    """Verdict keys that count for the scene: `detail` only where it applies (stock denoised)."""
    if f.get("detail_reason") == NOT_DENOISED:
        return ("energy", "efficiency")
    return ("energy", "efficiency", "detail")


_TOOLS_ROOT = Path(__file__).resolve().parents[3]  # source checkout, or `<package>/bevel_tools`
_SOURCE_ENGINE_PATH = _TOOLS_ROOT / "intern" / "cycles" / "blender" / "addon" / "bevel_engine.py"
_REGISTRY_MODULES: dict[str, object] = {}


def find_switch_registry(exe: str | Path | None = None) -> tuple[Path | None, str]:
    """(path of the switch registry `bevel_engine.py`, where it was found), first match of:

    1. `build`: the Cycles add-on of the Bevel exe under test (`<exe dir>/<version>/scripts/
       addons_core/cycles/`), so a run is judged with the defaults of the build that rendered it;
    2. `package`: the add-on of the package these tools came in (`<package>/bevel_tools/...`, the
       secondary GPU node layout of `bevel_package.py --include-tools`);
    3. `source`: the source tree these tools live in.
    (None, "missing") when none exists."""
    candidates: list[tuple[str, Path | None]] = []
    if exe:
        addon = cycles_addon_dir(exe)
        candidates.append(("build", addon / "bevel_engine.py" if addon else None))
    if _TOOLS_ROOT.name == "bevel_tools":
        found = sorted(_TOOLS_ROOT.parent.glob("*/scripts/addons_core/cycles/bevel_engine.py"))
        candidates.append(("package", found[-1] if found else None))
    candidates.append(("source", _SOURCE_ENGINE_PATH))
    for source, path in candidates:
        if path is not None and path.is_file():
            return path, source
    return None, "missing"


def _load_registry(path: Path):
    import importlib.util

    key = str(path.resolve())
    mod = _REGISTRY_MODULES.get(key)
    if mod is None:
        name = f"_bevel_engine_registry_{len(_REGISTRY_MODULES)}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # dataclass resolves its annotations through sys.modules
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(name, None)
            raise
        _REGISTRY_MODULES[key] = mod
    return mod


def nonstock_switches(exe: str | Path | None = None) -> list[str]:
    """Props of the Bevel switch registry whose Bevel default differs from the stock value
    (`bevel_mode` excluded: it is the mode selector). These are what `defaults` turns on, so
    `defaults` is judged by the look rule when the list is not empty. Read from the registry file
    found by `find_switch_registry(exe)` (`bevel_engine.py` imports without Blender); a missing
    registry gives an empty list, which `_scene_report` flags with `REGISTRY_MISSING`."""
    path, _source = find_switch_registry(exe)
    if path is None:
        return []
    return [sw.prop for sw in _load_registry(path).BEVEL_SWITCHES
            if sw.prop != "bevel_mode" and sw.default_bevel != sw.default_stock]


def _bevel_exe(recs: dict, scene: str) -> str | None:
    """The Bevel executable of the scene's records (`defaults` first, then any Bevel config)."""
    order = [f"{scene}__defaults"] + sorted(k for k, r in recs.items() if r.get("scene") == scene
                                            and r.get("config") not in STOCK_CONFIGS)
    return next((recs[k]["exe"] for k in order if k in recs and recs[k].get("exe")), None)


def _look_rule(recs: dict, scene: str, device: str) -> bool:
    """CPU identity on an unmodified production scene is the look check (its `_nouv` twin is strict)."""
    stock = recs.get(f"{scene}__stock") or {}
    return device.upper() == "CPU" and bool(stock.get("production")) and not stock.get("nouv")


def _stock_spread(out: Path, stock: dict | None, repeat: dict | None, scene: str) -> dict | None:
    """stock vs stock_repeat max_abs / PSNR: informational only, never a verdict input."""
    if _repeat_problem(stock, repeat) is not None:
        return None
    try:
        st = bevel_metrics.diff_stats(_exr(out, f"{scene}__stock"), _exr(out, f"{scene}__stock_repeat"))
    except (OSError, ValueError) as e:
        return {"error": str(e)}
    return {"max_abs": st["max_abs"], "psnr_db": st["psnr_db"]}


def _scene_report(out: Path, recs: dict, scene: str, device: str,
                  targets: Sequence[str] | Mapping[str, Iterable[str]] = ()) -> dict:
    """`targets`: scenes every `feat_*` config targets, or {feat config: its target scenes}."""
    stock = recs.get(f"{scene}__stock")
    repeat = recs.get(f"{scene}__stock_repeat")
    rep: dict = {"configs": {}, "noisy": None, "repeat_psnr_db": None, "threshold_db": None,
                 "repeat_time_ratio": None}
    repeat_reason = _repeat_problem(stock, repeat)
    repeat_psnr = None
    if device.upper() != "CPU" and repeat_reason is None:
        repeat_reason = "stock_repeat could not be compared"
        try:
            st = bevel_metrics.diff_stats(_exr(out, f"{scene}__stock"), _exr(out, f"{scene}__stock_repeat"))
            repeat_psnr = math.inf if st["psnr_db"] is None else st["psnr_db"]
            rep["repeat_psnr_db"] = _jsonable(repeat_psnr)
            rep["threshold_db"] = V.identity_threshold_db(repeat_psnr)
        except (OSError, ValueError) as e:
            rep["repeat_error"] = str(e)
    process_ratio = None
    if (_repeat_problem(stock, repeat) is None and not any(r.get("res_div") or r.get("reduced")
                                                             for r in (stock, repeat))
            and _shared_gpu(stock, repeat) is None and len(_warm(stock)) >= 2 and len(_warm(repeat)) >= 2):
        process_ratio = V.repeat_ratio(V.timing_stats(_warm(stock)), V.timing_stats(_warm(repeat)))
        rep["repeat_time_ratio"] = process_ratio
    rep["busy_thresholds"] = sorted({r["busy_threshold"] for r in recs.values()
                                     if r.get("scene") == scene and r.get("busy_threshold") is not None})
    if _status(stock) is None and len(_warm(stock)) >= 2:
        rep["noisy"] = V.is_noisy(V.timing_stats(_warm(stock)))

    look = _look_rule(recs, scene, device)
    if look:
        rep["identity_rule"] = "look"
        rep["stock_spread"] = _stock_spread(out, stock, repeat, scene)
    elif any(r.get("nouv") for r in recs.values() if r.get("scene") == scene):
        rep["identity_rule"] = "strict (UV-stripped)"
        rep["stock_spread"] = _stock_spread(out, stock, repeat, scene)  # the strict check's control

    # Judge the configs that were run; an absent compared config still counts as SKIPPED for the
    # scene, so a scene is PASS only when bstock, alloff and defaults all have records.
    exe = _bevel_exe(recs, scene)
    registry, registry_source = find_switch_registry(exe)
    rep["switch_registry"] = {"source": registry_source, "path": str(registry) if registry else None}
    if registry is None and f"{scene}__defaults" in recs:
        rep["registry_note"] = REGISTRY_MISSING
    nonstock = nonstock_switches(exe)
    defaults_why = f"non-stock switches: {', '.join(nonstock)}" if nonstock else None
    for cfg in (c for c in COMPARED if f"{scene}__{c}" in recs):
        why = defaults_why if cfg == "defaults" else None
        rep["configs"][cfg] = {**_identity(out, recs, scene, cfg, device, repeat_psnr, repeat_reason,
                                           look or bool(why), why),
                               **_tax(recs, scene, cfg, process_ratio)}
    alloff = recs.get(f"{scene}__alloff") or {}
    if "alloff" in rep["configs"]:
        for key in ("bevel_switches_checked",):
            if key in alloff:
                rep["configs"]["alloff"][key] = alloff[key]
        if alloff.get("bevel_switches_note"):
            rep["configs"]["alloff"]["alloff_note"] = alloff["bevel_switches_note"]  # alloff == defaults
    extra = []
    absent = [c for c in COMPARED if c not in rep["configs"]]
    if absent:
        rep["missing_configs"] = absent
        extra.append(V.Verdict.SKIPPED)
    bevel_hashes = {_bench(recs[f"{scene}__{c}"]).get("build_hash") for c in rep["configs"]
                    if recs[f"{scene}__{c}"].get("ok")}
    if len(bevel_hashes) > 1:
        rep["reason"] = "mixed Bevel builds"
        extra.append(V.Verdict.SKIPPED)
    ident = _worst([V.Verdict(c["identity"]) for c in rep["configs"].values()] + extra)
    tax = _worst([V.Verdict(c["tax"]) for c in rep["configs"].values()] + extra)
    rep["identity"], rep["tax"], rep["verdict"] = ident.value, tax.value, _worst((ident, tax)).value
    rep["reference"] = _reference(out, recs, scene)
    feats = sorted({r["config"] for r in recs.values()
                    if r.get("scene") == scene and str(r.get("config") or "").startswith(FEAT_PREFIXES)})
    if feats:
        def targeted(cfg: str) -> bool:
            return scene in (targets.get(cfg, ()) if isinstance(targets, Mapping) else targets)

        rep["features"] = {cfg: _feature(recs, scene, cfg, rep["reference"], targeted(cfg), process_ratio)
                           for cfg in feats}
        feature = _worst([V.Verdict(f[k]) for f in rep["features"].values() for k in _feature_keys(f)])
        rep["feature"] = feature.value
        rep["verdict"] = _worst((V.Verdict(rep["verdict"]), feature)).value
    return rep


def _skipped_scene() -> dict:
    s = V.Verdict.SKIPPED.value
    return {"configs": {}, "noisy": None, "repeat_psnr_db": None, "threshold_db": None, "busy_thresholds": [],
            "repeat_time_ratio": None, "identity": s, "tax": s, "verdict": s, "reference": None,
            "reason": "no results"}


def _builds(recs: dict) -> dict[str, list[str]]:
    builds: dict[str, set] = {"stock": set(), "bevel": set()}
    for rec in recs.values():
        h = _bench(rec).get("build_hash")
        if rec.get("ok") and h:
            builds["stock" if rec.get("config") in STOCK_CONFIGS else "bevel"].add(h)
    return {k: sorted(v) for k, v in builds.items()}


def _fmt(v, spec=".3f") -> str:
    return "-" if v is None else format(v, spec)


def _markdown(report: dict) -> str:
    builds = report["builds"]
    lines = [f"# Bevel gate report ({report['device']})", "",
             f"**Overall: {report['overall']}**" + (f" ({report['reason']})" if report.get("reason") else ""), "",
             f"Stock build: {', '.join(builds['stock']) or '-'}  ",
             f"Bevel build: {', '.join(builds['bevel']) or '-'}", "",
             f"Required scenes: {', '.join(report['required']) or '(none given: overall cannot PASS)'}", "",
             "Feature targets: " + ("; ".join(f"{cfg}: {', '.join(sc) or '-'}"
                                             for cfg, sc in (report.get("targets") or {}).items()) or "-"), "",
             "Controls: identity vs the stock binary; tax of alloff/defaults vs bstock (same Bevel build); "
             "feature efficiency and detail vs defaults for feat_* and vs alloff for solo_* (same Bevel "
             "build, the switch's own gain). Values marked "
             "'vs stock binary' are information only.", "",
             "| scene | identity | tax | verdict | noisy | repeat PSNR | threshold | repeat time ratio "
             "| GPU busy threshold | note |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in report["scenes"].items():
        busy = ", ".join(f"{t:g}%" for t in s["busy_thresholds"]) or "-"
        lines.append(f"| {name} | {s['identity']} | {s['tax']} | {s['verdict']} | {s['noisy']} | "
                     f"{_fmt(s['repeat_psnr_db'], '.2f')} | {_fmt(s['threshold_db'], '.2f')} | "
                     f"{_fmt(s['repeat_time_ratio'], '.2%')} | {busy} | "
                     f"{'; '.join(n for n in (s.get('reason'), s.get('registry_note')) if n)} |")
    if report["device"].upper() == "CPU":
        lines += ["", "CPU identity is `max_abs == 0`, except on production scenes, where `max_abs == 0` is "
                  "checked on the UV-stripped copy (`<scene>_nouv`, because Blender's evaluated UVs are not "
                  "bit-repeatable across processes) and the unmodified scene passes when its mean luminance "
                  "is within 1 % of stock (look check; stock's own spread is shown for context only)."]
    for name, s in report["scenes"].items():
        if not s["configs"]:
            continue
        lines += ["", f"## {name}", ""]
        if s.get("identity_rule"):
            lines += [f"Identity rule: {s['identity_rule']}", ""]
        spread = s.get("stock_spread")
        if spread and "error" not in spread:
            lines += [f"Stock's own spread (stock vs stock_repeat, informational): max_abs "
                      f"{_fmt(spread['max_abs'], '.3g')}, PSNR {_fmt(spread['psnr_db'], '.2f')} dB", ""]
        reg = s.get("switch_registry") or {}
        if reg:
            lines += [f"Switch registry (defaults rule): {reg['source']}"
                      + (f" `{reg['path']}`" if reg.get("path") else "")
                      + (f" -- **{s['registry_note']}**" if s.get("registry_note") else ""), ""]
        lines += ["| config | identity | rule | look mean_ratio | max_abs | PSNR dB | tax | tax control | control min "
                  "| config min | tolerance | vs stock binary (info) | identity reason | tax reason |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cfg, c in s["configs"].items():
            d, t = c.get("diff") or {}, c.get("timing") or {}
            lines.append(
                f"| {cfg} | {c['identity']} | {c.get('identity_rule', '-')} | {_fmt(c.get('look_mean_ratio'), '.4f')} | "
                f"{_fmt(d.get('max_abs'), '.3g')} | {_fmt(d.get('psnr_db'), '.2f')} | "
                f"{c['tax']} | {c.get('tax_control', 'stock')} | {_fmt((t.get('control') or {}).get('min'))} | "
                f"{_fmt((t.get('config') or {}).get('min'))} | {_fmt(t.get('tolerance'))} | "
                f"{_fmt(c.get('tax_vs_stock_binary'))} | {c.get('identity_reason', '')} | "
                f"{'; '.join(r for r in (c.get('tax_reason'), c.get('tax_control_note')) if r)} |")
        note = (s["configs"].get("alloff") or {}).get("alloff_note")
        if note:
            lines += ["", f"alloff: {note} (the switch registry has nothing to switch off, so alloff "
                      "renders the defaults)"]
        if s.get("features"):
            lines += ["", "| feature | energy | energy rule | mean_ratio | stock mean_ratio | efficiency | value | control "
                      "| vs stock binary (info) | detail | detail_error | control detail_error "
                      "| stock detail_error (info) | targeted | reason |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for cfg, f in s["features"].items():
                reasons = "; ".join(f"{k.split('_')[0]}: {f[k]}" for k in
                                    ("energy_reason", "efficiency_reason", "efficiency_control_note",
                                     "detail_reason") if f.get(k))
                lines.append(f"| {cfg} | {f['energy']} | {f.get('energy_rule', '-')} | {_fmt(f.get('mean_ratio'), '.4f')} | "
                             f"{_fmt(f.get('stock_mean_ratio'), '.4f')} | {f['efficiency']} | "
                             f"{_fmt(f.get('efficiency_value'), '.3f')} | {f.get('efficiency_control', '-')} | "
                             f"{_fmt(f.get('efficiency_vs_stock_binary'), '.3f')} | {f['detail']} | "
                             f"{_fmt(f.get('detail_error'), '.4f')} | {_fmt(f.get('control_detail_error'), '.4f')} | "
                             f"{_fmt(f.get('stock_detail_error'), '.4f')} | {f['targeted']} | {reasons} |")
        if s.get("reference"):
            lines += ["", "| config | mean_ratio | relMSE trim | time | efficiency vs stock binary (info) "
                      "| detail_error | detail corr | detail amp |", "|---|---|---|---|---|---|---|---|"]
            for cfg, m in s["reference"].items():
                lines.append(f"| {cfg} | {_fmt(m.get('mean_ratio'), '.4f')} | {_fmt(m.get('relmse_trim'), '.5f')} | "
                             f"{_fmt(m.get('time'))} | {_fmt(m.get('efficiency'), '.2f')} | "
                             f"{_fmt(m.get('detail_error'), '.4f')} | {_fmt(m.get('detail_corr'), '.3f')} | "
                             f"{_fmt(m.get('detail_amp_ratio'), '.3f')} |")
    return "\n".join(lines) + "\n"


def _keys(scene: dict) -> tuple[str, ...]:
    return ("identity", "tax", "feature") if "feature" in scene else ("identity", "tax")


def overall_verdict(scenes: dict, required: Sequence[str]) -> str:
    """FAIL if any scene fails; else over the required scenes: PASS if all PASS, PASS_WITH_NOISY if
    the only shortfall is NOISY (tax or feature efficiency), INCOMPLETE otherwise (or when no
    required list was given)."""
    if any(s[k] == "FAIL" for s in scenes.values() for k in _keys(s)):
        return V.Verdict.FAIL.value
    if not required:
        return INCOMPLETE
    verdicts = [scenes[r][k] for r in required for k in _keys(scenes[r])]
    if any(v in ("SKIPPED", "BUSY") for v in verdicts):
        return INCOMPLETE
    if all(v == "PASS" for v in verdicts):
        return V.Verdict.PASS.value
    return PASS_WITH_NOISY


def exit_code(overall: str) -> int:
    return {V.Verdict.PASS.value: 0, PASS_WITH_NOISY: 2}.get(overall, 1)


def parse_targets(items: Iterable[str]) -> tuple[list[str], dict[str, list[str]]]:
    """`--targets` items -> (scenes for every feature, {feature key: its scenes}).

    `<key>=<scene>[+<scene>...]` targets one feature (key: a `bevel_*` property or a `feat_*` /
    `solo_*` tag, with or without the prefix; a property key targets every feat and solo config
    that sets it); a plain `<scene>` targets every feature (old form)."""
    common: list[str] = []
    per: dict[str, list[str]] = {}
    for item in (i.strip() for i in items):
        if not item:
            continue
        key, sep, scenes = item.partition("=")
        if not sep:
            common.append(item)
            continue
        names = [n.strip() for n in scenes.split("+") if n.strip()]
        if not key.strip() or not names:
            raise ValueError(f"bad --targets item {item!r} (want <prop>=<scene>[+<scene>...])")
        per.setdefault(key.strip(), []).extend(n for n in names if n not in per.get(key.strip(), []))
    return common, per


def _feat_slug(cfg: str) -> str:
    """`feat_<slug>` / `solo_<slug>` -> `<slug>`."""
    return next((cfg[len(p):] for p in FEAT_PREFIXES if cfg.startswith(p)), cfg)


def _feat_props(recs: dict, cfg: str) -> set[str]:
    """The `bevel_*` properties a `feat_*` / `solo_*` config sets (from the record, else from its tag)."""
    props = {p.split("-", 1)[0] for p in _feat_slug(cfg).split("+")}
    for rec in recs.values():
        if rec.get("config") == cfg and isinstance(rec.get("feat"), dict):
            props |= set(rec["feat"])
    return props


def resolve_targets(recs: dict, targets: Iterable[str]) -> tuple[dict[str, list[str]], list[str]]:
    """({feat config: target scenes}, reasons the targets make the run INCOMPLETE).

    Every feature needs a target, every key must name a feature that ran, every target scene must
    have run, and each feature needs its own records, judged, on each of its target scenes."""
    targets = list(targets or [])
    common, per = parse_targets(targets)
    feats = sorted({str(r.get("config")) for r in recs.values()
                    if str(r.get("config") or "").startswith(FEAT_PREFIXES)})
    resolved = {cfg: list(common) for cfg in feats}
    reasons = []
    for key, names in per.items():
        matched = [cfg for cfg in feats
                   if key in (cfg, _feat_slug(cfg)) or key in _feat_props(recs, cfg)]
        if not matched:
            reasons.append(f"unknown target feature {key}")
        for cfg in matched:
            resolved[cfg] += [n for n in names if n not in resolved[cfg]]
    untargeted = [cfg for cfg in feats if not resolved[cfg]]
    if untargeted:
        reasons.append(NO_TARGETS if not targets else f"{NO_TARGETS}: {', '.join(untargeted)}")
    seen = {r.get("scene") for r in recs.values()}
    all_scenes = common + [n for names in per.values() for n in names]
    reasons += [f"unknown target {t}" for t in dict.fromkeys(all_scenes) if t not in seen]
    for cfg, names in resolved.items():
        reasons += [f"{cfg} has no records on target {n}" for n in names
                    if n in seen and f"{n}__{cfg}" not in recs]
    return resolved, reasons


def analyze(out: Path, device: str, required: Sequence[str] | None = None,
            targets: Sequence[str] | None = None, report_dir: Path | None = None) -> dict:
    """Build the gate report for `<out>/results.jsonl`, write gate_report.{json,md}, return it.

    Overall PASS needs an explicit non-empty `required` list; without one the best result is
    INCOMPLETE (the scenes that happened to run are not proof that the gate set ran). Bevel
    records from more than one build across the run make a non-FAIL overall INCOMPLETE.
    `targets` are `--targets` items (see `parse_targets`): the scenes each `feat_*` config targets
    (stricter efficiency floor). Reports go to `report_dir` (default `out`).
    """
    out = Path(out)
    recs = _load_results(out, device)
    feat_targets, target_reasons = resolve_targets(recs, targets or ())
    seen = sorted({r["scene"] for r in recs.values() if r.get("scene")})
    required = list(required or [])
    # A required production scene on CPU also requires its strict UV-stripped twin.
    for name in list(required):
        twin = f"{name}_nouv"
        if _look_rule(recs, name, device) and twin not in required:
            required.append(twin)
    scenes = {}
    for name in seen + [r for r in required if r not in seen]:
        has_results = any(r.get("scene") == name for r in recs.values())
        scenes[name] = _scene_report(out, recs, name, device, feat_targets) if has_results else _skipped_scene()
    builds = _builds(recs)
    overall = overall_verdict(scenes, required)
    report = {"device": device, "overall": overall, "required": required, "targets": feat_targets,
              "targets_given": list(targets or []), "builds": builds, "scenes": scenes}
    reasons = []
    if len(builds["bevel"]) > 1:
        reasons.append(MIXED_BUILDS)
    reasons += target_reasons
    if any(s.get("registry_note") for s in scenes.values()):
        reasons.append(REGISTRY_MISSING)
    for cfg, names in feat_targets.items():  # a target scene must judge its feature (M-a)
        for n in names:
            f = (scenes.get(n, {}).get("features") or {}).get(cfg)
            if f and any(f[k] in ("SKIPPED", "BUSY") for k in _feature_keys(f)):
                reasons.append(f"{cfg} not judged on target {n}")
    if reasons and overall != V.Verdict.FAIL.value:
        report["overall"], report["reason"] = INCOMPLETE, "; ".join(reasons)
    dest = Path(report_dir) if report_dir else out
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "gate_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (dest / "gate_report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _names(text: str) -> list[str]:
    return [s.strip() for s in (text or "").split(",") if s.strip()]


def main(args) -> int:
    """`bevel_gate.py analyze` (parsed by `bevel_gate.build_parser`)."""
    dest = Path(getattr(args, "report_dir", None) or args.out)
    report = analyze(Path(args.out), args.device, _names(args.required) or None, _names(args.targets), dest)
    print((dest / "gate_report.md").read_text(encoding="utf-8"))
    return exit_code(report["overall"])


if __name__ == "__main__":
    import bevel_gate

    sys.exit(main(bevel_gate.build_parser().parse_args(["analyze", *sys.argv[1:]])))
