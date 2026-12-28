# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Benchmark-gate render child; runs inside Blender/Bevel:

    <exe> -b [<blend> | --factory-startup] --debug-cycles -P bevel_gate_bench.py -- --job <job.json>

Renders one scene in one configuration `repeats` times, saves the first render's Combined as a
32-bit EXR at `<out_dir>/<tag>.exr`, and prints one `GATE_JSON {...}` line. The parent
(`bevel_gate.py`) parses Cycles' own `--debug-cycles` timing summary between the
`GATE_RENDER_BEGIN` / `GATE_RENDER_END` markers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

try:
    import bpy
except ImportError:  # Plain Python (unit tests import alloff_plan only).
    bpy = None

STOCK_CONFIGS = ("stock", "stock_repeat", "ref")


def _job() -> dict:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return json.loads(Path(argv[argv.index("--job") + 1]).read_text(encoding="utf-8"))


def _build(job: dict) -> bpy.types.Scene:
    spec = job["scene"]
    if not spec.get("builder"):
        return bpy.context.scene
    for extra in job.get("sys_path", []):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    import bevel_gate_scenes

    return getattr(bevel_gate_scenes, spec["builder"])(**spec.get("builder_kwargs", {}))


def _enable_device(scene: bpy.types.Scene, device: str) -> str:
    scene.render.engine = 'CYCLES'
    if device == 'CPU':
        scene.cycles.device = 'CPU'
        return 'CPU'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = device
    prefs.get_devices()
    used = []
    for d in prefs.devices:
        d.use = (d.type == device)
        if d.use:
            used.append(d.name)
    if not used:
        raise RuntimeError(f"no {device} device found")
    scene.cycles.device = 'GPU'
    return ", ".join(used)


def _same(value, default) -> bool:
    if isinstance(value, (list, tuple)) and isinstance(default, (list, tuple)):
        return len(value) == len(default) and all(_same(v, d) for v, d in zip(value, default))
    if isinstance(value, float) or isinstance(default, float):
        try:
            return math.isclose(float(value), float(default), rel_tol=1e-6, abs_tol=1e-9)
        except (TypeError, ValueError):
            return False
    return value == default


def alloff_plan(props: list[dict]) -> tuple[dict, list[str]]:
    """Pure plan for `alloff`: (assignments, errors) from plain property descriptors.

    Each descriptor: identifier, type ('BOOLEAN', 'ENUM', 'INT', 'FLOAT', 'STRING', 'POINTER', ...),
    value, default, and optionally is_array / array_length / enum_items. Booleans (arrays too) go
    False, enums with an OFF item go OFF. Anything alloff cannot switch off (numbers, strings,
    pointers, enums without OFF) must sit at its RNA default, else it is an error: a switch that
    stays on silently would make `alloff` mean "some features on".
    """
    assign: dict = {}
    errors: list[str] = []
    for d in props:
        ident, kind = d["identifier"], d["type"]
        if ident == "bevel_mode":
            continue
        if kind == "BOOLEAN":
            assign[ident] = [False] * int(d["array_length"]) if d.get("is_array") else False
        elif kind == "ENUM" and "OFF" in d.get("enum_items", ()):
            assign[ident] = "OFF"
        elif not _same(d.get("value"), d.get("default")):
            errors.append(f"{ident} ({kind}) = {d.get('value')!r} differs from its default {d.get('default')!r}; "
                          "alloff cannot switch it off")
    return assign, errors


def alloff_checked(assign: dict, registry: list[str]) -> dict:
    """Record fields proving `alloff` switched something off (pure; raises when it did not).

    `assign` is `alloff_plan`'s assignments, `registry` the Bevel switch names other than
    `bevel_mode`. Returns `bevel_switches_checked` (the switches set False / OFF); with an empty
    registry the list is empty and `bevel_switches_note` says "no switches" (alloff == defaults
    then). A registry with switches but nothing switched off means alloff tested nothing: error.
    """
    checked = sorted(assign)
    if checked:
        return {"bevel_switches_checked": checked}
    if registry:
        raise RuntimeError("alloff switched nothing off although the switch registry has "
                           f"{', '.join(sorted(registry))}")
    return {"bevel_switches_checked": [], "bevel_switches_note": "no switches"}


def _registry_switches() -> list[str]:
    """Bevel switch registry names (minus `bevel_mode`) from the running Cycles add-on."""
    from cycles import bevel_engine

    return [sw.prop for sw in bevel_engine.BEVEL_SWITCHES if sw.prop != "bevel_mode"]


def _plain(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "name"):  # ID pointer
        return value.name
    try:
        return [_plain(v) for v in value]
    except TypeError:
        return str(value)


def _describe(c, p) -> dict:
    """RNA property -> plain descriptor for `alloff_plan`."""
    d = {"identifier": p.identifier, "type": p.type, "value": _plain(getattr(c, p.identifier))}
    is_array = bool(getattr(p, "is_array", False))
    if p.type in ('BOOLEAN', 'INT', 'FLOAT'):
        d["is_array"], d["array_length"] = is_array, getattr(p, "array_length", 0)
        d["default"] = list(p.default_array) if is_array else p.default
    elif p.type == 'ENUM':
        d["enum_items"] = [i.identifier for i in p.enum_items]
        d["default"] = sorted(p.default_flag) if p.is_enum_flag else p.default
    elif p.type == 'STRING':
        d["default"] = p.default
    elif p.type == 'COLLECTION':
        d["value"], d["default"] = len(getattr(c, p.identifier)), 0
    else:  # POINTER and anything else: default is "unset".
        d["default"] = None
    return d


def _apply_config(c, config: str, feat: dict | None = None, registry=None,
                  checks: dict | None = None) -> dict:
    """Apply the gate configuration; returns the effective `bevel_*` values ({} on stock builds).

    `feat_<slug>` configs: Bevel mode, every switch at its default, then the `feat` properties set
    (the feature on top of earlier blocks). `solo_<slug>` configs: Bevel mode, every `alloff`
    assignment, then the `feat` properties set (the feature alone).
    `registry` (callable returning switch names) and `checks` (filled with the alloff proof
    fields) are only used by `alloff`.
    """
    if config in STOCK_CONFIGS:
        return {}
    if not hasattr(c, "bevel_mode"):
        raise RuntimeError(f"config {config!r} needs a Bevel build (no scene.cycles.bevel_mode)")
    props = [p for p in c.bl_rna.properties if p.identifier.startswith("bevel_")]
    # BEVEL: BV-B10-0 begin
    # Debug overrides (`debug_bevel_*`) start unset and are set only by a `feat:` / `solo:` config
    # that names them; they are not switches, so alloff ignores them.
    debug_props = [p for p in c.bl_rna.properties if p.identifier.startswith("debug_bevel_")]
    for p in props + debug_props:
        # BEVEL: BV-B10-0 end
        if c.is_property_set(p.identifier):
            c.property_unset(p.identifier)
    if config.startswith(("feat_", "solo_")):
        if not feat:
            raise ValueError(f"config {config!r} has no feat properties")
        known = {p.identifier for p in props + debug_props}  # BEVEL: BV-B10-0
        unknown = [k for k in feat if k not in known]
        if unknown:
            raise RuntimeError(f"config {config!r}: no such Bevel property: {', '.join(unknown)}")
    if config == "bstock":
        c.bevel_mode = 'STOCK'
    elif config == "alloff" or config.startswith(("feature:", "solo_")):
        c.bevel_mode = 'BEVEL'
        assign, errors = alloff_plan([_describe(c, p) for p in props])
        if errors:
            raise RuntimeError("alloff would leave Bevel switches on: " + "; ".join(errors))
        if config == "alloff":
            proof = alloff_checked(assign, (registry or _registry_switches)())
            if checks is not None:
                checks.update(proof)
        for ident, value in assign.items():
            setattr(c, ident, value)
        if config.startswith("feature:"):
            for k, v in json.loads(config[len("feature:"):]).items():
                setattr(c, k, v)
        if config.startswith("solo_"):
            for k, v in feat.items():
                setattr(c, k, v)
    elif config.startswith("feat_"):
        c.bevel_mode = 'BEVEL'
        for k, v in feat.items():
            setattr(c, k, v)
    elif config != "defaults":
        raise ValueError(f"unknown config {config!r}")
    state = {p.identifier: getattr(c, p.identifier) for p in props}
    # BEVEL: BV-B10-0 begin
    state.update({k: getattr(c, k) for k in (feat or {}) if k.startswith("debug_bevel_")})
    # BEVEL: BV-B10-0 end
    return state


OIDN_OVERRIDE = {
    "use_denoising": True,
    "denoiser": 'OPENIMAGEDENOISE',
    "denoising_input_passes": 'RGB_ALBEDO_NORMAL',
    "denoising_prefilter": 'ACCURATE',
    "denoising_quality": 'HIGH',
}


def _apply_denoise(scene, mode) -> None:
    """Job `denoise`: None keeps the scene's settings, a bool sets `use_denoising`, and "oidn"
    (`run --denoise oidn`) forces OIDN on the scene and on every view layer."""
    if mode is None:
        return
    if mode == "oidn":
        for k, v in OIDN_OVERRIDE.items():
            setattr(scene.cycles, k, v)
        for vl in scene.view_layers:
            vl.cycles.use_denoising = True
        return
    if not isinstance(mode, bool):
        raise ValueError(f"unknown denoise mode {mode!r}")
    scene.cycles.use_denoising = mode


def _strip_uvs() -> int:
    """`nouv` jobs: remove every UV layer from every non-linked mesh, in memory only (never saved).

    Blender 5.3's evaluated mesh UVs differ between processes by last-bit amounts, which UV-textured
    production scenes amplify; without UVs stock repeats bit-identically, so strict identity applies.
    """
    removed = 0
    for me in bpy.data.meshes:
        if me.library is not None:
            continue
        while me.uv_layers:
            me.uv_layers.remove(me.uv_layers[0])
            removed += 1
    return removed


def main() -> None:
    job = _job()
    spec = job["scene"]
    scene = _build(job)
    c = scene.cycles
    r = scene.render
    # BEVEL: BV-B10-0 begin
    if spec.get("frame") is not None:  # production stills at a given frame
        scene.frame_set(int(spec["frame"]))
    # BEVEL: BV-B10-0 end

    if spec.get("pct") is not None:
        r.resolution_percentage = int(spec["pct"])
    if job.get("res_div"):
        r.resolution_x = max(1, r.resolution_x // int(job["res_div"]))
        r.resolution_y = max(1, r.resolution_y // int(job["res_div"]))
    r.use_border = False
    r.use_compositing = False
    r.use_sequencer = False
    r.use_persistent_data = True
    if job.get("threads"):
        r.threads_mode = 'FIXED'
        r.threads = int(job["threads"])

    c.samples = int(job["spp"])
    c.use_preview_adaptive_sampling = False
    if job.get("adaptive") is not None:
        c.use_adaptive_sampling = bool(job["adaptive"])
    _apply_denoise(scene, job.get("denoise"))
    c.seed = int(job["seed"])
    c.use_animated_seed = False
    c.time_limit = 0.0

    checks: dict = {}
    bevel_state = _apply_config(c, job["config"], feat=job.get("feat"), checks=checks)
    dev_name = _enable_device(scene, job["device"])
    uv_removed = _strip_uvs() if job.get("nouv") else None

    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    exr = out_dir / (job["tag"] + ".exr")
    img = r.image_settings
    if hasattr(img, "media_type"):
        img.media_type = 'IMAGE'
    img.file_format = 'OPEN_EXR'
    img.color_mode = 'RGBA'
    img.color_depth = '32'
    img.exr_codec = 'ZIP'

    times = []
    for i in range(int(job["repeats"])):
        print(f"GATE_RENDER_BEGIN {i}", flush=True)
        t0 = time.perf_counter()
        res = bpy.ops.render.render(write_still=False, scene=scene.name)
        dt = time.perf_counter() - t0
        print(f"GATE_RENDER_END {i} {dt:.4f}", flush=True)
        if 'FINISHED' not in res:
            raise RuntimeError(f"render did not finish: {res}")
        times.append(round(dt, 4))
        if i == 0:
            bpy.data.images['Render Result'].save_render(str(exr), scene=scene)

    git_hash = bpy.app.build_hash
    git_hash = git_hash.decode() if isinstance(git_hash, bytes) else str(git_hash)
    result = {
        "tag": job["tag"],
        "config": job["config"],
        "exr": str(exr),
        "device": dev_name,
        # The parent's SHA-256 over the executable plus the Cycles add-on and kernels
        # (`bevel_gate.build_hash`); the git hash alone misses uncommitted and kernel-only rebuilds.
        "build_hash": job.get("build_hash") or git_hash,
        "git_build_hash": git_hash,
        "is_bevel_build": hasattr(c, "bevel_mode"),
        "res": [r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100],
        "spp": c.samples,
        "frame": scene.frame_current,  # BEVEL: BV-B10-0
        "seed": c.seed,
        "threads": r.threads if r.threads_mode == 'FIXED' else None,
        "persistent_data": r.use_persistent_data,
        "adaptive": [c.use_adaptive_sampling, round(c.adaptive_threshold, 5), c.adaptive_min_samples],
        "denoise": [c.use_denoising, c.denoiser, c.denoising_input_passes, c.denoising_prefilter,
                    c.denoising_quality],
        "denoise_mode": job.get("denoise") if job.get("denoise") == "oidn" else "scene",
        "light_tree": c.use_light_tree,
        "clamp": [c.sample_clamp_direct, c.sample_clamp_indirect],
        "caustics": [c.caustics_reflective, c.caustics_refractive, c.blur_glossy],
        "bounces": [c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces,
                    c.transparent_max_bounces],
        "bevel": bevel_state,
        "wall_times": times,
        **checks,
    }
    if job.get("feat"):
        result["feat"] = job["feat"]
    if uv_removed is not None:
        result["nouv"], result["uv_layers_removed"] = True, uv_removed
    print("GATE_JSON " + json.dumps(result, default=str), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        print("GATE_FAILED", flush=True)
        sys.exit(3)
