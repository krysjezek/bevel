# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Scene registry, golden path loader, build comparison, and repeat-floor data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import re

# Verified Blender 5.3 Cycles test scenes under `tests/files/render/`.
# Covers Principled/BSDF shaders, OSL, volumes, bake, light-linking, lights,
# integrator clamp/shadows, displacement/bump, denoise, and 3-frame animation.
IDENTITY_SET: tuple[str, ...] = (
    "principled_bsdf/principled_bsdf_coat",
    "principled_bsdf/principled_bsdf_transmission",
    "principled_bsdf/principled_bsdf_thin_glass",
    "bsdf/glossy_furnace",
    "bsdf/metallic_multiggx_physical",
    "integrator/clamp_both",
    "integrator/transparent_shadow",
    "light/multiple_area_lights",
    "light/light_spread",
    "displacement/true_displacement",
    "displacement/bump_glossy",
    "shader/glossy_normal_map",
    "denoise/denoise_specular",
    "osl/osl_burley_diffuse",
    "volume/volume_scatter",
    "bake/bake_roughness",
    "light_linking/light_link_simple",
    "motion_blur/shutter_moving_object_center",
)

# Scenes rendered across multiple consecutive frames to verify animation parity.
IDENTITY_ANIM_FRAMES: dict[str, tuple[int, ...]] = {
    "motion_blur/shutter_moving_object_center": (1, 2, 3),
}

# Scenes requiring OSL (`shading_system = True`), skipped on CUDA/Metal.
OSL_SCENE_PREFIXES: tuple[str, ...] = ("osl/",)

# Scenes executed via Cycles baking (`bpy.ops.object.bake`) rather than camera render.
BAKE_SCENE_PREFIXES: tuple[str, ...] = ("bake/", "bake_raytrace/")

OWNER_FLOOR_DB: float = 74.0
DEFAULT_FLOOR_MARGIN_DB: float = 10.0

_IDENTITY_ALLOWED = frozenset(IDENTITY_SET)
_SAFE_GOLDEN_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_VERSION_LINE_KEYS: dict[str, str] = {
    "build date": "build_date",
    "build hash": "build_hash",
    "build branch": "build_branch",
    "build platform": "build_platform",
    "build type": "build_type",
    "build c flags": "c_flags",
    "build c++ flags": "cxx_flags",
}

_OPTIONAL_VERSION_KEYS: dict[str, str] = {
    "build compiler": "compiler",
    "build system": "build_system",
}

_COMPARABLE_FIELDS: tuple[str, ...] = (
    "c_flags",
    "cxx_flags",
    "build_type",
    "build_platform",
)


@dataclass(frozen=True)
class GoldenScene:
    key: str
    blend: Path
    frame: int
    scene: str | None = None
    camera: str | None = None


def is_valid_golden_key(key: str) -> bool:
    """Return True if `key` is a safe identifier (no paths, slashes, or traversal)."""
    return bool(isinstance(key, str) and _SAFE_GOLDEN_KEY_RE.match(key))


def is_osl_scene(scene_key: str) -> bool:
    stem = scene_key.split("#", 1)[0]
    return stem.startswith(OSL_SCENE_PREFIXES)


def is_bake_scene(scene_key: str) -> bool:
    stem = scene_key.split("#", 1)[0]
    return stem.startswith(BAKE_SCENE_PREFIXES)


def load_golden(path: Path | str) -> dict[str, GoldenScene]:
    """Load optional local golden scene manifest (never required for CI).

    Returns `{}` if `path` does not exist.
    """
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"golden manifest must be a JSON object, got {type(data).__name__!r}")
    schema = data.get("schema_version", data.get("schema"))
    if isinstance(schema, bool) or schema != 1:
        raise ValueError(f"golden schema_version must be 1, got {schema!r}")
    scenes = data.get("scenes")
    if not isinstance(scenes, dict):
        raise ValueError("golden 'scenes' must be a mapping")
    out: dict[str, GoldenScene] = {}
    for key, spec in scenes.items():
        if not is_valid_golden_key(key):
            raise ValueError(f"invalid golden key (must be safe identifier): {key!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"golden entry {key!r} must be a mapping")
        frame = spec.get("frame")
        if not isinstance(frame, int) or isinstance(frame, bool):
            raise ValueError(f"golden {key!r} missing or non-int 'frame': {frame!r}")
        blend_raw = spec.get("blend")
        if not isinstance(blend_raw, str) or not blend_raw:
            raise ValueError(f"golden {key!r} missing 'blend' path")
        blend = Path(blend_raw)
        if not blend.exists():
            raise FileNotFoundError(f"golden {key!r} blend not found: {blend}")
        scene_name = spec.get("scene")
        if scene_name is not None and not isinstance(scene_name, str):
            raise ValueError(f"golden {key!r} 'scene' must be str or null")
        camera_name = spec.get("camera")
        if camera_name is not None and not isinstance(camera_name, str):
            raise ValueError(f"golden {key!r} 'camera' must be str or null")
        out[key] = GoldenScene(
            key=key,
            blend=blend,
            frame=frame,
            scene=scene_name,
            camera=camera_name,
        )
    return out


def parse_blender_version(text: str) -> dict[str, str]:
    """Parse `blender --version` / `bevel --version` output into a build metadata dict."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty blender --version output")
    first = lines[0].strip()
    if first.startswith("Blender "):
        version = first.removeprefix("Blender ").strip()
    elif first.startswith("Bevel "):
        version = first.removeprefix("Bevel ").strip()
    else:
        raise ValueError(f"unexpected version header: {first!r}")
    result: dict[str, str] = {"version": version}
    for line in lines[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k_norm = k.strip().lower()
        mapped = _VERSION_LINE_KEYS.get(k_norm) or _OPTIONAL_VERSION_KEYS.get(k_norm)
        if mapped is not None:
            result[mapped] = v.strip()
    missing = [k for k in ("version", *_VERSION_LINE_KEYS.values()) if k not in result]
    if missing:
        raise ValueError(f"missing blender --version fields: {missing}")
    return result


def check_comparable_builds(meta_a: dict[str, str], meta_b: dict[str, str]) -> None:
    """Verify two builds used matching compiler/flags, build_type, and platform."""
    fields = list(_COMPARABLE_FIELDS)
    if "compiler" in meta_a or "compiler" in meta_b:
        fields.append("compiler")
    for field in fields:
        if field not in meta_a or field not in meta_b:
            raise ValueError(
                f"{field} missing from build info (meta_a={field in meta_a}, meta_b={field in meta_b})"
            )
        av = meta_a[field]
        bv = meta_b[field]
        if av != bv:
            raise ValueError(f"{field} differ: {av!r} vs {bv!r}")


def check_out_dir_outside_repo(out_dir: Path | str, repo_root: Path | str) -> None:
    """Raise ValueError if `out_dir` resolves inside (or equal to) `repo_root`."""
    out_r = Path(out_dir).resolve()
    root_r = Path(repo_root).resolve()
    if out_r.is_relative_to(root_r):
        raise ValueError(f"--out must be outside the repository: {out_r} is inside {root_r}")


check_out_dir = check_out_dir_outside_repo


def scene_threshold_db(
    scene_min_psnr: float | None,
    floor_margin: float = DEFAULT_FLOOR_MARGIN_DB,
) -> float:
    """Compute per-scene PSNR threshold `min(scene_min_psnr - floor_margin, OWNER_FLOOR_DB)`."""
    if scene_min_psnr is None:
        return OWNER_FLOOR_DB
    return max(0.0, min(float(scene_min_psnr) - float(floor_margin), OWNER_FLOOR_DB))


def repeat_floor_entry(
    pair_psnrs: dict[str, list[float | None]],
    build_hash: str,
    repeats: int,
    floor_margin: float = DEFAULT_FLOOR_MARGIN_DB,
) -> dict:
    """Summarize pairwise repeat PSNRs into a device repeat-floor record."""
    scenes: dict[str, dict[str, float | None]] = {}
    finite_mins: list[float] = []
    for scene_key, values in pair_psnrs.items():
        non_none = [float(v) for v in values if v is not None]
        min_val = min(non_none) if non_none else None
        scenes[scene_key] = {
            "min_psnr_db": min_val,
            "threshold_db": scene_threshold_db(min_val, floor_margin),
        }
        if min_val is not None:
            finite_mins.append(min_val)
    floor_db = min(finite_mins) if finite_mins else None
    threshold_db = scene_threshold_db(floor_db, floor_margin)
    return {
        "build": build_hash,
        "date": date.today().isoformat(),
        "repeats": repeats,
        "floor_margin_db": float(floor_margin),
        "scenes": scenes,
        "floor_db": floor_db,
        "threshold_db": threshold_db,
    }


def load_floor(path: Path | str) -> dict:
    """Load `repeat_floor.json`, returning an empty v1 skeleton when absent."""
    p = Path(path)
    if not p.exists():
        return {
            "schema_version": 1,
            "metric": "psnr_db, linear EXR RGB, peak 1.0",
            "devices": {},
        }
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"repeat floor must be a JSON object, got {type(data).__name__!r}")
    schema = data.get("schema_version", data.get("schema"))
    if isinstance(schema, bool) or schema != 1:
        raise ValueError(f"repeat floor schema_version must be 1, got {schema!r}")
    return data


def _is_valid_scene_key(key: str) -> bool:
    if key in _IDENTITY_ALLOWED:
        return True
    if "#f" in key:
        stem, frame_str = key.rsplit("#f", 1)
        if stem in IDENTITY_ANIM_FRAMES and frame_str.isdigit():
            return int(frame_str) in IDENTITY_ANIM_FRAMES[stem]
    if key.startswith("golden:"):
        return is_valid_golden_key(key.removeprefix("golden:"))
    return False


def merge_floor(floor: dict, device_key: str, entry: dict) -> dict:
    """Validate scene keys (never accepting raw paths) and merge `entry` into `floor`."""
    scenes = entry.get("scenes")
    if not isinstance(scenes, dict):
        raise ValueError(f"floor entry 'scenes' must be a mapping, got {type(scenes).__name__!r}")
    for scene_key in scenes:
        if not _is_valid_scene_key(scene_key):
            raise ValueError(f"invalid floor scene key (paths not allowed): {scene_key!r}")
    devices = dict(floor.get("devices", {}))
    devices[device_key] = entry
    merged = dict(floor)
    merged["schema_version"] = 1
    merged["devices"] = devices
    return merged


def save_floor(path: Path | str, floor: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(floor, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def threshold_for(
    floor: dict,
    device_key: str,
    scene_key: str | None = None,
    floor_margin: float = DEFAULT_FLOOR_MARGIN_DB,
) -> float:
    """Return PSNR pass threshold in dB for `device_key` (and optional `scene_key`).

    When `scene_key` is present in the device's recorded scenes, computes
    `min(scene_min_psnr - floor_margin, OWNER_FLOOR_DB)` (clamped >= 0).
    """
    devices = floor.get("devices", {})
    if device_key not in devices:
        known = sorted(devices.keys())
        raise KeyError(f"no repeat floor recorded for {device_key!r}; known devices: {known}")
    entry = devices[device_key]
    if scene_key is not None:
        scenes = entry.get("scenes", {})
        if scene_key in scenes:
            return scene_threshold_db(scenes[scene_key].get("min_psnr_db"), floor_margin)
    if "floor_db" in entry:
        return scene_threshold_db(entry.get("floor_db"), floor_margin)
    return float(entry["threshold_db"])
