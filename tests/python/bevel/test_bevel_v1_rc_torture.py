# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: V1.0-RC-TORTURE
"""18-Case Automated Bevel V1.0 Release Candidate Torture Matrix.

Self-contained, zero-external-asset E2E verification suite exercising every Bevel V1.0
shipping default, NVRTC ABI v9 warm cubin adoption, Phase 15 specialization flags,
SSS, volumes, motion blur, curves, pointclouds, multi-pass/Cryptomatte/AOV/lightgroups,
border/tiling, baking, OSL fallback, Smart Upscale (QUALITY/PERFORMANCE/OPTIX_2X),
adaptive sampling + OIDN GPU/CPU, persistent-data animation, live BEVEL<->STOCK
isolation, Lookdev Clay F12 isolation, and the full opt-in Craft suite.

Usage:
    bevel -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tests/python/bevel/test_bevel_v1_rc_torture.py -- \\
        [--devices OPTIX,CUDA,CPU] [--cases all|1,4,7] [--quick] [--report-json path]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Callable
import zlib

import bmesh
import bpy
from mathutils import Euler, Vector
import numpy as np

try:
    import OpenImageIO as oiio
except ImportError:  # pragma: no cover - Blender 5.3 bundles OIIO
    oiio = None

# ------------------------------------------------------------------------------
# Diagnostics, log parsing, and runtime health checks
# ------------------------------------------------------------------------------

FORBIDDEN_LOG_PATTERNS: tuple[str, ...] = (
    "CUDA error",
    "CUDA_ERROR_",
    "OptiX error",
    "Illegal address",
    "misaligned",
    "kernel load failed",
    "Failed to load CUDA kernel",
    "kernel_params size mismatch",
    "OIDN error",
)

_ADOPTED_SUMMARY_RE = re.compile(r"Bevel CUDA-Spec:\s*adopted=(\d+)")
_ADOPTED_SLOT_RE = re.compile(r"Bevel CUDA specialization adopted slot\s+(\d+)")
_NVRTC_UNAVAIL_MARKER = "Bevel CUDA specialization unavailable"

_CANONICAL_SUFFIX_ORDER: dict[str, int] = {
    "R": 0, "G": 1, "B": 2, "A": 3,
    "X": 0, "Y": 1, "Z": 2, "W": 3,
}


@dataclass
class CaseResult:
    case_id: int
    name: str
    backend: str
    passed: bool
    elapsed_s: float
    psnr_db: float | None = None
    bias_pct: float | None = None
    max_abs: float | None = None
    nvrtc_adopted: int | None = None
    details: str = ""
    error: str = ""


def _safe_unlink(path: Path | str | None) -> None:
    if path is None:
        return
    try:
        p = Path(path)
        if p.is_file():
            p.unlink()
    except OSError:
        pass


def _safe_rmtree(path: Path | str | None) -> None:
    if path is None:
        return
    try:
        p = Path(path)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass


def _check_log_health(
    log: str,
    label: str,
    *,
    require_nvrtc_adopted: bool = False,
) -> tuple[int, bool]:
    """Validate zero GPU/runtime errors and parse warm NVRTC adoption count.

    Returns (adopted_count, nvrtc_unavailable).
    """
    for pat in FORBIDDEN_LOG_PATTERNS:
        if pat in log:
            raise AssertionError(
                f"[{label}] Forbidden runtime error {pat!r} detected in log:\n{log[-3000:]}"
            )

    nvrtc_unavail = (_NVRTC_UNAVAIL_MARKER in log) or (
        os.environ.get("BEVEL_DISABLE_CUDA_SPEC", "") == "1"
    )
    summary_counts = [int(m.group(1)) for m in _ADOPTED_SUMMARY_RE.finditer(log)]
    adopted_slots = {int(m.group(1)) for m in _ADOPTED_SLOT_RE.finditer(log)}
    adopted = max(summary_counts, default=0)
    adopted = max(adopted, len(adopted_slots))

    if require_nvrtc_adopted and not nvrtc_unavail and adopted < 1:
        raise AssertionError(
            f"[{label}] Expected warm NVRTC cubin adoption (`Bevel CUDA-Spec: adopted>=1`), "
            f"got adopted={adopted}:\n{log[-3000:]}"
        )
    return adopted, nvrtc_unavail


# ------------------------------------------------------------------------------
# Image I/O & metrics (bpy.data.images.load + numpy, plus OIIO multilayer EXR)
# ------------------------------------------------------------------------------

def load_exr_rgba(path: Path, *, delete_after: bool = True) -> np.ndarray:
    """Load a single-layer EXR as HxWx4 float32 via bpy.data.images.load + numpy."""
    if not path.is_file():
        raise FileNotFoundError(f"Expected rendered EXR missing: {path}")
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions ({w}x{h}) for {path}")
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4)).copy()
    finally:
        bpy.data.images.remove(img)
        if delete_after:
            _safe_unlink(path)
    return arr


def read_multilayer_exr_passes(path: Path, *, delete_after: bool = True) -> dict[str, np.ndarray]:
    """Read all passes from a Blender 5.3 multilayer EXR into {pass_name: HxWxC float32}."""
    if not path.is_file():
        raise FileNotFoundError(f"Expected multilayer EXR missing: {path}")
    if oiio is None:
        raise RuntimeError("OpenImageIO is required to inspect multilayer EXR passes")
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(f"Failed to open multilayer EXR {path}: {oiio.geterror()}")

    groups: dict[str, list[tuple[int, str, np.ndarray]]] = {}
    seq = 0
    try:
        sub = 0
        while True:
            if sub > 0 and not inp.seek_subimage(sub, 0):
                break
            spec = inp.spec()
            names = list(spec.channelnames)
            data = inp.read_image("float")
            if data is None:
                raise RuntimeError(f"Failed reading subimage {sub} of {path}: {inp.geterror()}")
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[..., None]
            for i, full in enumerate(names):
                parts = full.split(".")
                if len(parts) >= 2:
                    key, suffix = parts[-2], parts[-1]
                else:
                    key, suffix = "rgba", parts[0]
                groups.setdefault(key, []).append((seq, suffix, arr[..., i]))
                seq += 1
            sub += 1
    finally:
        inp.close()
        if delete_after:
            _safe_unlink(path)

    result: dict[str, np.ndarray] = {}
    for key, entries in groups.items():
        if all(s.upper() in _CANONICAL_SUFFIX_ORDER for _, s, _ in entries):
            entries = sorted(entries, key=lambda e: (_CANONICAL_SUFFIX_ORDER[e[1].upper()], e[0]))
        result[key] = np.ascontiguousarray(
            np.stack([ch for _, _, ch in entries], axis=-1),
            dtype=np.float32,
        )
    return result


def tonemap_reinhard(arr: np.ndarray) -> np.ndarray:
    """Reinhard tone-map x / (1 + x) on non-negative radiance."""
    c = np.maximum(np.asarray(arr, dtype=np.float64), 0.0)
    return c / (1.0 + c)


def psnr_tonemapped(test: np.ndarray, ref: np.ndarray) -> float:
    """PSNR in dB after x / (1 + x) tone-mapping on RGB (or scalar) channels."""
    t = np.asarray(test)
    r = np.asarray(ref)
    if t.shape != r.shape:
        raise ValueError(f"Shape mismatch: test={t.shape} vs ref={r.shape}")
    ta = t[..., :3] if (t.ndim == 3 and t.shape[2] >= 3) else t
    ra = r[..., :3] if (r.ndim == 3 and r.shape[2] >= 3) else r
    diff = tonemap_reinhard(ta) - tonemap_reinhard(ra)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * math.log10(1.0 / mse))


def psnr_linear(test: np.ndarray, ref: np.ndarray, peak: float | None = None) -> float:
    """Linear PSNR for signed/bounded passes (e.g. Normal, Alpha)."""
    t = np.asarray(test, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if t.shape != r.shape:
        raise ValueError(f"Shape mismatch: test={t.shape} vs ref={r.shape}")
    mse = float(np.mean((t - r) ** 2))
    if mse <= 0.0:
        return float("inf")
    if peak is None:
        peak = max(1.0, float(np.max(np.abs(r))))
    return float(10.0 * math.log10((peak * peak) / mse))


def luma709(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2 or a.shape[-1] == 1:
        return a.reshape(a.shape[:2])
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def mean_luma_diff_pct(test: np.ndarray, ref: np.ndarray) -> float:
    """Signed percentage difference in mean Rec.709 luminance: 100 * (mean(test) - mean(ref)) / mean(ref)."""
    l_ref = luma709(ref)
    l_test = luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if abs(ref_mean) <= 1e-12:
        return 0.0
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def max_abs_diff(test: np.ndarray, ref: np.ndarray) -> float:
    t = np.asarray(test, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if t.shape != r.shape:
        raise ValueError(f"Shape mismatch: test={t.shape} vs ref={r.shape}")
    return float(np.max(np.abs(t - r)))


def assert_finite_nonblack(arr: np.ndarray, label: str, *, allow_zero: bool = False) -> None:
    a = np.asarray(arr)
    if a.size == 0:
        raise AssertionError(f"[{label}] Empty array")
    if not bool(np.all(np.isfinite(a))):
        bad = int(np.count_nonzero(~np.isfinite(a)))
        raise AssertionError(f"[{label}] Found {bad} non-finite (NaN/Inf) values")
    if not allow_zero:
        rgb = a[..., :3] if (a.ndim == 3 and a.shape[2] >= 3) else a
        if not bool(np.any(rgb != 0.0)):
            raise AssertionError(f"[{label}] Image/pass is completely black (all zeros)")


def _canonicalize_crypto_ranks(passes: dict[str, np.ndarray], prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """Stack all Crypto<Kind>NN rank pairs per pixel and canonicalize equal-weight ties.

    Returns (ids_u32, weights_f32) of shape (H, W, num_ranks).
    """
    keys = sorted(k for k in passes if k.startswith(prefix) and k[len(prefix):].isdigit())
    if not keys:
        raise AssertionError(f"Missing Cryptomatte passes with prefix {prefix!r}; got {sorted(passes.keys())}")
    id_planes: list[np.ndarray] = []
    w_planes: list[np.ndarray] = []
    for k in keys:
        arr = np.ascontiguousarray(passes[k], dtype=np.float32)
        assert_finite_nonblack(arr, k, allow_zero=True)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise AssertionError(f"Unexpected Cryptomatte pass shape for {k}: {arr.shape}")
        id_planes.append(arr[..., 0].view(np.uint32))
        w_planes.append(arr[..., 1])
        id_planes.append(arr[..., 2].view(np.uint32))
        w_planes.append(arr[..., 3])
    ids = np.stack(id_planes, axis=-1)   # (H, W, R) uint32
    ws = np.stack(w_planes, axis=-1)     # (H, W, R) float32

    # Sort each pixel's ranks by (-weight, id_u32) so equal-weight atomic GPU ties match bit-identically.
    h, w, r = ids.shape
    flat_ids = ids.reshape(-1, r)
    flat_ws = ws.reshape(-1, r)
    # Lexsort sorts by last key first: primary key = -weight, secondary key = id_u32.
    order = np.lexsort((flat_ids, -flat_ws), axis=-1)
    rows = np.arange(flat_ids.shape[0])[:, None]
    return flat_ids[rows, order].reshape(h, w, r), flat_ws[rows, order].reshape(h, w, r)


# ------------------------------------------------------------------------------
# Device configuration & isolated child process execution
# ------------------------------------------------------------------------------

def configure_backend(scene: bpy.types.Scene, backend: str) -> str:
    """Configure Cycles for OPTIX, CUDA, or CPU. Raises RuntimeError if unavailable."""
    b = backend.upper()
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences

    if b == 'CPU':
        entries = prefs.get_devices_for_type('CPU')
        selected = [e for e in entries if e.type == 'CPU']
        if not selected:
            raise RuntimeError("No CPU device available")
        prefs.compute_device_type = 'NONE'
        scene.cycles.device = 'CPU'
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = False
    elif b in ('CUDA', 'OPTIX'):
        try:
            prefs.compute_device_type = b
        except TypeError as exc:
            raise RuntimeError(f"Backend {b} unsupported on this build") from exc
        entries = prefs.get_devices_for_type(b)
        selected = [
            e for e in entries
            if e.type == b and getattr(e, "meets_driver_requirement", True)
        ]
        if not selected:
            raise RuntimeError(f"No {b} GPU device available")
        scene.cycles.device = 'GPU'
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = True
    else:
        raise ValueError(f"Unsupported backend {backend!r}")

    selected_keys = {(e.type, e.id) for e in selected}
    for e in prefs.devices:
        e.use = (e.type, e.id) in selected_keys
    return f"{b}@{'+'.join(e.name for e in selected)}"


def probe_available_devices(requested: list[str]) -> list[str]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    avail: list[str] = []
    for dev in requested:
        try:
            label = configure_backend(scene, dev)
            print(f"[PROBE] Available: {label}", flush=True)
            avail.append(dev)
        except RuntimeError as exc:
            print(f"[PROBE] Skipping unavailable backend {dev}: {exc}", flush=True)
    return avail


def _isolated_env(
    work_dir: Path,
    cache_dir: Path,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "BEVEL_DISABLE_CUDA_SPEC",
        "BEVEL_NVRTC_PATH",
        "BEVEL_CUDA_SPEC_CACHE_DIR",
        "BEVEL_CUDA_SPEC_VIEWPORT",
    ):
        env.pop(k, None)
    for key, sub in (
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
    ):
        d = work_dir / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env["BEVEL_CUDA_SPEC_CACHE_DIR"] = str(cache_dir)
    if extra_env:
        env.update(extra_env)
    return env


def _wait_for_spec_cubins(cache_dir: Path, *, expected_min: int = 2, timeout_s: float = 75.0) -> int:
    """Wait after a cold GPU warm-up pass for async NVRTC cubin files to finish writing."""
    if os.environ.get("BEVEL_DISABLE_CUDA_SPEC", "") == "1":
        return 0
    t0 = time.monotonic()
    last_count = 0
    stable_since: float | None = None
    while time.monotonic() - t0 < timeout_s:
        cubins = [
            p for p in cache_dir.rglob("*")
            if p.is_file() and p.suffix in (".bvcs", ".cubin")
        ]
        n = len(cubins)
        if n >= expected_min:
            # Give any in-flight sibling slot a brief settle window (1.5s) to finish writing.
            if n != last_count:
                last_count = n
                stable_since = time.monotonic()
            elif stable_since is not None and (time.monotonic() - stable_since) >= 1.5:
                return n
        elif n > 0:
            if n != last_count:
                last_count = n
                stable_since = time.monotonic()
            elif stable_since is not None and (time.monotonic() - stable_since) >= 8.0:
                return n
        else:
            # If NVRTC is absent or disabled, avoid stalling forever.
            if (time.monotonic() - t0) >= 25.0:
                return 0
        time.sleep(0.25)
    return len([
        p for p in cache_dir.rglob("*")
        if p.is_file() and p.suffix in (".bvcs", ".cubin")
    ])


def spawn_worker(
    work_dir: Path,
    cache_dir: Path,
    job: dict[str, Any],
    *,
    timeout: int = 600,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Run a clean child bevel subprocess executing `job`, returning (returncode, combined_log)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    job_path = work_dir / f"job_{job.get('tag', 'run')}.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    binary = bpy.app.binary_path or sys.executable
    cmd = [
        binary,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--debug-cycles",
        "--log-level",
        "info",
        "--python-exit-code",
        "3",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--_worker-job",
        str(job_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=_isolated_env(work_dir, cache_dir, extra_env=extra_env),
        )
        return proc.returncode, proc.stdout or ""
    finally:
        _safe_unlink(job_path)


# ------------------------------------------------------------------------------
# Procedural scene-building primitives (100% self-contained, Blender 5.3 API)
# ------------------------------------------------------------------------------

def _base_scene(
    backend: str,
    mode: str,
    *,
    res_x: int = 160,
    res_y: int = 120,
    samples: int = 24,
    deterministic_seed: bool = True,
    multilayer: bool = False,
    persistent_data: bool = False,
    cpu_single_thread: bool = False,
) -> bpy.types.Scene:
    """Create a fresh Cycles scene keeping ALL Bevel V1.0 shipping defaults intact."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r = scene.render
    r.engine = 'CYCLES'
    r.resolution_x = res_x
    r.resolution_y = res_y
    r.resolution_percentage = 100
    r.use_compositing = False
    r.use_sequencer = False
    r.use_persistent_data = persistent_data
    r.dither_intensity = 0.0
    if backend == 'CPU' and cpu_single_thread:
        r.threads_mode = 'FIXED'
        r.threads = 1
    else:
        r.threads_mode = 'AUTO'

    if multilayer:
        if hasattr(r.image_settings, "media_type"):
            r.image_settings.media_type = 'MULTI_LAYER_IMAGE'
        r.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    else:
        if hasattr(r.image_settings, "media_type"):
            r.image_settings.media_type = 'IMAGE'
        r.image_settings.file_format = 'OPEN_EXR'
        r.image_settings.color_mode = 'RGBA'
    r.image_settings.color_depth = '32'

    configure_backend(scene, backend)

    c = scene.cycles
    c.bevel_mode = mode
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.shading_system = False
    c.seed = 1337
    c.use_animated_seed = False
    if deterministic_seed and hasattr(c, "bevel_animated_seed"):
        # Only disable animated seed for 1:1 deterministic single-frame PSNR checks vs Stock.
        c.bevel_animated_seed = False
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.transmission_bounces = 6
    c.transparent_max_bounces = 16
    c.volume_bounces = 0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0

    world = bpy.data.worlds.new("RCWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.09, 0.11, 0.15, 1.0)
        bg.inputs["Strength"].default_value = 0.45
    scene.world = world
    return scene


def _add_camera(
    scene: bpy.types.Scene,
    location: tuple[float, float, float],
    target: tuple[float, float, float] = (0.0, 0.0, 0.8),
    lens: float = 40.0,
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("RCCam")
    cam_data.lens = lens
    cam_obj = bpy.data.objects.new("RCCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(location)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_obj
    return cam_obj


def _add_area_light(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float] = (0.0, 0.0, 0.6),
    *,
    energy: float = 220.0,
    size: float = 2.0,
    color: tuple[float, float, float] = (1.0, 0.96, 0.90),
    lightgroup: str | None = None,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name, type='AREA')
    ldata.energy = energy
    ldata.size = size
    ldata.color = color
    lobj = bpy.data.objects.new(name, ldata)
    scene.collection.objects.link(lobj)
    lobj.location = Vector(location)
    direction = Vector(target) - lobj.location
    lobj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    if lightgroup:
        lobj.lightgroup = lightgroup
    return lobj


def _add_sun_light(
    scene: bpy.types.Scene,
    name: str = "RCSun",
    rotation_deg: tuple[float, float, float] = (42.0, -18.0, 26.0),
    *,
    energy: float = 3.5,
    angle_deg: float = 1.5,
    lightgroup: str | None = None,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name, type='SUN')
    ldata.energy = energy
    ldata.angle = math.radians(angle_deg)
    lobj = bpy.data.objects.new(name, ldata)
    scene.collection.objects.link(lobj)
    lobj.rotation_euler = tuple(math.radians(a) for a in rotation_deg)
    if lightgroup:
        lobj.lightgroup = lightgroup
    return lobj


def _make_principled(
    name: str,
    color: tuple[float, float, float, float],
    *,
    roughness: float = 0.45,
    metallic: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.45,
    subsurface_weight: float = 0.0,
    subsurface_scale: float = 0.12,
    subsurface_method: str = 'RANDOM_WALK',
    subsurface_radius: tuple[float, float, float] = (1.0, 0.45, 0.25),
    coat_weight: float = 0.0,
    alpha: float = 1.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    bump_scale: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if subsurface_weight > 0.0:
        if hasattr(bsdf, "subsurface_method"):
            bsdf.subsurface_method = subsurface_method
        bsdf.inputs["Subsurface Weight"].default_value = subsurface_weight
        bsdf.inputs["Subsurface Scale"].default_value = subsurface_scale
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = subsurface_radius
    if emission_color is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_color
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    if bump_scale > 0.0:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = bump_scale
        noise.inputs["Detail"].default_value = 4.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.45
        bump.inputs["Distance"].default_value = 0.08
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_plane(
    scene: bpy.types.Scene,
    name: str,
    size: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    h = size * 0.5
    mesh = bpy.data.meshes.new(name + "Mesh")
    mesh.from_pydata([(-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0)], [], [(0, 1, 2, 3)])
    uvl = mesh.uv_layers.new(name="UVMap")
    uvl.uv.foreach_set("vector", [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_box(
    scene: bpy.types.Scene,
    name: str,
    dims: tuple[float, float, float],
    location: tuple[float, float, float],
    mat: bpy.types.Material | None = None,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    hx, hy, hz = dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5
    verts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    faces = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (0, 4, 7, 3), (1, 2, 6, 5),
    ]
    mesh = bpy.data.meshes.new(name + "Mesh")
    mesh.from_pydata(verts, [], faces)
    # Non-overlapping 3x2 UV atlas layout across the 6 faces so baking works cleanly.
    uvl = mesh.uv_layers.new(name="UVMap")
    uv_coords: list[float] = []
    for fidx in range(6):
        col = fidx % 3
        row = fidx // 3
        u0, u1 = col / 3.0 + 0.02, (col + 1) / 3.0 - 0.02
        v0, v1 = row / 2.0 + 0.02, (row + 1) / 2.0 - 0.02
        uv_coords.extend([u0, v0, u1, v0, u1, v1, u0, v1])
    uvl.uv.foreach_set("vector", uv_coords)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = rotation
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_uv_sphere(
    scene: bpy.types.Scene,
    name: str,
    radius: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material | None = None,
    *,
    segments: int = 32,
    rings: int = 16,
    smooth: bool = True,
) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, radius=radius, location=location
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = smooth
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _write_rgba_png(path: Path, rgba_u8: np.ndarray) -> None:
    """Write an 8-bit RGBA PNG using Python stdlib only (no PIL dependency)."""
    arr = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 4
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _make_packed_leaf_cutout_image(name: str = "RCLeafCutout") -> bpy.types.Image:
    """Create a procedural leaf-shaped alpha cutout PNG, pack into .blend memory, delete temp file."""
    n = 64
    ys, xs = np.meshgrid(
        np.linspace(-1.0, 1.0, n, dtype=np.float32),
        np.linspace(-1.0, 1.0, n, dtype=np.float32),
        indexing="ij",
    )
    # Leaf silhouette with crisp binary alpha so bevel_omm cutout grids engage strongly.
    leaf = ((xs / 0.62) ** 2 + ((ys * 0.95) ** 2) * (1.0 + 0.35 * ys)) <= 0.72
    hole = ((xs - 0.12) ** 2 + (ys + 0.08) ** 2) <= 0.06
    mask = leaf & (~hole)
    rgba = np.zeros((n, n, 4), dtype=np.uint8)
    rgba[mask, 0] = 52
    rgba[mask, 1] = 158
    rgba[mask, 2] = 44
    rgba[mask, 3] = 255
    with tempfile.TemporaryDirectory(prefix="bevel_rc_png_") as td:
        png_path = Path(td) / f"{name}.png"
        _write_rgba_png(png_path, rgba)
        img = bpy.data.images.load(str(png_path), check_existing=False)
        img.name = name
        img.alpha_mode = 'STRAIGHT'
        img.pack()
    return img


def _make_leaf_cutout_material(name: str, img: bpy.types.Image) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = 'Linear'
    tex.extension = 'CLIP'
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "UVMap"
    nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], diff.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(diff.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _make_glass_material(
    name: str,
    *,
    ior: float = 1.5,
    roughness: float = 0.02,
    color: tuple[float, float, float, float] = (0.95, 0.98, 1.0, 1.0),
    arch_shadow: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["Color"].default_value = color
    glass.inputs["Roughness"].default_value = roughness
    glass.inputs["IOR"].default_value = ior
    if arch_shadow:
        lp = nt.nodes.new("ShaderNodeLightPath")
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp.inputs["Color"].default_value = (0.85, 0.90, 0.92, 1.0)
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs["Fac"])
        nt.links.new(glass.outputs["BSDF"], mix.inputs[1])
        nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(glass.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_hair_material(name: str = "RCHairMat") -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hair = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    if "Color" in hair.inputs:
        hair.inputs["Color"].default_value = (0.45, 0.22, 0.10, 1.0)
    if "Melanin" in hair.inputs:
        hair.inputs["Melanin"].default_value = 0.45
    if "Roughness" in hair.inputs:
        hair.inputs["Roughness"].default_value = 0.28
    nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_hair_curves(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    *,
    num_strands: int = 24,
) -> bpy.types.Object:
    curves = bpy.data.hair_curves.new(name + "Data")
    pts_per_strand = 5
    curves.add_curves([pts_per_strand] * num_strands)
    pos_attr = curves.attributes["position"]
    rad_attr = curves.attributes.get("radius")
    if rad_attr is None:
        rad_attr = curves.attributes.new("radius", 'FLOAT', 'POINT')
    idx = 0
    for s in range(num_strands):
        gx = (s % 6) * 0.16 - 0.40
        gy = (s // 6) * 0.16 - 0.24
        for p in range(pts_per_strand):
            t = p / float(pts_per_strand - 1)
            px = gx + 0.08 * math.sin(t * math.pi + s * 0.6)
            py = gy + 0.05 * math.cos(t * math.pi * 0.5 + s * 0.3)
            pz = t * 1.15
            pos_attr.data[idx].vector = (px, py, pz)
            rad_attr.data[idx].value = 0.032 * (1.0 - 0.45 * t)
            idx += 1
    obj = bpy.data.objects.new(name, curves)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def _add_pointcloud(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    *,
    num_points: int = 28,
) -> bpy.types.Object:
    pc = bpy.data.pointclouds.new(name + "Data")
    pc.resize(num_points)
    for i in range(num_points):
        ang = 2.0 * math.pi * i / float(num_points)
        rad = 0.32 + 0.22 * math.sin(i * 1.9)
        pc.points[i].co = (rad * math.cos(ang), rad * math.sin(ang), 0.12 + 0.035 * i)
        pc.points[i].radius = 0.065 + 0.02 * (i % 3)
    obj = bpy.data.objects.new(name, pc)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def _make_volume_material(
    name: str,
    *,
    heterogeneous: bool = False,
    density: float = 0.18,
    color: tuple[float, float, float, float] = (0.76, 0.84, 0.92, 1.0),
    anisotropy: float = 0.25,
    absorption_density: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if absorption_density > 0.0 and not heterogeneous:
        scat = nt.nodes.new("ShaderNodeVolumeScatter")
        scat.inputs["Color"].default_value = color
        scat.inputs["Density"].default_value = density
        scat.inputs["Anisotropy"].default_value = anisotropy
        absn = nt.nodes.new("ShaderNodeVolumeAbsorption")
        absn.inputs["Color"].default_value = (0.88, 0.78, 0.68, 1.0)
        absn.inputs["Density"].default_value = absorption_density
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(scat.outputs["Volume"], add.inputs[0])
        nt.links.new(absn.outputs["Volume"], add.inputs[1])
        nt.links.new(add.outputs["Shader"], out.inputs["Volume"])
        return mat

    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = color
    vol.inputs["Anisotropy"].default_value = anisotropy
    if heterogeneous:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 2.6
        noise.inputs["Detail"].default_value = 3.0
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = density
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], vol.inputs["Density"])
    else:
        vol.inputs["Density"].default_value = density
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def _add_sky_world(scene: bpy.types.Scene, strength: float = 0.45) -> None:
    world = scene.world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    sky = nt.nodes.new("ShaderNodeTexSky")
    if hasattr(sky, "sun_disc"):
        sky.sun_disc = False
    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = math.radians(24.0)
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _add_coarse_disp_grid(
    scene: bpy.types.Scene,
    name: str,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    half_size: float = 0.9,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "Mesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=3, y_segments=3, size=half_size)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        face.smooth = True
        for loop in face.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (
                (co.x + half_size) / (2.0 * half_size),
                (co.y + half_size) / (2.0 * half_size),
            )
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    return obj


# ------------------------------------------------------------------------------
# Procedural scene builders for all 18 cases
# ------------------------------------------------------------------------------

def _build_case1_sss_instanced(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp)
    _add_camera(scene, (0.0, -5.8, 2.0), target=(0.0, 0.3, 0.85), lens=38.0)
    _add_plane(scene, "Floor", 16.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.42, 0.42, 0.44, 1.0), roughness=0.75))

    specs = (
        ("SSS_Burley", 'BURLEY', (-1.55, 0.0, 0.68), (0.86, 0.42, 0.32, 1.0)),
        ("SSS_RW", 'RANDOM_WALK', (0.0, 0.0, 0.68), (0.90, 0.78, 0.66, 1.0)),
        ("SSS_RWSkin", 'RANDOM_WALK_SKIN', (1.55, 0.0, 0.68), (0.82, 0.56, 0.46, 1.0)),
    )
    hero_objs: list[bpy.types.Object] = []
    for name, method, loc, col in specs:
        mat = _make_principled(
            f"Mat_{name}",
            col,
            roughness=0.35,
            subsurface_weight=1.0,
            subsurface_scale=0.14,
            subsurface_method=method,
            subsurface_radius=(1.0, 0.48, 0.26),
        )
        hero_objs.append(_add_uv_sphere(scene, name, 0.62, loc, mat, segments=32, rings=16))

    # 4 non-uniformly scaled linked instances sharing hero sphere meshes.
    inst_placements = (
        (-2.0, 1.7, 0.72, 0, 15.0),
        (-0.65, 1.9, 0.72, 1, -22.0),
        (0.70, 1.9, 0.72, 2, 32.0),
        (2.05, 1.7, 0.72, 0, -18.0),
    )
    for idx, (ix, iy, iz, src_idx, rot_z) in enumerate(inst_placements):
        inst = bpy.data.objects.new(f"SSS_Inst_{idx}", hero_objs[src_idx].data)
        scene.collection.objects.link(inst)
        inst.location = (ix, iy, iz)
        inst.scale = (1.6, 0.7, 1.2)
        inst.rotation_euler = (0.0, 0.0, math.radians(rot_z))

    _add_area_light(scene, "KeyArea", (-2.8, -3.2, 3.6), (0.0, 0.4, 0.7), energy=360.0, size=2.2)
    _add_area_light(scene, "RimArea", (2.2, 3.6, 2.4), (0.0, 0.2, 0.7), energy=420.0, size=1.8, color=(0.90, 0.95, 1.0))
    return scene


def _build_case2_sss_in_volumes(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp)
    scene.cycles.volume_bounces = 2
    _add_sky_world(scene, strength=0.35)
    _add_camera(scene, (0.0, -5.2, 1.7), target=(0.0, 0.0, 0.8), lens=38.0)
    _add_plane(scene, "Floor", 16.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.45, 0.44, 0.42, 1.0), roughness=0.7))

    mat_rw = _make_principled(
        "Mat_RW_Vol", (0.88, 0.50, 0.36, 1.0), roughness=0.32,
        subsurface_weight=1.0, subsurface_scale=0.16, subsurface_method='RANDOM_WALK',
    )
    mat_bu = _make_principled(
        "Mat_Burley_Vol", (0.72, 0.85, 0.65, 1.0), roughness=0.35,
        subsurface_weight=1.0, subsurface_scale=0.16, subsurface_method='BURLEY',
    )
    _add_uv_sphere(scene, "SSS_RW", 0.68, (-0.95, 0.1, 0.72), mat_rw)
    _add_uv_sphere(scene, "SSS_Burley", 0.68, (0.95, 0.1, 0.72), mat_bu)

    # Enclosing homogeneous absorption + scatter volume cube surrounding both SSS spheres.
    mat_vol = _make_volume_material(
        "EnclosingVol", heterogeneous=False, density=0.09, absorption_density=0.04,
        color=(0.78, 0.86, 0.94, 1.0), anisotropy=0.3,
    )
    _add_box(scene, "EnclosingVolumeBox", (5.2, 4.2, 3.0), (0.0, 0.1, 1.55), mat_vol)

    _add_area_light(scene, "KeyArea", (-2.6, -2.8, 3.8), (0.0, 0.0, 0.8), energy=420.0, size=2.0)
    _add_area_light(scene, "BackRim", (2.0, 3.2, 2.2), (0.0, 0.0, 0.8), energy=320.0, size=1.6, color=(0.85, 0.92, 1.0))
    return scene


def _build_case3_mblur_hair_pc(
    backend: str,
    mode: str,
    res: tuple[int, int],
    spp: int,
    *,
    curve_shape: str = 'RIBBONS',
) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.5
    if hasattr(scene, "cycles_curves"):
        scene.cycles_curves.shape = curve_shape

    _add_plane(scene, "Floor", 16.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.50, 0.50, 0.52, 1.0), roughness=0.65))

    # Animated moving cube.
    cube = _add_box(scene, "MovingCube", (0.85, 0.85, 0.85), (-1.5, 0.0, 0.5), _make_principled("CubeMat", (0.82, 0.24, 0.18, 1.0), roughness=0.35))
    cube.location = (-1.65, -0.1, 0.5)
    cube.keyframe_insert(data_path="location", frame=1)
    cube.location = (-1.15, 0.15, 0.72)
    cube.keyframe_insert(data_path="location", frame=3)

    # Shape-key deforming sphere.
    sphere = _add_uv_sphere(scene, "DeformSphere", 0.52, (-0.1, 0.2, 0.62), _make_principled("DeformMat", (0.25, 0.62, 0.86, 1.0), roughness=0.28, metallic=0.2))
    sphere.shape_key_add(name="Basis", from_mix=False)
    sk = sphere.shape_key_add(name="Stretch", from_mix=False)
    for vert in sk.data:
        vert.co.x *= 0.82
        vert.co.y *= 0.82
        vert.co.z *= 1.32
    sk.value = 0.0
    sk.keyframe_insert(data_path="value", frame=1)
    sk.value = 1.0
    sk.keyframe_insert(data_path="value", frame=3)

    # Hair curves (Principled Hair BSDF).
    _add_hair_curves(scene, "HeroHair", (1.25, -0.15, 0.0), _make_hair_material(), num_strands=24)

    # PointCloud.
    _add_pointcloud(
        scene,
        "HeroPC",
        (0.55, 1.15, 0.05),
        _make_principled("PCMat", (0.90, 0.72, 0.25, 1.0), roughness=0.22, metallic=0.85),
        num_points=28,
    )

    # Rotating camera.
    cam = _add_camera(scene, (0.0, -5.2, 1.9), target=(0.0, 0.2, 0.65), lens=38.0)
    base_rot = cam.rotation_euler.copy()
    cam.rotation_euler = Euler((base_rot.x, base_rot.y, base_rot.z - math.radians(2.0)), 'XYZ')
    cam.keyframe_insert(data_path="rotation_euler", frame=1)
    cam.rotation_euler = Euler((base_rot.x, base_rot.y, base_rot.z + math.radians(2.0)), 'XYZ')
    cam.keyframe_insert(data_path="rotation_euler", frame=3)

    _add_area_light(scene, "KeyArea", (-2.5, -3.0, 4.0), (0.0, 0.2, 0.6), energy=340.0, size=2.2)
    _add_sun_light(scene, "Sun", (40.0, -20.0, 22.0), energy=2.5)
    scene.frame_set(2)
    return scene


def _build_case4_vol_glass_cutout(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp)
    scene.cycles.volume_bounces = 2
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 16
    _add_sky_world(scene, strength=0.35)
    _add_camera(scene, (0.0, -5.6, 2.2), target=(0.0, 0.2, 0.8), lens=38.0)
    _add_plane(scene, "Floor", 18.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.62, 0.60, 0.56, 1.0), roughness=0.65))

    # 1. Heterogeneous 3D Noise Principled Volume box.
    mat_het = _make_volume_material("HetVol", heterogeneous=True, density=0.45, color=(0.92, 0.78, 0.66, 1.0))
    _add_box(scene, "HetVolumeBox", (1.5, 1.5, 1.4), (-1.65, 0.4, 0.72), mat_het)

    # 2. Homogeneous fog box.
    mat_hom = _make_volume_material("HomVol", heterogeneous=False, density=0.14, color=(0.72, 0.84, 0.96, 1.0))
    _add_box(scene, "HomFogBox", (1.6, 1.4, 1.3), (1.65, 0.5, 0.68), mat_hom)

    # 3. Refractive IOR 1.5 glass slab + architectural shadow glass pane.
    _add_box(scene, "GlassSlab", (1.1, 0.14, 1.3), (0.0, -0.45, 0.68), _make_glass_material("SolidGlass", ior=1.5, roughness=0.02))
    _add_box(scene, "ArchGlassPane", (1.0, 0.08, 1.2), (0.0, 1.15, 0.65), _make_glass_material("ArchGlass", ior=1.5, roughness=0.02, arch_shadow=True))

    # 4. UV alpha-cutout leaf card stack (packed PNG -> engages bevel_omm + SLOT_SHADOW).
    leaf_img = _make_packed_leaf_cutout_image("Case4Leaf")
    leaf_mat = _make_leaf_cutout_material("LeafCutoutMat", leaf_img)
    for k in range(3):
        card = _add_plane(scene, f"LeafCard_{k}", 1.35, (-0.35 + k * 0.35, -1.25 + k * 0.25, 1.35 + k * 0.22), leaf_mat)
        card.rotation_euler = (math.radians(18.0), math.radians(-10.0 * k), math.radians(22.0 * k))

    _add_sun_light(scene, "Sun", (36.0, -18.0, 20.0), energy=4.0)
    _add_area_light(scene, "FillArea", (2.6, -2.4, 3.6), (0.0, 0.0, 0.7), energy=220.0, size=2.0)
    return scene


def _build_case5_passes_crypto_aov_lg_sc(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp, multilayer=True)
    scene.cycles.volume_bounces = 2
    _add_camera(scene, (0.0, -5.8, 2.3), target=(0.0, 0.2, 0.7), lens=38.0)

    vl = scene.view_layers[0]
    vl.use_pass_cryptomatte_object = True
    vl.use_pass_cryptomatte_material = True
    vl.use_pass_cryptomatte_asset = True
    vl.pass_cryptomatte_depth = 6

    aov_col = vl.aovs.add()
    aov_col.name = "BevelColAOV"
    aov_col.type = 'COLOR'
    aov_val = vl.aovs.add()
    aov_val.name = "BevelValAOV"
    aov_val.type = 'VALUE'

    vl.use_pass_diffuse_direct = True
    vl.use_pass_diffuse_indirect = True
    vl.use_pass_diffuse_color = True
    vl.use_pass_glossy_direct = True
    vl.use_pass_glossy_indirect = True
    vl.use_pass_glossy_color = True
    vl.use_pass_transmission_direct = True
    vl.use_pass_transmission_indirect = True
    vl.use_pass_transmission_color = True
    vl.cycles.use_pass_volume_direct = True
    vl.cycles.use_pass_volume_indirect = True
    vl.cycles.use_pass_shadow_catcher = True

    vl.lightgroups.add(name="Key")
    vl.lightgroups.add(name="Rim")

    # Root asset empty parent so CryptoAsset hashes cleanly.
    asset_root = bpy.data.objects.new("HeroAssetRoot", None)
    scene.collection.objects.link(asset_root)

    # Diffuse floor + foreground shadow catcher plane.
    floor_mat = _make_principled("FloorMat", (0.58, 0.56, 0.52, 1.0), roughness=0.72)
    _add_plane(scene, "Floor", 16.0, (0.0, 1.8, 0.0), floor_mat)
    catcher = _add_plane(scene, "ShadowCatcherPlane", 4.5, (0.0, -1.6, 0.02), floor_mat)
    catcher.is_shadow_catcher = True

    # Diffuse cube with Shader AOV outputs (Color + Value).
    mat_aov = _make_principled("AOVDiffuseMat", (0.80, 0.28, 0.20, 1.0), roughness=0.62)
    nt = mat_aov.node_tree
    aov_c_node = nt.nodes.new("ShaderNodeOutputAOV")
    aov_c_node.aov_name = "BevelColAOV"
    aov_c_node.inputs["Color"].default_value = (0.25, 0.75, 0.45, 1.0)
    aov_v_node = nt.nodes.new("ShaderNodeOutputAOV")
    aov_v_node.aov_name = "BevelValAOV"
    aov_v_node.inputs["Value"].default_value = 0.65
    cube = _add_box(scene, "DiffuseAOVBox", (1.1, 1.1, 1.1), (-1.55, 0.2, 0.58), mat_aov, rotation=(0.0, 0.0, 0.35))
    cube.parent = asset_root

    # Glossy metallic sphere.
    metal_sph = _add_uv_sphere(scene, "GlossyMetalSphere", 0.58, (0.0, 0.35, 0.60), _make_principled("MetalMat", (0.88, 0.72, 0.28, 1.0), roughness=0.14, metallic=0.92))
    metal_sph.parent = asset_root

    # Refractive glass sphere (feeds Transmission Direct/Indirect/Color).
    glass_sph = _add_uv_sphere(scene, "GlassSphere", 0.58, (1.45, 0.05, 0.60), _make_glass_material("GlassMat", ior=1.48, roughness=0.03))
    glass_sph.parent = asset_root

    # Homogeneous scatter volume box (feeds Volume Direct + Indirect).
    vol_box = _add_box(scene, "VolumeBox", (2.2, 1.4, 1.5), (0.0, 1.55, 0.80), _make_volume_material("PassVolMat", density=0.22))
    vol_box.parent = asset_root

    _add_area_light(scene, "KeyLight", (-2.6, -2.8, 3.8), (0.0, 0.2, 0.6), energy=360.0, size=2.0, lightgroup="Key")
    _add_area_light(scene, "RimLight", (2.8, 2.6, 3.0), (0.0, 0.2, 0.6), energy=320.0, size=1.8, color=(0.82, 0.90, 1.0), lightgroup="Rim")
    return scene


def _build_case6_phase15_flags(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp)
    scene.render.film_transparent = True
    c = scene.cycles
    c.sample_clamp_direct = 2.0
    c.sample_clamp_indirect = 1.0
    c.blur_glossy = 0.5
    c.use_fast_gi = True
    c.fast_gi_method = 'REPLACE'
    c.ao_bounces_render = 2

    _add_camera(scene, (0.0, -5.2, 2.0), target=(0.0, 0.2, 0.75), lens=38.0)
    _add_plane(scene, "Floor", 12.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.58, 0.55, 0.50, 1.0), roughness=0.6))
    _add_box(scene, "BackWall", (8.0, 0.2, 4.0), (0.0, 2.4, 2.0), _make_principled("WallMat", (0.52, 0.56, 0.62, 1.0), roughness=0.7))

    # 1. Active Holdout object (cuts alpha == 0 hole).
    holdout_obj = _add_box(scene, "HoldoutCube", (0.9, 0.9, 0.9), (-1.35, -0.2, 0.50), _make_principled("DummyHoldout", (0.8, 0.2, 0.2, 1.0)))
    holdout_obj.is_holdout = True

    # 2. Holdout BSDF mix material.
    mat_hmix = bpy.data.materials.new("HoldoutMixMat")
    mat_hmix.use_nodes = True
    nt = mat_hmix.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.24, 0.72, 0.42, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.25
    hold = nt.nodes.new("ShaderNodeHoldout")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.45
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(hold.outputs["Holdout"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    _add_uv_sphere(scene, "HoldoutMixSphere", 0.58, (0.0, 0.1, 0.62), mat_hmix)

    # 3. Glossy metal + bright emissive accent (exercises clamp_direct/indirect + blur_glossy + fast_gi).
    _add_uv_sphere(scene, "GlossyMetal", 0.55, (1.35, 0.1, 0.58), _make_principled("MetalGloss", (0.90, 0.78, 0.45, 1.0), roughness=0.06, metallic=0.95))
    _add_box(scene, "BrightEmit", (0.5, 0.5, 0.35), (0.8, 1.3, 1.5), _make_principled("EmitMat", (1.0, 0.9, 0.7, 1.0), emission_color=(1.0, 0.92, 0.75, 1.0), emission_strength=18.0))

    _add_area_light(scene, "KeyArea", (-2.2, -2.5, 3.6), (0.0, 0.2, 0.6), energy=450.0, size=1.4)
    return scene


def _build_case7_border_tile(
    backend: str,
    mode: str,
    spp: int,
    *,
    submode: str,
) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=320, res_y=240, samples=spp)
    r = scene.render
    c = scene.cycles
    if submode == "border_uncropped":
        r.use_border = True
        r.use_crop_to_border = False
        r.border_min_x, r.border_max_x = 0.25, 0.75
        r.border_min_y, r.border_max_y = 0.20, 0.80
    elif submode == "border_cropped":
        r.use_border = True
        r.use_crop_to_border = True
        r.border_min_x, r.border_max_x = 0.25, 0.75
        r.border_min_y, r.border_max_y = 0.20, 0.80
    elif submode == "multitile":
        r.use_border = False
        r.use_crop_to_border = False
        c.use_auto_tile = True
        if hasattr(c, "use_tiling"):
            c.use_tiling = True
        c.tile_size = 128
    else:
        raise ValueError(f"Unknown case7 submode: {submode}")

    _add_camera(scene, (0.0, -5.0, 2.1), target=(0.0, 0.0, 0.65), lens=38.0)
    _add_plane(scene, "Floor", 14.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.52, 0.50, 0.48, 1.0), roughness=0.65))
    _add_box(scene, "RedBox", (1.0, 1.0, 1.1), (-1.1, 0.2, 0.55), _make_principled("RedMat", (0.82, 0.22, 0.16, 1.0), roughness=0.35), rotation=(0.0, 0.0, 0.4))
    _add_uv_sphere(scene, "BlueSphere", 0.62, (0.9, -0.1, 0.64), _make_principled("BlueMat", (0.20, 0.48, 0.85, 1.0), roughness=0.22, metallic=0.6))
    _add_area_light(scene, "KeyArea", (-2.2, -2.8, 3.8), (0.0, 0.0, 0.6), energy=280.0, size=2.0)
    return scene


def _build_case8_bake(backend: str, mode: str, spp: int) -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.Object]:
    scene = _base_scene(backend, mode, res_x=128, res_y=128, samples=spp)
    _add_camera(scene, (0.0, -5.0, 2.4), target=(0.0, 0.0, 0.6), lens=40.0)
    _add_plane(scene, "Floor", 12.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.55, 0.52, 0.48, 1.0), roughness=0.7))

    cube = _add_box(scene, "BakeCube", (1.2, 1.2, 1.2), (-0.9, 0.0, 0.65), _make_principled("CubeBakeMat", (0.76, 0.36, 0.24, 1.0), roughness=0.45))
    sphere = _add_uv_sphere(scene, "BakeSphere", 0.62, (0.95, 0.0, 0.65), _make_principled("SphereBakeMat", (0.34, 0.62, 0.80, 1.0), roughness=0.35, bump_scale=8.0))

    # Alpha-cutout leaf caster between Sun and bake targets so bevel_omm participates in baking.
    leaf_img = _make_packed_leaf_cutout_image("Case8Leaf")
    leaf_mat = _make_leaf_cutout_material("BakeLeafMat", leaf_img)
    card = _add_plane(scene, "BakeCutoutCaster", 1.8, (-0.3, -0.8, 2.3), leaf_mat)
    card.rotation_euler = (math.radians(25.0), math.radians(-12.0), 0.0)

    _add_sun_light(scene, "Sun", (35.0, -15.0, 18.0), energy=4.2)
    _add_area_light(scene, "FillArea", (2.5, -2.5, 3.2), (0.0, 0.0, 0.6), energy=200.0, size=2.0)
    return scene, cube, sphere


def _build_case9_osl(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    from cycles import engine as cycles_engine
    from cycles import osl as cycles_osl

    if not cycles_engine.with_osl():
        raise RuntimeError("This Cycles build does not have OSL enabled")

    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp)
    scene.cycles.shading_system = True
    _add_camera(scene, (0.0, -4.6, 1.9), target=(0.0, 0.0, 0.7), lens=40.0)
    _add_plane(scene, "Floor", 12.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.50, 0.50, 0.52, 1.0), roughness=0.65))

    osl_src = (
        "shader bevel_rc_checker(\n"
        "    point Pos = P,\n"
        "    color ColA = color(0.84, 0.24, 0.18),\n"
        "    color ColB = color(0.18, 0.58, 0.82),\n"
        "    float Scale = 3.0,\n"
        "    output color OutCol = color(0.5)\n"
        ")\n"
        "{\n"
        "    int ix = (int)floor(Pos[0] * Scale);\n"
        "    int iy = (int)floor(Pos[1] * Scale);\n"
        "    int iz = (int)floor(Pos[2] * Scale);\n"
        "    OutCol = ((ix + iy + iz) & 1) ? ColA : ColB;\n"
        "}\n"
    )
    txt = bpy.data.texts.new("bevel_rc_checker.osl")
    txt.from_string(osl_src)

    mat = bpy.data.materials.new("OSLHeroMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.32
    script_node = nt.nodes.new("ShaderNodeScript")
    script_node.mode = 'INTERNAL'
    script_node.script = txt

    errors: list[str] = []

    def _report(level, msg):
        if 'ERROR' in level:
            errors.append(str(msg))

    ok = cycles_osl.update_script_node(script_node, _report)
    if not ok or errors or "OutCol" not in script_node.outputs:
        raise RuntimeError(f"Failed compiling inline OSL shader: ok={ok}, errors={errors}")

    nt.links.new(script_node.outputs["OutCol"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    _add_uv_sphere(scene, "OSLSphere", 0.72, (-0.75, 0.0, 0.74), mat)
    _add_box(scene, "OSLCube", (1.0, 1.0, 1.0), (0.9, 0.2, 0.52), mat, rotation=(0.0, 0.0, 0.45))
    _add_area_light(scene, "KeyArea", (-2.4, -2.8, 3.6), (0.0, 0.0, 0.6), energy=300.0, size=2.0)
    return scene


def _build_upscale_scene(
    backend: str,
    mode: str,
    res: tuple[int, int],
    spp: int,
    *,
    smart_upscale: str,
    multilayer: bool = False,
    sharpen: bool = True,
) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp, multilayer=multilayer)
    c = scene.cycles
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.adaptive_min_samples = min(8, max(2, spp // 2))
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(c, "denoising_input_passes"):
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(c, "denoising_use_gpu"):
        c.denoising_use_gpu = (backend != 'CPU')
    if hasattr(c, "bevel_smart_upscale"):
        c.bevel_smart_upscale = smart_upscale
    if hasattr(c, "bevel_optix_upscale2x_sharpen"):
        c.bevel_optix_upscale2x_sharpen = sharpen

    if multilayer:
        vl = scene.view_layers[0]
        vl.use_pass_normal = True
        aov = vl.aovs.add()
        aov.name = "BevelUpscaleAOV"
        aov.type = 'COLOR'

    _add_camera(scene, (0.0, -5.2, 2.0), target=(0.0, 0.2, 0.85), lens=38.0)
    _add_plane(scene, "Floor", 14.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.52, 0.52, 0.55, 1.0), roughness=0.65))

    # High-frequency textured diffuse checker wall (+ optional Color AOV).
    wall_mat = bpy.data.materials.new("CheckerWallMat")
    wall_mat.use_nodes = True
    nt = wall_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    tc = nt.nodes.new("ShaderNodeTexCoord")
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 20.0
    chk.inputs["Color1"].default_value = (0.18, 0.26, 0.22, 1.0)
    chk.inputs["Color2"].default_value = (0.78, 0.74, 0.68, 1.0)
    nt.links.new(tc.outputs["Generated"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if multilayer:
        aov_n = nt.nodes.new("ShaderNodeOutputAOV")
        aov_n.aov_name = "BevelUpscaleAOV"
        nt.links.new(chk.outputs["Color"], aov_n.inputs["Color"])
    _add_box(scene, "CheckerWall", (3.2, 0.12, 2.2), (-0.8, 1.4, 1.15), wall_mat)

    # Smooth reflective/refractive glass sphere.
    _add_uv_sphere(scene, "GlassSphere", 0.66, (0.95, -0.3, 0.72), _make_glass_material("UpscaleGlass", ior=1.48, roughness=0.02))

    # Hair curves patch.
    _add_hair_curves(scene, "UpscaleHair", (-1.15, -0.35, 0.0), _make_hair_material("UpscaleHairMat"), num_strands=20)

    _add_area_light(scene, "KeyArea", (2.6, -2.8, 4.0), (0.0, 0.2, 0.8), energy=300.0, size=2.2)
    return scene


def _build_case12_cornell_adaptive_oidn(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp)
    c = scene.cycles
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.015
    c.adaptive_min_samples = min(12, max(4, spp // 4))
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(c, "denoising_input_passes"):
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(c, "denoising_use_gpu"):
        c.denoising_use_gpu = (backend != 'CPU')

    _add_camera(scene, (0.0, -4.6, 1.6), target=(0.0, 0.5, 1.2), lens=34.0)

    white = _make_principled("CornellWhite", (0.72, 0.70, 0.68, 1.0), roughness=0.8)
    red = _make_principled("CornellRed", (0.76, 0.16, 0.14, 1.0), roughness=0.8)
    green = _make_principled("CornellGreen", (0.16, 0.68, 0.22, 1.0), roughness=0.8)

    _add_box(scene, "Floor", (4.2, 4.2, 0.1), (0.0, 0.5, -0.05), white)
    _add_box(scene, "Ceiling", (4.2, 4.2, 0.1), (0.0, 0.5, 3.05), white)
    _add_box(scene, "BackWall", (4.2, 0.1, 3.1), (0.0, 2.55, 1.5), white)
    _add_box(scene, "LeftWall", (0.1, 4.2, 3.1), (-2.05, 0.5, 1.5), red)
    _add_box(scene, "RightWall", (0.1, 4.2, 3.1), (2.05, 0.5, 1.5), green)

    # Glass sphere + bumped smooth metallic cube.
    _add_uv_sphere(scene, "CornellGlass", 0.58, (-0.72, 0.45, 0.60), _make_glass_material("CornellGlassMat", ior=1.5, roughness=0.02))
    _add_box(
        scene,
        "BumpedMetal",
        (0.95, 0.95, 1.15),
        (0.75, 0.65, 0.60),
        _make_principled("BumpedMetalMat", (0.86, 0.76, 0.52, 1.0), roughness=0.18, metallic=0.92, bump_scale=12.0),
        rotation=(0.0, 0.0, -0.42),
    )

    _add_area_light(scene, "CeilingLight", (0.0, 0.5, 2.92), (0.0, 0.5, 0.0), energy=180.0, size=1.4, color=(1.0, 0.96, 0.90))
    return scene


def _build_kitchen_sink_scene(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    """Combined kitchen-sink scene (Cases 13 & 14): SSS + Volume + Hair + PointCloud + Cutout + Glass + Motion Blur + Bump + Adaptive + OIDN."""
    scene = _base_scene(backend, mode, res_x=res[0], res_y=res[1], samples=spp)
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.5
    c = scene.cycles
    c.volume_bounces = 2
    c.transmission_bounces = 6
    c.transparent_max_bounces = 16
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.025
    c.adaptive_min_samples = min(8, max(2, spp // 4))
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(c, "denoising_input_passes"):
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(c, "denoising_use_gpu"):
        c.denoising_use_gpu = (backend != 'CPU')

    _add_camera(scene, (0.0, -6.2, 2.3), target=(0.0, 0.2, 0.8), lens=38.0)
    _add_plane(scene, "Floor", 18.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.54, 0.52, 0.50, 1.0), roughness=0.68))

    # SSS spheres (Random Walk + Burley).
    _add_uv_sphere(
        scene, "KS_SSS_RW", 0.55, (-1.8, -0.2, 0.58),
        _make_principled("KS_RW", (0.88, 0.45, 0.34, 1.0), roughness=0.35, subsurface_weight=1.0, subsurface_scale=0.14, subsurface_method='RANDOM_WALK'),
    )
    _add_uv_sphere(
        scene, "KS_SSS_Burley", 0.48, (-1.2, 1.1, 0.50),
        _make_principled("KS_Burley", (0.70, 0.82, 0.62, 1.0), roughness=0.38, subsurface_weight=1.0, subsurface_scale=0.14, subsurface_method='BURLEY'),
    )

    # Heterogeneous Principled Volume box.
    _add_box(scene, "KS_Volume", (1.6, 1.4, 1.4), (0.0, 1.6, 0.72), _make_volume_material("KS_VolMat", heterogeneous=True, density=0.38))

    # Hair curves + PointCloud.
    _add_hair_curves(scene, "KS_Hair", (1.55, 0.8, 0.0), _make_hair_material("KS_HairMat"), num_strands=20)
    _add_pointcloud(scene, "KS_PC", (1.8, -0.6, 0.05), _make_principled("KS_PCMat", (0.88, 0.70, 0.24, 1.0), roughness=0.22, metallic=0.88), num_points=24)

    # Glass slab + alpha cutout card.
    _add_box(scene, "KS_Glass", (0.95, 0.14, 1.25), (0.0, -0.45, 0.66), _make_glass_material("KS_GlassMat", ior=1.5, roughness=0.02))
    leaf_img = _make_packed_leaf_cutout_image("KS_Leaf")
    card = _add_plane(scene, "KS_LeafCard", 1.35, (-0.35, -1.2, 1.55), _make_leaf_cutout_material("KS_LeafMat", leaf_img))
    card.rotation_euler = (math.radians(20.0), math.radians(-10.0), 0.2)

    # Moving bumped metallic cube (exercises motion blur + bump normal).
    mv = _add_box(
        scene, "KS_MovingMetal", (0.75, 0.75, 0.75), (0.85, -0.2, 0.42),
        _make_principled("KS_BumpMetal", (0.78, 0.80, 0.84, 1.0), roughness=0.2, metallic=0.9, bump_scale=10.0),
    )
    mv.location = (0.75, -0.25, 0.42)
    mv.keyframe_insert(data_path="location", frame=1)
    mv.location = (1.05, -0.10, 0.56)
    mv.keyframe_insert(data_path="location", frame=3)

    _add_sun_light(scene, "KS_Sun", (38.0, -18.0, 22.0), energy=3.5)
    _add_area_light(scene, "KS_Area", (-2.6, -2.8, 3.8), (0.0, 0.2, 0.7), energy=300.0, size=2.2)
    scene.frame_set(2)
    return scene


def _build_case15_anim_scene(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    scene = _base_scene(
        backend,
        mode,
        res_x=res[0],
        res_y=res[1],
        samples=spp,
        deterministic_seed=False,
        persistent_data=True,
    )
    c = scene.cycles
    if hasattr(c, "bevel_pipe_vram_hygiene"):
        c.bevel_pipe_vram_hygiene = True
    if hasattr(c, "bevel_animated_seed"):
        c.bevel_animated_seed = True
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(c, "denoising_input_passes"):
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(c, "denoising_use_gpu"):
        c.denoising_use_gpu = (backend != 'CPU')

    _add_plane(scene, "Floor", 14.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.55, 0.54, 0.52, 1.0), roughness=0.6))
    hero = _add_box(scene, "AnimBox", (1.0, 1.0, 1.0), (-1.2, 0.0, 0.55), _make_principled("AnimBoxMat", (0.80, 0.26, 0.18, 1.0), roughness=0.3))
    _add_uv_sphere(scene, "StaticMetal", 0.55, (1.1, 0.2, 0.58), _make_principled("AnimMetal", (0.86, 0.74, 0.30, 1.0), roughness=0.18, metallic=0.9))

    cam = _add_camera(scene, (-1.2, -5.0, 2.0), target=(0.0, 0.0, 0.6), lens=38.0)
    key = _add_area_light(scene, "AnimKey", (-2.5, -2.5, 3.6), (0.0, 0.0, 0.6), energy=300.0, size=2.0)

    for f in range(1, 6):
        t = (f - 1) / 4.0
        hero.location = (-1.2 + 1.0 * t, 0.2 * math.sin(t * math.pi), 0.55 + 0.25 * t)
        hero.rotation_euler = (0.0, 0.0, math.radians(40.0 * t))
        hero.keyframe_insert(data_path="location", frame=f)
        hero.keyframe_insert(data_path="rotation_euler", frame=f)

        cam.location = (-1.2 + 2.4 * t, -5.0 + 0.5 * math.sin(t * math.pi), 2.0 + 0.3 * t)
        cam.rotation_euler = (Vector((0.0, 0.0, 0.6)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
        cam.keyframe_insert(data_path="location", frame=f)
        cam.keyframe_insert(data_path="rotation_euler", frame=f)

        key.location = (-2.5 + 4.5 * t, -2.5, 3.6)
        key.rotation_euler = (Vector((0.0, 0.0, 0.6)) - key.location).to_track_quat('-Z', 'Y').to_euler()
        key.keyframe_insert(data_path="location", frame=f)
        key.keyframe_insert(data_path="rotation_euler", frame=f)

    scene.frame_set(1)
    return scene


def _build_case16_toggle_scene(backend: str, mode: str, res: tuple[int, int], spp: int, *, persistent: bool) -> bpy.types.Scene:
    scene = _base_scene(
        backend,
        mode,
        res_x=res[0],
        res_y=res[1],
        samples=spp,
        deterministic_seed=True,
        persistent_data=persistent,
        cpu_single_thread=(backend == 'CPU'),
    )
    scene.cycles.sample_clamp_indirect = 8.0
    _add_camera(scene, (0.0, -4.8, 1.9), target=(0.0, 0.0, 0.65), lens=40.0)
    _add_plane(scene, "Floor", 12.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.55, 0.55, 0.58, 1.0), roughness=0.65))
    _add_box(scene, "BoxA", (1.0, 1.0, 1.0), (-0.9, 0.1, 0.52), _make_principled("MatA", (0.78, 0.24, 0.18, 1.0), roughness=0.35), rotation=(0.0, 0.0, 0.35))
    _add_uv_sphere(scene, "SphereB", 0.58, (0.95, -0.1, 0.60), _make_principled("MatB", (0.24, 0.56, 0.84, 1.0), roughness=0.25, metallic=0.75))
    _add_area_light(scene, "KeyArea", (-2.2, -2.4, 3.6), (0.0, 0.0, 0.6), energy=260.0, size=2.0)
    return scene


def _build_case17_lookdev_scene(backend: str, mode: str, res: tuple[int, int], spp: int) -> bpy.types.Scene:
    scene = _base_scene(
        backend,
        mode,
        res_x=res[0],
        res_y=res[1],
        samples=spp,
        deterministic_seed=False,
        cpu_single_thread=(backend == 'CPU'),
    )
    _add_camera(scene, (0.0, -4.8, 1.8), target=(0.0, 0.1, 0.7), lens=38.0)
    _add_plane(scene, "Floor", 12.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.25, 0.62, 0.34, 1.0), roughness=0.65))
    _add_box(scene, "RedPanel", (1.8, 0.15, 1.5), (-0.6, 1.1, 0.78), _make_principled("RedMat", (0.85, 0.14, 0.10, 1.0), roughness=0.5))
    _add_box(scene, "GlassPane", (1.0, 0.1, 1.2), (0.4, -0.4, 0.65), _make_glass_material("GlassMat", ior=1.5, roughness=0.04))
    _add_uv_sphere(scene, "GoldSphere", 0.52, (1.25, 0.3, 0.54), _make_principled("GoldMat", (0.90, 0.74, 0.24, 1.0), roughness=0.2, metallic=0.95))
    _add_box(scene, "EmitStrip", (1.0, 0.35, 0.12), (0.0, 0.3, 1.85), _make_principled("EmitMat", (1.0, 0.85, 0.45, 1.0), emission_color=(1.0, 0.85, 0.45, 1.0), emission_strength=6.0))
    _add_area_light(scene, "KeyArea", (-2.2, -2.5, 3.6), (0.0, 0.0, 0.7), energy=220.0, size=2.0)
    return scene


def _build_case18_craft_combo(
    backend: str,
    mode: str,
    res: tuple[int, int],
    spp: int,
    *,
    enable_opt_ins: bool,
) -> bpy.types.Scene:
    scene = _base_scene(
        backend,
        mode,
        res_x=res[0],
        res_y=res[1],
        samples=spp,
        deterministic_seed=True,
        cpu_single_thread=(backend == 'CPU'),
    )
    c = scene.cycles
    c.sample_clamp_indirect = 2.0
    if enable_opt_ins:
        if hasattr(c, "bevel_lt03_glass_shadows"):
            c.bevel_lt03_glass_shadows = True
        if hasattr(c, "bevel_smart_clamp"):
            c.bevel_smart_clamp = True
        if hasattr(c, "bevel_bounded_vndf"):
            c.bevel_bounded_vndf = True
        if hasattr(scene.world, "cycles"):
            wc = scene.world.cycles
            if hasattr(wc, "bevel_camera_mult"):
                wc.bevel_camera_mult = 0.80
            if hasattr(wc, "bevel_diffuse_mult"):
                wc.bevel_diffuse_mult = 1.30
            if hasattr(wc, "bevel_glossy_mult"):
                wc.bevel_glossy_mult = 1.15

    _add_camera(scene, (0.0, -5.6, 2.2), target=(0.0, 0.2, 0.7), lens=38.0)
    _add_plane(scene, "Floor", 14.0, (0.0, 0.0, 0.0), _make_principled("FloorMat", (0.62, 0.60, 0.56, 1.0), roughness=0.65))

    # 1. Flat solid glass slab (exercises bevel_lt03_glass_shadows).
    _add_box(scene, "LT03GlassSlab", (1.2, 0.12, 1.3), (-1.45, -0.35, 0.72), _make_glass_material("LT03Glass", ior=1.5, roughness=0.01))

    # 2. Hard-edged metallic cube with ShaderNodeBevel(bevel_ray_free=True) + bevel_round_edges_cache.
    mat_bevel = bpy.data.materials.new("CraftRoundEdgeMat")
    mat_bevel.use_nodes = True
    if enable_opt_ins and hasattr(mat_bevel.cycles, "bevel_round_edges_cache"):
        mat_bevel.cycles.bevel_round_edges_cache = True
    nt_b = mat_bevel.node_tree
    nt_b.nodes.clear()
    out_b = nt_b.nodes.new("ShaderNodeOutputMaterial")
    bsdf_b = nt_b.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_b.inputs["Base Color"].default_value = (0.76, 0.78, 0.82, 1.0)
    bsdf_b.inputs["Metallic"].default_value = 0.92
    bsdf_b.inputs["Roughness"].default_value = 0.14
    bev_n = nt_b.nodes.new("ShaderNodeBevel")
    bev_n.samples = 4
    bev_n.inputs["Radius"].default_value = 0.07
    if enable_opt_ins and hasattr(bev_n, "bevel_ray_free"):
        bev_n.bevel_ray_free = True
    nt_b.links.new(bev_n.outputs["Normal"], bsdf_b.inputs["Normal"])
    nt_b.links.new(bsdf_b.outputs["BSDF"], out_b.inputs["Surface"])
    _add_box(scene, "RoundEdgeCube", (1.05, 1.05, 1.05), (0.0, 0.15, 0.58), mat_bevel, rotation=(0.15, -0.1, 0.55))

    # 3. Coarse grid with bevel_disp_one_switch=True wave displacement.
    mat_disp = bpy.data.materials.new("CraftDispMat")
    mat_disp.use_nodes = True
    mat_disp.displacement_method = 'BOTH'
    if enable_opt_ins and hasattr(mat_disp.cycles, "bevel_disp_one_switch"):
        mat_disp.cycles.bevel_disp_one_switch = True
    if hasattr(mat_disp.cycles, "bevel_disp_max_subdivisions"):
        mat_disp.cycles.bevel_disp_max_subdivisions = 6
    nt_d = mat_disp.node_tree
    nt_d.nodes.clear()
    out_d = nt_d.nodes.new("ShaderNodeOutputMaterial")
    bsdf_d = nt_d.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_d.inputs["Base Color"].default_value = (0.68, 0.54, 0.42, 1.0)
    bsdf_d.inputs["Roughness"].default_value = 0.45
    tc_d = nt_d.nodes.new("ShaderNodeTexCoord")
    wave = nt_d.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 3.0
    disp = nt_d.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Scale"].default_value = 0.22
    nt_d.links.new(tc_d.outputs["Object"], wave.inputs["Vector"])
    nt_d.links.new(wave.outputs["Fac"], disp.inputs["Height"])
    nt_d.links.new(bsdf_d.outputs["BSDF"], out_d.inputs["Surface"])
    nt_d.links.new(disp.outputs["Displacement"], out_d.inputs["Displacement"])
    _add_coarse_disp_grid(scene, "DispHeroGrid", (1.65, 0.35, 0.18), mat_disp, half_size=0.80)

    # 4. LT04 per-light multipliers + linear shadow opacity on Key Area light.
    key = _add_area_light(scene, "LT04KeyArea", (-2.4, -2.8, 3.8), (0.0, 0.1, 0.6), energy=320.0, size=2.0)
    if enable_opt_ins and hasattr(key.data, "cycles"):
        lc = key.data.cycles
        if hasattr(lc, "bevel_diffuse_mult"):
            lc.bevel_diffuse_mult = 1.25
        if hasattr(lc, "bevel_glossy_mult"):
            lc.bevel_glossy_mult = 1.50
        if hasattr(lc, "bevel_shadow_opacity"):
            lc.bevel_shadow_opacity = 0.65
    _add_sun_light(scene, "CraftSun", (40.0, -18.0, 20.0), energy=3.2)
    return scene


# ------------------------------------------------------------------------------
# Worker execution engine (runs inside clean child bevel subprocesses)
# ------------------------------------------------------------------------------

def _render_still(scene: bpy.types.Scene, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_path)
    res = bpy.ops.render.render(write_still=True)
    if 'FINISHED' not in res:
        raise RuntimeError(f"bpy.ops.render.render did not finish: {res}")


def _build_standard_case(case_id: int, backend: str, mode: str, res: tuple[int, int], spp: int, extra: dict[str, Any]) -> bpy.types.Scene:
    if case_id == 1:
        return _build_case1_sss_instanced(backend, mode, res, spp)
    if case_id == 2:
        return _build_case2_sss_in_volumes(backend, mode, res, spp)
    if case_id == 3:
        return _build_case3_mblur_hair_pc(backend, mode, res, spp, curve_shape=extra.get("curve_shape", "RIBBONS"))
    if case_id == 4:
        return _build_case4_vol_glass_cutout(backend, mode, res, spp)
    if case_id == 5:
        return _build_case5_passes_crypto_aov_lg_sc(backend, mode, res, spp)
    if case_id == 6:
        return _build_case6_phase15_flags(backend, mode, res, spp)
    if case_id == 7:
        return _build_case7_border_tile(backend, mode, spp, submode=extra["submode"])
    if case_id == 9:
        return _build_case9_osl(backend, mode, res, spp)
    if case_id == 10:
        return _build_upscale_scene(
            backend, mode, res, spp,
            smart_upscale=extra.get("smart_upscale", "QUALITY"),
            multilayer=bool(extra.get("multilayer", True)),
        )
    if case_id == 11:
        return _build_upscale_scene(
            backend, mode, res, spp,
            smart_upscale=extra.get("smart_upscale", "PERFORMANCE"),
            multilayer=False,
            sharpen=bool(extra.get("sharpen", True)),
        )
    if case_id == 12:
        return _build_case12_cornell_adaptive_oidn(backend, mode, res, spp)
    if case_id in (13, 14):
        return _build_kitchen_sink_scene(backend, mode, res, spp)
    if case_id == 15:
        return _build_case15_anim_scene(backend, mode, res, spp)
    if case_id == 16:
        return _build_case16_toggle_scene(backend, mode, res, spp, persistent=bool(extra.get("persistent", False)))
    if case_id == 17:
        return _build_case17_lookdev_scene(backend, mode, res, spp)
    if case_id == 18:
        return _build_case18_craft_combo(backend, mode, res, spp, enable_opt_ins=bool(extra.get("enable_opt_ins", True)))
    raise ValueError(f"Unsupported standard worker case_id={case_id}")


def _save_image_datablock_exr(img: bpy.types.Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(out_path)
    img.file_format = 'OPEN_EXR'
    img.save()


def _run_worker_job(job: dict[str, Any]) -> int:
    kind = job["kind"]
    backend = job["backend"]
    mode = job["mode"]
    res = tuple(job.get("res", (160, 120)))
    spp = int(job.get("spp", 24))
    extra = job.get("extra", {})

    if kind == "standard":
        scene = _build_standard_case(int(job["case_id"]), backend, mode, res, spp, extra)
        out_path = Path(job["out_path"])
        _render_still(scene, out_path)
        if job.get("cold_warmup"):
            _safe_unlink(out_path)
            cache_dir = Path(os.environ["BEVEL_CUDA_SPEC_CACHE_DIR"])
            n = _wait_for_spec_cubins(cache_dir, expected_min=int(extra.get("expected_slots", 2)))
            print(f"RC_WARMUP_CUBINS {n}", flush=True)
        return 0

    if kind == "case8_bake":
        scene, cube, sphere = _build_case8_bake(backend, mode, spp)
        scene.render.bake.use_selected_to_active = False
        scene.render.bake.margin = 4
        scene.render.bake.use_clear = True
        bake_res = int(extra.get("bake_res", 128))
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        targets = (
            ("COMBINED", cube),
            ("DIFFUSE", cube),
            ("NORMAL", sphere),
        )
        for bake_type, obj in targets:
            img = bpy.data.images.new(f"Bake_{bake_type}", width=bake_res, height=bake_res, alpha=True, float_buffer=True)
            mat = obj.data.materials[0]
            nt = mat.node_tree
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            nt.nodes.active = tex
            for ob in scene.objects:
                ob.select_set(False)
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj

            if bake_type == "DIFFUSE":
                res_op = bpy.ops.object.bake(type='DIFFUSE', pass_filter={'DIRECT', 'INDIRECT', 'COLOR'})
            else:
                res_op = bpy.ops.object.bake(type=bake_type)
            if 'FINISHED' not in res_op:
                raise RuntimeError(f"Bake {bake_type} failed: {res_op}")
            _save_image_datablock_exr(img, out_dir / f"bake_{bake_type}.exr")
            nt.nodes.remove(tex)
            bpy.data.images.remove(img)
        return 0

    if kind == "case15_anim":
        scene = _build_case15_anim_scene(backend, mode, res, spp)
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in range(1, 6):
            scene.frame_set(f)
            print(f"RC_ANIM_FRAME {f}", flush=True)
            _render_still(scene, out_dir / f"frame_{f}.exr")

        print("RC_SEED_CHECK", flush=True)
        # Verify animated seed changes RNG noise across frames on identical static geometry.
        static_scene = _base_scene(backend, 'BEVEL', res_x=64, res_y=64, samples=4, deterministic_seed=False)
        if hasattr(static_scene.cycles, "bevel_animated_seed"):
            static_scene.cycles.bevel_animated_seed = True
        _add_camera(static_scene, (0.0, -4.5, 1.8), target=(0.0, 0.0, 0.6))
        _add_plane(static_scene, "Floor", 10.0, (0.0, 0.0, 0.0), _make_principled("SF", (0.6, 0.6, 0.6, 1.0), roughness=0.7))
        _add_uv_sphere(static_scene, "Sph", 0.6, (0.0, 0.0, 0.62), _make_principled("SS", (0.7, 0.3, 0.2, 1.0), roughness=0.4))
        _add_area_light(static_scene, "SL", (-2.0, -2.0, 3.0), (0.0, 0.0, 0.6), energy=220.0, size=2.0)
        static_scene.frame_set(1)
        _render_still(static_scene, out_dir / "seed_f1.exr")
        static_scene.frame_set(2)
        _render_still(static_scene, out_dir / "seed_f2.exr")
        return 0

    if kind == "case16_live_toggle":
        scene = _build_case16_toggle_scene(backend, 'BEVEL', res, spp, persistent=True)
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        seq = (
            ("bevel_1", 'BEVEL'),
            ("stock_1", 'STOCK'),
            ("bevel_2", 'BEVEL'),
            ("stock_2", 'STOCK'),
        )
        for tag, m in seq:
            scene.cycles.bevel_mode = m
            scene.update_tag()
            print(f"RC_TOGGLE_STEP {tag} mode={m}", flush=True)
            _render_still(scene, out_dir / f"{tag}.exr")
        return 0

    if kind == "case17_lookdev":
        from cycles import bevel_engine

        scene = _build_case17_lookdev_scene(backend, 'BEVEL', res, spp)
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        # Baseline F12 with lookdev OFF.
        scene.cycles.bevel_lookdev_override = 'OFF'
        scene.update_tag()
        _render_still(scene, out_dir / "f12_base.exr")

        # Cycle all 3 clay override modes and verify override reporting + F12 isolation.
        for ov in ('CLAY', 'CLAY_PRESERVE_GLASS', 'CLAY_WIREFRAME'):
            scene.cycles.bevel_mode = 'BEVEL'
            scene.cycles.bevel_lookdev_override = ov
            rep_bevel = bevel_engine.active_overrides_report(scene)
            rep_ids = {r["feature_id"] for r in rep_bevel}
            expected_ids = {"BV-LOOKDEV-CLAY"}
            if rep_ids != expected_ids:
                raise AssertionError(f"Expected {sorted(expected_ids)} active overrides for {ov}, got {rep_bevel}")
            scene.cycles.bevel_mode = 'STOCK'
            rep_stock = bevel_engine.active_overrides_report(scene)
            if rep_stock:
                raise AssertionError(f"Expected empty overrides report in STOCK mode, got {rep_stock}")
            scene.cycles.bevel_mode = 'BEVEL'
            scene.update_tag()
            _render_still(scene, out_dir / f"f12_{ov.lower()}.exr")
        return 0

    if kind == "case18_craft_and_toggle":
        scene = _build_case18_craft_combo(backend, 'BEVEL', res, spp, enable_opt_ins=True)
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        print("RC_CRAFT_BEVEL", flush=True)
        _render_still(scene, out_dir / "craft_bevel.exr")
        print("RC_CRAFT_STOCK_TOGGLE", flush=True)
        scene.cycles.bevel_mode = 'STOCK'
        scene.update_tag()
        _render_still(scene, out_dir / "stock_after_craft.exr")
        return 0

    raise ValueError(f"Unknown worker job kind: {kind!r}")


# ------------------------------------------------------------------------------
# Warm 2-pass GPU + Stock comparison helpers (Parent Orchestrator)
# ------------------------------------------------------------------------------

def _run_bevel_with_warmup(
    case_dir: Path,
    cache_dir: Path,
    *,
    case_id: int,
    backend: str,
    res: tuple[int, int],
    spp: int,
    tag: str,
    extra: dict[str, Any] | None = None,
    require_nvrtc: bool = True,
    skip_warmup: bool = False,
) -> tuple[Path, int, str]:
    """Run optional GPU 2-pass warm-up (4 spp cold -> target spp warm) and return (exr_path, adopted, log)."""
    ex = dict(extra or {})
    is_gpu = backend in ('OPTIX', 'CUDA')
    if is_gpu and not skip_warmup:
        cold_exr = case_dir / f"{tag}_cold.exr"
        rc_c, log_c = spawn_worker(
            case_dir / f"{tag}_cold_run",
            cache_dir,
            {
                "kind": "standard",
                "tag": f"{tag}_cold",
                "case_id": case_id,
                "backend": backend,
                "mode": "BEVEL",
                "res": list(res),
                "spp": 4,
                "out_path": str(cold_exr),
                "cold_warmup": True,
                "extra": ex,
            },
        )
        _safe_unlink(cold_exr)
        _check_log_health(log_c, f"{tag}/cold", require_nvrtc_adopted=False)
        if rc_c != 0:
            raise AssertionError(f"[{tag}/cold] Child failed rc={rc_c}:\n{log_c[-3000:]}")

    warm_exr = case_dir / f"{tag}_warm.exr"
    rc_w, log_w = spawn_worker(
        case_dir / f"{tag}_warm_run",
        cache_dir,
        {
            "kind": "standard",
            "tag": f"{tag}_warm",
            "case_id": case_id,
            "backend": backend,
            "mode": "BEVEL",
            "res": list(res),
            "spp": spp,
            "out_path": str(warm_exr),
            "cold_warmup": False,
            "extra": ex,
        },
    )
    adopted, _ = _check_log_health(
        log_w,
        f"{tag}/warm",
        require_nvrtc_adopted=(is_gpu and require_nvrtc),
    )
    if rc_w != 0:
        raise AssertionError(f"[{tag}/warm] Child failed rc={rc_w}:\n{log_w[-3000:]}")
    return warm_exr, adopted, log_w


def _run_stock_ref(
    case_dir: Path,
    *,
    case_id: int,
    backend: str,
    res: tuple[int, int],
    spp: int,
    tag: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    stock_cache = case_dir / f"{tag}_stock_cache"
    stock_exr = case_dir / f"{tag}_stock.exr"
    rc, log = spawn_worker(
        case_dir / f"{tag}_stock_run",
        stock_cache,
        {
            "kind": "standard",
            "tag": f"{tag}_stock",
            "case_id": case_id,
            "backend": backend,
            "mode": "STOCK",
            "res": list(res),
            "spp": spp,
            "out_path": str(stock_exr),
            "cold_warmup": False,
            "extra": dict(extra or {}),
        },
    )
    _check_log_health(log, f"{tag}/stock", require_nvrtc_adopted=False)
    if rc != 0:
        raise AssertionError(f"[{tag}/stock] Child failed rc={rc}:\n{log[-3000:]}")
    return stock_exr


def _scale_spp(spp: int, quick: bool, floor: int = 8) -> int:
    return max(floor, spp // 2) if quick else spp


def _scale_res(res: tuple[int, int], quick: bool, *, fixed: bool = False) -> tuple[int, int]:
    if not quick or fixed:
        return res
    return (max(64, int(res[0] * 0.75) & ~1), max(64, int(res[1] * 0.75) & ~1))


# ------------------------------------------------------------------------------
# All 18 Case Runners
# ------------------------------------------------------------------------------

def run_case_1(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((160, 120), quick)
    spp = _scale_spp(64, quick, floor=24)
    cache_dir = case_dir / "spec_cache"
    warm_exr, adopted, _ = _run_bevel_with_warmup(case_dir, cache_dir, case_id=1, backend=backend, res=res, spp=spp, tag="c1")
    bevel_img = load_exr_rgba(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(case_dir, case_id=1, backend=backend, res=res, spp=spp, tag="c1")
    stock_img = load_exr_rgba(stock_exr, delete_after=True)

    assert_finite_nonblack(bevel_img, "c1/bevel")
    assert_finite_nonblack(stock_img, "c1/stock")
    p = psnr_tonemapped(bevel_img, stock_img)
    bias = mean_luma_diff_pct(bevel_img, stock_img)
    m_abs = max_abs_diff(bevel_img, stock_img)
    assert p >= 31.5, f"PSNR {p:.2f} dB < 31.5 dB (bias={bias:+.3f}%)"
    assert abs(bias) <= 1.0, f"|Bias| {abs(bias):.3f}% > 1.0% (PSNR={p:.2f} dB)"
    return CaseResult(1, "sss_all_methods_instanced", backend, True, time.perf_counter() - t0, p, bias, m_abs, adopted, f"{res[0]}x{res[1]}@{spp}spp")


def run_case_2(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((160, 120), quick)
    spp = _scale_spp(48, quick, floor=24)
    cache_dir = case_dir / "spec_cache"
    warm_exr, adopted, _ = _run_bevel_with_warmup(case_dir, cache_dir, case_id=2, backend=backend, res=res, spp=spp, tag="c2")
    bevel_img = load_exr_rgba(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(case_dir, case_id=2, backend=backend, res=res, spp=spp, tag="c2")
    stock_img = load_exr_rgba(stock_exr, delete_after=True)

    assert_finite_nonblack(bevel_img, "c2/bevel")
    assert_finite_nonblack(stock_img, "c2/stock")
    p = psnr_tonemapped(bevel_img, stock_img)
    bias = mean_luma_diff_pct(bevel_img, stock_img)
    m_abs = max_abs_diff(bevel_img, stock_img)
    assert p >= 34.0, f"PSNR {p:.2f} dB < 34.0 dB (bias={bias:+.3f}%)"
    assert abs(bias) <= 1.0, f"|Bias| {abs(bias):.3f}% > 1.0% (PSNR={p:.2f} dB)"
    return CaseResult(2, "sss_inside_volumes", backend, True, time.perf_counter() - t0, p, bias, m_abs, adopted, f"{res[0]}x{res[1]}@{spp}spp")


def run_case_3(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((160, 120), quick)
    spp = _scale_spp(24, quick, floor=12)
    cache_dir = case_dir / "spec_cache"
    min_psnr = float("inf")
    worst_bias = 0.0
    worst_max = 0.0
    max_adopted = 0

    for shape in ("RIBBONS", "THICK"):
        tag = f"c3_{shape.lower()}"
        # RIBBONS and THICK change kernel_features (distinct NVRTC specialization keys), so warm up each.
        warm_exr, adopted, _ = _run_bevel_with_warmup(
            case_dir, cache_dir, case_id=3, backend=backend, res=res, spp=spp, tag=tag,
            extra={"curve_shape": shape},
            skip_warmup=False,
        )
        bevel_img = load_exr_rgba(warm_exr, delete_after=True)
        stock_exr = _run_stock_ref(case_dir, case_id=3, backend=backend, res=res, spp=spp, tag=tag, extra={"curve_shape": shape})
        stock_img = load_exr_rgba(stock_exr, delete_after=True)
        assert_finite_nonblack(bevel_img, f"{tag}/bevel")
        assert_finite_nonblack(stock_img, f"{tag}/stock")
        p = psnr_tonemapped(bevel_img, stock_img)
        bias = mean_luma_diff_pct(bevel_img, stock_img)
        m_abs = max_abs_diff(bevel_img, stock_img)
        assert p >= 36.0, f"{shape}: PSNR {p:.2f} dB < 36.0 dB"
        min_psnr = min(min_psnr, p)
        if abs(bias) > abs(worst_bias):
            worst_bias = bias
        worst_max = max(worst_max, m_abs)
        max_adopted = max(max_adopted, adopted)
    return CaseResult(3, "motion_blur_deform_cam_hair_pc", backend, True, time.perf_counter() - t0, min_psnr, worst_bias, worst_max, max_adopted, "RIBBONS+THICK")


def run_case_4(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((160, 120), quick)
    spp = _scale_spp(24, quick, floor=12)
    cache_dir = case_dir / "spec_cache"
    warm_exr, adopted, _ = _run_bevel_with_warmup(case_dir, cache_dir, case_id=4, backend=backend, res=res, spp=spp, tag="c4")
    bevel_img = load_exr_rgba(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(case_dir, case_id=4, backend=backend, res=res, spp=spp, tag="c4")
    stock_img = load_exr_rgba(stock_exr, delete_after=True)

    assert_finite_nonblack(bevel_img, "c4/bevel")
    assert_finite_nonblack(stock_img, "c4/stock")
    p = psnr_tonemapped(bevel_img, stock_img)
    bias = mean_luma_diff_pct(bevel_img, stock_img)
    m_abs = max_abs_diff(bevel_img, stock_img)
    assert p >= 34.0, f"PSNR {p:.2f} dB < 34.0 dB"
    return CaseResult(4, "volumes_het_hom_glass_cutout", backend, True, time.perf_counter() - t0, p, bias, m_abs, adopted, "het+hom+glass+omm")


def run_case_5(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((160, 120), quick)
    spp = _scale_spp(32, quick, floor=16)
    cache_dir = case_dir / "spec_cache"
    warm_exr, adopted, _ = _run_bevel_with_warmup(case_dir, cache_dir, case_id=5, backend=backend, res=res, spp=spp, tag="c5")
    bevel_passes = read_multilayer_exr_passes(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(case_dir, case_id=5, backend=backend, res=res, spp=spp, tag="c5")
    stock_passes = read_multilayer_exr_passes(stock_exr, delete_after=True)

    if set(bevel_passes.keys()) != set(stock_passes.keys()):
        raise AssertionError(
            f"Multilayer pass key mismatch: bevel={sorted(bevel_passes.keys())} vs stock={sorted(stock_passes.keys())}"
        )

    def _find_pass(passes: dict[str, np.ndarray], aliases: tuple[str, ...]) -> tuple[str, np.ndarray]:
        for a in aliases:
            if a in passes:
                return a, passes[a]
        raise AssertionError(f"Missing expected pass {aliases!r}; available={sorted(passes.keys())}")

    required_groups = (
        ("Combined",),
        ("BevelColAOV",),
        ("BevelValAOV",),
        ("DiffDir", "Diffuse Direct"),
        ("DiffInd", "Diffuse Indirect"),
        ("DiffCol", "Diffuse Color"),
        ("GlossDir", "Glossy Direct"),
        ("GlossInd", "Glossy Indirect"),
        ("GlossCol", "Glossy Color"),
        ("TransDir", "Transmission Direct"),
        ("TransInd", "Transmission Indirect"),
        ("TransCol", "Transmission Color"),
        ("VolumeDir", "Volume Direct"),
        ("VolumeInd", "Volume Indirect"),
        ("Combined_Key",),
        ("Combined_Rim",),
        ("Shadow Catcher", "ShadowCatcher"),
    )

    noisy_indirect_passes = {
        "DiffInd", "Diffuse Indirect",
        "GlossInd", "Glossy Indirect",
        "TransInd", "Transmission Indirect",
        "VolumeInd", "Volume Indirect",
        "Shadow Catcher", "ShadowCatcher",
    }
    min_psnr = float("inf")
    worst_max = 0.0
    checked = 0
    for aliases in required_groups:
        pname, b_arr = _find_pass(bevel_passes, aliases)
        _, s_arr = _find_pass(stock_passes, aliases)
        assert_finite_nonblack(b_arr, f"c5/{pname}/bevel")
        assert_finite_nonblack(s_arr, f"c5/{pname}/stock")
        p = psnr_tonemapped(b_arr, s_arr)
        m = max_abs_diff(b_arr, s_arr)
        min_req = 27.5 if pname in noisy_indirect_passes else 35.5
        assert p >= min_req, f"Pass {pname!r} PSNR {p:.2f} dB < {min_req:.1f} dB (max_abs={m:.5g})"
        min_psnr = min(min_psnr, p)
        worst_max = max(worst_max, m)
        checked += 1

    # Cryptomatte exactness across Object, Material, and Asset (depth=6 -> 3 rank EXR layers each).
    # Opaque surfaces match bit-identically; pixels behind the stochastic VolumeBox have small MC
    # transmittance variance (Stock vs Stock seed+1 is ~41.6 dB), while IDs match 100% exactly.
    for prefix in ("CryptoObject", "CryptoMaterial", "CryptoAsset"):
        b_ids, b_ws = _canonicalize_crypto_ranks(bevel_passes, prefix)
        s_ids, s_ws = _canonicalize_crypto_ranks(stock_passes, prefix)
        assert bool(np.any(b_ws > 0.0)), f"{prefix} is all zero"
        if not np.array_equal(b_ids, s_ids):
            raise AssertionError(f"{prefix} ID mismatch vs Stock after rank tie canonicalization")
        w_psnr = psnr_linear(b_ws, s_ws, peak=1.0)
        w_mean = float(np.mean(np.abs(b_ws - s_ws)))
        if w_psnr < 48.0 or w_mean > 0.001:
            raise AssertionError(
                f"{prefix} weight mismatch vs Stock: PSNR={w_psnr:.2f} dB, mean_abs={w_mean:.6g}"
            )
        checked += 1

    comb_bias = mean_luma_diff_pct(bevel_passes["Combined"], stock_passes["Combined"])
    assert abs(comb_bias) <= 1.0, f"Combined |Bias| {abs(comb_bias):.3f}% > 1.0%"
    return CaseResult(5, "passes_crypto_aov_lightgroups_sc", backend, True, time.perf_counter() - t0, min_psnr, comb_bias, worst_max, adopted, f"{checked} passes verified")


def run_case_6(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((160, 120), quick)
    spp = _scale_spp(32, quick, floor=16)
    cache_dir = case_dir / "spec_cache"
    warm_exr, adopted, _ = _run_bevel_with_warmup(case_dir, cache_dir, case_id=6, backend=backend, res=res, spp=spp, tag="c6")
    bevel_img = load_exr_rgba(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(case_dir, case_id=6, backend=backend, res=res, spp=spp, tag="c6")
    stock_img = load_exr_rgba(stock_exr, delete_after=True)

    assert_finite_nonblack(bevel_img, "c6/bevel")
    assert_finite_nonblack(stock_img, "c6/stock")
    # Confirm Holdout actually punched transparent alpha holes.
    assert float(np.min(bevel_img[..., 3])) < 0.05, "Holdout object did not produce alpha < 0.05"
    p_rgb = psnr_tonemapped(bevel_img, stock_img)
    p_alpha = psnr_linear(bevel_img[..., 3], stock_img[..., 3], peak=1.0)
    bias = mean_luma_diff_pct(bevel_img, stock_img)
    m_abs = max_abs_diff(bevel_img, stock_img)
    assert p_rgb >= 38.0, f"RGB PSNR {p_rgb:.2f} dB < 38.0 dB"
    assert p_alpha >= 40.0, f"Alpha PSNR {p_alpha:.2f} dB < 40.0 dB"
    return CaseResult(6, "phase15_spec_flags_positive", backend, True, time.perf_counter() - t0, p_rgb, bias, m_abs, adopted, f"alphaPSNR={p_alpha:.1f}dB")


def run_case_7(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    spp = _scale_spp(16, quick, floor=8)
    cache_dir = case_dir / "spec_cache"
    min_psnr = float("inf")
    worst_bias = 0.0
    worst_max = 0.0
    max_adopted = 0

    for idx, submode in enumerate(("border_uncropped", "border_cropped", "multitile")):
        tag = f"c7_{submode}"
        warm_exr, adopted, _ = _run_bevel_with_warmup(
            case_dir, cache_dir, case_id=7, backend=backend, res=(320, 240), spp=spp, tag=tag,
            extra={"submode": submode},
            skip_warmup=(idx > 0),
        )
        bevel_img = load_exr_rgba(warm_exr, delete_after=True)
        stock_exr = _run_stock_ref(case_dir, case_id=7, backend=backend, res=(320, 240), spp=spp, tag=tag, extra={"submode": submode})
        stock_img = load_exr_rgba(stock_exr, delete_after=True)

        assert bevel_img.shape == stock_img.shape, f"{submode} shape mismatch {bevel_img.shape} vs {stock_img.shape}"
        assert_finite_nonblack(bevel_img, f"{tag}/bevel")
        assert_finite_nonblack(stock_img, f"{tag}/stock")

        if submode == "border_uncropped":
            assert bevel_img.shape == (240, 320, 4), f"Expected (240,320,4), got {bevel_img.shape}"
            # Verify exact 0 outside active border [0.25..0.75] x [0.20..0.80] with 2-px seam guard.
            x0, x1 = int(320 * 0.25), int(320 * 0.75)
            y0, y1 = int(240 * 0.20), int(240 * 0.80)
            outside = np.ones((240, 320), dtype=bool)
            outside[max(0, y0 - 2):min(240, y1 + 2), max(0, x0 - 2):min(320, x1 + 2)] = False
            outside_max = float(np.max(np.abs(bevel_img[outside])))
            assert outside_max == 0.0, f"Non-zero pixel outside uncropped border: max={outside_max:g}"
            b_roi = bevel_img[y0 + 1:y1 - 1, x0 + 1:x1 - 1]
            s_roi = stock_img[y0 + 1:y1 - 1, x0 + 1:x1 - 1]
            p = psnr_tonemapped(b_roi, s_roi)
            bias = mean_luma_diff_pct(b_roi, s_roi)
            m_abs = max_abs_diff(b_roi, s_roi)
        elif submode == "border_cropped":
            assert bevel_img.shape == (144, 160, 4), f"Expected cropped (144,160,4), got {bevel_img.shape}"
            p = psnr_tonemapped(bevel_img, stock_img)
            bias = mean_luma_diff_pct(bevel_img, stock_img)
            m_abs = max_abs_diff(bevel_img, stock_img)
        else:
            assert bevel_img.shape == (240, 320, 4), f"Expected multitile (240,320,4), got {bevel_img.shape}"
            p = psnr_tonemapped(bevel_img, stock_img)
            bias = mean_luma_diff_pct(bevel_img, stock_img)
            m_abs = max_abs_diff(bevel_img, stock_img)

        assert p >= 40.0, f"{submode}: PSNR {p:.2f} dB < 40.0 dB"
        min_psnr = min(min_psnr, p)
        if abs(bias) > abs(worst_bias):
            worst_bias = bias
        worst_max = max(worst_max, m_abs)
        max_adopted = max(max_adopted, adopted)

    return CaseResult(7, "border_and_multitile", backend, True, time.perf_counter() - t0, min_psnr, worst_bias, worst_max, max_adopted, "uncrop+crop+tile128")


def run_case_8(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    spp = _scale_spp(24, quick, floor=12)
    bake_res = 96 if quick else 128
    cache_dir = case_dir / "spec_cache"
    b_dir = case_dir / "bevel_bakes"
    s_dir = case_dir / "stock_bakes"

    rc_b, log_b = spawn_worker(
        case_dir / "bevel_bake_run",
        cache_dir,
        {"kind": "case8_bake", "tag": "c8_bevel", "backend": backend, "mode": "BEVEL", "spp": spp, "out_dir": str(b_dir), "extra": {"bake_res": bake_res}},
    )
    adopted, _ = _check_log_health(log_b, "c8/bevel", require_nvrtc_adopted=False)
    if rc_b != 0:
        raise AssertionError(f"[c8/bevel] Bake failed rc={rc_b}:\n{log_b[-3000:]}")

    rc_s, log_s = spawn_worker(
        case_dir / "stock_bake_run",
        case_dir / "stock_cache",
        {"kind": "case8_bake", "tag": "c8_stock", "backend": backend, "mode": "STOCK", "spp": spp, "out_dir": str(s_dir), "extra": {"bake_res": bake_res}},
    )
    _check_log_health(log_s, "c8/stock", require_nvrtc_adopted=False)
    if rc_s != 0:
        raise AssertionError(f"[c8/stock] Bake failed rc={rc_s}:\n{log_s[-3000:]}")

    min_psnr = float("inf")
    worst_max = 0.0
    for bake_type in ("COMBINED", "DIFFUSE", "NORMAL"):
        b_img = load_exr_rgba(b_dir / f"bake_{bake_type}.exr", delete_after=True)
        s_img = load_exr_rgba(s_dir / f"bake_{bake_type}.exr", delete_after=True)
        assert_finite_nonblack(b_img, f"c8/{bake_type}/bevel")
        assert_finite_nonblack(s_img, f"c8/{bake_type}/stock")
        p = psnr_linear(b_img[..., :3], s_img[..., :3], peak=1.0) if bake_type == "NORMAL" else psnr_tonemapped(b_img, s_img)
        m = max_abs_diff(b_img, s_img)
        assert p >= 36.0, f"Bake {bake_type}: PSNR {p:.2f} dB < 36.0 dB"
        min_psnr = min(min_psnr, p)
        worst_max = max(worst_max, m)
    return CaseResult(8, "baking_full_stack", backend, True, time.perf_counter() - t0, min_psnr, 0.0, worst_max, adopted, "COMBINED+DIFFUSE+NORMAL")


def run_case_9(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((128, 128), quick)
    spp = _scale_spp(16, quick, floor=8)
    cache_dir = case_dir / "spec_cache"
    # OSL skips NVRTC specialization cleanly (require_nvrtc=False).
    warm_exr, adopted, log_b = _run_bevel_with_warmup(
        case_dir, cache_dir, case_id=9, backend=backend, res=res, spp=spp, tag="c9",
        require_nvrtc=False, skip_warmup=True,
    )
    if backend == 'OPTIX':
        # Confirm NVRTC cleanly skipped OSL rather than attempting to adopt incompatible SVM slots.
        assert adopted == 0, f"OPTIX OSL unexpectedly adopted {adopted} SVM specialized slots:\n{log_b[-2000:]}"
    bevel_img = load_exr_rgba(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(case_dir, case_id=9, backend=backend, res=res, spp=spp, tag="c9")
    stock_img = load_exr_rgba(stock_exr, delete_after=True)

    assert_finite_nonblack(bevel_img, "c9/bevel")
    assert_finite_nonblack(stock_img, "c9/stock")
    p = psnr_tonemapped(bevel_img, stock_img)
    bias = mean_luma_diff_pct(bevel_img, stock_img)
    m_abs = max_abs_diff(bevel_img, stock_img)
    assert p >= 40.0, f"OSL PSNR {p:.2f} dB < 40.0 dB"
    return CaseResult(9, "osl_fallback_cpu_and_optix", backend, True, time.perf_counter() - t0, p, bias, m_abs, adopted, "OSL clean fallback")


def run_case_10(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = (384, 256)
    spp = _scale_spp(32, quick, floor=16)
    cache_dir = case_dir / "spec_cache"
    warm_exr, adopted, _ = _run_bevel_with_warmup(
        case_dir, cache_dir, case_id=10, backend=backend, res=res, spp=spp, tag="c10",
        extra={"smart_upscale": "QUALITY", "multilayer": True},
    )
    bevel_passes = read_multilayer_exr_passes(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(
        case_dir, case_id=10, backend=backend, res=res, spp=spp, tag="c10",
        extra={"smart_upscale": "OFF", "multilayer": True},
    )
    stock_passes = read_multilayer_exr_passes(stock_exr, delete_after=True)

    for pname in ("Combined", "Normal", "BevelUpscaleAOV"):
        assert pname in bevel_passes, f"Missing pass {pname!r}; got {sorted(bevel_passes.keys())}"
        arr = bevel_passes[pname]
        assert arr.shape[:2] == (256, 384), f"{pname} wrong shape {arr.shape[:2]} != (256, 384)"
        assert_finite_nonblack(arr, f"c10/{pname}")

    p = psnr_tonemapped(bevel_passes["Combined"], stock_passes["Combined"])
    bias = mean_luma_diff_pct(bevel_passes["Combined"], stock_passes["Combined"])
    m_abs = max_abs_diff(bevel_passes["Combined"], stock_passes["Combined"])
    assert p >= 26.0, f"Smart Upscale QUALITY PSNR {p:.2f} dB < 26.0 dB"
    return CaseResult(10, "smart_upscale_quality_adapt_oidn", backend, True, time.perf_counter() - t0, p, bias, m_abs, adopted, "384x256+Normal+AOV")


def run_case_11(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    spp = _scale_spp(24, quick, floor=12)
    cache_dir = case_dir / "spec_cache"
    modes = ("PERFORMANCE", "OPTIX_2X") if backend == 'OPTIX' else ("PERFORMANCE",)
    dims_list = ((384, 256), (385, 257))
    min_psnr = float("inf")
    worst_bias = 0.0
    worst_max = 0.0
    max_adopted = 0
    first = True

    for res in dims_list:
        stock_exr = _run_stock_ref(
            case_dir, case_id=11, backend=backend, res=res, spp=spp, tag=f"c11_ref_{res[0]}x{res[1]}",
            extra={"smart_upscale": "OFF"},
        )
        stock_img = load_exr_rgba(stock_exr, delete_after=True)
        assert stock_img.shape == (res[1], res[0], 4)

        for umode in modes:
            tag = f"c11_{umode.lower()}_{res[0]}x{res[1]}"
            warm_exr, adopted, _ = _run_bevel_with_warmup(
                case_dir, cache_dir, case_id=11, backend=backend, res=res, spp=spp, tag=tag,
                extra={"smart_upscale": umode, "sharpen": True},
                skip_warmup=(not first),
            )
            first = False
            img = load_exr_rgba(warm_exr, delete_after=True)
            assert img.shape == (res[1], res[0], 4), f"{tag}: expected {(res[1], res[0], 4)}, got {img.shape}"
            assert_finite_nonblack(img, tag)
            p = psnr_tonemapped(img, stock_img)
            bias = mean_luma_diff_pct(img, stock_img)
            m_abs = max_abs_diff(img, stock_img)
            assert p >= 22.0, f"{tag}: PSNR {p:.2f} dB < 22.0 dB"
            min_psnr = min(min_psnr, p)
            if abs(bias) > abs(worst_bias):
                worst_bias = bias
            worst_max = max(worst_max, m_abs)
            max_adopted = max(max_adopted, adopted)

    return CaseResult(11, "smart_upscale_perf_and_optix2x", backend, True, time.perf_counter() - t0, min_psnr, worst_bias, worst_max, max_adopted, f"{'+'.join(modes)} 384+385")


def run_case_12(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((192, 192), quick)
    spp = _scale_spp(96, quick, floor=48)
    cache_dir = case_dir / "spec_cache"
    warm_exr, adopted, _ = _run_bevel_with_warmup(case_dir, cache_dir, case_id=12, backend=backend, res=res, spp=spp, tag="c12")
    bevel_img = load_exr_rgba(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(case_dir, case_id=12, backend=backend, res=res, spp=spp, tag="c12")
    stock_img = load_exr_rgba(stock_exr, delete_after=True)

    assert_finite_nonblack(bevel_img, "c12/bevel")
    assert_finite_nonblack(stock_img, "c12/stock")
    p = psnr_tonemapped(bevel_img, stock_img)
    bias = mean_luma_diff_pct(bevel_img, stock_img)
    m_abs = max_abs_diff(bevel_img, stock_img)
    assert p >= 32.0, f"Adaptive+OIDN PSNR {p:.2f} dB < 32.0 dB"
    return CaseResult(12, "adaptive_oidn_gpu_cpu_parity", backend, True, time.perf_counter() - t0, p, bias, m_abs, adopted, f"AS0.015@{spp}spp+OIDN")


def _run_kitchen_sink(case_id: int, name: str, backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    base_res = (192, 144) if backend == 'CUDA' else (160, 120)
    base_spp = 32 if backend == 'CUDA' else 24
    res = _scale_res(base_res, quick)
    spp = _scale_spp(base_spp, quick, floor=12)
    cache_dir = case_dir / "spec_cache"
    warm_exr, adopted, _ = _run_bevel_with_warmup(case_dir, cache_dir, case_id=case_id, backend=backend, res=res, spp=spp, tag=f"c{case_id}")
    bevel_img = load_exr_rgba(warm_exr, delete_after=True)
    stock_exr = _run_stock_ref(case_dir, case_id=case_id, backend=backend, res=res, spp=spp, tag=f"c{case_id}")
    stock_img = load_exr_rgba(stock_exr, delete_after=True)

    assert_finite_nonblack(bevel_img, f"c{case_id}/bevel")
    assert_finite_nonblack(stock_img, f"c{case_id}/stock")
    p = psnr_tonemapped(bevel_img, stock_img)
    bias = mean_luma_diff_pct(bevel_img, stock_img)
    m_abs = max_abs_diff(bevel_img, stock_img)
    assert p >= 32.0, f"{name} PSNR {p:.2f} dB < 32.0 dB"
    return CaseResult(case_id, name, backend, True, time.perf_counter() - t0, p, bias, m_abs, adopted, f"kitchen-sink {res[0]}x{res[1]}")


def run_case_13(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    return _run_kitchen_sink(13, "pure_cuda_kitchen_sink", backend, case_dir, quick)


def run_case_14(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    return _run_kitchen_sink(14, "pure_cpu_kitchen_sink", backend, case_dir, quick)


def run_case_15(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((160, 120), quick)
    spp = _scale_spp(16, quick, floor=8)
    cache_dir = case_dir / "spec_cache"

    # Cold warm-up pass with exact Case 15 scene so all 5 persistent animation frames adopt & reuse warm cubins.
    cold_exr = case_dir / "c15_cold.exr"
    rc_c, log_c = spawn_worker(
        case_dir / "c15_cold_run",
        cache_dir,
        {
            "kind": "standard",
            "tag": "c15_cold",
            "case_id": 15,
            "backend": backend,
            "mode": "BEVEL",
            "res": list(res),
            "spp": 4,
            "out_path": str(cold_exr),
            "cold_warmup": True,
        },
    )
    _safe_unlink(cold_exr)
    _check_log_health(log_c, "c15/cold", require_nvrtc_adopted=False)
    if rc_c != 0:
        raise AssertionError(f"[c15/cold] Failed rc={rc_c}:\n{log_c[-3000:]}")

    out_dir = case_dir / "anim_frames"
    rc_a, log_a = spawn_worker(
        case_dir / "c15_anim_run",
        cache_dir,
        {
            "kind": "case15_anim",
            "tag": "c15_anim",
            "backend": backend,
            "mode": "BEVEL",
            "res": list(res),
            "spp": spp,
            "out_dir": str(out_dir),
        },
    )
    _check_log_health(log_a, "c15/anim_full", require_nvrtc_adopted=False)
    anim_log = log_a.split("RC_SEED_CHECK", 1)[0]
    adopted, nvrtc_unavail = _check_log_health(anim_log, "c15/anim_5frames", require_nvrtc_adopted=True)
    if rc_a != 0:
        raise AssertionError(f"[c15/anim] Failed rc={rc_a}:\n{log_a[-3000:]}")
    if not nvrtc_unavail and "RC_ANIM_FRAME 2" in anim_log:
        frames_2_to_5_log = anim_log.split("RC_ANIM_FRAME 2", 1)[1]
        assert "loaded NVRTC" not in frames_2_to_5_log, (
            f"Frames 2-5 unexpectedly reloaded NVRTC instead of reusing warm cache:\n{frames_2_to_5_log[-2000:]}"
        )

    frames: list[np.ndarray] = []
    for f in range(1, 6):
        img = load_exr_rgba(out_dir / f"frame_{f}.exr", delete_after=True)
        assert_finite_nonblack(img, f"c15/frame_{f}")
        frames.append(img)
    for f in range(4):
        delta = max_abs_diff(frames[f], frames[f + 1])
        assert delta > 1e-2, f"Consecutive frames {f + 1} and {f + 2} look identical (max_abs={delta:g})"

    # Verify bevel_animated_seed=True produced distinct RNG seeds on static scene.
    s_f1 = load_exr_rgba(out_dir / "seed_f1.exr", delete_after=True)
    s_f2 = load_exr_rgba(out_dir / "seed_f2.exr", delete_after=True)
    assert_finite_nonblack(s_f1, "c15/seed_f1")
    assert_finite_nonblack(s_f2, "c15/seed_f2")
    seed_delta = max_abs_diff(s_f1, s_f2)
    assert seed_delta > 1e-3, f"bevel_animated_seed=True produced identical static frames (max_abs={seed_delta:g})"

    return CaseResult(15, "anim_5frame_persistent_data", backend, True, time.perf_counter() - t0, None, None, seed_delta, adopted, f"5 frames+distinct seeds")


def run_case_16(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((128, 96), quick)
    spp = _scale_spp(16, quick, floor=8)
    cache_dir = case_dir / "spec_cache"

    # 1. Clean Stock-only reference process.
    ref_stock_exr = _run_stock_ref(case_dir, case_id=16, backend=backend, res=res, spp=spp, tag="c16_ref")
    ref_stock = load_exr_rgba(ref_stock_exr, delete_after=True)
    assert_finite_nonblack(ref_stock, "c16/ref_stock")

    # 2. Warm up GPU NVRTC cache so BEVEL steps adopt warm cubins inside the live toggle process.
    if backend in ('OPTIX', 'CUDA'):
        cold_exr = case_dir / "c16_cold.exr"
        rc_c, log_c = spawn_worker(
            case_dir / "c16_cold_run",
            cache_dir,
            {
                "kind": "standard",
                "tag": "c16_cold",
                "case_id": 16,
                "backend": backend,
                "mode": "BEVEL",
                "res": list(res),
                "spp": 4,
                "out_path": str(cold_exr),
                "cold_warmup": True,
            },
        )
        _safe_unlink(cold_exr)
        _check_log_health(log_c, "c16/cold", require_nvrtc_adopted=False)
        if rc_c != 0:
            raise AssertionError(f"[c16/cold] Failed rc={rc_c}:\n{log_c[-3000:]}")

    # 3. Single live process: BEVEL -> STOCK -> BEVEL -> STOCK.
    out_dir = case_dir / "toggle_out"
    rc_t, log_t = spawn_worker(
        case_dir / "c16_toggle_run",
        cache_dir,
        {
            "kind": "case16_live_toggle",
            "tag": "c16_toggle",
            "backend": backend,
            "mode": "BEVEL",
            "res": list(res),
            "spp": spp,
            "out_dir": str(out_dir),
        },
    )
    adopted, _ = _check_log_health(log_t, "c16/toggle", require_nvrtc_adopted=(backend in ('OPTIX', 'CUDA')))
    if rc_t != 0:
        raise AssertionError(f"[c16/toggle] Failed rc={rc_t}:\n{log_t[-3000:]}")

    b1 = load_exr_rgba(out_dir / "bevel_1.exr", delete_after=True)
    s1 = load_exr_rgba(out_dir / "stock_1.exr", delete_after=True)
    b2 = load_exr_rgba(out_dir / "bevel_2.exr", delete_after=True)
    s2 = load_exr_rgba(out_dir / "stock_2.exr", delete_after=True)
    for lbl, arr in (("bevel_1", b1), ("stock_1", s1), ("bevel_2", b2), ("stock_2", s2)):
        assert_finite_nonblack(arr, f"c16/{lbl}")

    d1 = max_abs_diff(s1, ref_stock)
    d2 = max_abs_diff(s2, ref_stock)
    d12 = max_abs_diff(s1, s2)
    worst_d = max(d1, d2)
    min_p = min(psnr_tonemapped(s1, ref_stock), psnr_tonemapped(s2, ref_stock))
    if backend == 'CPU':
        # Intra-process STOCK toggles must be 0-ULP bit-identical; cross-process Embree TBB BVH
        # builds can occasionally differ by a few ULPs (~1e-6), so bound cross-process diff to <= 1e-5.
        assert d12 == 0.0, f"CPU STOCK_1 vs STOCK_2 toggle not bit-identical: d12={d12:g}"
        assert worst_d <= 1e-5, f"CPU STOCK toggle drifted vs clean Stock: d1={d1:g}, d2={d2:g}"
    else:
        assert worst_d <= 1e-5, f"{backend} STOCK toggle drifted vs clean Stock: d1={d1:g}, d2={d2:g}"
    return CaseResult(16, "live_toggle_bevel_stock_isolation", backend, True, time.perf_counter() - t0, min_p, 0.0, worst_d, adopted, f"S1={d1:.1e} S2={d2:.1e}")


def run_case_17(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((128, 96), quick)
    spp = _scale_spp(16, quick, floor=8)
    cache_dir = case_dir / "spec_cache"

    if backend in ('OPTIX', 'CUDA'):
        cold_exr = case_dir / "c17_cold.exr"
        rc_c, log_c = spawn_worker(
            case_dir / "c17_cold_run",
            cache_dir,
            {
                "kind": "standard",
                "tag": "c17_cold",
                "case_id": 17,
                "backend": backend,
                "mode": "BEVEL",
                "res": list(res),
                "spp": 4,
                "out_path": str(cold_exr),
                "cold_warmup": True,
            },
        )
        _safe_unlink(cold_exr)
        _check_log_health(log_c, "c17/cold", require_nvrtc_adopted=False)
        if rc_c != 0:
            raise AssertionError(f"[c17/cold] Failed rc={rc_c}:\n{log_c[-3000:]}")

    out_dir = case_dir / "lookdev_out"
    rc_l, log_l = spawn_worker(
        case_dir / "c17_lookdev_run",
        cache_dir,
        {
            "kind": "case17_lookdev",
            "tag": "c17_lookdev",
            "backend": backend,
            "mode": "BEVEL",
            "res": list(res),
            "spp": spp,
            "out_dir": str(out_dir),
        },
    )
    adopted, _ = _check_log_health(
        log_l,
        "c17/lookdev",
        require_nvrtc_adopted=(backend in ('OPTIX', 'CUDA')),
    )
    if rc_l != 0:
        raise AssertionError(f"[c17/lookdev] Failed rc={rc_l}:\n{log_l[-3000:]}")

    base_img = load_exr_rgba(out_dir / "f12_base.exr", delete_after=True)
    assert_finite_nonblack(base_img, "c17/base")
    min_psnr = float("inf")
    worst_max = 0.0
    for ov in ("clay", "clay_preserve_glass", "clay_wireframe"):
        img = load_exr_rgba(out_dir / f"f12_{ov}.exr", delete_after=True)
        assert_finite_nonblack(img, f"c17/{ov}")
        m = max_abs_diff(img, base_img)
        p = psnr_tonemapped(img, base_img)
        if backend == 'CPU':
            assert m == 0.0, f"CPU F12 leaked {ov}: max_abs={m:g}"
        else:
            assert m == 0.0 or p >= 70.0, f"{backend} F12 leaked {ov}: PSNR={p:.2f} dB, max_abs={m:g}"
        min_psnr = min(min_psnr, p)
        worst_max = max(worst_max, m)
    return CaseResult(17, "lookdev_clay", backend, True, time.perf_counter() - t0, min_psnr, 0.0, worst_max, adopted, "F12 ignores clay")


def run_case_18(backend: str, case_dir: Path, quick: bool) -> CaseResult:
    t0 = time.perf_counter()
    res = _scale_res((160, 120), quick)
    spp = _scale_spp(24, quick, floor=12)
    cache_dir = case_dir / "spec_cache"

    # 1. Warm up GPU NVRTC cache on the exact Case 18 opt-in Craft suite scene.
    if backend in ('OPTIX', 'CUDA'):
        cold_exr = case_dir / "c18_cold.exr"
        rc_c, log_c = spawn_worker(
            case_dir / "c18_cold_run",
            cache_dir,
            {
                "kind": "standard",
                "tag": "c18_cold",
                "case_id": 18,
                "backend": backend,
                "mode": "BEVEL",
                "res": list(res),
                "spp": 4,
                "out_path": str(cold_exr),
                "cold_warmup": True,
                "extra": {"enable_opt_ins": True},
            },
        )
        _safe_unlink(cold_exr)
        _check_log_health(log_c, "c18/cold", require_nvrtc_adopted=False)
        if rc_c != 0:
            raise AssertionError(f"[c18/cold] Failed rc={rc_c}:\n{log_c[-3000:]}")

    # 2. Single process: render all opt-in Craft switches ON in BEVEL mode, then immediately toggle STOCK.
    out_dir = case_dir / "craft_out"
    rc_k, log_k = spawn_worker(
        case_dir / "c18_craft_run",
        cache_dir,
        {
            "kind": "case18_craft_and_toggle",
            "tag": "c18_craft",
            "backend": backend,
            "mode": "BEVEL",
            "res": list(res),
            "spp": spp,
            "out_dir": str(out_dir),
        },
    )
    adopted, _ = _check_log_health(log_k, "c18/craft", require_nvrtc_adopted=(backend in ('OPTIX', 'CUDA')))
    if rc_k != 0:
        raise AssertionError(f"[c18/craft] Failed rc={rc_k}:\n{log_k[-3000:]}")

    bevel_img = load_exr_rgba(out_dir / "craft_bevel.exr", delete_after=True)
    stock_after_craft = load_exr_rgba(out_dir / "stock_after_craft.exr", delete_after=True)
    assert_finite_nonblack(bevel_img, "c18/craft_bevel")
    assert_finite_nonblack(stock_after_craft, "c18/stock_after_craft")
    mean_luma = float(np.mean(luma709(bevel_img)))
    assert mean_luma > 0.02, f"Craft combo mean luma too low: {mean_luma:.5f}"

    # 3. Clean Stock-only reference with all opt-in Craft switches OFF.
    stock_clean_exr = _run_stock_ref(
        case_dir, case_id=18, backend=backend, res=res, spp=spp, tag="c18_stock_clean",
        extra={"enable_opt_ins": False},
    )
    stock_clean = load_exr_rgba(stock_clean_exr, delete_after=True)
    assert_finite_nonblack(stock_clean, "c18/stock_clean")

    m_abs = max_abs_diff(stock_after_craft, stock_clean)
    p = psnr_tonemapped(stock_after_craft, stock_clean)
    if backend == 'CPU':
        assert m_abs == 0.0, f"CPU STOCK toggle did not restore exact Stock output: max_abs={m_abs:g}"
    else:
        assert m_abs <= 1e-6 or p >= 70.0, (
            f"{backend} STOCK toggle did not restore Stock output: PSNR={p:.2f} dB max_abs={m_abs:g}"
        )

    return CaseResult(18, "opt_in_craft_suite_combo", backend, True, time.perf_counter() - t0, p, 0.0, m_abs, adopted, f"luma={mean_luma:.3f} stock_iso")


# ------------------------------------------------------------------------------
# Case registry, CLI parsing, live table reporting, and main entrypoint
# ------------------------------------------------------------------------------

@dataclass(frozen=True)
class CaseSpec:
    case_id: int
    name: str
    backends: tuple[str, ...]
    runner: Callable[[str, Path, bool], CaseResult]


ALL_CASES: tuple[CaseSpec, ...] = (
    CaseSpec(1, "sss_all_methods_instanced", ("OPTIX", "CUDA", "CPU"), run_case_1),
    CaseSpec(2, "sss_inside_volumes", ("OPTIX", "CUDA"), run_case_2),
    CaseSpec(3, "motion_blur_deform_cam_hair_pc", ("OPTIX", "CUDA"), run_case_3),
    CaseSpec(4, "volumes_het_hom_glass_cutout", ("OPTIX", "CUDA", "CPU"), run_case_4),
    CaseSpec(5, "passes_crypto_aov_lightgroups_sc", ("OPTIX", "CUDA", "CPU"), run_case_5),
    CaseSpec(6, "phase15_spec_flags_positive", ("OPTIX", "CUDA"), run_case_6),
    CaseSpec(7, "border_and_multitile", ("OPTIX", "CUDA", "CPU"), run_case_7),
    CaseSpec(8, "baking_full_stack", ("OPTIX", "CUDA", "CPU"), run_case_8),
    CaseSpec(9, "osl_fallback_cpu_and_optix", ("OPTIX", "CPU"), run_case_9),
    CaseSpec(10, "smart_upscale_quality_adapt_oidn", ("OPTIX", "CUDA", "CPU"), run_case_10),
    CaseSpec(11, "smart_upscale_perf_and_optix2x", ("OPTIX", "CUDA", "CPU"), run_case_11),
    CaseSpec(12, "adaptive_oidn_gpu_cpu_parity", ("OPTIX", "CUDA", "CPU"), run_case_12),
    CaseSpec(13, "pure_cuda_kitchen_sink", ("CUDA",), run_case_13),
    CaseSpec(14, "pure_cpu_kitchen_sink", ("CPU",), run_case_14),
    CaseSpec(15, "anim_5frame_persistent_data", ("OPTIX", "CUDA"), run_case_15),
    CaseSpec(16, "live_toggle_bevel_stock_isolation", ("OPTIX", "CUDA", "CPU"), run_case_16),
    CaseSpec(17, "lookdev_clay", ("OPTIX", "CUDA", "CPU"), run_case_17),
    CaseSpec(18, "opt_in_craft_suite_combo", ("OPTIX", "CUDA", "CPU"), run_case_18),
)


def _parse_case_selection(spec: str) -> list[CaseSpec]:
    s = spec.strip().lower()
    if s in ("", "all"):
        return list(ALL_CASES)
    by_id = {c.case_id: c for c in ALL_CASES}
    by_name = {c.name.lower(): c for c in ALL_CASES}
    chosen_ids: list[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok and all(p.isdigit() for p in tok.split("-", 1)):
            lo, hi = (int(p) for p in tok.split("-", 1))
            for cid in range(lo, hi + 1):
                if cid not in by_id:
                    raise ValueError(f"Unknown case id in range: {cid}")
                if cid not in chosen_ids:
                    chosen_ids.append(cid)
        elif tok.isdigit():
            cid = int(tok)
            if cid not in by_id:
                raise ValueError(f"Unknown case id: {cid}")
            if cid not in chosen_ids:
                chosen_ids.append(cid)
        elif tok in by_name:
            cid = by_name[tok].case_id
            if cid not in chosen_ids:
                chosen_ids.append(cid)
        else:
            raise ValueError(f"Unknown case selector: {tok!r}")
    return [by_id[cid] for cid in chosen_ids]


def _fmt_psnr(val: float | None) -> str:
    if val is None:
        return "   -   "
    if math.isinf(val):
        return "  inf  "
    return f"{val:6.2f} "


def _fmt_bias(val: float | None) -> str:
    if val is None:
        return "    -   "
    return f"{val:+6.2f}%"


def _fmt_nvrtc(val: int | None, backend: str) -> str:
    if backend == 'CPU' or val is None:
        return "  -  "
    return f"{val:3d}  "


def _print_header() -> None:
    hdr = f"{'ID':>2}  {'Case':<34}  {'Dev':<5}  {'Status':<6}  {'Time':>6}  {'PSNRdB':>7}  {'Bias%':>7}  {'NVRTC':>5}  Details"
    print("=" * len(hdr), flush=True)
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)


def _print_row(r: CaseResult) -> None:
    status = "PASS" if r.passed else "FAIL"
    info = r.details if r.passed else r.error.splitlines()[0][:80]
    print(
        f"{r.case_id:2d}  {r.name:<34}  {r.backend:<5}  {status:<6}  "
        f"{r.elapsed_s:5.1f}s  {_fmt_psnr(r.psnr_db)}  {_fmt_bias(r.bias_pct)}  "
        f"{_fmt_nvrtc(r.nvrtc_adopted, r.backend)}  {info}",
        flush=True,
    )


def _json_safe(val: Any) -> Any:
    if isinstance(val, float):
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        if math.isnan(val):
            return "nan"
    return val


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv if argv is None else argv
    script_args = raw[raw.index("--") + 1:] if "--" in raw else []

    parser = argparse.ArgumentParser(description="Bevel V1.0 RC 18-Case Automated Torture Matrix")
    parser.add_argument("--devices", default="OPTIX,CUDA,CPU", help="Comma-separated devices (default: OPTIX,CUDA,CPU)")
    parser.add_argument("--cases", default="all", help="all or comma-separated case numbers/ranges/names (e.g. 1,4,7)")
    parser.add_argument("--quick", action="store_true", help="Reduced SPP/res smoke run")
    parser.add_argument("--report-json", default=None, help="Optional JSON report output path")
    parser.add_argument("--_worker-job", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(script_args)

    if args._worker_job is not None:
        job = json.loads(Path(args._worker_job).read_text(encoding="utf-8"))
        return _run_worker_job(job)

    requested_devs = [d.strip().upper() for d in args.devices.split(",") if d.strip()]
    selected_cases = _parse_case_selection(args.cases)
    avail_devs = probe_available_devices(requested_devs)
    if not avail_devs:
        print(f"ERROR: None of requested devices {requested_devs} are available.", file=sys.stderr, flush=True)
        return 1

    print(
        f"\n[BEVEL V1.0 RC TORTURE] binary={bpy.app.binary_path} "
        f"devices={','.join(avail_devs)} cases={len(selected_cases)} quick={args.quick}",
        flush=True,
    )
    _print_header()

    results: list[CaseResult] = []
    t_suite = time.perf_counter()
    tmp_root = Path(tempfile.mkdtemp(prefix="bevel_v1_rc_torture_"))
    try:
        for spec in selected_cases:
            targets = [d for d in avail_devs if d in spec.backends]
            for backend in targets:
                case_dir = tmp_root / f"c{spec.case_id:02d}_{backend.lower()}"
                case_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                try:
                    res = spec.runner(backend, case_dir, args.quick)
                except Exception as exc:
                    tb = traceback.format_exc()
                    res = CaseResult(
                        case_id=spec.case_id,
                        name=spec.name,
                        backend=backend,
                        passed=False,
                        elapsed_s=time.perf_counter() - t0,
                        error=f"{exc}\n{tb[-1200:]}",
                    )
                finally:
                    # Immediately wipe per-case temp EXRs/cubins so disk usage stays < 50 MB.
                    _safe_rmtree(case_dir)
                results.append(res)
                _print_row(res)
    finally:
        _safe_rmtree(tmp_root)

    total_s = time.perf_counter() - t_suite
    passed_n = sum(1 for r in results if r.passed)
    failed_n = len(results) - passed_n
    print("=" * 105, flush=True)
    print(
        f"BEVEL V1.0 RC TORTURE SUMMARY: {passed_n}/{len(results)} PASSED, "
        f"{failed_n} FAILED ({total_s:.1f}s)",
        flush=True,
    )
    if failed_n:
        print("\n--- FAILURE DETAILS ---", flush=True)
        for r in results:
            if not r.passed:
                print(f"[FAIL] Case {r.case_id:02d} {r.name} ({r.backend}):\n{r.error}\n", flush=True)

    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "binary": bpy.app.binary_path,
            "devices_requested": requested_devs,
            "devices_available": avail_devs,
            "quick": bool(args.quick),
            "passed": (failed_n == 0 and len(results) > 0),
            "passed_count": passed_n,
            "failed_count": failed_n,
            "total_elapsed_s": round(total_s, 3),
            "results": [
                {k: _json_safe(v) for k, v in asdict(r).items()}
                for r in results
            ],
        }
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {report_path}", flush=True)

    return 0 if (failed_n == 0 and len(results) > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
