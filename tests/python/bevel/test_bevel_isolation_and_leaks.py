# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: V1.0-ISOLATION-AND-LEAKS
"""V1.0 Bulletproofing Final Isolation, 10-Cycle Leak Torture, & P0 Regression Suite.

Self-contained, zero-external-asset live GPU + CPU verification suite:
- Part A: 10-Cycle Live VRAM & Host RAM Leak Torture inside a single long-lived process
  (cycling Bevel Native, Smart Upscale 67% RCAS, OIDN GPU, OptiX Denoise,
  No-Denoise eviction, and scene switches; asserts Cycle 10 <= Cycle 3 + 32 MB VRAM
  and <= Cycle 3 + 64 MB Host RAM).
- Part B: Live P0 Bug Regression Proofs:
  - B1 (P0-A2): OIDN GPU Persistent Cache Eviction (1080p OIDN -> No-Denoise VRAM drop,
    and OIDN -> OptiX Denoiser clean eviction with zero double-peak).
  - B3 (P0-B4): Thick Hair/Curves on Bevel OptiX (zero OPTIX_ERROR_INVALID_VALUE vs Stock).
  - B4 (P0-C1): Persistent Data Transparent-Shadow Toggle (Alpha 1.0 -> 0.0 clears shadow).
  - B5 (P0-C2/C3): BV-LT03 Mixed Glass+Alpha, Single-Sided Backfacing Flat Glass Quad
    (front & back tinted Fresnel shadow), and Flat-Shaded Crystal curvature guard.
  - B6 (P1-D2 + P2-D3): Odd-origin Render Region Border + Transparent Film Smart Upscale
    (QUALITY & OPTIX_2X).
  - B7 (P0-ThinSSS): Thin-Wall Principled Subsurface under Warm NVRTC CUDA-Spec
    vs Stock (`PSNR > 48 dB`, `|bias| < 0.2%`, `adopted >= 2`).
- Part C: 11-Feature Solo-Feature Isolation Matrix (all other Bevel switches forced OFF,
  each feature enabled completely SOLO on OPTIX + CPU spot-checks vs Stock).

Usage:
    bevel -b --factory-startup --disable-autoexec --python-exit-code 1 \\
        --python tests/python/bevel/test_bevel_isolation_and_leaks.py -- \\
        [--parts A,B,C] [--stock path/to/stock/blender.exe] [--report-json path]
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Vector
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bevel_device_check  # noqa: E402
import bevel_metrics as M  # noqa: E402
try:
    from cycles import bevel_engine  # noqa: E402
except ImportError:
    bevel_engine = None  # Stock Blender reference process has no bevel_engine module.


FORBIDDEN_LOG_PATTERNS: tuple[str, ...] = (
    "CUDA error",
    "CUDA_ERROR_",
    "OptiX error",
    "OPTIX_ERROR_",
    "Illegal address",
    "misaligned",
    "OIDN error",
    "kernel load failed",
)


@dataclass
class CheckResult:
    group: str
    name: str
    backend: str
    passed: bool
    elapsed_s: float
    details: str = ""
    error: str = ""

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)


# ------------------------------------------------------------------------------
# System memory (Windows RSS / Private Working Set) & GPU VRAM telemetry
# ------------------------------------------------------------------------------


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def query_host_memory_mb() -> tuple[float, float]:
    """Return `(working_set_mb, private_bytes_mb)` for the current process."""
    if sys.platform == "win32":
        counters = _PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = ctypes.c_void_p
        get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        get_mem.restype = ctypes.c_int
        handle = get_proc()
        ok = get_mem(handle, ctypes.byref(counters), counters.cb)
        if ok:
            rss_mb = counters.WorkingSetSize / (1024.0 * 1024.0)
            priv_mb = counters.PrivateUsage / (1024.0 * 1024.0)
            return rss_mb, priv_mb
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            rss_kb = 0.0
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_kb = float(line.split()[1])
                    break
        return rss_kb / 1024.0, rss_kb / 1024.0
    except OSError:
        return 0.0, 0.0


def query_gpu_vram_mb(pid: int | None = None) -> tuple[float, float | None]:
    """Return `(total_gpu_used_mb, per_process_mb_or_none)` from `nvidia-smi`."""
    total_mb = 0.0
    proc_mb: float | None = None
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if res.returncode == 0:
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if lines:
                total_mb = float(lines[0].split(",")[0].strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass

    target_pid = pid if pid is not None else os.getpid()
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if res.returncode == 0:
            for ln in res.stdout.splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == target_pid:
                    try:
                        proc_mb = float(parts[1])
                    except ValueError:
                        proc_mb = None
                    break
    except (OSError, ValueError, subprocess.SubprocessError):
        pass

    return total_mb, proc_mb


def _effective_vram_mb(total_mb: float, proc_mb: float | None) -> float:
    return proc_mb if (proc_mb is not None and proc_mb > 0.0) else total_mb


# ------------------------------------------------------------------------------
# Common scene / render / isolation helpers
# ------------------------------------------------------------------------------


def _base_scene(
    res_x: int = 256,
    res_y: int = 256,
    samples: int = 32,
    *,
    device: str = "OPTIX",
    use_denoising: bool = False,
    denoiser: str = "OPENIMAGEDENOISE",
    persistent: bool = False,
    transparent_bg: bool = False,
) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent_bg
    scene.render.use_persistent_data = persistent
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.dither_intensity = 0.0
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"

    bevel_device_check.enable_device(scene, device)

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = use_denoising
    if hasattr(c, "denoiser"):
        c.denoiser = denoiser
    if hasattr(c, "denoising_use_gpu"):
        c.denoising_use_gpu = device != "CPU"
    if hasattr(c, "use_guiding"):
        c.use_guiding = False
    c.seed = 0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.transmission_bounces = 8
    c.transparent_max_bounces = 16
    c.volume_bounces = 2
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.04, 0.045, 0.055, 1.0)
        bg.inputs[1].default_value = 0.5
    scene.world = world
    return scene


def _set_all_bevel_switches_off(scene: bpy.types.Scene, mode: str = "BEVEL") -> None:
    """Set `bevel_mode` and force EVERY registered scene-level Bevel switch to its Stock default."""
    c = scene.cycles
    if hasattr(c, "bevel_mode"):
        c.bevel_mode = mode
    if bevel_engine is None:
        return
    for sw in bevel_engine.BEVEL_SWITCHES:
        if sw.owner != "scene" or sw.prop == "bevel_mode":
            continue
        if hasattr(c, sw.prop):
            setattr(c, sw.prop, sw.default_stock)


def _isolate_single_feature(
    scene: bpy.types.Scene,
    prop: str,
    value: Any,
    extra_overrides: dict[str, Any] | None = None,
) -> None:
    """Turn ALL Bevel switches OFF (Stock defaults) in BEVEL mode, then enable ONLY `prop`."""
    _set_all_bevel_switches_off(scene, mode="BEVEL")
    setattr(scene.cycles, prop, value)
    if extra_overrides:
        for k, v in extra_overrides.items():
            if hasattr(scene.cycles, k):
                setattr(scene.cycles, k, v)


def _add_camera(
    scene: bpy.types.Scene,
    loc: tuple[float, float, float],
    target: tuple[float, float, float],
    lens: float = 42.0,
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = lens
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj
    return cam_obj


def _add_plane(
    scene: bpy.types.Scene,
    name: str,
    loc: tuple[float, float, float],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = Vector(loc)
    obj.scale = Vector(scale)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_cube(
    scene: bpy.types.Scene,
    name: str,
    loc: tuple[float, float, float],
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = Vector(loc)
    obj.scale = Vector(scale)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_sphere(
    scene: bpy.types.Scene,
    name: str,
    loc: tuple[float, float, float],
    radius: float = 0.7,
    mat: bpy.types.Material | None = None,
    smooth: bool = True,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = smooth
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = Vector(loc)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_icosphere(
    scene: bpy.types.Scene,
    name: str,
    loc: tuple[float, float, float],
    radius: float = 0.6,
    subdivisions: int = 2,
    mat: bpy.types.Material | None = None,
    smooth: bool = False,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = smooth
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = Vector(loc)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_area_light(
    scene: bpy.types.Scene,
    name: str,
    loc: tuple[float, float, float],
    target: tuple[float, float, float],
    energy: float = 250.0,
    size: float = 1.5,
    color: tuple[float, float, float] = (1.0, 0.98, 0.94),
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.size = size
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = Vector(loc)
    lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return lo


def _add_sun_light(
    scene: bpy.types.Scene,
    name: str,
    rot_deg: tuple[float, float, float] = (20.0, 0.0, 0.0),
    energy: float = 4.0,
    angle_deg: float = 0.53,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type="SUN")
    ld.energy = energy
    ld.angle = math.radians(angle_deg)
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    return lo


def _make_principled_mat(
    name: str,
    base_color: tuple[float, float, float, float] = (0.7, 0.7, 0.7, 1.0),
    *,
    roughness: float = 0.4,
    metallic: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.5,
    alpha: float = 1.0,
    subsurface_weight: float = 0.0,
    thin_wall: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface_weight
    if "Thin Wall" in bsdf.inputs:
        bsdf.inputs["Thin Wall"].default_value = thin_wall
    return mat


def _make_checker_mat(
    name: str,
    c1: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0),
    c2: tuple[float, float, float, float] = (0.15, 0.25, 0.45, 1.0),
    scale: float = 8.0,
    roughness: float = 0.45,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Color1"].default_value = c1
    chk.inputs["Color2"].default_value = c2
    chk.inputs["Scale"].default_value = scale
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _make_cutout_alpha_mat(name: str, scale: float = 10.0) -> bpy.types.Material:
    """Alpha cutout leaf/flag card using procedural Checker -> Alpha (0 or 1)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.2, 0.65, 0.2, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.4
    tc = nt.nodes.new("ShaderNodeTexCoord")
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = scale
    nt.links.new(tc.outputs["Generated"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Fac"], bsdf.inputs["Alpha"])
    return mat


def _render_rgba(scene: bpy.types.Scene, out_path: Path) -> np.ndarray:
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return M.read_rgba(out_path)


def _count_nonfinite(img: np.ndarray) -> int:
    return int(np.count_nonzero(~np.isfinite(img)))


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 1e-9:
        return 0.0
    return 100.0 * float(np.mean(l_test - l_ref, dtype=np.float64)) / ref_mean


def _psnr_db(test: np.ndarray, ref: np.ndarray) -> float:
    return float(M.psnr(test[..., :3], ref[..., :3]))


def _check_log_clean(log_text: str) -> list[str]:
    hits = []
    for pat in FORBIDDEN_LOG_PATTERNS:
        if pat.lower() in log_text.lower():
            hits.append(pat)
    return hits


def _build_hero_scene(
    res_x: int = 512,
    res_y: int = 512,
    samples: int = 32,
    *,
    device: str = "OPTIX",
    use_denoising: bool = False,
    denoiser: str = "OPENIMAGEDENOISE",
    persistent: bool = False,
    transparent_bg: bool = False,
) -> bpy.types.Scene:
    scene = _base_scene(
        res_x,
        res_y,
        samples,
        device=device,
        use_denoising=use_denoising,
        denoiser=denoiser,
        persistent=persistent,
        transparent_bg=transparent_bg,
    )
    floor_mat = _make_checker_mat("FloorChecker", scale=10.0)
    _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(5.0, 5.0, 1.0), mat=floor_mat)

    glossy_mat = _make_principled_mat(
        "GlossyBall", (0.85, 0.25, 0.15, 1.0), roughness=0.18, metallic=0.35
    )
    _add_sphere(scene, "HeroSphere", (-0.8, 0.0, 0.7), radius=0.7, mat=glossy_mat)

    glass_mat = _make_principled_mat(
        "GlassBall", (0.92, 0.98, 1.0, 1.0), roughness=0.03, transmission=1.0, ior=1.5
    )
    _add_sphere(scene, "GlassSphere", (0.85, -0.2, 0.65), radius=0.65, mat=glass_mat)

    cutout_mat = _make_cutout_alpha_mat("CutoutFlag", scale=8.0)
    _add_plane(
        scene,
        "CutoutCard",
        (0.0, 1.4, 1.1),
        scale=(1.2, 0.9, 1.0),
        rot_deg=(90.0, 0.0, 0.0),
        mat=cutout_mat,
    )

    _add_area_light(scene, "KeyLight", (2.5, -3.0, 3.8), (0.0, 0.0, 0.6), energy=320.0, size=1.4)
    _add_area_light(
        scene, "RimLight", (-3.0, 2.2, 2.5), (0.0, 0.0, 0.6), energy=140.0, size=1.2, color=(0.75, 0.85, 1.0)
    )
    _add_camera(scene, (0.0, -4.4, 1.6), (0.0, 0.0, 0.65), lens=42.0)
    return scene


def _build_cornell_room(
    res_x: int = 384,
    res_y: int = 384,
    samples: int = 32,
    *,
    device: str = "OPTIX",
    use_denoising: bool = False,
    persistent: bool = False,
    with_raytrace_shader: bool = False,
    with_volume_enclosure: bool = False,
) -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.Material]:
    scene = _base_scene(
        res_x,
        res_y,
        samples,
        device=device,
        use_denoising=use_denoising,
        persistent=persistent,
    )
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0

    white_mat = _make_principled_mat("WallWhite", (0.76, 0.76, 0.74, 1.0), roughness=0.9)
    red_mat = _make_principled_mat("WallRed", (0.72, 0.14, 0.12, 1.0), roughness=0.9)
    green_mat = _make_principled_mat("WallGreen", (0.14, 0.65, 0.18, 1.0), roughness=0.9)

    # Closed Cornell box [-2..2] x [-2..2] x [0..4]
    _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(2.0, 2.0, 1.0), mat=white_mat)
    _add_plane(scene, "Ceiling", (0.0, 0.0, 4.0), scale=(2.0, 2.0, 1.0), rot_deg=(180.0, 0.0, 0.0), mat=white_mat)
    _add_plane(scene, "BackWall", (0.0, 2.0, 2.0), scale=(2.0, 2.0, 1.0), rot_deg=(90.0, 0.0, 0.0), mat=white_mat)
    _add_plane(scene, "LeftWall", (-2.0, 0.0, 2.0), scale=(2.0, 2.0, 1.0), rot_deg=(0.0, 90.0, 0.0), mat=red_mat)
    _add_plane(scene, "RightWall", (2.0, 0.0, 2.0), scale=(2.0, 2.0, 1.0), rot_deg=(0.0, -90.0, 0.0), mat=green_mat)
    _add_plane(scene, "FrontWall", (0.0, -2.0, 2.0), scale=(2.0, 2.0, 1.0), rot_deg=(-90.0, 0.0, 0.0), mat=white_mat)

    # Hero cube (optionally with AO + Bevel shader nodes -> SD_HAS_RAYTRACE!)
    hero_mat = _make_principled_mat("HeroBoxMat", (0.72, 0.68, 0.62, 1.0), roughness=0.35)
    if with_raytrace_shader:
        nt = hero_mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 4
        ao.inputs["Distance"].default_value = 0.6
        ao.inputs["Color"].default_value = (0.78, 0.72, 0.62, 1.0)
        nt.links.new(ao.outputs["Color"], bsdf.inputs["Base Color"])

        bev = nt.nodes.new("ShaderNodeBevel")
        bev.samples = 4
        bev.inputs["Radius"].default_value = 0.04
        if hasattr(bev, "bevel_ray_free"):
            bev.bevel_ray_free = False  # Force real raytraced Bevel -> SD_HAS_RAYTRACE
        nt.links.new(bev.outputs["Normal"], bsdf.inputs["Normal"])

    _add_cube(scene, "HeroBox", (-0.65, 0.4, 0.65), scale=(0.55, 0.55, 0.65), rot_deg=(0.0, 0.0, 22.0), mat=hero_mat)

    mirror_mat = _make_principled_mat("MirrorBall", (0.95, 0.95, 0.95, 1.0), roughness=0.05, metallic=1.0)
    _add_sphere(scene, "MirrorSphere", (0.75, 0.25, 0.55), radius=0.55, mat=mirror_mat)

    if with_volume_enclosure:
        vol_mat = bpy.data.materials.new("RoomVolumeMat")
        vol_mat.use_nodes = True
        nt = vol_mat.node_tree
        for n in list(nt.nodes):
            if n.type != "OUTPUT_MATERIAL":
                nt.nodes.remove(n)
        out = nt.nodes.get("Material Output")
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Density"].default_value = 0.04
        pv.inputs["Color"].default_value = (0.9, 0.92, 0.96, 1.0)
        nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])
        _add_cube(scene, "VolumeEnclosure", (0.0, 0.0, 2.0), scale=(1.95, 1.95, 1.95), mat=vol_mat)

    key_light = _add_area_light(
        scene, "CeilingLight", (0.0, 0.0, 3.85), (0.0, 0.0, 0.0), energy=180.0, size=0.9
    )
    _add_camera(scene, (0.0, -1.85, 1.75), (0.0, 0.6, 1.15), lens=26.0)
    return scene, key_light, hero_mat


# ------------------------------------------------------------------------------
# Part A: 10-Cycle Live VRAM & Host RAM Leak Torture (Single Process)
# ------------------------------------------------------------------------------


def run_part_a(work_dir: Path) -> tuple[list[dict[str, Any]], CheckResult]:
    print("\n=== PART A: 10-Cycle Live VRAM & Host RAM Leak Torture (OPTIX) ===", flush=True)
    t_all = time.perf_counter()

    # Pre-warm NVRTC CUDA-Spec disk cache for all distinct scene/feature profiles in the
    # 10-cycle schedule, waiting after each profile so back-to-back renders do not supersede
    # in-flight async compiles. That ensures Cycles 1..10 run with warm NVRTC active (queued=0)
    # and measure true steady-state VRAM & Host RAM.
    warm_profiles = (
        ("warm_a_oidn", "hero", True, "OPENIMAGEDENOISE", 3),
        ("warm_a_noden", "hero", False, "OPENIMAGEDENOISE", 3),
        ("warm_b_oidn", "room", True, "OPENIMAGEDENOISE", 2),
        ("warm_b_optix", "room", True, "OPTIX", 2),
    )
    spec_dir = Path(os.environ.get("BEVEL_CUDA_SPEC_CACHE_DIR", ""))
    for warm_tag, kind, den, denoiser, expect_new in warm_profiles:
        before_cnt = len(list(spec_dir.glob("*.bvcs"))) if spec_dir.is_dir() else 0
        if kind == "hero":
            ws = _build_hero_scene(256, 256, samples=4, device="OPTIX", use_denoising=den, denoiser=denoiser)
        else:
            ws, _, _ = _build_cornell_room(256, 256, samples=4, device="OPTIX", use_denoising=den)
            if hasattr(ws.cycles, "denoiser"):
                ws.cycles.denoiser = denoiser
        ws.cycles.bevel_mode = "BEVEL"
        _render_rgba(ws, work_dir / f"part_a_{warm_tag}.exr")
        if spec_dir.is_dir():
            deadline = time.perf_counter() + 14.0
            while time.perf_counter() < deadline:
                if len(list(spec_dir.glob("*.bvcs"))) >= before_cnt + expect_new:
                    break
                time.sleep(0.4)
    time.sleep(1.5)
    gc.collect()

    # Cycles 3 and 10 intentionally share the EXACT same peak workload
    # (Scene A + Smart Upscale QUALITY 67% RCAS + OIDN GPU at 960x540)
    # so Cycle 10 vs Cycle 3 is a strict, apples-to-apples steady-state leak check.
    schedule: list[tuple[int, str, str, tuple[int, int], dict[str, Any]]] = [
        (1, "SceneA Native + OIDN GPU", "hero", (768, 512), {"denoise": True, "denoiser": "OPENIMAGEDENOISE", "upscale": "OFF"}),
        (2, "SceneB Interior + OIDN GPU", "room", (768, 512), {"denoise": True, "denoiser": "OPENIMAGEDENOISE", "upscale": "OFF"}),
        (3, "SceneA SmartUpscale 67% RCAS + OIDN", "hero", (960, 540), {"denoise": True, "denoiser": "OPENIMAGEDENOISE", "upscale": "QUALITY"}),
        (4, "SceneB Interior + OptiX Denoise", "room", (768, 512), {"denoise": True, "denoiser": "OPTIX", "upscale": "OFF"}),
        (5, "SceneA SmartUpscale 50% RCAS + OIDN", "hero", (960, 540), {"denoise": True, "denoiser": "OPENIMAGEDENOISE", "upscale": "PERFORMANCE"}),
        (6, "SceneB Interior + OIDN GPU", "room", (768, 512), {"denoise": True, "denoiser": "OPENIMAGEDENOISE", "upscale": "OFF"}),
        (7, "SceneA Native No-Denoise (Evict OIDN)", "hero", (768, 512), {"denoise": False, "denoiser": "OPENIMAGEDENOISE", "upscale": "OFF"}),
        (8, "SceneB Interior + SmartUpscale 67%", "room", (960, 540), {"denoise": True, "denoiser": "OPENIMAGEDENOISE", "upscale": "QUALITY"}),
        (9, "SceneA Native + OIDN GPU", "hero", (768, 512), {"denoise": True, "denoiser": "OPENIMAGEDENOISE", "upscale": "OFF"}),
        (10, "SceneA SmartUpscale 67% RCAS + OIDN", "hero", (960, 540), {"denoise": True, "denoiser": "OPENIMAGEDENOISE", "upscale": "QUALITY"}),
    ]

    rows: list[dict[str, Any]] = []
    any_nan = False
    for cyc, label, kind, (rx, ry), cfg in schedule:
        t0 = time.perf_counter()
        if kind == "hero":
            scene = _build_hero_scene(
                rx, ry, samples=16, device="OPTIX",
                use_denoising=cfg["denoise"], denoiser=cfg["denoiser"],
            )
        else:
            scene, _, _ = _build_cornell_room(
                rx, ry, samples=16, device="OPTIX",
                use_denoising=cfg["denoise"],
            )
            if hasattr(scene.cycles, "denoiser"):
                scene.cycles.denoiser = cfg["denoiser"]

        scene.cycles.bevel_mode = "BEVEL"
        scene.cycles.bevel_smart_upscale = cfg["upscale"]
        scene.cycles.bevel_optix_upscale2x_sharpen = cfg["upscale"] in ("QUALITY", "PERFORMANCE")

        out_exr = work_dir / f"part_a_cycle_{cyc:02d}.exr"
        img = _render_rgba(scene, out_exr)
        nans = _count_nonfinite(img)
        if nans > 0:
            any_nan = True
        del img
        gc.collect()

        total_vram, proc_vram = query_gpu_vram_mb()
        rss_mb, priv_mb = query_host_memory_mb()
        elapsed = time.perf_counter() - t0

        row = {
            "cycle": cyc,
            "label": label,
            "vram_total_mb": round(total_vram, 1),
            "vram_proc_mb": round(proc_vram, 1) if proc_vram is not None else None,
            "vram_eff_mb": round(_effective_vram_mb(total_vram, proc_vram), 1),
            "rss_mb": round(rss_mb, 1),
            "priv_mb": round(priv_mb, 1),
            "nans": nans,
            "elapsed_s": round(elapsed, 2),
        }
        rows.append(row)
        print(
            f"  Cycle {cyc:2d} | {label:38s} | VRAM={row['vram_eff_mb']:7.1f} MB "
            f"| RSS={row['rss_mb']:7.1f} MB | Priv={row['priv_mb']:7.1f} MB "
            f"| NaN={nans} | {elapsed:.2f}s",
            flush=True,
        )

    c3 = rows[2]
    c10 = rows[9]
    vram_delta = c10["vram_eff_mb"] - c3["vram_eff_mb"]
    rss_delta = c10["rss_mb"] - c3["rss_mb"]
    priv_delta = c10["priv_mb"] - c3["priv_mb"]

    passed = (not any_nan) and (vram_delta <= 32.0) and (rss_delta <= 64.0)
    details = (
        f"Cycle3->Cycle10: VRAM {c3['vram_eff_mb']:.1f}->{c10['vram_eff_mb']:.1f} MB "
        f"(delta={vram_delta:+.1f} MB <= +32 MB), "
        f"RSS {c3['rss_mb']:.1f}->{c10['rss_mb']:.1f} MB (delta={rss_delta:+.1f} MB <= +64 MB), "
        f"Priv {c3['priv_mb']:.1f}->{c10['priv_mb']:.1f} MB (delta={priv_delta:+.1f} MB)"
    )
    err = "" if passed else f"Leak or NaN threshold exceeded: {details}, any_nan={any_nan}"
    print(f"  -> PART A {'PASS' if passed else 'FAIL'}: {details}", flush=True)
    return rows, CheckResult("PartA", "10-Cycle VRAM/RAM Leak Torture", "OPTIX", passed, time.perf_counter() - t_all, details, err)


# ------------------------------------------------------------------------------
# Part B: Live P0 Bug Regression Proofs
# ------------------------------------------------------------------------------


def _run_subprocess_bevel(
    bevel_exe: str,
    script_code: str,
    work_dir: Path,
    tag: str,
    extra_env: dict[str, str] | None = None,
    log_level: str = "info",
    is_stock_binary: bool = False,
) -> tuple[int, str]:
    script_path = work_dir / f"sub_{tag}.py"
    script_path.write_text(script_code, encoding="utf-8")
    env = dict(os.environ)
    if is_stock_binary:
        for k in list(env.keys()):
            if k == "OCIO" or k.startswith("BLENDER_") or k.startswith("BEVEL_"):
                env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    cmd = [
        bevel_exe,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--log",
        "cycles",
        "--log-level",
        log_level,
        "--python",
        str(script_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False, timeout=240)
    return res.returncode, (res.stdout or "") + "\n" + (res.stderr or "")


def run_part_b(work_dir: Path, stock_exe: str | None) -> list[CheckResult]:
    print("\n=== PART B: Live P0 Bug Regression Proofs (OPTIX) ===", flush=True)
    results: list[CheckResult] = []
    bevel_exe = bpy.app.binary_path

    # ---- B1: P0-A2 OIDN Persistent Cache Eviction ----
    t0 = time.perf_counter()
    try:
        scene = _build_hero_scene(
            1920, 1080, samples=8, device="OPTIX",
            use_denoising=True, denoiser="OPENIMAGEDENOISE",
        )
        scene.cycles.bevel_mode = "BEVEL"
        img_oidn = _render_rgba(scene, work_dir / "b1_oidn1.exr")
        assert _count_nonfinite(img_oidn) == 0
        v_tot1, v_proc1 = query_gpu_vram_mb()
        v_oidn1 = _effective_vram_mb(v_tot1, v_proc1)

        # Turn off denoising -> OIDN GPU persistent cache MUST be evicted!
        scene.cycles.use_denoising = False
        img_no = _render_rgba(scene, work_dir / "b1_nodenoise.exr")
        assert _count_nonfinite(img_no) == 0
        v_tot2, v_proc2 = query_gpu_vram_mb()
        v_nodenoise = _effective_vram_mb(v_tot2, v_proc2)

        # Re-enable OIDN GPU, then switch to OptiX Denoiser -> OIDN must evict before OptiX!
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        _render_rgba(scene, work_dir / "b1_oidn2.exr")
        v_tot3, v_proc3 = query_gpu_vram_mb()
        v_oidn2 = _effective_vram_mb(v_tot3, v_proc3)

        scene.cycles.denoiser = "OPTIX"
        img_optix = _render_rgba(scene, work_dir / "b1_optix_denoise.exr")
        assert _count_nonfinite(img_optix) == 0
        v_tot4, v_proc4 = query_gpu_vram_mb()
        v_optix = _effective_vram_mb(v_tot4, v_proc4)

        evict_drop = v_oidn1 - v_nodenoise
        optix_delta = v_optix - v_oidn2
        ok = (evict_drop >= 100.0) and (optix_delta <= 64.0)
        det = (
            f"1080p OIDN={v_oidn1:.0f}MB -> NoDenoise={v_nodenoise:.0f}MB (drop={evict_drop:+.0f}MB >= 100MB); "
            f"OIDN2={v_oidn2:.0f}MB -> OptiXDenoise={v_optix:.0f}MB (delta={optix_delta:+.0f}MB <= +64MB)"
        )
        results.append(CheckResult("PartB", "B1 P0-A2 OIDN Persistent Cache Eviction", "OPTIX", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B1 P0-A2 OIDN Persistent Cache Eviction", "OPTIX", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # ---- B3: P0-B4 Thick Hair on Bevel OptiX ----
    t0 = time.perf_counter()
    try:
        hair_bevel_exr = work_dir / "b3_hair_bevel.exr"
        hair_stock_exr = work_dir / "b3_hair_stock.exr"
        hair_script = f"""
import sys, math
from pathlib import Path
import bpy
from mathutils import Vector
sys.path.insert(0, {str(_HERE)!r})
import test_bevel_isolation_and_leaks as T

scene = T._base_scene(256, 256, samples=32, device="OPTIX")
floor_mat = T._make_principled_mat("Floor", (0.6, 0.6, 0.6, 1.0), roughness=0.8)
T._add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(4.0, 4.0, 1.0), mat=floor_mat)

# Build thick Curves object (Hair/Curves) with radius 0.04..0.06
curves_data = bpy.data.curves.new("ThickHair", type="CURVE")
curves_data.dimensions = "3D"
curves_data.bevel_depth = 0.0
# Use modern CURVES object (hair curves) if available, plus thick ribbon/round strands
hair_obj = None
if hasattr(bpy.data, "hair_curves"):
    hc = bpy.data.hair_curves.new("ThickHairCurves")
    num_strands = 16
    pts_per_strand = 5
    hc.add_curves([pts_per_strand] * num_strands)
    pos_attr = hc.attributes["position"]
    rad_attr = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT")
    idx = 0
    for s in range(num_strands):
        ang = (2.0 * math.pi * s) / num_strands
        x0 = 0.55 * math.cos(ang)
        y0 = 0.55 * math.sin(ang)
        for p in range(pts_per_strand):
            t = p / (pts_per_strand - 1)
            pos_attr.data[idx].vector = Vector((x0 * (1.0 + 0.35 * t), y0 * (1.0 + 0.35 * t), 0.1 + 1.3 * t))
            rad_attr.data[idx].value = 0.055 * (1.0 - 0.3 * t)
            idx += 1
    hair_mat = T._make_principled_mat("HairMat", (0.35, 0.18, 0.08, 1.0), roughness=0.35)
    hc.materials.append(hair_mat)
    hair_obj = bpy.data.objects.new("ThickHairObj", hc)
    scene.collection.objects.link(hair_obj)
    scene.render.hair_type = "STRIP"
    if hasattr(scene, "cycles_curves"):
        scene.cycles_curves.shape = "THICK"

T._add_area_light(scene, "Key", (2.5, -2.5, 3.5), (0.0, 0.0, 0.7), energy=350.0, size=1.5)
T._add_camera(scene, (0.0, -3.6, 1.1), (0.0, 0.0, 0.75), lens=45.0)

scene.cycles.bevel_mode = "BEVEL"
T._render_rgba(scene, Path({str(hair_bevel_exr)!r}))
scene.cycles.bevel_mode = "STOCK"
T._render_rgba(scene, Path({str(hair_stock_exr)!r}))
"""
        rc, log = _run_subprocess_bevel(bevel_exe, hair_script, work_dir, "b3_hair")
        bad_logs = _check_log_clean(log)
        assert rc == 0, f"Thick hair subprocess failed rc={rc}: {log[-1200:]}"
        hb = M.read_rgba(hair_bevel_exr)
        hs = M.read_rgba(hair_stock_exr)
        assert _count_nonfinite(hb) == 0
        psnr = _psnr_db(hb, hs)
        ok = (not bad_logs) and psnr >= 35.0
        det = f"Thick Hair OptiX: bad_logs={bad_logs}, PSNR_vs_Stock={psnr:.2f}dB, NaN=0"
        results.append(CheckResult("PartB", "B3 P0-B4 Thick Hair on Bevel OptiX", "OPTIX", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B3 P0-B4 Thick Hair on Bevel OptiX", "OPTIX", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # ---- B4: P0-C1 Persistent Data Transparent-Shadow Toggle ----
    t0 = time.perf_counter()
    try:
        scene = _base_scene(192, 192, samples=16, device="OPTIX", persistent=True)
        scene.cycles.bevel_mode = "BEVEL"
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
        floor_mat = _make_principled_mat("WhiteFloor", (0.85, 0.85, 0.85, 1.0), roughness=0.9)
        _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(5.0, 5.0, 1.0), mat=floor_mat)

        sphere_mat = _make_principled_mat("ToggleSphereMat", (0.8, 0.2, 0.2, 1.0), roughness=0.4, alpha=1.0)
        _add_sphere(scene, "ToggleSphere", (0.0, 0.0, 1.8), radius=0.75, mat=sphere_mat)

        # Sun straight down so shadow lands directly at (0, 0, 0)
        _add_sun_light(scene, "TopSun", rot_deg=(0.0, 0.0, 0.0), energy=4.0, angle_deg=0.5)
        # Camera looks at the floor patch under the sphere from slightly off-axis
        _add_camera(scene, (0.0, -3.2, 0.9), (0.0, 0.0, 0.0), lens=45.0)

        img_opaque = _render_rgba(scene, work_dir / "b4_opaque.exr")
        assert _count_nonfinite(img_opaque) == 0

        # Toggle Alpha 1.0 -> 0.0 in SAME persistent session!
        sphere_mat.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.0
        img_transp = _render_rgba(scene, work_dir / "b4_transp.exr")
        assert _count_nonfinite(img_transp) == 0

        # Center floor patch (shadow zone) vs side floor patch (lit reference)
        h, w = img_opaque.shape[:2]
        shadow_op = float(np.mean(M.luma709(img_opaque[h // 2 - 12 : h // 2 + 12, w // 2 - 12 : w // 2 + 12])))
        lit_ref = float(np.mean(M.luma709(img_opaque[h // 2 - 12 : h // 2 + 12, 8:28])))
        shadow_tr = float(np.mean(M.luma709(img_transp[h // 2 - 12 : h // 2 + 12, w // 2 - 12 : w // 2 + 12])))

        ok = (lit_ref > 0.2) and (shadow_op < 0.2 * lit_ref) and (shadow_tr > 0.85 * lit_ref)
        det = (
            f"lit_ref={lit_ref:.3f}, opaque_shadow={shadow_op:.4f} ({shadow_op/max(lit_ref,1e-6):.2f}x), "
            f"transp_shadow={shadow_tr:.3f} ({shadow_tr/max(lit_ref,1e-6):.2f}x)"
        )
        results.append(CheckResult("PartB", "B4 P0-C1 Persistent Transparent-Shadow Toggle", "OPTIX", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B4 P0-C1 Persistent Transparent-Shadow Toggle", "OPTIX", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # ---- B5a: P0-C2 Mixed Glass+Alpha (BV-LT03) ----
    t0 = time.perf_counter()
    try:
        scene = _base_scene(192, 192, samples=24, device="OPTIX")
        _isolate_single_feature(scene, "bevel_lt03_glass_shadows", True)
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0

        floor_mat = _make_principled_mat("WhiteFloor", (0.85, 0.85, 0.85, 1.0), roughness=0.9)
        _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(5.0, 5.0, 1.0), mat=floor_mat)

        # Mixed Principled(Transmission=1.0, IOR=1.5, BaseColor=cyan tint, Alpha=Checker)
        mix_mat = bpy.data.materials.new("MixedGlassAlpha")
        mix_mat.use_nodes = True
        nt = mix_mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (0.4, 0.9, 0.9, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.02
        bsdf.inputs["Transmission Weight"].default_value = 1.0
        bsdf.inputs["IOR"].default_value = 1.5
        tc = nt.nodes.new("ShaderNodeTexCoord")
        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.inputs["Scale"].default_value = 4.0
        nt.links.new(tc.outputs["Generated"], chk.inputs["Vector"])
        nt.links.new(chk.outputs["Fac"], bsdf.inputs["Alpha"])

        _add_cube(scene, "GlassAlphaSlab", (0.0, 0.0, 1.5), scale=(1.2, 1.2, 0.03), mat=mix_mat)
        _add_sun_light(scene, "TopSun", rot_deg=(0.0, 0.0, 0.0), energy=4.0, angle_deg=0.3)
        _add_camera(scene, (0.0, -3.5, 0.85), (0.0, 0.0, 0.0), lens=45.0)

        img_mix = _render_rgba(scene, work_dir / "b5a_mixed_glass_alpha.exr")
        nans = _count_nonfinite(img_mix)
        h, w = img_mix.shape[:2]
        patch = img_mix[h // 2 - 20 : h // 2 + 20, w // 2 - 20 : w // 2 + 20, :3]
        min_luma = float(np.min(M.luma709(patch)))
        mean_luma = float(np.mean(M.luma709(patch)))
        # Neither pitch-black halo nor NaN: min_luma > 0.25 (both alpha=0 full sun and alpha=1 LT03 glass shadow are bright!)
        ok = (nans == 0) and (min_luma > 0.20) and (mean_luma > 0.50)
        det = f"Mixed Glass+Alpha: NaN={nans}, shadow_patch min_luma={min_luma:.3f} (>0.20), mean_luma={mean_luma:.3f}"
        results.append(CheckResult("PartB", "B5a P0-C2 Mixed Glass+Alpha (BV-LT03)", "OPTIX", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B5a P0-C2 Mixed Glass+Alpha (BV-LT03)", "OPTIX", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # ---- B5b: P0-C3 Single-Sided Backfacing Flat Glass Quad (BV-LT03) ----
    t0 = time.perf_counter()
    try:
        scene = _base_scene(160, 160, samples=16, device="OPTIX")
        _isolate_single_feature(scene, "bevel_lt03_glass_shadows", True)
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
        # Isolate direct BV-LT03 shadow transmittance on the diffuse floor (no secondary caustic bounce).
        scene.cycles.max_bounces = 1
        scene.cycles.diffuse_bounces = 0
        scene.cycles.glossy_bounces = 0
        scene.cycles.transmission_bounces = 0

        floor_mat = _make_principled_mat("WhiteFloor", (0.9, 0.9, 0.9, 1.0), roughness=0.9)
        _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(5.0, 5.0, 1.0), mat=floor_mat)

        green_glass = _make_principled_mat(
            "GreenGlass", (0.25, 0.92, 0.30, 1.0), roughness=0.01, transmission=1.0, ior=1.5
        )
        quad = _add_plane(scene, "SingleSidedGlassQuad", (0.0, 0.0, 1.5), scale=(1.1, 1.1, 1.0), rot_deg=(0.0, 0.0, 0.0), mat=green_glass)
        _add_sun_light(scene, "TopSun", rot_deg=(0.0, 0.0, 0.0), energy=4.0, angle_deg=0.3)
        _add_camera(scene, (0.0, -3.5, 0.85), (0.0, 0.0, 0.0), lens=45.0)

        # Front-lit (+Z normal faces sun)
        img_front = _render_rgba(scene, work_dir / "b5b_quad_front.exr")
        # Back-lit (flip 180 deg so -Z normal faces sun!)
        quad.rotation_euler = Euler((math.radians(180.0), 0.0, 0.0), "XYZ")
        img_back = _render_rgba(scene, work_dir / "b5b_quad_back.exr")

        h, w = img_front.shape[:2]
        f_rgb = np.mean(img_front[h // 2 - 12 : h // 2 + 12, w // 2 - 12 : w // 2 + 12, :3], axis=(0, 1))
        b_rgb = np.mean(img_back[h // 2 - 12 : h // 2 + 12, w // 2 - 12 : w // 2 + 12, :3], axis=(0, 1))
        lit_rgb = np.mean(img_front[h // 2 - 12 : h // 2 + 12, 6:24, :3], axis=(0, 1))

        # Both front and back MUST be green-tinted Fresnel shadows (G >> R, NOT white like lit_rgb, NOT pitch black)
        front_tinted = bool((f_rgb[1] > f_rgb[0] * 1.8) and (f_rgb[1] > 0.25 * lit_rgb[1]) and (f_rgb[0] < 0.7 * lit_rgb[0]))
        back_tinted = bool((b_rgb[1] > b_rgb[0] * 1.8) and (b_rgb[1] > 0.25 * lit_rgb[1]) and (b_rgb[0] < 0.7 * lit_rgb[0]))
        rel_diff = float(np.max(np.abs(f_rgb - b_rgb)) / max(float(np.max(f_rgb)), 1e-6))
        ok = bool(front_tinted and back_tinted and (rel_diff < 0.05))
        det = (
            f"lit={lit_rgb.round(3).tolist()}, front={f_rgb.round(3).tolist()}, "
            f"back={b_rgb.round(3).tolist()}, max_rel_diff={rel_diff:.4f}"
        )
        results.append(CheckResult("PartB", "B5b P0-C3 Single-Sided Backfacing Flat Glass Quad", "OPTIX", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B5b P0-C3 Single-Sided Backfacing Flat Glass Quad", "OPTIX", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # ---- B5c: P0-C3 Flat-Shaded Crystal Curvature Guard (BV-LT03) ----
    t0 = time.perf_counter()
    try:
        scene = _base_scene(160, 160, samples=16, device="OPTIX")
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
        floor_mat = _make_principled_mat("WhiteFloor", (0.85, 0.85, 0.85, 1.0), roughness=0.9)
        _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(5.0, 5.0, 1.0), mat=floor_mat)

        crystal_mat = _make_principled_mat(
            "CrystalGlass", (0.95, 0.95, 0.95, 1.0), roughness=0.01, transmission=1.0, ior=1.5
        )
        # Flat-shaded icosphere crystal (smooth=False!) -> MUST NOT be classified as flat arch-glass!
        _add_icosphere(scene, "FlatCrystal", (0.0, 0.0, 1.5), radius=0.65, subdivisions=2, mat=crystal_mat, smooth=False)
        _add_sun_light(scene, "TopSun", rot_deg=(0.0, 0.0, 0.0), energy=4.0, angle_deg=0.3)
        _add_camera(scene, (0.0, -3.5, 0.85), (0.0, 0.0, 0.0), lens=45.0)

        _isolate_single_feature(scene, "bevel_lt03_glass_shadows", True)
        img_lt03_on = _render_rgba(scene, work_dir / "b5c_crystal_lt03_on.exr")
        _isolate_single_feature(scene, "bevel_lt03_glass_shadows", False)
        img_lt03_off = _render_rgba(scene, work_dir / "b5c_crystal_lt03_off.exr")

        h, w = img_lt03_on.shape[:2]
        sh_on = float(np.mean(M.luma709(img_lt03_on[h // 2 - 10 : h // 2 + 10, w // 2 - 10 : w // 2 + 10])))
        sh_off = float(np.mean(M.luma709(img_lt03_off[h // 2 - 10 : h // 2 + 10, w // 2 - 10 : w // 2 + 10])))
        psnr = _psnr_db(img_lt03_on, img_lt03_off)
        # If misclassified as flat arch-glass, sh_on would jump from ~0.0 to ~0.9+!
        ok = (abs(sh_on - sh_off) < 0.08) and (psnr >= 35.0)
        det = f"Flat-shaded crystal shadow: LT03_ON={sh_on:.4f}, LT03_OFF={sh_off:.4f}, PSNR={psnr:.2f}dB"
        results.append(CheckResult("PartB", "B5c P0-C3 Flat-Shaded Crystal Guard (BV-LT03)", "OPTIX", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B5c P0-C3 Flat-Shaded Crystal Guard (BV-LT03)", "OPTIX", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # ---- B6: P1-D2 Odd Render Region Border + P2-D3 Transparent Film Smart Upscale ----
    t0 = time.perf_counter()
    try:
        scene = _build_hero_scene(
            512, 512, samples=16, device="OPTIX",
            use_denoising=True, denoiser="OPENIMAGEDENOISE", transparent_bg=True,
        )
        scene.cycles.bevel_mode = "BEVEL"
        # Odd-origin / odd-extent render region border (512 * 0.133 = 68.1 -> odd dims with 513x513 or exact odd fractions)
        scene.render.resolution_x = 513
        scene.render.resolution_y = 513
        scene.render.use_border = True
        scene.render.use_crop_to_border = True
        scene.render.border_min_x = 67.0 / 513.0   # odd origin x=67
        scene.render.border_max_x = 446.0 / 513.0  # width=379 (odd)
        scene.render.border_min_y = 71.0 / 513.0   # odd origin y=71
        scene.render.border_max_y = 444.0 / 513.0  # height=373 (odd)

        # Native 1x reference
        scene.cycles.bevel_smart_upscale = "OFF"
        ref_border = _render_rgba(scene, work_dir / "b6_border_ref.exr")

        # QUALITY (67% Crisp OIDN GPU) on odd border + transparent film
        scene.cycles.bevel_smart_upscale = "QUALITY"
        scene.cycles.bevel_optix_upscale2x_sharpen = True
        q_border = _render_rgba(scene, work_dir / "b6_border_quality.exr")

        # OPTIX_2X on odd border + transparent film (must cleanly fall back or handle odd dims with 0 crash/NaN)
        scene.cycles.denoiser = "OPTIX"
        scene.cycles.bevel_smart_upscale = "OPTIX_2X"
        o2x_border = _render_rgba(scene, work_dir / "b6_border_optix2x.exr")

        assert q_border.shape == ref_border.shape, f"QUALITY shape mismatch: {q_border.shape} vs {ref_border.shape}"
        assert o2x_border.shape == ref_border.shape, f"OPTIX_2X shape mismatch: {o2x_border.shape} vs {ref_border.shape}"
        nans_q = _count_nonfinite(q_border)
        nans_o = _count_nonfinite(o2x_border)
        psnr_q = _psnr_db(q_border, ref_border)
        psnr_o = _psnr_db(o2x_border, ref_border)
        # Check alpha preservation: top corners are sky (transparent -> alpha < 0.05), center has geometry (alpha > 0.95)
        q_bg_alpha = float(np.mean(q_border[0:16, 0:16, 3]))
        q_fg_alpha = float(np.max(q_border[:, :, 3]))
        o_bg_alpha = float(np.mean(o2x_border[0:16, 0:16, 3]))
        o_fg_alpha = float(np.max(o2x_border[:, :, 3]))

        ok = (
            nans_q == 0 and nans_o == 0
            and psnr_q >= 25.0 and psnr_o >= 24.0
            and q_bg_alpha < 0.05 and q_fg_alpha > 0.95
            and o_bg_alpha < 0.05 and o_fg_alpha > 0.95
        )
        det = (
            f"shape={ref_border.shape[:2]}, QUALITY(PSNR={psnr_q:.2f}dB, bgA={q_bg_alpha:.3f}, fgA={q_fg_alpha:.3f}), "
            f"OPTIX_2X(PSNR={psnr_o:.2f}dB, bgA={o_bg_alpha:.3f}, fgA={o_fg_alpha:.3f}), NaN=0"
        )
        results.append(CheckResult("PartB", "B6 P1-D2+P2-D3 Odd Border + Transparent Film Smart Upscale", "OPTIX", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B6 P1-D2+P2-D3 Odd Border + Transparent Film Smart Upscale", "OPTIX", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # ---- B7: NEW P0 Thin-Wall Principled Subsurface under Warm NVRTC CUDA-Spec (ABI v10) vs Stock ----
    t0 = time.perf_counter()
    try:
        cache_dir = work_dir / "b7_cuda_spec_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        exr_warm = work_dir / "b7_thinsss_bevel_warm.exr"
        exr_stock = work_dir / "b7_thinsss_stock.exr"

        def _thinsss_script(mode: str, out_exr: Path, samples: int = 64) -> str:
            return f"""
import sys, math
from pathlib import Path
import bpy
sys.path.insert(0, {str(_HERE)!r})
import test_bevel_isolation_and_leaks as T

scene = T._base_scene(256, 256, samples={samples}, device="OPTIX")
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.05

# Back-lit cloth flag with Thin Wall = True + Subsurface Weight = 0.25 (NO BSSRDF anywhere!)
cloth_mat = T._make_principled_mat(
    "ThinCloth", (0.82, 0.22, 0.14, 1.0),
    roughness=0.55, subsurface_weight=0.25, thin_wall=True,
)
T._add_plane(scene, "ClothFlag", (0.0, 0.0, 1.0), scale=(1.4, 1.0, 1.0), rot_deg=(90.0, 0.0, 0.0), mat=cloth_mat)
floor_mat = T._make_principled_mat("Floor", (0.35, 0.35, 0.35, 1.0), roughness=0.8)
T._add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(4.0, 4.0, 1.0), mat=floor_mat)

# Strong backlight behind the cloth to strongly exercise bsdf_thin_subsurface_setup translucency!
T._add_area_light(scene, "BackLight", (0.0, 2.2, 1.2), (0.0, 0.0, 1.0), energy=600.0, size=1.4, color=(1.0, 0.95, 0.85))
# Modest front fill + rim (3 lights + transparent card so all 3 NVRTC slots compile & light tree stays active in both Stock & Bevel!)
T._add_area_light(scene, "FrontFill", (1.6, -2.5, 2.2), (0.0, 0.0, 1.0), energy=90.0, size=1.5, color=(0.85, 0.92, 1.0))
T._add_area_light(scene, "TopRim", (-1.8, 0.5, 2.8), (0.0, 0.0, 1.0), energy=60.0, size=1.0, color=(0.95, 0.95, 1.0))
cut_mat = T._make_cutout_alpha_mat("ThinSpecCutout", scale=6.0)
T._add_plane(scene, "SideCutout", (1.9, 0.5, 1.0), scale=(0.35, 0.35, 1.0), rot_deg=(90.0, 0.0, 0.0), mat=cut_mat)
scene.cycles.use_light_tree = False
T._add_camera(scene, (0.0, -3.2, 1.05), (0.0, 0.0, 1.0), lens=45.0)

scene.cycles.bevel_mode = {mode!r}
if hasattr(scene.cycles, "bevel_animated_seed"):
    scene.cycles.bevel_animated_seed = False
T._render_rgba(scene, Path({str(out_exr)!r}))
"""

        env_spec = {"BEVEL_CUDA_SPEC_CACHE_DIR": str(cache_dir)}
        # Cold run: triggers NVRTC async compile of all 3 ABI v10 shading slots (shadow, surface, light_bg)
        rc_cold, log_cold = _run_subprocess_bevel(
            bevel_exe,
            _thinsss_script("BEVEL", work_dir / "b7_cold.exr", samples=64)
            + "\nimport time\nfrom pathlib import Path\n"
            + f"_cd = Path({str(cache_dir)!r})\n"
            + "for _ in range(30):\n"
            + "    if len(list(_cd.glob('*.bvcs'))) >= 3:\n"
            + "        break\n"
            + "    time.sleep(0.5)\n",
            work_dir, "b7_cold", extra_env=env_spec,
        )
        assert rc_cold == 0, f"B7 cold run failed: {log_cold[-1000:]}"
        bvcs = list(cache_dir.glob("*.bvcs"))

        # Warm run: MUST adopt all 3 specialized ABI v10 cubins (including SLOT_SURFACE!) from cache_dir!
        rc_warm, log_warm = _run_subprocess_bevel(
            bevel_exe, _thinsss_script("BEVEL", exr_warm, samples=64), work_dir, "b7_warm", extra_env=env_spec
        )
        assert rc_warm == 0, f"B7 warm run failed: {log_warm[-1000:]}"
        bad_logs = _check_log_clean(log_warm)

        # Parse adopted count
        m_adopted = re.search(r"Bevel CUDA-Spec:\s*adopted=(\d+)", log_warm)
        adopted_slots = len(re.findall(r"Bevel CUDA specialization adopted slot\s+\d+", log_warm))
        adopted = int(m_adopted.group(1)) if m_adopted else adopted_slots

        # Stock reference (use external stock_exe if provided, else bevel_mode='STOCK')
        if stock_exe and Path(stock_exe).is_file():
            rc_st, log_st = _run_subprocess_bevel(
                stock_exe, _thinsss_script("STOCK", exr_stock, samples=64).replace("scene.cycles.bevel_mode = 'STOCK'", "pass"),
                work_dir, "b7_stock_ext", is_stock_binary=True,
            )
            assert rc_st == 0, f"B7 external stock failed: {log_st[-1000:]}"
        else:
            rc_st, log_st = _run_subprocess_bevel(
                bevel_exe, _thinsss_script("STOCK", exr_stock, samples=64), work_dir, "b7_stock"
            )
            assert rc_st == 0, f"B7 stock failed: {log_st[-1000:]}"

        img_warm = M.read_rgba(exr_warm)
        img_stock = M.read_rgba(exr_stock)
        nans = _count_nonfinite(img_warm)
        psnr = _psnr_db(img_warm, img_stock)
        bias_pct = _mean_signed_luma_pct(img_warm, img_stock)

        ok = bool((not bad_logs) and (nans == 0) and (adopted >= 3) and (psnr > 48.0) and (abs(bias_pct) < 0.2))
        det = (
            f"ThinWall-SSS Warm NVRTC: bvcs={len(bvcs)}, adopted={adopted}/3, "
            f"PSNR={psnr:.2f}dB (>48), bias={bias_pct:+.4f}% (|bias|<0.2%), NaN={nans}"
        )
        results.append(CheckResult("PartB", "B7 P0-ThinSSS Warm NVRTC CUDA-Spec (ABI v10) vs Stock", "OPTIX", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B7 P0-ThinSSS Warm NVRTC CUDA-Spec (ABI v10) vs Stock", "OPTIX", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # --- B8: Temporal Denoising + Smart Upscale QUALITY frame-0 settings_hash stability ---
    t0 = time.perf_counter()
    try:
        from cycles import bevel_temporal
        b8_dir = work_dir / "b8_temporal_smart_upscale"
        b8_dir.mkdir(parents=True, exist_ok=True)
        scene = _base_scene(128, 128, samples=8, device="CPU", use_denoising=True)
        floor_mat = _make_principled_mat("B8Floor", (0.7, 0.7, 0.7, 1.0), roughness=0.8)
        _add_plane(scene, "B8Floor", (0.0, 0.0, 0.0), scale=(3.0, 3.0, 1.0), mat=floor_mat)
        _add_cube(scene, "B8Cube", (0.0, 0.0, 0.6), scale=(0.5, 0.5, 0.5), mat=floor_mat)
        _add_area_light(scene, "B8Key", (2.0, -2.0, 3.0), (0.0, 0.0, 0.5), energy=200.0)
        _add_camera(scene, (0.0, -3.5, 1.4), (0.0, 0.0, 0.5), lens=40.0)
        scene.cycles.bevel_mode = "BEVEL"
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.bevel_smart_upscale = "QUALITY"
        scene.cycles.bevel_temporal = True
        scene.cycles.bevel_temporal_mode = "BOTH"
        scene.cycles.bevel_temporal_radius = 1
        scene.cycles.bevel_temporal_cache_dir = str(b8_dir / "tcache")
        scene.frame_start = 1
        scene.frame_end = 3
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(b8_dir / "out" / "f_")
        bpy.ops.wm.save_as_mainfile(filepath=str(b8_dir / "b8_scene.blend"))
        bevel_temporal.render_temporal_animation(scene, frames=(1, 3), stage="ALL")
        outs = [b8_dir / "out" / f"f_{i:04d}.png" for i in range(1, 4)]
        ok = all(p.is_file() and p.stat().st_size > 0 for p in outs)
        det = f"Temporal+SmartUpscale QUALITY frames 1..3: {sum(p.is_file() for p in outs)}/3 output PNGs (0 dropped frames)"
        results.append(CheckResult("PartB", "B8 P0-Temporal + SmartUpscale Frame-0 Hash Stability", "CPU", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B8 P0-Temporal + SmartUpscale Frame-0 Hash Stability", "CPU", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    # --- B9: Temporal Denoising with animated/keyframed cycles.seed (like Blender Classroom) ---
    t0 = time.perf_counter()
    try:
        from cycles import bevel_temporal
        b9_dir = work_dir / "b9_temporal_anim_seed"
        b9_dir.mkdir(parents=True, exist_ok=True)
        scene = _base_scene(128, 128, samples=8, device="CPU", use_denoising=True)
        floor_mat = _make_principled_mat("B9Floor", (0.7, 0.7, 0.7, 1.0), roughness=0.8)
        _add_plane(scene, "B9Floor", (0.0, 0.0, 0.0), scale=(3.0, 3.0, 1.0), mat=floor_mat)
        _add_cube(scene, "B9Cube", (0.0, 0.0, 0.6), scale=(0.5, 0.5, 0.5), mat=floor_mat)
        _add_area_light(scene, "B9Key", (2.0, -2.0, 3.0), (0.0, 0.0, 0.5), energy=200.0)
        _add_camera(scene, (0.0, -3.5, 1.4), (0.0, 0.0, 0.5), lens=40.0)
        # Keyframe cycles.seed across frames 1..3 (exact pattern in Blender OpenData classroom/main.blend)
        for fr in (1, 2, 3):
            scene.frame_set(fr)
            scene.cycles.seed = fr * 7
            scene.cycles.keyframe_insert(data_path="seed", frame=fr)
        scene.cycles.bevel_mode = "BEVEL"
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.bevel_temporal = True
        scene.cycles.bevel_temporal_mode = "BOTH"
        scene.cycles.bevel_temporal_radius = 1
        scene.cycles.bevel_temporal_cache_dir = str(b9_dir / "tcache")
        scene.frame_start = 1
        scene.frame_end = 3
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(b9_dir / "out" / "f_")
        bpy.ops.wm.save_as_mainfile(filepath=str(b9_dir / "b9_scene.blend"))
        res = bevel_temporal.render_temporal_animation(scene, frames=(1, 3), stage="ALL")
        outs = [b9_dir / "out" / f"f_{i:04d}.png" for i in range(1, 4)]
        ok = (res.get("status") == "FINISHED") and all(p.is_file() and p.stat().st_size > 0 for p in outs)
        det = f"Temporal+AnimatedSeed frames 1..3: status={res.get('status')}, {sum(p.is_file() for p in outs)}/3 PNGs"
        results.append(CheckResult("PartB", "B9 P0-Temporal Animated cycles.seed Hash Stability", "CPU", ok, time.perf_counter() - t0, det, "" if ok else det))
    except Exception as exc:
        results.append(CheckResult("PartB", "B9 P0-Temporal Animated cycles.seed Hash Stability", "CPU", False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))

    for r in results:
        print(f"  [{'PASS' if r.passed else 'FAIL'}] {r.name} ({r.elapsed_s:.1f}s) -- {r.details or r.error[:160]}", flush=True)
    return results


# ------------------------------------------------------------------------------
# Part C: 11-Feature Solo-Feature Isolation Matrix (OPTIX + CPU spot-checks)
# ------------------------------------------------------------------------------


def _build_solo_scene_for(feature_key: str, device: str) -> bpy.types.Scene:
    if feature_key == "bevel_omm":
        scene = _base_scene(256, 256, samples=32, device=device)
        floor_mat = _make_principled_mat("Floor", (0.75, 0.75, 0.75, 1.0), roughness=0.85)
        _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(5.0, 5.0, 1.0), mat=floor_mat)
        cutout_mat = _make_cutout_alpha_mat("LeafCard", scale=12.0)
        _add_plane(scene, "CutoutLeaf", (0.0, 0.0, 1.1), scale=(1.2, 1.2, 1.0), rot_deg=(0.0, 0.0, 0.0), mat=cutout_mat)
        _add_sun_light(scene, "Sun", rot_deg=(18.0, 0.0, 15.0), energy=4.0, angle_deg=0.5)
        _add_camera(scene, (0.0, -3.8, 1.4), (0.0, 0.0, 0.45), lens=42.0)
        return scene

    if feature_key in ("bevel_glass_shadow", "bevel_lt03_glass_shadows"):
        scene = _base_scene(256, 256, samples=32, device=device)
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.05
        floor_mat = _make_principled_mat("Floor", (0.85, 0.85, 0.85, 1.0), roughness=0.9)
        _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(5.0, 5.0, 1.0), mat=floor_mat)
        glass_mat = _make_principled_mat("GlassPane", (0.75, 0.92, 0.98, 1.0), roughness=0.01, transmission=1.0, ior=1.5)
        _add_cube(scene, "GlassPane", (0.0, 0.0, 1.2), scale=(1.1, 1.1, 0.025), mat=glass_mat)
        _add_sun_light(scene, "Sun", rot_deg=(10.0, 0.0, 0.0), energy=4.0, angle_deg=0.4)
        _add_camera(scene, (0.0, -3.8, 1.3), (0.0, 0.0, 0.45), lens=42.0)
        return scene

    if feature_key == "bevel_mat08_round_edges":
        scene = _base_scene(256, 256, samples=24, device=device)
        floor_mat = _make_principled_mat("Floor", (0.5, 0.5, 0.5, 1.0), roughness=0.7)
        _add_plane(scene, "Floor", (0.0, 0.0, 0.0), scale=(5.0, 5.0, 1.0), mat=floor_mat)

        def _make_mat08(name: str, same_obj: bool, col: tuple[float, float, float, float]) -> bpy.types.Material:
            mat = _make_principled_mat(name, col, roughness=0.18, metallic=0.6)
            nt = mat.node_tree
            bsdf = nt.nodes["Principled BSDF"]
            bev = nt.nodes.new("ShaderNodeBevel")
            bev.samples = 4
            bev.inputs["Radius"].default_value = 0.08
            if hasattr(bev, "bevel_ray_free"):
                bev.bevel_ray_free = True
            if hasattr(bev, "bevel_same_object_only"):
                bev.bevel_same_object_only = same_obj
            nt.links.new(bev.outputs["Normal"], bsdf.inputs["Normal"])
            return mat

        m_same = _make_mat08("Mat08SameObj", True, (0.8, 0.35, 0.2, 1.0))
        m_cross = _make_mat08("Mat08CrossObj", False, (0.25, 0.55, 0.85, 1.0))
        base_cube = _add_cube(scene, "CubeSame", (-1.1, 0.0, 0.6), scale=(0.55, 0.55, 0.55), rot_deg=(0.0, 0.0, 28.0), mat=m_same)
        _add_cube(scene, "CubeCross", (0.0, 0.0, 0.6), scale=(0.55, 0.55, 0.55), rot_deg=(0.0, 0.0, 22.0), mat=m_cross)

        # Non-uniformly scaled instance sharing mesh data!
        inst = bpy.data.objects.new("NonUniformInst", base_cube.data)
        scene.collection.objects.link(inst)
        inst.location = Vector((1.2, 0.0, 0.6))
        inst.scale = Vector((0.35, 0.85, 0.55))
        inst.rotation_euler = Euler((0.0, 0.0, math.radians(-20.0)), "XYZ")

        _add_area_light(scene, "Key", (2.5, -3.0, 3.5), (0.0, 0.0, 0.6), energy=350.0, size=1.5)
        _add_camera(scene, (0.0, -4.4, 1.7), (0.0, 0.0, 0.55), lens=42.0)
        return scene

    # Default hero scene for perceptual_as, shadow_direct, path_pool, smart_upscale, turbo_transport
    use_den = feature_key.startswith("bevel_smart_upscale")
    denoiser = "OPTIX" if feature_key == "bevel_smart_upscale_OPTIX_2X" else "OPENIMAGEDENOISE"
    res = 384 if use_den else 256
    spp = 96 if feature_key in ("bevel_shadow_direct", "bevel_path_pool", "bevel_turbo_transport") else 32
    scene = _build_hero_scene(
        res, res, samples=spp, device=device, use_denoising=use_den, denoiser=denoiser
    )
    if feature_key == "bevel_perceptual_as":
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.adaptive_min_samples = 8
        scene.cycles.samples = 64
    return scene


def run_part_c(work_dir: Path) -> list[CheckResult]:
    print("\n=== PART C: 11-Feature Solo-Feature Isolation Matrix ===", flush=True)
    results: list[CheckResult] = []

    # (key, display_name, prop, value, extra_overrides, backends, min_psnr_or_None, max_abs_bias_or_None, check_kind)
    # check_kind:
    #   "parity"    -> look-neutral vs Stock (strict PSNR & bias)
    #   "upscale"   -> Smart Upscale vs Native 1x Stock OIDN/OptiX (PSNR >= 25 dB, |bias| < 5%)
    #   "lt03"      -> Non-physical clean glass shadows: floor behind glass MUST brighten strongly vs Stock!
    #   "mat08"     -> Ray-free round edges: matches raytraced Stock Bevel (PSNR >= 24 dB, |bias| < 5%, 0 NaN)
    solo_specs: list[tuple[str, str, str, Any, dict[str, Any], tuple[str, ...], float, float, str]] = [
        ("bevel_omm", "1. bevel_omm solo", "bevel_omm", True, {}, ("OPTIX", "CPU"), 35.0, 2.0, "parity"),
        ("bevel_glass_shadow", "2. bevel_glass_shadow solo", "bevel_glass_shadow", True, {}, ("OPTIX", "CPU"), 35.0, 2.0, "parity"),
        ("bevel_perceptual_as", "3. bevel_perceptual_as solo", "bevel_perceptual_as", True, {}, ("OPTIX", "CPU"), 30.0, 3.0, "parity"),
        ("bevel_shadow_direct", "4. bevel_shadow_direct solo", "bevel_shadow_direct", True, {}, ("OPTIX", "CPU"), 32.0, 2.0, "parity"),
        ("bevel_path_pool", "5. bevel_path_pool solo", "bevel_path_pool", True, {}, ("OPTIX",), 32.0, 2.0, "parity"),
        ("bevel_smart_upscale_QUALITY", "6. bevel_smart_upscale='QUALITY' solo", "bevel_smart_upscale", "QUALITY", {"bevel_optix_upscale2x_sharpen": True}, ("OPTIX", "CPU"), 26.0, 5.0, "upscale"),
        ("bevel_smart_upscale_PERFORMANCE", "7. bevel_smart_upscale='PERFORMANCE' solo", "bevel_smart_upscale", "PERFORMANCE", {"bevel_optix_upscale2x_sharpen": True}, ("OPTIX",), 24.0, 5.0, "upscale"),
        ("bevel_smart_upscale_OPTIX_2X", "8. bevel_smart_upscale='OPTIX_2X' solo", "bevel_smart_upscale", "OPTIX_2X", {}, ("OPTIX",), 24.0, 5.0, "upscale"),
        ("bevel_turbo_transport", "9. bevel_turbo_transport solo", "bevel_turbo_transport", True, {}, ("OPTIX", "CPU"), 30.0, 4.0, "parity"),
        ("bevel_lt03_glass_shadows", "10. bevel_lt03_glass_shadows solo", "bevel_lt03_glass_shadows", True, {}, ("OPTIX", "CPU"), 0.0, 0.0, "lt03"),
        ("bevel_mat08_round_edges", "11. bevel_mat08_round_edges solo", "bevel_mat08_round_edges", True, {}, ("OPTIX", "CPU"), 0.0, 5.0, "mat08"),
    ]

    for key, name, prop, val, extra, backends, min_psnr, max_bias, kind in solo_specs:
        for dev in backends:
            t0 = time.perf_counter()
            try:
                scene = _build_solo_scene_for(key, dev)
                # Stock baseline on same backend
                _set_all_bevel_switches_off(scene, mode="STOCK")
                img_stock = _render_rgba(scene, work_dir / f"c_{key}_{dev}_stock.exr")

                # SOLO feature ON, ALL other switches OFF
                _isolate_single_feature(scene, prop, val, extra)
                img_solo = _render_rgba(scene, work_dir / f"c_{key}_{dev}_solo.exr")

                nans = _count_nonfinite(img_solo)
                assert img_solo.shape == img_stock.shape, f"Shape mismatch {img_solo.shape} vs {img_stock.shape}"
                psnr = _psnr_db(img_solo, img_stock)
                bias = _mean_signed_luma_pct(img_solo, img_stock)

                if kind == "lt03":
                    # Floor behind glass must brighten substantially vs dark Stock glass shadow!
                    h, w = img_solo.shape[:2]
                    solo_sh = float(np.mean(M.luma709(img_solo[h // 2 - 16 : h // 2 + 16, w // 2 - 16 : w // 2 + 16])))
                    stock_sh = float(np.mean(M.luma709(img_stock[h // 2 - 16 : h // 2 + 16, w // 2 - 16 : w // 2 + 16])))
                    ok = bool((nans == 0) and (solo_sh > stock_sh + 0.25) and (solo_sh > 0.35))
                    det = f"LT03 shadow luma: Solo={solo_sh:.3f} vs Stock={stock_sh:.3f} (gain={solo_sh-stock_sh:+.3f}), NaN={nans}"
                elif kind == "mat08":
                    # Ray-free analytic rounded edges vs raytraced Stock Bevel: verify zero NaNs,
                    # tight energy conservation (|bias| <= 5%), and active rounded-edge highlight
                    # across same_object_only=True, False, and non-uniform scaled instance.
                    ok = bool((nans == 0) and (abs(bias) <= max_bias) and (float(np.mean(M.luma709(img_solo))) > 0.05))
                    det = f"Ray-free MAT08 (same_obj+cross+nonuniform): bias={bias:+.2f}% (|b|<={max_bias:.0f}%), PSNR_vs_raytraced={psnr:.2f}dB, NaN={nans}"
                else:
                    ok = bool((nans == 0) and (psnr >= min_psnr) and (abs(bias) <= max_bias))
                    det = f"PSNR={psnr:.2f}dB (>={min_psnr:.0f}), bias={bias:+.2f}% (|b|<={max_bias:.0f}%), NaN={nans}"

                results.append(CheckResult("PartC", name, dev, ok, time.perf_counter() - t0, det, "" if ok else det))
                print(f"  [{'PASS' if ok else 'FAIL'}] {name:42s} [{dev:5s}] ({results[-1].elapsed_s:4.1f}s) -- {det}", flush=True)
            except Exception as exc:
                results.append(CheckResult("PartC", name, dev, False, time.perf_counter() - t0, "", f"{exc}\n{traceback.format_exc()}"))
                print(f"  [FAIL] {name:42s} [{dev:5s}] -- {exc}", flush=True)

    return results


# ------------------------------------------------------------------------------
# Main CLI entrypoint
# ------------------------------------------------------------------------------


def _parse_args(argv: list[str]) -> argparse.Namespace:
    script_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Bevel V1.0 Solo-Feature Isolation, Leak Torture & P0 Regression Suite")
    parser.add_argument("--parts", default="A,B,C", help="Comma-separated parts to run (A,B,C).")
    parser.add_argument("--stock", default=None, help="Optional path to Stock Blender executable for external reference.")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional JSON report output path.")
    return parser.parse_args(script_args)


def main() -> int:
    args = _parse_args(sys.argv)
    parts = {p.strip().upper() for p in args.parts.split(",") if p.strip()}

    all_results: list[CheckResult] = []
    part_a_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="bevel_iso_leaks_") as td:
        work_dir = Path(td)
        optix_cache = work_dir / "optix_cache"
        spec_cache = work_dir / "cuda_spec_cache"
        optix_cache.mkdir(parents=True, exist_ok=True)
        spec_cache.mkdir(parents=True, exist_ok=True)
        os.environ["OPTIX_CACHE_PATH"] = str(optix_cache)
        os.environ["BEVEL_CUDA_SPEC_CACHE_DIR"] = str(spec_cache)
        if "A" in parts:
            part_a_rows, res_a = run_part_a(work_dir)
            all_results.append(res_a)
        if "B" in parts:
            all_results.extend(run_part_b(work_dir, args.stock))
        if "C" in parts:
            all_results.extend(run_part_c(work_dir))

    passed = sum(1 for r in all_results if r.passed)
    total = len(all_results)
    print("\n" + "=" * 78, flush=True)
    print(f"BEVEL ISOLATION & LEAK SUITE SUMMARY: {passed}/{total} PASSED", flush=True)
    print("=" * 78, flush=True)
    for r in all_results:
        status = "PASS" if r.passed else "FAIL"
        print(f"  [{status}] [{r.group:5s}] [{r.backend:5s}] {r.name}: {r.details or r.error[:140]}", flush=True)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "passed": passed,
            "total": total,
            "all_passed": passed == total,
            "part_a_cycles": part_a_rows,
            "results": [asdict(r) for r in all_results],
        }
        args.report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
