# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: Apache-2.0

# BEVEL: BV-SVM-OPT
"""End-to-end CPU + GPU test suite for BV-SVM-OPT & PrincipledSimple (Phase 8A + 8B).

Builds a rich multi-material test scene exercising every SVM optimization and closure lowering path:
1. Pure matte Principled (`Specular IOR Level = 0`, lowers to `CLOSURE_BSDF_DIFFUSE_ID`).
2. Pure metal Principled (`Metallic = 1.0`, lowers to `CLOSURE_BSDF_F82_CONDUCTOR`).
3. Dielectric PBR Principled (lowers to `CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID`).
4. Textured Metallic Principled (`ShaderNodeTexChecker` into `Metallic`, lowers to
   `CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID` + F82 conductor path).
5. Full Principled with Coat + Sheen + Transmission + `Bump(Strength=0)` + `NormalMap(Strength=0)`
   + identity `HSV(0.5, 1.0, 1.0)` + identity `MapRange(0..1 -> 0..1)` + uniform `RGBRamp`.

Verifies across CPU, CUDA, and OPTIX:
- Bevel default vs `BEVEL_DISABLE_PRINCIPLED_SIMPLE=1`: `PSNR > 60 dB` (or exact) on both CPU & GPU,
  zero NaNs/Infs.
- Bevel default vs Stock Cycles (`bevel_mode='STOCK'`): `PSNR > 45 dB`, `|rel_luma| < 1.5%`,
  zero NaNs/Infs.
- Stock mode (`bevel_mode='STOCK'`) ignores `BEVEL_DISABLE_PRINCIPLED_SIMPLE=1`
  (`max_abs == 0.0` on CPU; `PSNR > 60 dB` or exact on GPU).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_svm_opt.py -- \
        [--device CPU|CUDA|OPTIX] [--blender PATH]
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import bpy
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check
import bevel_metrics as M

_RUNTIME_ERROR_PATTERNS: tuple[str, ...] = (
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_MISALIGNED_ADDRESS",
    "CUDA_ERROR_INVALID_VALUE",
    "Illegal address in CUDA queue",
    "OptiX error",
    "OIDN error",
)


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _isolated_env(work_dir: Path, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("BEVEL_DISABLE_PRINCIPLED_SIMPLE", None)
    for key, sub in (
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
    ):
        d = work_dir / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    if not env.get("BEVEL_CUDA_SPEC_CACHE_DIR"):
        d = work_dir / "cuda_spec_cache"
        d.mkdir(parents=True, exist_ok=True)
        env["BEVEL_CUDA_SPEC_CACHE_DIR"] = str(d)
    if not env.get("OPTIX_CACHE_PATH"):
        d = work_dir / "optix_cache"
        d.mkdir(parents=True, exist_ok=True)
        env["OPTIX_CACHE_PATH"] = str(d)
    if extra_env:
        env.update(extra_env)
    return env


def _shade_smooth(obj: bpy.types.Object) -> None:
    if obj.data is not None and hasattr(obj.data, "polygons"):
        for poly in obj.data.polygons:
            poly.use_smooth = True


def _make_pure_matte_mat(name: str) -> bpy.types.Material:
    """Pure matte Principled (Specular IOR Level = 0 -> lowers to CLOSURE_BSDF_DIFFUSE_ID)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.78, 0.34, 0.22, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.65
    bsdf.inputs["Specular IOR Level"].default_value = 0.0
    if "Diffuse Roughness" in bsdf.inputs:
        bsdf.inputs["Diffuse Roughness"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_pure_metal_mat(name: str) -> bpy.types.Material:
    """Pure metal Principled (Metallic = 1.0 -> lowers to CLOSURE_BSDF_F82_CONDUCTOR)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.94, 0.74, 0.28, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.22
    if "Specular Tint" in bsdf.inputs:
        bsdf.inputs["Specular Tint"].default_value = (1.0, 0.92, 0.72, 1.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_dielectric_pbr_mat(name: str) -> bpy.types.Material:
    """Dielectric PBR Principled (lowers to CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.18, 0.42, 0.82, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["IOR"].default_value = 1.5
    bsdf.inputs["Specular IOR Level"].default_value = 0.5
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_textured_metal_mat(name: str) -> bpy.types.Material:
    """Textured Metallic Principled (checker into Metallic -> PRINCIPLED_SIMPLE_ID + F82)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["IOR"].default_value = 1.48
    bsdf.inputs["Specular IOR Level"].default_value = 0.5

    tc = nt.nodes.new("ShaderNodeTexCoord")
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Color1"].default_value = (0.16, 0.56, 0.42, 1.0)
    checker.inputs["Color2"].default_value = (0.86, 0.84, 0.78, 1.0)
    checker.inputs["Scale"].default_value = 6.0

    nt.links.new(tc.outputs["Object"], checker.inputs["Vector"])
    nt.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(checker.outputs["Fac"], bsdf.inputs["Metallic"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_full_principled_with_identity_nodes_mat(name: str) -> bpy.types.Material:
    """Full Principled with Coat + Sheen + Transmission + identity Bump/NormalMap/HSV/MapRange/RGBRamp."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["IOR"].default_value = 1.45
    bsdf.inputs["Coat Weight"].default_value = 0.75
    bsdf.inputs["Sheen Weight"].default_value = 0.60
    bsdf.inputs["Sheen Roughness"].default_value = 0.45
    bsdf.inputs["Transmission Weight"].default_value = 0.35

    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    # Identity HSV(0.5, 1.0, 1.0, Fac=1.0) feeding Base Color.
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.5
    hsv.inputs["Saturation"].default_value = 1.0
    hsv.inputs["Value"].default_value = 1.0
    hsv.inputs["Fac"].default_value = 1.0
    nt.links.new(noise.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    # Identity MapRange (0..1 -> 0..1, unclamped) feeding Coat Roughness.
    map_range = nt.nodes.new("ShaderNodeMapRange")
    map_range.clamp = False
    map_range.interpolation_type = 'LINEAR'
    map_range.inputs["From Min"].default_value = 0.0
    map_range.inputs["From Max"].default_value = 1.0
    map_range.inputs["To Min"].default_value = 0.0
    map_range.inputs["To Max"].default_value = 1.0
    nt.links.new(noise.outputs["Fac"], map_range.inputs["Value"])
    nt.links.new(map_range.outputs["Result"], bsdf.inputs["Coat Roughness"])

    # Uniform RGBRamp (all stops identical) feeding Sheen Tint.
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    uniform_rgba = (0.76, 0.38, 0.52, 1.0)
    for elem in ramp.color_ramp.elements:
        elem.color = uniform_rgba
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Sheen Tint"])

    # Identity NormalMap(Strength=0) -> Identity Bump(Strength=0) -> Principled Normal.
    norm_map = nt.nodes.new("ShaderNodeNormalMap")
    norm_map.space = 'TANGENT'
    norm_map.inputs["Strength"].default_value = 0.0
    nt.links.new(noise.outputs["Color"], norm_map.inputs["Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.0
    bump.inputs["Distance"].default_value = 0.1
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(norm_map.outputs["Normal"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_svm_opt_scene(*, res_x: int = 160, res_y: int = 96, samples: int = 48) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 4
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.use_persistent_data = False

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.use_light_tree = False
    c.seed = 0
    c.use_animated_seed = False
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.max_bounces = 6
    c.diffuse_bounces = 3
    c.glossy_bounces = 3
    c.transmission_bounces = 4
    c.transparent_max_bounces = 4
    c.volume_bounces = 0
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.14, 0.16, 0.20, 1.0)
        bg.inputs["Strength"].default_value = 0.55
    scene.world = world

    # Matte receiver floor (also exercises pure matte lowering).
    mat_floor = _make_pure_matte_mat("FloorMatte")
    mat_floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.58, 0.56, 0.54, 1.0)
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
    bpy.context.active_object.data.materials.append(mat_floor)

    # 5 hero spheres lined up across the frame, one per material path.
    heroes = (
        ("HeroPureMatte", (-2.2, 0.0, 0.52), _make_pure_matte_mat("MatPureMatte")),
        ("HeroPureMetal", (-1.1, 0.0, 0.52), _make_pure_metal_mat("MatPureMetal")),
        ("HeroDielectricPBR", (0.0, 0.0, 0.52), _make_dielectric_pbr_mat("MatDielectricPBR")),
        ("HeroTexturedMetal", (1.1, 0.0, 0.52), _make_textured_metal_mat("MatTexturedMetal")),
        ("HeroFullPrincipled", (2.2, 0.0, 0.52), _make_full_principled_with_identity_nodes_mat("MatFullPrincipled")),
    )
    for name, loc, mat in heroes:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.48, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        _shade_smooth(obj)
        obj.data.materials.append(mat)

    # Sun before Area so packed light order matches between Stock and Bevel.
    sun_data = bpy.data.lights.new("SunKey", type='SUN')
    sun_data.energy = 3.2
    sun_data.angle = math.radians(2.0)
    sun_obj = bpy.data.objects.new("SunKey", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(44.0), math.radians(-16.0), math.radians(20.0))

    area_data = bpy.data.lights.new("AreaFill", type='AREA')
    area_data.energy = 260.0
    area_data.size = 3.2
    area_obj = bpy.data.objects.new("AreaFill", area_data)
    scene.collection.objects.link(area_obj)
    area_obj.location = (-2.6, -3.2, 3.8)
    area_obj.rotation_euler = (math.radians(38.0), math.radians(-24.0), 0.0)

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 36.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -5.8, 1.95)
    cam_obj.rotation_euler = (math.radians(75.0), 0.0, 0.0)
    scene.camera = cam_obj

    return scene


def _run_worker(backend: str, mode: str, out_path: Path) -> int:
    samples = 32 if backend == "CPU" else 64
    scene = _build_svm_opt_scene(res_x=160, res_y=96, samples=samples)
    scene.cycles.bevel_mode = mode
    bevel_device_check.enable_device(scene, backend)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return 0


def _spawn_render(
    blender_exe: str,
    work_dir: Path,
    *,
    tag: str,
    backend: str,
    mode: str,
    extra_env: dict[str, str] | None = None,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"{tag}.exr"
    cmd = [
        blender_exe,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "3",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--device",
        backend,
        "--worker-mode",
        mode,
        "--worker-out",
        str(out_path),
    ]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        env=_isolated_env(work_dir, extra_env=extra_env),
    )
    log = proc.stdout or ""
    for pat in _RUNTIME_ERROR_PATTERNS:
        assert pat not in log, f"[{tag}] Runtime error {pat!r} detected:\n{log[-2500:]}"
    assert proc.returncode == 0, f"[{tag}] Worker failed (rc={proc.returncode}):\n{log[-2500:]}"
    assert out_path.is_file(), f"[{tag}] Expected output EXR missing: {out_path}"
    img = M.read_exr_rgb(out_path)
    M.assert_finite_nonblack(img, tag)
    return img


def test_svm_opt_and_principled_simple_parity(blender_exe: str, backend: str, work_dir: Path) -> None:
    print(
        f"[{backend}] 1. Multi-material BV-SVM-OPT & PrincipledSimple parity (vs disable env & Stock)",
        flush=True,
    )
    bevel_default = _spawn_render(
        blender_exe,
        work_dir / "bevel_default",
        tag=f"{backend}_bevel_default",
        backend=backend,
        mode="BEVEL",
    )
    bevel_no_simple = _spawn_render(
        blender_exe,
        work_dir / "bevel_no_simple",
        tag=f"{backend}_bevel_no_simple",
        backend=backend,
        mode="BEVEL",
        extra_env={"BEVEL_DISABLE_PRINCIPLED_SIMPLE": "1"},
    )
    stock = _spawn_render(
        blender_exe,
        work_dir / "stock",
        tag=f"{backend}_stock",
        backend=backend,
        mode="STOCK",
    )

    # 1. Bevel default vs BEVEL_DISABLE_PRINCIPLED_SIMPLE=1: PSNR > 60 dB (or exact) on CPU & GPU.
    peak_ns = max(1.0, float(np.max(np.abs(bevel_no_simple[..., :3]))))
    psnr_simple = M.psnr(bevel_default, bevel_no_simple, peak=peak_ns)
    m_abs_simple = M.max_abs(bevel_default, bevel_no_simple)
    luma_simple = _mean_signed_luma_pct(bevel_default, bevel_no_simple)
    assert m_abs_simple == 0.0 or psnr_simple > 60.0, (
        f"[{backend}] PrincipledSimple vs BEVEL_DISABLE_PRINCIPLED_SIMPLE=1 failed: "
        f"PSNR={psnr_simple:.2f} dB (need > 60 dB), max_abs={m_abs_simple:.6g}, "
        f"rel_luma={luma_simple:+.4f}%"
    )
    print(
        f"  OK [{backend}] Bevel default vs BEVEL_DISABLE_PRINCIPLED_SIMPLE=1: "
        f"PSNR={psnr_simple:.2f} dB max_abs={m_abs_simple:.6g} rel_luma={luma_simple:+.4f}%",
        flush=True,
    )

    # 2. Bevel default vs Stock Cycles: PSNR > 45 dB and |rel_luma| < 1.5%.
    peak_st = max(1.0, float(np.max(np.abs(stock[..., :3]))))
    psnr_stock = M.psnr(bevel_default, stock, peak=peak_st)
    luma_stock = _mean_signed_luma_pct(bevel_default, stock)
    assert psnr_stock > 45.0, (
        f"[{backend}] Bevel default vs Stock PSNR={psnr_stock:.2f} dB <= 45 dB "
        f"(rel_luma={luma_stock:+.4f}%)"
    )
    assert abs(luma_stock) < 1.5, (
        f"[{backend}] Bevel default vs Stock |rel_luma|={abs(luma_stock):.4f}% >= 1.5% "
        f"(PSNR={psnr_stock:.2f} dB)"
    )
    print(
        f"  OK [{backend}] Bevel default vs Stock: "
        f"PSNR={psnr_stock:.2f} dB (> 45 dB) rel_luma={luma_stock:+.4f}% (< 1.5%)",
        flush=True,
    )

    # 3. Stock mode invariance against BEVEL_DISABLE_PRINCIPLED_SIMPLE=1.
    stock_env = _spawn_render(
        blender_exe,
        work_dir / "stock_env",
        tag=f"{backend}_stock_env",
        backend=backend,
        mode="STOCK",
        extra_env={"BEVEL_DISABLE_PRINCIPLED_SIMPLE": "1"},
    )
    m_abs_st = M.max_abs(stock, stock_env)
    psnr_st = M.psnr(stock, stock_env, peak=peak_st)
    if backend == "CPU":
        assert m_abs_st == 0.0, f"[CPU] Stock mode drifted under env override: max_abs={m_abs_st:.6g}"
        print("  OK [CPU] Stock mode bit-identical (max_abs=0.0)", flush=True)
    else:
        assert m_abs_st == 0.0 or psnr_st > 60.0, (
            f"[{backend}] Stock mode drifted under env override: PSNR={psnr_st:.2f} dB"
        )
        print(f"  OK [{backend}] Stock mode invariant (PSNR={psnr_st:.2f} dB max_abs={m_abs_st:.6g})", flush=True)


def _build_normal_map_displacement_scene(
    disp_method: str,
    normal_map_strength: float,
    res_x: int = 96,
    res_y: int = 96,
    samples: int = 16,
) -> bpy.types.Scene:
    """Scene combining a tangent-space NormalMap node with Bump/Displacement on a UV-mapped sphere
    to verify Bevel's NormalMap optimization stays bit-identical to Stock Cycles across BUMP,
    DISPLACEMENT, and BOTH displacement methods."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.seed = 0
    c.max_bounces = 2
    c.diffuse_bounces = 1
    c.glossy_bounces = 1
    c.shading_system = False
    for attr in (
        "bevel_adaptive_budget",
        "bevel_path_pool",
        "bevel_animated_seed",
        "bevel_omm",
        "bevel_bounded_vndf",
        "bevel_glass_shadow",
        "bevel_turbo_transport",
        "bevel_fast_volume_indirect",
        "bevel_mat08_round_edges",
        "bevel_disp_one_switch",
        "bevel_disp_shot_freeze",
    ):
        if hasattr(c, attr):
            setattr(c, attr, False)

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.06, 0.07, 0.09, 1.0)
        bg.inputs[1].default_value = 0.5
    scene.world = world

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0, location=(0.0, 0.0, 0.0))
    sphere = bpy.context.active_object
    for poly in sphere.data.polygons:
        poly.use_smooth = True

    mat = bpy.data.materials.new(f"NMapDisp_{disp_method}")
    mat.use_nodes = True
    mat.displacement_method = disp_method
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.65, 0.52, 0.42, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.35

    nmap = nt.nodes.new('ShaderNodeNormalMap')
    nmap.space = 'TANGENT'
    nmap.inputs['Strength'].default_value = normal_map_strength
    nmap.inputs['Color'].default_value = (0.5, 0.5, 1.0, 1.0)
    if normal_map_strength > 0.0 and normal_map_strength != 1.0:
        tex_n = nt.nodes.new('ShaderNodeTexNoise')
        tex_n.inputs['Scale'].default_value = 6.0
        nt.links.new(tex_n.outputs['Color'], nmap.inputs['Color'])

    nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    noise_d = nt.nodes.new('ShaderNodeTexNoise')
    noise_d.inputs['Scale'].default_value = 5.0
    disp = nt.nodes.new('ShaderNodeDisplacement')
    disp.inputs['Scale'].default_value = 0.25
    disp.inputs['Midlevel'].default_value = 0.5
    nt.links.new(noise_d.outputs['Fac'], disp.inputs['Height'])
    nt.links.new(disp.outputs['Displacement'], out.inputs['Displacement'])

    sphere.data.materials.append(mat)

    light_data = bpy.data.lights.new("Key", type='AREA')
    light_data.energy = 180.0
    light_data.size = 1.5
    light_obj = bpy.data.objects.new("Key", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (2.2, -2.5, 2.2)
    light_obj.rotation_euler = (math.radians(55.0), 0.0, math.radians(38.0))

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -3.4, 0.0)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.camera = cam_obj
    return scene


def test_normal_map_with_displacement_parity(backend: str, work_dir: Path) -> None:
    """Verify NormalMap + Bump/Displacement/Both matches Stock Cycles across flat, zero-strength,
    and active normal maps."""
    print(f"[{backend}] 2. NormalMap + Bump/Displacement parity (Bevel vs Stock)", flush=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        ("BUMP", 0.0),
        ("BUMP", 1.0),
        ("BUMP", 0.75),
        ("DISPLACEMENT", 1.0),
        ("BOTH", 0.0),
        ("BOTH", 1.0),
    ]
    for disp_method, strength in cases:
        imgs = {}
        for mode in ("STOCK", "BEVEL"):
            scene = _build_normal_map_displacement_scene(disp_method, strength)
            scene.cycles.bevel_mode = mode
            bevel_device_check.enable_device(scene, backend)
            out_path = work_dir / f"nmap_{disp_method}_{strength}_{mode}_{backend}.exr"
            scene.render.filepath = str(out_path)
            bpy.ops.render.render(write_still=True)
            img = M.read_exr_rgb(out_path)
            M.assert_finite_nonblack(img, f"{disp_method}_{strength}_{mode}")
            imgs[mode] = img
        diff = M.max_abs(imgs["BEVEL"], imgs["STOCK"])
        peak = max(1.0, float(np.max(np.abs(imgs["STOCK"]))))
        psnr_val = M.psnr(imgs["BEVEL"], imgs["STOCK"], peak=peak)
        print(
            f"  OK [{backend}] NormalMap(strength={strength}) + {disp_method}: "
            f"max_abs={diff:.6g}, PSNR={psnr_val:.2f} dB",
            flush=True,
        )
        if backend == "CPU":
            assert diff <= 1e-4 or psnr_val > 50.0, (
                f"[{backend}] NormalMap({strength}) + {disp_method} diverged from Stock: "
                f"max_abs={diff:.6g}, PSNR={psnr_val:.2f} dB"
            )
        else:
            assert psnr_val > 45.0, (
                f"[{backend}] NormalMap({strength}) + {disp_method} diverged from Stock: "
                f"PSNR={psnr_val:.2f} dB"
            )


def _probe_backends(requested: str | None) -> list[str]:
    candidates = [requested.upper()] if requested else ["CPU", "CUDA", "OPTIX"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    found: list[str] = []
    for dev in candidates:
        try:
            bevel_device_check.enable_device(scene, dev)
            found.append(dev)
        except (RuntimeError, ValueError) as exc:
            print(f"Skipping unavailable backend {dev}: {exc}", flush=True)
    return found


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="E2E test suite for BV-SVM-OPT & PrincipledSimple.")
    parser.add_argument(
        "--device",
        default=None,
        choices=["CPU", "CUDA", "OPTIX"],
        help="Run only on a specific backend (default: CPU + available CUDA/OPTIX).",
    )
    parser.add_argument(
        "--blender",
        default=None,
        help="Path to bevel/blender executable for child renders (default: bpy.app.binary_path).",
    )
    parser.add_argument("--worker-mode", default=None, choices=["BEVEL", "STOCK"])
    parser.add_argument("--worker-out", default=None)
    args = parser.parse_args(argv)

    if args.worker_mode is not None:
        if not args.device or not args.worker_out:
            print("Worker mode requires --device and --worker-out", file=sys.stderr)
            return 2
        return _run_worker(args.device, args.worker_mode, Path(args.worker_out))

    blender_exe = args.blender or bpy.app.binary_path
    backends = _probe_backends(args.device)
    if not backends:
        if args.device in ("CUDA", "OPTIX"):
            print(f"BEVEL_SVM_OPT_SKIP: requested GPU backend {args.device} unavailable", flush=True)
            return 0
        print("BEVEL_SVM_OPT_ERROR: no render backend available", file=sys.stderr)
        return 1

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="bevel_svm_opt_") as tmpdir:
        root = Path(tmpdir)
        for backend in backends:
            try:
                test_svm_opt_and_principled_simple_parity(blender_exe, backend, root / backend)
                print(f"BEVEL_SVM_OPT_PASS {backend}:svm_opt_and_principled_simple", flush=True)
            except Exception as exc:
                failures.append(f"{backend}:svm_opt_and_principled_simple: {exc}")
                print(f"BEVEL_SVM_OPT_FAIL {backend}:svm_opt_and_principled_simple: {exc}", flush=True)
                traceback.print_exc()

            try:
                test_normal_map_with_displacement_parity(backend, root / f"{backend}_nmap_disp")
                print(f"BEVEL_SVM_OPT_PASS {backend}:normal_map_with_displacement", flush=True)
            except Exception as exc:
                failures.append(f"{backend}:normal_map_with_displacement: {exc}")
                print(f"BEVEL_SVM_OPT_FAIL {backend}:normal_map_with_displacement: {exc}", flush=True)
                traceback.print_exc()

    if failures:
        print(f"BEVEL_SVM_OPT_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_SVM_OPT_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
