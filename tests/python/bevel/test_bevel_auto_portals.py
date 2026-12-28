# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-AUTO-PORTALS
"""End-to-end Blender Python test suite for BV-AUTO-PORTALS (100% host-only automatic
architectural glass sky portals).

Verifies across available backends (CPU, CUDA, OPTIX):
1. Placement & Toggle Gating:
   - Enclosed interior box room with bright Sky world + 1 architectural glass window pane:
     - `bevel_mode='BEVEL'`, `bevel_auto_portals=True` -> logs `Bevel Auto-Portals: placed 1`.
     - `bevel_mode='BEVEL'`, `bevel_auto_portals=False` -> 0 auto-portals placed.
     - `bevel_mode='STOCK'`, `bevel_auto_portals=True` -> 0 auto-portals placed.
2. Unbiased Mean-Luma Parity & Interior Noise Reduction:
   - Matched-SPP render (Bevel+AutoPortals vs Stock): `|luma_bias| < 2.0%`, zero NaN/Inf.
   - Low-SPP (16 spp) interior render vs high-SPP reference: strictly lower MSE and higher PSNR
     with auto-portals than without portals.
   - Exact Stock bit-identity on CPU when `bevel_auto_portals=False` (`max_abs == 0.0`).
3. Classroom-Pattern Safety (0 Auto-Portals):
   - Black world `(0, 0, 0)` strength `0.0` + emissive window mesh + glass pane -> 0 auto-portals.
   - Bright sky + emissive-only window mesh -> 0 auto-portals.
4. Manual User Portal Non-Override:
   - Bright sky + architectural glass window + manual `AREA` portal (`light.cycles.is_portal=True`)
     -> 0 auto-portals placed (manual portal respected).

Run:
    bevel -b --factory-startup --disable-autoexec --python tests/python/bevel/test_bevel_auto_portals.py -- [--device CPU|CUDA|OPTIX] [-v]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import bpy
from mathutils import Vector
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check
import bevel_metrics as M

REQUESTED_DEVICES: list[str] = []

_AUTO_PORTAL_LOG_RE = re.compile(
    r"Bevel Auto-Portals:\s+placed\s+(\d+)\s+unbiased sky portal\(s\)"
)


def _available_backends() -> list[str]:
    candidates = REQUESTED_DEVICES or ["CPU", "CUDA", "OPTIX"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    found: list[str] = []
    for dev in candidates:
        try:
            bevel_device_check.enable_device(scene, dev)
            found.append(dev)
        except (RuntimeError, ValueError) as exc:
            print(f"Skipping unavailable backend {dev}: {exc}", flush=True)
    return found


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _mse_rgb(a: np.ndarray, b: np.ndarray) -> float:
    diff = a[..., :3].astype(np.float64) - b[..., :3].astype(np.float64)
    return float(np.mean(diff * diff))


def _reset_scene(
    res_x: int = 96,
    res_y: int = 96,
    samples: int = 32,
) -> bpy.types.Scene:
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
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.caustics_reflective = True
    c.caustics_refractive = True
    c.blur_glossy = 0.0
    c.max_bounces = 6
    c.diffuse_bounces = 4
    c.glossy_bounces = 4
    c.transmission_bounces = 6
    c.transparent_max_bounces = 16
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 0.0
    scene.world = world
    return scene


def _configure_auto_portals(
    scene: bpy.types.Scene,
    mode: str,
    auto_portals: bool,
    *,
    lt03_glass_shadows: bool = False,
) -> None:
    """Isolate BV-AUTO-PORTALS cleanly by disabling unrelated Bevel toggles."""
    c = scene.cycles
    c.bevel_mode = mode
    assert hasattr(c, "bevel_auto_portals"), (
        "Expected CyclesRenderSettings.bevel_auto_portals RNA property"
    )
    if mode == 'BEVEL':
        for attr in (
            "bevel_adaptive_budget",
            "bevel_path_pool",
            "bevel_denoise_bump_normal",
            "bevel_temporal",
            "bevel_animated_seed",
            "bevel_balanced_tiles",
            "bevel_pipe_vram_hygiene",
            "bevel_pipe_auto_evict",
            "bevel_pipe_image_dedupe",
            "bevel_omm",
            "bevel_bounded_vndf",
            "bevel_light_mixer_denoise",
            "bevel_disp_shot_freeze",
            "bevel_glass_shadow",
            "bevel_turbo_transport",
            "bevel_fast_volume_indirect",
            "bevel_optix_upscale2x",
            "bevel_mat08_round_edges",
            "bevel_shadow_direct",
            "bevel_perceptual_as",
            "bevel_optix_opaque",
            "bevel_multi_work_steal",
            "bevel_smart_clamp",
        ):
            if hasattr(c, attr):
                setattr(c, attr, False)
        if hasattr(c, "bevel_lt03_glass_shadows"):
            c.bevel_lt03_glass_shadows = lt03_glass_shadows
    c.bevel_auto_portals = auto_portals


def _add_camera(
    scene: bpy.types.Scene,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    lens: float = 28.0,
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = lens
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = Vector(location)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_obj
    return cam_obj


def _make_diffuse_mat(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfDiffuse')
    bsdf.inputs['Color'].default_value = (*color, 1.0)
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _make_arch_glass_mat(
    name: str,
    ior: float = 1.5,
    roughness: float = 0.0,
) -> bpy.types.Material:
    """Architectural window glass using standard Cycles Glass + Transparent on Shadow/Diffuse rays
    so direct sky NEE and indirect diffuse BSDF rays obey exact MIS without singular glass
    `PATH_RAY_MIS_SKIP` double-counting in either Stock or Bevel."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    mix = nt.nodes.new('ShaderNodeMixShader')
    lp = nt.nodes.new('ShaderNodeLightPath')
    math_max = nt.nodes.new('ShaderNodeMath')
    math_max.operation = 'MAXIMUM'
    glass = nt.nodes.new('ShaderNodeBsdfGlass')
    glass.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    glass.inputs['IOR'].default_value = ior
    glass.inputs['Roughness'].default_value = roughness
    transp = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(lp.outputs['Is Shadow Ray'], math_max.inputs[0])
    nt.links.new(lp.outputs['Is Diffuse Ray'], math_max.inputs[1])
    nt.links.new(math_max.outputs['Value'], mix.inputs[0])
    nt.links.new(glass.outputs['BSDF'], mix.inputs[1])
    nt.links.new(transp.outputs['BSDF'], mix.inputs[2])
    nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
    return mat


def _make_emission_mat(
    name: str,
    color: tuple[float, float, float],
    strength: float,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (*color, 1.0)
    em.inputs['Strength'].default_value = strength
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return mat


def _add_quad(
    scene: bpy.types.Scene,
    name: str,
    verts: list[tuple[float, float, float]],
    mat: bpy.types.Material,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def _add_box_room_with_window_opening(
    scene: bpy.types.Scene,
    mat_wall: bpy.types.Material,
    mat_floor: bpy.types.Material,
    *,
    hx: float = 2.0,
    hy: float = 2.0,
    z_top: float = 2.6,
    win_half_w: float = 0.35,
    win_z_lo: float = 1.0,
    win_z_hi: float = 1.7,
) -> None:
    """Build a closed interior room `[-hx, hx] x [-hy, hy] x [0, z_top]` with a rectangular
    window aperture on the `+Y` wall (`x in [-win_half_w, +win_half_w]`, `z in [win_z_lo, win_z_hi]`).
    """
    # Floor (z = 0) and Ceiling (z = z_top).
    _add_quad(scene, "Floor", [(-hx, -hy, 0.0), (hx, -hy, 0.0), (hx, hy, 0.0), (-hx, hy, 0.0)], mat_floor)
    _add_quad(scene, "Ceiling", [(-hx, hy, z_top), (hx, hy, z_top), (hx, -hy, z_top), (-hx, -hy, z_top)], mat_wall)

    # Back wall (-Y), Left wall (-X), Right wall (+X).
    _add_quad(scene, "Wall_Back", [(-hx, -hy, 0.0), (-hx, -hy, z_top), (hx, -hy, z_top), (hx, -hy, 0.0)], mat_wall)
    _add_quad(scene, "Wall_Left", [(-hx, hy, 0.0), (-hx, hy, z_top), (-hx, -hy, z_top), (-hx, -hy, 0.0)], mat_wall)
    _add_quad(scene, "Wall_Right", [(hx, -hy, 0.0), (hx, -hy, z_top), (hx, hy, z_top), (hx, hy, 0.0)], mat_wall)

    # Front wall (+Y) split into 4 opaque strips framing the window opening.
    _add_quad(
        scene,
        "Wall_Front_Bottom",
        [(-hx, hy, 0.0), (hx, hy, 0.0), (hx, hy, win_z_lo), (-hx, hy, win_z_lo)],
        mat_wall,
    )
    _add_quad(
        scene,
        "Wall_Front_Top",
        [(-hx, hy, win_z_hi), (hx, hy, win_z_hi), (hx, hy, z_top), (-hx, hy, z_top)],
        mat_wall,
    )
    _add_quad(
        scene,
        "Wall_Front_Left",
        [(-hx, hy, win_z_lo), (-win_half_w, hy, win_z_lo), (-win_half_w, hy, win_z_hi), (-hx, hy, win_z_hi)],
        mat_wall,
    )
    _add_quad(
        scene,
        "Wall_Front_Right",
        [(win_half_w, hy, win_z_lo), (hx, hy, win_z_lo), (hx, hy, win_z_hi), (win_half_w, hy, win_z_hi)],
        mat_wall,
    )


def _build_interior_sky_room(
    *,
    res_x: int = 96,
    res_y: int = 96,
    samples: int = 32,
    sky_color: tuple[float, float, float] = (0.85, 0.92, 1.0),
    sky_strength: float = 12.0,
    with_glass_window: bool = True,
    glass_ior: float = 1.5,
    emissive_window: bool = False,
    with_manual_portal: bool = False,
) -> bpy.types.Scene:
    """Enclosed diffuse box room illuminated solely through a small window aperture on +Y."""
    scene = _reset_scene(res_x=res_x, res_y=res_y, samples=samples)
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (*sky_color, 1.0)
    bg.inputs[1].default_value = sky_strength

    mat_wall = _make_diffuse_mat("WallMat", (0.72, 0.72, 0.70))
    mat_floor = _make_diffuse_mat("FloorMat", (0.55, 0.52, 0.48))
    _add_box_room_with_window_opening(scene, mat_wall, mat_floor)

    win_verts = [
        (-0.35, 2.0, 1.0),
        (0.35, 2.0, 1.0),
        (0.35, 2.0, 1.7),
        (-0.35, 2.0, 1.7),
    ]
    if emissive_window:
        mat_em = _make_emission_mat("EmissiveWindow", (1.0, 0.95, 0.9), 8.0)
        _add_quad(scene, "OBwindows", win_verts, mat_em)
    elif with_glass_window:
        mat_glass = _make_arch_glass_mat("WindowGlass", ior=glass_ior)
        _add_quad(scene, "WindowGlassPane", win_verts, mat_glass)

    if with_manual_portal:
        ld = bpy.data.lights.new("ManualPortal", type='AREA')
        ld.shape = 'RECTANGLE'
        ld.size = 0.7
        ld.size_y = 0.7
        ld.cycles.is_portal = True
        lo = bpy.data.objects.new("ManualPortal", ld)
        scene.collection.objects.link(lo)
        lo.location = Vector((0.0, 2.0, 1.35))
        # Point portal -Z axis inward toward -Y (room interior).
        direction = Vector((0.0, -1.0, 0.0))
        lo.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

    # Camera inside the room looking across the diffuse floor and left wall (indirect/direct sky
    # light entering strictly through the small +Y window opening).
    _add_camera(scene, (1.2, -1.4, 1.25), (-0.8, 0.4, 0.65), lens=26.0)
    return scene


def _isolated_env(work_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    for key, sub in (
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
    ):
        d = work_dir / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    return env


def _run_child_script(
    work_dir: Path,
    script_name: str,
    script_body: str,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    script_path = work_dir / script_name
    script_path.write_text(script_body, encoding="utf-8")
    return subprocess.run(
        [
            bpy.app.binary_path,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--debug-cycles",
            "--log-level",
            "info",
            "--python-exit-code",
            "3",
            "--python",
            str(script_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout,
        env=_isolated_env(work_dir),
    )


def _parse_placed_portals(log_text: str) -> list[int]:
    return [int(m.group(1)) for m in _AUTO_PORTAL_LOG_RE.finditer(log_text)]


def _render_rgba(
    scene: bpy.types.Scene,
    backend: str,
    tmpdir: Path,
    tag: str,
) -> np.ndarray:
    bevel_device_check.enable_device(scene, backend)
    out_path = tmpdir / f"{tag}.exr"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return M.read_rgba(out_path)


class TestBevelAutoPortals(unittest.TestCase):
    backends: list[str] = []

    @classmethod
    def setUpClass(cls) -> None:
        cls.backends = _available_backends()
        if not cls.backends:
            raise unittest.SkipTest("No Cycles render backends available")
        print(f"BV-AUTO-PORTALS E2E backends: {', '.join(cls.backends)}", flush=True)

    # ------------------------------------------------------------------
    # 1. Placement Log & Mode Toggle Gating
    # ------------------------------------------------------------------
    def test_01_log_placement_and_toggles(self) -> None:
        backend = self.backends[0]
        with tempfile.TemporaryDirectory(prefix="bevel_autoportals_log_") as tmp:
            tmpdir = Path(tmp)
            cases = [
                ("bevel_on", "BEVEL", True, True, [1]),
                ("bevel_on_no_lt03", "BEVEL", True, False, [1]),
                ("bevel_off", "BEVEL", False, True, []),
                ("stock_mode", "STOCK", True, False, []),
            ]
            for label, mode, auto_portals, lt03, expected_counts in cases:
                with self.subTest(case=label):
                    child_dir = tmpdir / label
                    out_exr = child_dir / f"{label}.exr"
                    script = f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
import test_bevel_auto_portals as T
import bevel_device_check
import bpy

scene = T._build_interior_sky_room(res_x=48, res_y=48, samples=8)
T._configure_auto_portals(scene, {mode!r}, {auto_portals!r}, lt03_glass_shadows={lt03!r})
bevel_device_check.enable_device(scene, {backend!r})
scene.render.filepath = {str(out_exr)!r}
bpy.ops.render.render(write_still=True)
"""
                    proc = _run_child_script(child_dir, f"run_{label}.py", script)
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"{label} child failed (rc={proc.returncode}):\n{proc.stdout}",
                    )
                    placed = _parse_placed_portals(proc.stdout)
                    print(f"  [log/{label}] placed={placed}", flush=True)
                    self.assertEqual(
                        placed,
                        expected_counts,
                        f"{label}: expected auto-portal counts {expected_counts}, got {placed}",
                    )

    # ------------------------------------------------------------------
    # 2. Unbiased Mean-Luma Parity & Interior Noise Reduction
    # ------------------------------------------------------------------
    def test_02_unbiased_parity_and_noise_reduction(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bevel_autoportals_parity_") as tmp:
            tmpdir = Path(tmp)
            for backend in self.backends:
                with self.subTest(backend=backend):
                    # High-SPP unbiased reference (256 spp with portals for very low variance).
                    scene_ref = _build_interior_sky_room(
                        res_x=96, res_y=96, samples=256, glass_ior=1.5
                    )
                    _configure_auto_portals(scene_ref, 'BEVEL', True, lt03_glass_shadows=False)
                    img_ref = _render_rgba(scene_ref, backend, tmpdir, f"ref_{backend}")
                    M.assert_finite_nonblack(img_ref, f"ref/{backend}")

                    # Matched-SPP (128 spp) unbiased mean-luma parity vs Stock (no portal).
                    scene_stock_hi = _build_interior_sky_room(
                        res_x=96, res_y=96, samples=128, glass_ior=1.5
                    )
                    _configure_auto_portals(scene_stock_hi, 'STOCK', False)
                    img_stock_hi = _render_rgba(scene_stock_hi, backend, tmpdir, f"stock128_{backend}")
                    M.assert_finite_nonblack(img_stock_hi, f"stock128/{backend}")

                    scene_auto_hi = _build_interior_sky_room(
                        res_x=96, res_y=96, samples=128, glass_ior=1.5
                    )
                    _configure_auto_portals(scene_auto_hi, 'BEVEL', True, lt03_glass_shadows=False)
                    img_auto_hi = _render_rgba(scene_auto_hi, backend, tmpdir, f"auto128_{backend}")
                    M.assert_finite_nonblack(img_auto_hi, f"auto128/{backend}")

                    luma_bias_pct = _mean_signed_luma_pct(img_auto_hi, img_stock_hi)

                    # Also verify exact parity against Stock + Manual Portal on real IOR=1.5 glass.
                    scene_manual_15 = _build_interior_sky_room(
                        res_x=96, res_y=96, samples=64, glass_ior=1.5, with_manual_portal=True
                    )
                    _configure_auto_portals(scene_manual_15, 'STOCK', False)
                    img_manual_15 = _render_rgba(
                        scene_manual_15, backend, tmpdir, f"manual15_{backend}"
                    )
                    scene_auto_15 = _build_interior_sky_room(
                        res_x=96, res_y=96, samples=64, glass_ior=1.5
                    )
                    _configure_auto_portals(scene_auto_15, 'BEVEL', True, lt03_glass_shadows=False)
                    img_auto_15 = _render_rgba(scene_auto_15, backend, tmpdir, f"auto15_{backend}")
                    manual_bias_pct = _mean_signed_luma_pct(img_auto_15, img_manual_15)

                    # Low-SPP (16 spp) noise comparison: no portals vs auto-portals vs reference.
                    scene_no_lo = _build_interior_sky_room(
                        res_x=96, res_y=96, samples=16, glass_ior=1.5
                    )
                    _configure_auto_portals(scene_no_lo, 'BEVEL', False, lt03_glass_shadows=False)
                    img_no_lo = _render_rgba(scene_no_lo, backend, tmpdir, f"noportal16_{backend}")
                    M.assert_finite_nonblack(img_no_lo, f"noportal16/{backend}")

                    scene_auto_lo = _build_interior_sky_room(
                        res_x=96, res_y=96, samples=16, glass_ior=1.5
                    )
                    _configure_auto_portals(scene_auto_lo, 'BEVEL', True, lt03_glass_shadows=False)
                    img_auto_lo = _render_rgba(scene_auto_lo, backend, tmpdir, f"auto16_{backend}")
                    M.assert_finite_nonblack(img_auto_lo, f"auto16/{backend}")

                    peak = max(float(np.percentile(img_ref[..., :3], 99.5)), 1.0)
                    mse_no = _mse_rgb(img_no_lo, img_ref)
                    mse_auto = _mse_rgb(img_auto_lo, img_ref)
                    psnr_no = M.psnr_db(img_no_lo, img_ref, peak=peak)
                    psnr_auto = M.psnr_db(img_auto_lo, img_ref, peak=peak)

                    print(
                        f"  [parity/{backend}] luma_bias(vs_stock)={luma_bias_pct:+.3f}%, "
                        f"luma_bias(ior1.5_vs_manual_portal)={manual_bias_pct:+.3f}%, "
                        f"mse(16spp): no_portal={mse_no:.6f} -> auto_portal={mse_auto:.6f}, "
                        f"psnr(16spp): {psnr_no:.2f} dB -> {psnr_auto:.2f} dB",
                        flush=True,
                    )

                    self.assertLess(
                        abs(luma_bias_pct),
                        2.0,
                        f"{backend}: auto-portal luma bias {luma_bias_pct:+.3f}% >= 2.0%",
                    )
                    self.assertLess(
                        abs(manual_bias_pct),
                        2.0,
                        f"{backend}: IOR=1.5 auto-portal vs manual portal bias "
                        f"{manual_bias_pct:+.3f}% >= 2.0%",
                    )
                    self.assertLess(
                        mse_auto,
                        mse_no,
                        f"{backend}: expected lower interior MSE with auto-portals "
                        f"({mse_auto:.6f} vs {mse_no:.6f})",
                    )
                    self.assertGreater(
                        psnr_auto,
                        psnr_no + 0.5,
                        f"{backend}: expected >= 0.5 dB PSNR improvement with auto-portals "
                        f"({psnr_auto:.2f} vs {psnr_no:.2f} dB)",
                    )

                    # Exact Stock bit-identity on CPU when bevel_auto_portals=False.
                    if backend == "CPU":
                        scene_stock_lo = _build_interior_sky_room(
                            res_x=96, res_y=96, samples=16, glass_ior=1.5
                        )
                        _configure_auto_portals(scene_stock_lo, 'STOCK', False)
                        img_stock_lo = _render_rgba(
                            scene_stock_lo, backend, tmpdir, f"stock16_{backend}"
                        )
                        diff_max = M.max_abs(img_no_lo, img_stock_lo)
                        self.assertEqual(
                            diff_max,
                            0.0,
                            f"CPU Stock vs BEVEL(auto_portals=False) max_abs={diff_max} != 0.0",
                        )

    # ------------------------------------------------------------------
    # 3. Classroom-Pattern Safety (Black World & Emissive Window -> 0 Portals)
    # ------------------------------------------------------------------
    def test_03_classroom_pattern_zero_portals(self) -> None:
        backend = self.backends[0]
        with tempfile.TemporaryDirectory(prefix="bevel_autoportals_classroom_") as tmp:
            tmpdir = Path(tmp)
            # Case A: Classroom pattern (black world 0,0,0 strength 0 + emissive window + glass pane).
            child_a = tmpdir / "black_world"
            script_a = f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
import test_bevel_auto_portals as T
import bevel_device_check
import bpy

scene = T._build_interior_sky_room(
    res_x=48, res_y=48, samples=8,
    sky_color=(0.0, 0.0, 0.0), sky_strength=0.0,
    with_glass_window=False, emissive_window=True,
)
# Also place an interior architectural glass pane to prove black world vetoes all portals.
mat_glass = T._make_arch_glass_mat("InteriorGlass")
T._add_quad(
    scene, "InteriorGlassPane",
    [(-0.5, 1.0, 0.5), (0.5, 1.0, 0.5), (0.5, 1.0, 1.5), (-0.5, 1.0, 1.5)],
    mat_glass,
)
T._configure_auto_portals(scene, 'BEVEL', True, lt03_glass_shadows=True)
bevel_device_check.enable_device(scene, {backend!r})
scene.render.filepath = {str(child_a / "classroom.exr")!r}
bpy.ops.render.render(write_still=True)
"""
            proc_a = _run_child_script(child_a, "run_classroom_black.py", script_a)
            self.assertEqual(proc_a.returncode, 0, f"Classroom child failed:\n{proc_a.stdout}")
            placed_a = _parse_placed_portals(proc_a.stdout)
            print(f"  [classroom/black_world] placed={placed_a}", flush=True)
            self.assertEqual(placed_a, [], f"Expected 0 portals on black world, got {placed_a}")

            # Case B: Bright sky + emissive window mesh only (no arch-glass) -> 0 portals.
            child_b = tmpdir / "emissive_window"
            script_b = f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
import test_bevel_auto_portals as T
import bevel_device_check
import bpy

scene = T._build_interior_sky_room(
    res_x=48, res_y=48, samples=8,
    sky_color=(0.8, 0.9, 1.0), sky_strength=8.0,
    with_glass_window=False, emissive_window=True,
)
T._configure_auto_portals(scene, 'BEVEL', True, lt03_glass_shadows=True)
bevel_device_check.enable_device(scene, {backend!r})
scene.render.filepath = {str(child_b / "emissive.exr")!r}
bpy.ops.render.render(write_still=True)
"""
            proc_b = _run_child_script(child_b, "run_emissive_window.py", script_b)
            self.assertEqual(proc_b.returncode, 0, f"Emissive child failed:\n{proc_b.stdout}")
            placed_b = _parse_placed_portals(proc_b.stdout)
            print(f"  [classroom/emissive_window] placed={placed_b}", flush=True)
            self.assertEqual(placed_b, [], f"Expected 0 portals on emissive mesh, got {placed_b}")

    # ------------------------------------------------------------------
    # 4. Manual Portal Non-Override
    # ------------------------------------------------------------------
    def test_04_manual_portal_respected(self) -> None:
        backend = self.backends[0]
        with tempfile.TemporaryDirectory(prefix="bevel_autoportals_manual_") as tmp:
            child_dir = Path(tmp) / "manual"
            script = f"""
import sys
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
import test_bevel_auto_portals as T
import bevel_device_check
import bpy

scene = T._build_interior_sky_room(
    res_x=48, res_y=48, samples=8,
    with_glass_window=True, with_manual_portal=True,
)
T._configure_auto_portals(scene, 'BEVEL', True, lt03_glass_shadows=True)
bevel_device_check.enable_device(scene, {backend!r})
scene.render.filepath = {str(child_dir / "manual.exr")!r}
bpy.ops.render.render(write_still=True)
"""
            proc = _run_child_script(child_dir, "run_manual_portal.py", script)
            self.assertEqual(proc.returncode, 0, f"Manual portal child failed:\n{proc.stdout}")
            placed = _parse_placed_portals(proc.stdout)
            print(f"  [manual_portal] placed={placed}", flush=True)
            self.assertEqual(
                placed,
                [],
                f"Expected 0 auto-portals when manual user portal exists, got {placed}",
            )


def _parse_args(argv: list[str]) -> tuple[list[str], list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", action="append", default=[])
    known, rest = parser.parse_known_args(argv)
    return [d.upper() for d in known.device], rest


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    devices, unittest_args = _parse_args(argv)
    global REQUESTED_DEVICES
    REQUESTED_DEVICES = devices

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBevelAutoPortals)
    verbosity = 2 if "-v" in unittest_args or "--verbose" in unittest_args else 1
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
