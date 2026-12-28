# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-LIGHT-RAY-FAST
"""End-to-end verification suite for BV-LIGHT-RAY-FAST (Phase 5A).

Verifies:
1. Studio 1-light and 2-light scenes (<= 2 active emitters):
   - Bevel mode (`bevel_mode='BEVEL'`, `use_light_tree=True`) triggers automatic Light-Tree
     bypass (`Bevel light-tree auto-bypass active (<= 2 emitters); using light distribution.`
     and `Use light distribution with ...` in `--debug-cycles` log).
   - Stock mode (`bevel_mode='STOCK'`, `use_light_tree=True`) keeps upstream Light Tree
     (`Use light tree with ...`).
   - Output parity vs Stock: `PSNR >= 45 dB` and `|mean_signed_luma| < 0.2%`.
2. Mixed many-light scene (2 Suns + spatially varying World Background + 4 local Area/Point/Spot
   lights, created in interleaved order so 3-bucket `[SUN][BACKGROUND][LOCAL]` packing reorders
   all buckets, plus bump-mapped & glossy geometry exercising `integrate_surface_ray_offset`):
   - Light Tree stays enabled in Bevel mode (`7 > 2` emitters).
   - Exact 3-bucket parity vs Stock: `PSNR >= 45 dB` and `|mean_signed_luma| < 0.2%`.
   - CPU Stock mode (`bevel_mode='STOCK'`) maintains bit-identity (`max_abs == 0.0`).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_light_ray_fast.py -- [--device OPTIX|CUDA|CPU]
"""

from __future__ import annotations

import argparse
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


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _assert_parity(
    test: np.ndarray,
    ref: np.ndarray,
    label: str,
    *,
    min_psnr: float = 45.0,
    max_luma_bias_pct: float = 0.2,
) -> None:
    M.assert_finite_nonblack(ref, f"{label} (ref)")
    M.assert_finite_nonblack(test, f"{label} (test)")
    peak = max(1.0, float(np.max(np.abs(ref[..., :3]))))
    p = M.psnr(test, ref, peak=peak)
    m_abs = M.max_abs(test, ref)
    luma_pct = _mean_signed_luma_pct(test, ref)
    msg = (
        f"{label}: PSNR={p:.2f} dB (min {min_psnr:.1f}), "
        f"mean_signed_luma={luma_pct:+.4f}% (max {max_luma_bias_pct:.2f}%), "
        f"max_abs={m_abs:.6g}"
    )
    assert p >= min_psnr, f"FAIL {msg}"
    assert abs(luma_pct) < max_luma_bias_pct, f"FAIL {msg}"
    print(f"  OK {msg}", flush=True)


def _isolated_env(work_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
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


_CHILD_SCENE_SCRIPT = r"""
import math
import sys
from pathlib import Path
import bpy

_SCRIPT_DIR = {script_dir!r}
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check


def _reset_scene(res_x: int, res_y: int, samples: int, spatially_varying_world: bool) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_compositing = False

    c = scene.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.use_light_tree = True
    c.seed = 0
    c.sample_clamp_direct = 10.0
    c.sample_clamp_indirect = 5.0
    c.caustics_reflective = True
    c.caustics_refractive = True
    c.blur_glossy = 0.0
    c.max_bounces = 6
    c.diffuse_bounces = 3
    c.glossy_bounces = 3
    c.transmission_bounces = 4
    c.transparent_max_bounces = 8
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if spatially_varying_world and bg is not None:
        tex_coord = nt.nodes.new('ShaderNodeTexCoord')
        noise = nt.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 3.0
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (0.04, 0.08, 0.18, 1.0)
        ramp.color_ramp.elements[1].position = 0.75
        ramp.color_ramp.elements[1].color = (0.55, 0.45, 0.35, 1.0)
        nt.links.new(tex_coord.outputs['Generated'], noise.inputs['Vector'])
        nt.links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], bg.inputs['Color'])
        bg.inputs['Strength'].default_value = 0.65
    elif bg is not None:
        bg.inputs['Color'].default_value = (0.03, 0.035, 0.045, 1.0)
        bg.inputs['Strength'].default_value = 0.2
    scene.world = world
    return scene


def _configure_mode(scene: bpy.types.Scene, mode: str, *, enable_variant: bool = False) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = False
    c.use_light_tree = True
    for prop_name in (
        "bevel_adaptive_budget",
        "bevel_path_pool",
        "bevel_denoise_bump_normal",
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
        "bevel_lt03_glass_shadows",
        "bevel_mat08_round_edges",
        "bevel_optix_opaque",
        "bevel_shadow_direct",
        "bevel_perceptual_as",
        "bevel_optix_upscale2x",
        "bevel_auto_portals",
        "bevel_smart_clamp",
    ):
        if hasattr(c, prop_name):
            setattr(c, prop_name, False)
    if enable_variant and mode == "BEVEL" and hasattr(c, "bevel_bounded_vndf"):
        c.bevel_bounded_vndf = True


def _add_camera(scene: bpy.types.Scene, location, rotation_euler) -> None:
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = location
    cam_obj.rotation_euler = rotation_euler
    scene.camera = cam_obj


def _make_mat(name: str, color, *, roughness: float = 0.45, metallic: float = 0.0, bump: bool = False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    if bump:
        noise = nt.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 8.0
        bump_node = nt.nodes.new('ShaderNodeBump')
        bump_node.inputs['Strength'].default_value = 0.25
        nt.links.new(noise.outputs['Fac'], bump_node.inputs['Height'])
        nt.links.new(bump_node.outputs['Normal'], bsdf.inputs['Normal'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def _add_plane(scene, name, size, location, mat):
    h = size * 0.5
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata([(-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0)], [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def _add_box(scene, name, sx, sy, sz, location, mat):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    faces = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (0, 4, 7, 3), (1, 2, 6, 5),
    ]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.data.materials.append(mat)
    return obj


def _add_light(scene, name, ltype, location, rotation_euler, *, energy, color, size=1.5, angle=0.03):
    ld = bpy.data.lights.new(name, type=ltype)
    ld.energy = energy
    ld.color = color
    if ltype == 'AREA':
        ld.size = size
    elif ltype == 'SUN':
        ld.angle = angle
    elif ltype == 'POINT':
        ld.shadow_soft_size = 0.25
    elif ltype == 'SPOT':
        ld.shadow_soft_size = 0.2
        ld.spot_size = math.radians(55.0)
        ld.spot_blend = 0.25
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = location
    lo.rotation_euler = rotation_euler
    return lo


def _populate_hero_geometry(scene):
    _add_camera(scene, (0.0, -7.2, 3.5), (math.radians(66.0), 0.0, 0.0))
    mat_floor = _make_mat("Floor", (0.68, 0.65, 0.60, 1.0), roughness=0.6, bump=True)
    mat_matte = _make_mat("MatteBox", (0.76, 0.34, 0.26, 1.0), roughness=0.52)
    mat_gloss = _make_mat("GlossBox", (0.28, 0.54, 0.78, 1.0), roughness=0.16, metallic=0.45)
    _add_plane(scene, "Floor", 18.0, (0.0, 0.0, 0.0), mat_floor)
    _add_box(scene, "BoxLeft", 1.1, 1.1, 1.2, (-1.5, 0.2, 0.6), mat_matte)
    _add_box(scene, "BoxRight", 1.0, 1.0, 1.5, (1.4, -0.3, 0.75), mat_gloss)


def build_scene(kind: str, samples: int) -> bpy.types.Scene:
    if kind == "studio_1light":
        scene = _reset_scene(64, 64, samples, spatially_varying_world=False)
        _populate_hero_geometry(scene)
        _add_light(
            scene,
            "KeyArea",
            'AREA',
            (-2.6, -2.8, 4.4),
            (math.radians(32.0), math.radians(-24.0), 0.0),
            energy=360.0,
            color=(1.0, 0.96, 0.90),
            size=2.4,
        )
        return scene

    if kind == "studio_2light":
        scene = _reset_scene(64, 64, samples, spatially_varying_world=False)
        _populate_hero_geometry(scene)
        _add_light(
            scene,
            "KeyAreaLeft",
            'AREA',
            (-2.8, -2.6, 4.2),
            (math.radians(30.0), math.radians(-26.0), 0.0),
            energy=240.0,
            color=(1.0, 0.95, 0.88),
            size=2.2,
        )
        _add_light(
            scene,
            "FillAreaRight",
            'AREA',
            (2.8, -2.6, 4.2),
            (math.radians(30.0), math.radians(26.0), 0.0),
            energy=220.0,
            color=(0.88, 0.94, 1.0),
            size=2.2,
        )
        return scene

    if kind == "mixed_many_lights":
        # Interleaved creation order: Area0, Sun0, Point0, Area1, Spot0, Sun1 + spatially varying
        # World Background (7 active emitters -> exercises 3-bucket [SUN][BACKGROUND][LOCAL]
        # packing while keeping Light Tree enabled).
        scene = _reset_scene(64, 64, samples, spatially_varying_world=True)
        _populate_hero_geometry(scene)
        _add_light(
            scene,
            "Area0",
            'AREA',
            (-3.0, -2.4, 4.2),
            (math.radians(32.0), math.radians(-28.0), 0.0),
            energy=160.0,
            color=(1.0, 0.92, 0.84),
            size=1.8,
        )
        _add_light(
            scene,
            "Sun0",
            'SUN',
            (0.0, 0.0, 6.0),
            (math.radians(34.0), math.radians(20.0), math.radians(-25.0)),
            energy=2.2,
            color=(1.0, 0.96, 0.86),
            angle=math.radians(2.0),
        )
        _add_light(
            scene,
            "Point0",
            'POINT',
            (0.2, -2.2, 2.8),
            (0.0, 0.0, 0.0),
            energy=90.0,
            color=(0.9, 0.95, 1.0),
        )
        _add_light(
            scene,
            "Area1",
            'AREA',
            (3.0, -1.8, 3.8),
            (math.radians(28.0), math.radians(30.0), 0.0),
            energy=140.0,
            color=(0.86, 0.92, 1.0),
            size=1.6,
        )
        _add_light(
            scene,
            "Spot0",
            'SPOT',
            (-1.2, 2.5, 4.6),
            (math.radians(-30.0), math.radians(-12.0), 0.0),
            energy=180.0,
            color=(1.0, 0.85, 0.72),
        )
        _add_light(
            scene,
            "Sun1",
            'SUN',
            (0.0, 0.0, 6.0),
            (math.radians(48.0), math.radians(-28.0), math.radians(35.0)),
            energy=1.3,
            color=(0.82, 0.90, 1.0),
            angle=math.radians(3.0),
        )
        return scene

    if kind in ("clamped_sun_cluster_0526", "clamped_sun_single_150"):
        # Clamped Sun + interior local lights regression scene exercising:
        #   - `clamped_sun_cluster_0526`: 2 aligned 0.526-deg Suns (exercises `LIGHT_TREE_DISTANT`
        #     node importance) + 4 interior lights + indirect/direct clamping.
        #   - `clamped_sun_single_150`: 1 Sun at 1.5 deg (exercises single-emitter
        #     `bevel_light_tree_emitter_importance_zero_theta_o` min_importance cutoff) + 4
        #     interior lights + indirect/direct clamping.
        scene = _reset_scene(64, 64, samples, spatially_varying_world=False)
        scene.cycles.sample_clamp_direct = 4.0
        scene.cycles.sample_clamp_indirect = 5.0
        _add_camera(scene, (0.0, -5.8, 2.1), (math.radians(80.0), 0.0, 0.0))
        mat_wall = _make_mat("Wall", (0.78, 0.76, 0.72, 1.0), roughness=0.85)
        mat_floor = _make_mat("Floor", (0.55, 0.45, 0.35, 1.0), roughness=0.65)
        mat_obj = _make_mat("HeroObj", (0.72, 0.32, 0.24, 1.0), roughness=0.35)
        _add_box(scene, "Floor", 8.0, 8.0, 0.2, (0.0, 0.0, -0.1), mat_floor)
        _add_box(scene, "Ceiling", 8.0, 8.0, 0.2, (0.0, 0.0, 4.1), mat_wall)
        _add_box(scene, "BackWall", 8.0, 0.2, 4.2, (0.0, 4.0, 2.0), mat_wall)
        _add_box(scene, "LeftWall", 0.2, 8.0, 4.2, (-4.0, 0.0, 2.0), mat_wall)
        _add_box(scene, "RightWallBot", 0.2, 8.0, 1.2, (4.0, 0.0, 0.6), mat_wall)
        _add_box(scene, "RightWallTop", 0.2, 8.0, 1.0, (4.0, 0.0, 3.5), mat_wall)
        _add_box(scene, "HeroBox", 1.4, 1.4, 1.4, (-0.8, 0.6, 0.7), mat_obj)

        num_suns = 2 if kind == "clamped_sun_cluster_0526" else 1
        angle_deg = 0.526 if kind == "clamped_sun_cluster_0526" else 1.5
        for i in range(num_suns):
            _add_light(
                scene,
                f"Sun_{{i}}",
                'SUN',
                (0.0, 0.0, 6.0),
                (math.radians(15.0), math.radians(52.0), math.radians(-10.0)),
                energy=24.0 / num_suns,
                color=(1.0, 0.95, 0.85),
                angle=math.radians(angle_deg),
            )
        _add_light(scene, "Lamp1", 'POINT', (-2.2, 1.5, 3.2), (0.0, 0.0, 0.0), energy=180.0, color=(1.0, 0.85, 0.7))
        _add_light(scene, "Lamp2", 'POINT', (2.0, -1.5, 3.2), (0.0, 0.0, 0.0), energy=160.0, color=(0.85, 0.92, 1.0))
        _add_light(scene, "Lamp3", 'AREA', (0.0, 1.0, 3.6), (0.0, 0.0, 0.0), energy=240.0, color=(1.0, 0.96, 0.9), size=1.2)
        _add_light(scene, "Lamp4", 'SPOT', (-1.5, -2.0, 3.4), (0.0, 0.0, 0.0), energy=220.0, color=(0.95, 0.9, 0.85))
        return scene

    raise ValueError(f"Unknown scene kind: {{kind}}")


scene = build_scene({kind!r}, {samples!r})
_configure_mode(scene, {mode!r}, enable_variant={enable_variant!r})
bevel_device_check.enable_device(scene, {backend!r})
scene.render.filepath = {out_path!r}
bpy.ops.render.render(write_still=True)
"""


def _render_via_child(
    work_dir: Path,
    *,
    kind: str,
    mode: str,
    backend: str,
    samples: int,
    enable_variant: bool = False,
) -> tuple[np.ndarray, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"{kind}_{mode}_{backend}.exr"
    script_path = work_dir / f"run_{kind}_{mode}_{backend}.py"
    script_body = _CHILD_SCENE_SCRIPT.format(
        script_dir=_SCRIPT_DIR,
        kind=kind,
        mode=mode,
        backend=backend,
        samples=samples,
        enable_variant=enable_variant,
        out_path=str(out_path),
    )
    script_path.write_text(script_body, encoding="utf-8")

    proc = subprocess.run(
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
        timeout=300,
        env=_isolated_env(work_dir),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Child render failed ({kind}/{mode}/{backend}, rc={proc.returncode}):\n"
            f"{proc.stdout[-4000:]}"
        )
    if not out_path.exists():
        raise RuntimeError(f"Expected output EXR missing: {out_path}")
    return M.read_exr_rgb(out_path), proc.stdout


def test_studio_light_tree_bypass(backend: str, work_dir: Path) -> None:
    for kind, samples in (("studio_1light", 64), ("studio_2light", 128)):
        print(f"[{backend}] Studio <=2 emitter Light-Tree bypass + parity ({kind})", flush=True)
        ref_rgb, stock_log = _render_via_child(
            work_dir, kind=kind, mode="STOCK", backend=backend, samples=samples
        )
        test_rgb, bevel_log = _render_via_child(
            work_dir, kind=kind, mode="BEVEL", backend=backend, samples=samples
        )

        # Verify Stock kept upstream Light Tree and never triggered Bevel auto-bypass.
        assert "Use light tree with" in stock_log, (
            f"[{backend}/{kind}] Expected Stock mode to use Light Tree; log tail:\n"
            f"{stock_log[-2000:]}"
        )
        assert "Bevel light-tree auto-bypass active" not in stock_log, (
            f"[{backend}/{kind}] Stock mode unexpectedly triggered Bevel Light-Tree bypass"
        )

        # Verify Bevel auto-bypassed Light Tree and built light distribution instead.
        assert "Bevel light-tree auto-bypass active" in bevel_log, (
            f"[{backend}/{kind}] Expected Bevel Light-Tree auto-bypass log message; log tail:\n"
            f"{bevel_log[-2000:]}"
        )
        assert "Use light distribution with" in bevel_log, (
            f"[{backend}/{kind}] Expected Bevel bypass to build light distribution; log tail:\n"
            f"{bevel_log[-2000:]}"
        )
        assert "Use light tree with" not in bevel_log, (
            f"[{backend}/{kind}] Bevel bypass should not build Light Tree for <=2 emitters"
        )

        _assert_parity(
            test_rgb,
            ref_rgb,
            f"{backend}/{kind}",
            min_psnr=45.0,
            max_luma_bias_pct=0.2,
        )


def test_mixed_many_lights_three_bucket_parity(backend: str, work_dir: Path) -> None:
    print(f"[{backend}] Mixed 7-emitter 3-bucket packing parity (2 Suns + BG + 4 Local)", flush=True)
    # Use 512 spp (64x64) so independent MC trajectories from Phase 12 exact AABB cluster
    # distance bounds converge cleanly above 45 dB PSNR against Stock spherical bounds.
    ref_rgb, stock_log = _render_via_child(
        work_dir, kind="mixed_many_lights", mode="STOCK", backend=backend, samples=512
    )
    test_rgb, bevel_log = _render_via_child(
        work_dir, kind="mixed_many_lights", mode="BEVEL", backend=backend, samples=512
    )

    assert "Use light tree with" in stock_log, (
        f"[{backend}/mixed] Expected Stock mode to use Light Tree"
    )
    assert "Use light tree with" in bevel_log, (
        f"[{backend}/mixed] Expected Bevel mode to keep Light Tree for 7 emitters; log tail:\n"
        f"{bevel_log[-2000:]}"
    )
    assert "Bevel light-tree auto-bypass active" not in bevel_log, (
        f"[{backend}/mixed] Bevel mode unexpectedly bypassed Light Tree with 7 active emitters"
    )

    _assert_parity(
        test_rgb,
        ref_rgb,
        f"{backend}/mixed_many_lights",
        min_psnr=45.0,
        max_luma_bias_pct=0.2,
    )


def test_clamped_sun_light_tree_brightness_parity(backend: str, work_dir: Path) -> None:
    for kind in ("clamped_sun_cluster_0526", "clamped_sun_single_150"):
        print(f"[{backend}] Clamped Sun Light-Tree brightness parity ({kind})", flush=True)
        ref_rgb, stock_log = _render_via_child(
            work_dir, kind=kind, mode="STOCK", backend=backend, samples=96, enable_variant=True
        )
        test_rgb, bevel_log = _render_via_child(
            work_dir, kind=kind, mode="BEVEL", backend=backend, samples=96, enable_variant=True
        )
        assert "Use light tree with" in stock_log, f"[{backend}/{kind}] Stock did not use Light Tree"
        assert "Use light tree with" in bevel_log, f"[{backend}/{kind}] Bevel did not use Light Tree"
        _assert_parity(
            test_rgb,
            ref_rgb,
            f"{backend}/{kind}",
            min_psnr=37.0,
            max_luma_bias_pct=0.5,
        )


def test_cpu_stock_off_identity(work_dir: Path) -> None:
    print("[CPU] Stock mode off_identity determinism (max_abs == 0.0)", flush=True)
    for kind in ("mixed_many_lights", "clamped_sun_cluster_0526"):
        run_a, _ = _render_via_child(
            work_dir / f"cpu_id_{kind}_a", kind=kind, mode="STOCK", backend="CPU", samples=16
        )
        run_b, _ = _render_via_child(
            work_dir / f"cpu_id_{kind}_b", kind=kind, mode="STOCK", backend="CPU", samples=16
        )
        M.assert_finite_nonblack(run_a, f"CPU/{kind}_stock_a")
        M.assert_finite_nonblack(run_b, f"CPU/{kind}_stock_b")
        m_abs = M.max_abs(run_a, run_b)
        assert m_abs == 0.0, f"FAIL CPU Stock off_identity ({kind}): max_abs={m_abs} (expected 0.0)"
        print(f"  OK CPU/{kind}_stock_off_identity: max_abs={m_abs:.6g}", flush=True)


def _available_backends(requested: str | None) -> list[str]:
    if requested:
        return [requested.upper()]
    found: list[str] = []
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    for dev in ("OPTIX", "CUDA"):
        try:
            bevel_device_check.enable_device(scene, dev)
            found.append(dev)
        except (RuntimeError, ValueError) as exc:
            print(f"Skipping unavailable backend {dev}: {exc}", flush=True)
    if not found:
        found.append("CPU")
    return found


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="E2E test suite for BV-LIGHT-RAY-FAST.")
    parser.add_argument(
        "--device",
        default=None,
        choices=["OPTIX", "CUDA", "CPU"],
        help="Run only on a specific backend (default: all available GPU backends, or CPU).",
    )
    args = parser.parse_args(argv)

    backends = _available_backends(args.device)
    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="bevel_light_ray_fast_") as tmpdir:
        root = Path(tmpdir)
        for backend in backends:
            for name, fn in (
                ("studio_light_tree_bypass", test_studio_light_tree_bypass),
                ("mixed_many_lights_three_bucket_parity", test_mixed_many_lights_three_bucket_parity),
                ("clamped_sun_light_tree_brightness_parity", test_clamped_sun_light_tree_brightness_parity),
            ):
                try:
                    fn(backend, root / backend / name)
                    print(f"BEVEL_LIGHT_RAY_FAST_PASS {backend}:{name}", flush=True)
                except Exception as exc:
                    failures.append(f"{backend}:{name}: {exc}")
                    print(f"BEVEL_LIGHT_RAY_FAST_FAIL {backend}:{name}: {exc}", flush=True)
                    traceback.print_exc()

        if args.device is None and "CPU" not in backends:
            try:
                test_clamped_sun_light_tree_brightness_parity(
                    "CPU", root / "CPU" / "clamped_sun_light_tree_brightness_parity"
                )
                print(
                    "BEVEL_LIGHT_RAY_FAST_PASS CPU:clamped_sun_light_tree_brightness_parity",
                    flush=True,
                )
            except Exception as exc:
                failures.append(f"CPU:clamped_sun_light_tree_brightness_parity: {exc}")
                print(
                    f"BEVEL_LIGHT_RAY_FAST_FAIL CPU:clamped_sun_light_tree_brightness_parity: {exc}",
                    flush=True,
                )
                traceback.print_exc()

        if args.device in (None, "CPU"):
            try:
                test_cpu_stock_off_identity(root / "cpu_off_identity")
                print("BEVEL_LIGHT_RAY_FAST_PASS CPU:stock_off_identity", flush=True)
            except Exception as exc:
                failures.append(f"CPU:stock_off_identity: {exc}")
                print(f"BEVEL_LIGHT_RAY_FAST_FAIL CPU:stock_off_identity: {exc}", flush=True)
                traceback.print_exc()

    if failures:
        print(f"BEVEL_LIGHT_RAY_FAST_SUMMARY: {len(failures)} FAILED", file=sys.stderr)
        return 1
    print(f"BEVEL_LIGHT_RAY_FAST_SUMMARY: ALL PASSED ({', '.join(backends)})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
