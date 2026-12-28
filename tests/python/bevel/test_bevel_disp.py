# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""End-to-end Blender Python test suite for BV-DISP (One-Switch, Shot-Frozen, Crack-Free
Adaptive Displacement — CPU/Host tessellation & displacement).

Verifies:
1. 1-Switch Displacement (`bevel_disp_one_switch = True`) produces real displaced silhouette and
   grazing self-shadowing without requiring a trailing Subdivision modifier (compared vs flat
   Bump-only).
2. Shot-Frozen Orbit Test (`bevel_disp_shot_freeze = True`): orbiting camera around a displaced
   hero object across animation frames produces stable, shimmer-free radiance with zero NaNs/Infs.
3. Legacy `DISPLACE_BUMP`-only material safety (`bevel_disp_linked = False`): legacy Bump-only
   materials NEVER auto-subdivide or explode memory (matching Stock Bump-only silhouette).
4. Stock mode CPU bit-identical fallback (`bevel_mode = 'STOCK'` -> `max_abs == 0.0`).
5. CPU vs GPU (CUDA / OPTIX / METAL) parity on adaptive displaced geometry.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile
import traceback

import bmesh
import bpy
from mathutils import Vector
import numpy as np

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import bevel_device_check
import bevel_metrics


def _reset_scene(res_x: int = 128, res_y: int = 128, samples: int = 32) -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.shading_system = False

    world = bpy.data.worlds.new("World")
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs[0].default_value = (0.04, 0.05, 0.07, 1.0)
            bg.inputs[1].default_value = 0.2
    scene.world = world
    return scene


def _configure_disp_mode(
    scene: bpy.types.Scene,
    bevel_mode: str,
    shot_freeze: bool = False,
    vram_budget_mb: int = 1024,
) -> None:
    """Configure Bevel switches to isolate BV-DISP cleanly."""
    c = scene.cycles
    if hasattr(c, "bevel_mode"):
        c.bevel_mode = bevel_mode
    if hasattr(c, "bevel_animated_seed"):
        c.bevel_animated_seed = False
    if hasattr(c, "bevel_adaptive_budget"):
        c.bevel_adaptive_budget = False
    if hasattr(c, "bevel_omm"):
        c.bevel_omm = False
    if hasattr(c, "bevel_bounded_vndf"):
        c.bevel_bounded_vndf = False
    if hasattr(c, "bevel_glass_shadow"):
        c.bevel_glass_shadow = False
    if hasattr(c, "bevel_turbo_transport"):
        c.bevel_turbo_transport = False
    if hasattr(c, "bevel_fast_volume_indirect"):
        c.bevel_fast_volume_indirect = False
    if hasattr(c, "bevel_disp_shot_freeze"):
        c.bevel_disp_shot_freeze = shot_freeze
    if hasattr(c, "bevel_disp_vram_budget_mb"):
        c.bevel_disp_vram_budget_mb = vram_budget_mb


def _add_camera(
    scene: bpy.types.Scene,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    lens: float = 50.0,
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


def _add_grazing_sun(
    scene: bpy.types.Scene,
    direction_euler: tuple[float, float, float] = (math.radians(78.0), 0.0, math.radians(-35.0)),
    energy: float = 4.0,
) -> bpy.types.Object:
    light_data = bpy.data.lights.new("Sun", type='SUN')
    light_data.energy = energy
    light_data.angle = math.radians(1.5)
    light_obj = bpy.data.objects.new("Sun", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.rotation_euler = direction_euler
    return light_obj


def _make_displaced_mat(
    name: str,
    displacement_method: str,
    one_switch: bool,
    linked: bool = False,
    scale: float = 0.35,
    max_subdivisions: int = 8,
    dicing_rate: float = 1.0,
    residual_bump: bool = True,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.displacement_method = displacement_method
    if hasattr(mat.cycles, "bevel_disp_one_switch"):
        mat.cycles.bevel_disp_one_switch = one_switch
    if hasattr(mat.cycles, "bevel_disp_linked"):
        mat.cycles.bevel_disp_linked = linked
    if hasattr(mat.cycles, "bevel_disp_max_subdivisions"):
        mat.cycles.bevel_disp_max_subdivisions = max_subdivisions
    if hasattr(mat.cycles, "bevel_disp_dicing_rate"):
        mat.cycles.bevel_disp_dicing_rate = dicing_rate
    if hasattr(mat.cycles, "bevel_disp_residual_bump"):
        mat.cycles.bevel_disp_residual_bump = residual_bump

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.65, 0.58, 0.50, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55

    # Deterministic wave pattern producing crisp ridges that cast strong grazing shadows and alter
    # the object silhouette when truly displaced.
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'X'
    wave.inputs["Scale"].default_value = 3.0
    wave.inputs["Distortion"].default_value = 0.0

    disp = nt.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Midlevel"].default_value = 0.0
    disp.inputs["Scale"].default_value = scale

    nt.links.new(tex_coord.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], disp.inputs["Height"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nt.links.new(disp.outputs["Displacement"], out.inputs["Displacement"])
    return mat


def _add_coarse_plane(
    scene: bpy.types.Scene,
    name: str,
    mat: bpy.types.Material,
    half_size: float = 1.5,
    grid_subdiv: int = 2,
) -> bpy.types.Object:
    """Create a coarse quad grid with NO Subdivision modifier (relies on 1-switch auto-subd)."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=grid_subdiv, y_segments=grid_subdiv, size=half_size)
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
    return obj


def _add_coarse_cube(
    scene: bpy.types.Scene,
    name: str,
    mat: bpy.types.Material,
    size: float = 1.6,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=size)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        face.smooth = True
        for loop in face.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (0.5 + co.x / (2.0 * size), 0.5 + co.y / (2.0 * size))
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def _render_rgb(scene: bpy.types.Scene, device: str, tmpdir: Path, tag: str) -> np.ndarray:
    bevel_device_check.enable_device(scene, device)
    out_path = tmpdir / f"{tag}.exr"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    img = bevel_metrics.read_exr_rgb(out_path)
    bevel_metrics.assert_finite_nonblack(img, label=tag)
    return img


def test_one_switch_silhouette_and_grazing_shadow(tmpdir: Path) -> None:
    """Test 1: 1-switch displacement produces real displaced silhouette & grazing self-shadowing
    without any Subdivision modifier (compared against flat Bump-only)."""
    scene_bump = _reset_scene(res_x=128, res_y=128, samples=16)
    _configure_disp_mode(scene_bump, 'BEVEL', shot_freeze=False)
    mat_bump = _make_displaced_mat(
        "MatBumpOnly",
        displacement_method='BUMP',
        one_switch=False,
        linked=False,
        scale=0.40,
    )
    _add_coarse_plane(scene_bump, "PlaneBump", mat_bump, half_size=1.5, grid_subdiv=2)
    _add_camera(scene_bump, (0.0, -3.6, 0.32), (0.0, 0.0, 0.12), lens=45.0)
    _add_grazing_sun(scene_bump)
    img_bump = _render_rgb(scene_bump, "CPU", tmpdir, "one_switch_bump_only")

    scene_disp = _reset_scene(res_x=128, res_y=128, samples=16)
    _configure_disp_mode(scene_disp, 'BEVEL', shot_freeze=False)
    mat_disp = _make_displaced_mat(
        "MatOneSwitch",
        displacement_method='BOTH',
        one_switch=True,
        linked=False,
        scale=0.40,
        max_subdivisions=7,
        dicing_rate=1.0,
    )
    _add_coarse_plane(scene_disp, "PlaneDisp", mat_disp, half_size=1.5, grid_subdiv=2)
    _add_camera(scene_disp, (0.0, -3.6, 0.32), (0.0, 0.0, 0.12), lens=45.0)
    _add_grazing_sun(scene_disp)
    img_disp = _render_rgb(scene_disp, "CPU", tmpdir, "one_switch_displaced")

    diff_l1 = float(np.mean(np.abs(img_disp - img_bump)))
    # OIIO EXR read is top-down (`row 0` = top of image), so `[:64]` is the upper silhouette band
    # and `[64:]` is the lower grazing plane surface (which darkens with real self-shadowing).
    upper_half_disp = float(np.mean(img_disp[:64, :, :]))
    upper_half_bump = float(np.mean(img_bump[:64, :, :]))
    lower_half_disp = float(np.mean(img_disp[64:, :, :]))
    lower_half_bump = float(np.mean(img_bump[64:, :, :]))
    print(
        f"  [one_switch] mean_abs_diff={diff_l1:.4f} upper_sil_disp={upper_half_disp:.4f} "
        f"upper_sil_bump={upper_half_bump:.4f} lower_disp={lower_half_disp:.4f} "
        f"lower_bump={lower_half_bump:.4f}",
        flush=True,
    )
    assert diff_l1 > 0.015, (
        f"Expected clear geometric displacement vs Bump-only, got diff_l1={diff_l1:.5f}"
    )
    assert (upper_half_disp > upper_half_bump + 0.005) or (lower_half_disp < lower_half_bump - 0.01), (
        "Expected displaced ridges to alter silhouette and/or cast real grazing self-shadows"
    )


def test_shot_frozen_orbit(tmpdir: Path) -> None:
    """Test 2: Shot-frozen camera orbit around a displaced hero cube stays shimmer-free."""
    scene = _reset_scene(res_x=96, res_y=96, samples=16)
    _configure_disp_mode(scene, 'BEVEL', shot_freeze=True)
    # Explicitly opt in to shot-frozen animation dicing (default is False for adaptive stills).
    scene.cycles.bevel_disp_shot_freeze = True
    mat = _make_displaced_mat(
        "MatOrbit",
        displacement_method='DISPLACEMENT',
        one_switch=True,
        scale=0.22,
        max_subdivisions=6,
        dicing_rate=1.5,
    )
    _add_coarse_cube(scene, "HeroCube", mat, size=1.4)
    cam_obj = _add_camera(scene, (4.0, 0.0, 1.5), (0.0, 0.0, 0.0), lens=50.0)
    # Symmetric overhead illumination so orbiting around Z evaluates identical lighting geometry
    # across 0 / 90 / 180 / 360 deg without directional front-vs-back-lit bias.
    _add_grazing_sun(scene, direction_euler=(0.0, 0.0, 0.0))

    luma_means = []
    imgs = []
    for idx, angle_deg in enumerate((0.0, 90.0, 180.0, 360.0)):
        rad = math.radians(angle_deg)
        cam_obj.location = Vector((4.0 * math.cos(rad), 4.0 * math.sin(rad), 1.5))
        direction = Vector((0.0, 0.0, 0.0)) - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
        img = _render_rgb(scene, "CPU", tmpdir, f"shot_freeze_orbit_{idx}")
        imgs.append(img)
        luma = float(np.mean(0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]))
        luma_means.append(luma)

    rel_spread = (max(luma_means) - min(luma_means)) / max(float(np.mean(luma_means)), 1e-5)
    return_max_abs = bevel_metrics.max_abs(imgs[0], imgs[-1])
    print(
        f"  [shot_freeze_orbit] luminances={[round(x, 4) for x in luma_means]} "
        f"rel_spread={rel_spread:.4f} return_0deg_max_abs={return_max_abs:.6g}",
        flush=True,
    )
    assert all(x > 0.01 for x in luma_means), f"Unexpected black orbit frame: {luma_means}"
    assert rel_spread < 0.25, f"Unexpected shimmer/instability across orbit: {luma_means}"
    assert return_max_abs < 1e-4, f"Shot-frozen return to 0 deg drifted: {return_max_abs}"


def test_legacy_bump_only_safety(tmpdir: Path) -> None:
    """Test 3: Legacy DISPLACE_BUMP-only material (`bevel_disp_linked = False`) NEVER
    auto-subdivides or displaces silhouette even if `bevel_disp_one_switch = True`."""
    scene_stock = _reset_scene(res_x=96, res_y=96, samples=16)
    _configure_disp_mode(scene_stock, 'STOCK', shot_freeze=False)
    mat_stock = _make_displaced_mat(
        "LegacyBumpStock",
        displacement_method='BUMP',
        one_switch=False,
        linked=False,
        scale=0.40,
    )
    _add_coarse_plane(scene_stock, "PlaneLegacyStock", mat_stock, half_size=1.5, grid_subdiv=2)
    _add_camera(scene_stock, (0.0, -3.6, 0.32), (0.0, 0.0, 0.12), lens=45.0)
    _add_grazing_sun(scene_stock)
    img_stock = _render_rgb(scene_stock, "CPU", tmpdir, "legacy_bump_stock")

    scene_bevel = _reset_scene(res_x=96, res_y=96, samples=16)
    _configure_disp_mode(scene_bevel, 'BEVEL', shot_freeze=False)
    mat_bevel = _make_displaced_mat(
        "LegacyBumpBevel",
        displacement_method='BUMP',
        one_switch=True,
        linked=False,
        scale=0.40,
    )
    _add_coarse_plane(scene_bevel, "PlaneLegacyBevel", mat_bevel, half_size=1.5, grid_subdiv=2)
    _add_camera(scene_bevel, (0.0, -3.6, 0.32), (0.0, 0.0, 0.12), lens=45.0)
    _add_grazing_sun(scene_bevel)
    img_bevel = _render_rgb(scene_bevel, "CPU", tmpdir, "legacy_bump_bevel")

    scene_bevel_off = _reset_scene(res_x=96, res_y=96, samples=16)
    _configure_disp_mode(scene_bevel_off, 'BEVEL', shot_freeze=False)
    mat_bevel_off = _make_displaced_mat(
        "LegacyBumpBevelOff",
        displacement_method='BUMP',
        one_switch=False,
        linked=False,
        scale=0.40,
    )
    _add_coarse_plane(scene_bevel_off, "PlaneLegacyBevelOff", mat_bevel_off, half_size=1.5, grid_subdiv=2)
    _add_camera(scene_bevel_off, (0.0, -3.6, 0.32), (0.0, 0.0, 0.12), lens=45.0)
    _add_grazing_sun(scene_bevel_off)
    img_bevel_off = _render_rgb(scene_bevel_off, "CPU", tmpdir, "legacy_bump_bevel_off")

    diff_bevel = bevel_metrics.max_abs(img_bevel, img_bevel_off)
    diff_stock = bevel_metrics.max_abs(img_bevel, img_stock)
    psnr_stock = bevel_metrics.psnr(img_bevel, img_stock)
    print(
        f"  [legacy_bump_safety] bevel_on_vs_off_max_abs={diff_bevel:.6f} "
        f"vs_stock_max_abs={diff_stock:.6f} psnr={psnr_stock:.2f}dB",
        flush=True,
    )
    assert diff_bevel == 0.0, f"Legacy DISPLACE_BUMP material with linked=False was altered by one_switch! diff={diff_bevel}"
    assert diff_stock < 1e-3 and psnr_stock > 60.0, (
        f"Legacy DISPLACE_BUMP material diverged from Stock! diff={diff_stock} psnr={psnr_stock:.2f}dB"
    )


def test_stock_cpu_bit_identical(tmpdir: Path) -> None:
    """Test 4: Stock mode (`bevel_mode = 'STOCK'`) renders bit-identically on CPU."""
    scene_a = _reset_scene(res_x=96, res_y=96, samples=16)
    _configure_disp_mode(scene_a, 'STOCK', shot_freeze=False)
    mat_a = _make_displaced_mat(
        "MatStockA",
        displacement_method='BOTH',
        one_switch=True,
        linked=True,
        scale=0.25,
    )
    _add_coarse_cube(scene_a, "CubeA", mat_a, size=1.4)
    _add_camera(scene_a, (3.2, -3.2, 2.0), (0.0, 0.0, 0.0), lens=50.0)
    _add_grazing_sun(scene_a)
    img_a = _render_rgb(scene_a, "CPU", tmpdir, "stock_ident_a")

    scene_b = _reset_scene(res_x=96, res_y=96, samples=16)
    _configure_disp_mode(scene_b, 'STOCK', shot_freeze=False)
    mat_b = _make_displaced_mat(
        "MatStockB",
        displacement_method='BOTH',
        one_switch=False,
        linked=False,
        scale=0.25,
    )
    _add_coarse_cube(scene_b, "CubeB", mat_b, size=1.4)
    _add_camera(scene_b, (3.2, -3.2, 2.0), (0.0, 0.0, 0.0), lens=50.0)
    _add_grazing_sun(scene_b)
    img_b = _render_rgb(scene_b, "CPU", tmpdir, "stock_ident_b")

    diff = bevel_metrics.max_abs(img_a, img_b)
    print(f"  [stock_cpu] max_abs={diff:g}", flush=True)
    assert diff == 0.0, f"Expected exact Stock mode CPU bit-identity, got max_abs={diff:g}"


def test_cpu_gpu_parity(tmpdir: Path) -> None:
    """Test 5: CPU vs GPU (CUDA / OPTIX / METAL) parity on adaptive displaced mesh."""
    def _build_scene() -> bpy.types.Scene:
        sc = _reset_scene(res_x=128, res_y=128, samples=32)
        _configure_disp_mode(sc, 'BEVEL', shot_freeze=False, vram_budget_mb=1024)
        mat = _make_displaced_mat(
            "MatDispParity",
            displacement_method='DISPLACEMENT',
            one_switch=True,
            scale=0.28,
            max_subdivisions=7,
            dicing_rate=1.0,
        )
        _add_coarse_plane(sc, "DispPlane", mat, half_size=1.8, grid_subdiv=4)
        _add_camera(sc, (0.0, -3.5, 1.4), (0.0, 0.0, 0.0), lens=45.0)
        _add_grazing_sun(sc, direction_euler=(math.radians(65.0), 0.0, math.radians(-30.0)))
        return sc

    img_cpu = _render_rgb(_build_scene(), "CPU", tmpdir, "parity_cpu")
    tested_any_gpu = False

    for backend in ("CUDA", "OPTIX", "METAL"):
        sc_gpu = _build_scene()
        try:
            bevel_device_check.enable_device(sc_gpu, backend)
        except RuntimeError:
            continue

        tested_any_gpu = True
        img_gpu = _render_rgb(sc_gpu, backend, tmpdir, f"parity_{backend.lower()}")
        psnr_val = bevel_metrics.psnr(img_cpu, img_gpu)
        ratio_val = bevel_metrics.mean_ratio(img_cpu, img_gpu)
        print(
            f"  [cpu_gpu/{backend}] psnr={psnr_val:.2f}dB mean_ratio={ratio_val:.6f}",
            flush=True,
        )
        assert psnr_val >= 28.0, f"CPU vs {backend} PSNR too low: {psnr_val:.2f} dB"
        assert abs(ratio_val - 1.0) <= 0.05, (
            f"CPU vs {backend} mean radiance drift: mean_ratio={ratio_val:.6f}"
        )

    if not tested_any_gpu:
        print("  [cpu_gpu] SKIP (no GPU backend available)", flush=True)


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv if argv is None else argv
    script_args = raw[raw.index("--") + 1:] if "--" in raw else []
    parser = argparse.ArgumentParser(description="BV-DISP Core Adaptive Displacement tests.")
    parser.add_argument("--only", default=None, help="Run a single named test.")
    args = parser.parse_args(script_args)

    all_tests = [
        ("one_switch_silhouette_and_grazing_shadow", test_one_switch_silhouette_and_grazing_shadow),
        ("shot_frozen_orbit", test_shot_frozen_orbit),
        ("legacy_bump_only_safety", test_legacy_bump_only_safety),
        ("stock_cpu_bit_identical", test_stock_cpu_bit_identical),
        ("cpu_gpu_parity", test_cpu_gpu_parity),
    ]

    if args.only:
        selected = [(name, fn) for name, fn in all_tests if name == args.only]
        if not selected:
            known = ", ".join(name for name, _ in all_tests)
            print(f"BEVEL_DISP_ERROR: unknown test {args.only!r} (known: {known})", file=sys.stderr)
            return 2
    else:
        selected = all_tests

    failed = 0
    with tempfile.TemporaryDirectory(prefix="bevel_disp_") as tmp:
        tmpdir = Path(tmp)
        for name, fn in selected:
            try:
                fn(tmpdir)
                print(f"BEVEL_DISP_PASS {name}", flush=True)
            except Exception as exc:
                failed += 1
                print(f"BEVEL_DISP_FAIL {name}: {exc}", flush=True)
                traceback.print_exc()

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
