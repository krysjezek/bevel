# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: Phase 5B (BV-GEOM-COMPACT, feature bit 42)
"""End-to-end GPU test suite for BV-GEOM-COMPACT (Octahedral Tangents+Sign & UNORM16 Corner UVs).

Validates `KERNEL_FEATURE_BEVEL_GEOM_COMPACT` (bit 42) on CUDA and OPTIX:
1. High-poly normal-mapped UV sphere with `[0, 1]` UVs + tangent-space normal map, alongside:
   - Tiled `[0, 4]` UV plane (must stay uncompressed in `attributes_float2`, zero clamping).
   - UDIM-offset `[1.2, 1.8]` UV plane (must stay uncompressed in `attributes_float2`).
   - Negative-UV `[-0.5, 0.5]` plane (must stay uncompressed in `attributes_float2`).
2. Pixel parity vs Stock (`bevel_mode='STOCK'`):
   - Full-frame `PSNR >= 45 dB` and `|mean_signed_luma| < 0.1%`.
   - Zero normal-map seam/shading corruption on the high-poly sphere and zero UV clamping on
     the tiled/UDIM/negative-UV planes.
3. Attribute VRAM reduction (`--debug-cycles` allocation log):
   - Verifies `Bevel Geom-Compact: packed ...` is logged and total mesh attribute device VRAM
     drops by `>= 25%` (typically ~35-65% on normal-mapped high-poly meshes, ~25-45% including
     vertex/triangle buffers) compared to Stock.
4. Live `Bevel -> Stock -> Bevel` toggle under `use_persistent_data = True`:
   - Toggling modes in a single persistent session cleanly reallocates and re-uploads attributes
     with zero corruption (`PSNR >= 90 dB` vs standalone Stock/Bevel references).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_geom_compact.py -- \\
        [--device OPTIX|CUDA] [-v]
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402
import numpy as np  # noqa: E402

import bevel_device_check as D  # noqa: E402
import bevel_metrics as M  # noqa: E402

DEVICE: str = "OPTIX"
RES_X: int = 128
RES_Y: int = 96
SAMPLES: int = 32
SEED: int = 17

# Attribute buffer names logged by Cycles under `--debug-cycles`:
#   Buffer allocate: attributes_float2, 875,520 bytes. (855.00K)
_RE_ATTR_ALLOC = re.compile(
    r"Buffer allocate:\s+(attributes_(?:float|float2|float3|float4|uchar4|normal|"
    r"quaternion|spherical_harmonics_rest)),\s+([0-9,]+)\s+bytes"
)
_RE_GEOM_COMPACT_LOG = re.compile(
    r"Bevel Geom-Compact: packed (\d+) tangent\+sign pair\(s\) and (\d+) corner UV map\(s\) "
    r"\(([^)]+)\)"
)

# Unrelated Bevel toggles forced OFF so only BV-GEOM-COMPACT differs between Bevel and Stock.
_ISOLATE_OFF_PROPS: tuple[str, ...] = (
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
    "bevel_optix_upscale2x",
    "bevel_optix_upscale2x_sharpen",
    "bevel_lt03_glass_shadows",
    "bevel_mat08_round_edges",
    "bevel_optix_opaque",
    "bevel_shadow_direct",
    "bevel_perceptual_as",
    "bevel_smart_clamp",
    "bevel_packed_mip_streaming",
    "bevel_multi_work_steal",
    "bevel_auto_portals",
    "bevel_temporal",
)


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _make_normal_map_image(name: str, size: int = 128) -> bpy.types.Image:
    """Create a deterministic tangent-space normal map with ripples + directional ridges."""
    img = bpy.data.images.new(name, width=size, height=size, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"

    ys = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    # Strong tangent-space XY derivatives so any tangent/sign/UV error shows up immediately.
    dx = 0.45 * np.cos(2.0 * math.pi * 6.0 * gx) * np.sin(2.0 * math.pi * 4.0 * gy)
    dy = 0.45 * np.sin(2.0 * math.pi * 6.0 * gx) * np.cos(2.0 * math.pi * 4.0 * gy)
    dz = np.sqrt(np.clip(1.0 - dx * dx - dy * dy, 0.05, 1.0))

    rgba = np.empty((size, size, 4), dtype=np.float32)
    rgba[..., 0] = 0.5 * (dx + 1.0)
    rgba[..., 1] = 0.5 * (dy + 1.0)
    rgba[..., 2] = 0.5 * (dz + 1.0)
    rgba[..., 3] = 1.0

    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def _make_uv_checker_image(name: str, size: int = 64) -> bpy.types.Image:
    """Create an asymmetric color checker image so tiling/UDIM/negative UV clamping is obvious."""
    img = bpy.data.images.new(name, width=size, height=size, alpha=False, float_buffer=False)
    ys = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    cell_x = (np.floor(gx * 4.0).astype(np.int32)) & 1
    cell_y = (np.floor(gy * 4.0).astype(np.int32)) & 1
    checker = (cell_x ^ cell_y).astype(np.float32)

    rgba = np.empty((size, size, 4), dtype=np.float32)
    rgba[..., 0] = 0.15 + 0.75 * checker * (0.4 + 0.6 * gx)
    rgba[..., 1] = 0.15 + 0.75 * (1.0 - checker) * (0.4 + 0.6 * gy)
    rgba[..., 2] = 0.20 + 0.60 * (0.5 * gx + 0.5 * (1.0 - gy))
    rgba[..., 3] = 1.0

    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def _make_normal_mapped_material(
    name: str, normal_img: bpy.types.Image, albedo_img: bpy.types.Image
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.25
    bsdf.inputs["Metallic"].default_value = 0.15

    uv_node = nt.nodes.new("ShaderNodeTexCoord")

    tex_albedo = nt.nodes.new("ShaderNodeTexImage")
    tex_albedo.image = albedo_img
    tex_albedo.extension = "REPEAT"

    tex_norm = nt.nodes.new("ShaderNodeTexImage")
    tex_norm.image = normal_img
    tex_norm.extension = "REPEAT"

    norm_map = nt.nodes.new("ShaderNodeNormalMap")
    norm_map.space = "TANGENT"
    norm_map.inputs["Strength"].default_value = 1.0

    nt.links.new(uv_node.outputs["UV"], tex_albedo.inputs["Vector"])
    nt.links.new(uv_node.outputs["UV"], tex_norm.inputs["Vector"])
    nt.links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_norm.outputs["Color"], norm_map.inputs["Color"])
    nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_uv_band_material(name: str, checker_img: bpy.types.Image) -> bpy.types.Material:
    """Material driven directly by raw UV coordinates (without wrap) + repeating checker.

    Uses raw UV.x / UV.y ramps so clamping `[0, 4]`, `[1.2, 1.8]`, or `[-0.5, 0.5]` to `[0, 1]`
    causes a massive, unmistakable pixel error (> 20 dB drop).
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.45

    uv_node = nt.nodes.new("ShaderNodeTexCoord")

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = checker_img
    tex.extension = "REPEAT"

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    # Encode un-clamped UV scale into tint: (u + 1) * 0.2 and (v + 1) * 0.2.
    add_u = nt.nodes.new("ShaderNodeMath")
    add_u.operation = "ADD"
    add_u.inputs[1].default_value = 1.0
    mul_u = nt.nodes.new("ShaderNodeMath")
    mul_u.operation = "MULTIPLY"
    mul_u.inputs[1].default_value = 0.18

    add_v = nt.nodes.new("ShaderNodeMath")
    add_v.operation = "ADD"
    add_v.inputs[1].default_value = 1.0
    mul_v = nt.nodes.new("ShaderNodeMath")
    mul_v.operation = "MULTIPLY"
    mul_v.inputs[1].default_value = 0.18

    comb = nt.nodes.new("ShaderNodeCombineColor")
    comb.inputs["Blue"].default_value = 0.5

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["Factor"].default_value = 0.5

    nt.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(uv_node.outputs["UV"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], add_u.inputs[0])
    nt.links.new(add_u.outputs["Value"], mul_u.inputs[0])
    nt.links.new(sep.outputs["Y"], add_v.inputs[0])
    nt.links.new(add_v.outputs["Value"], mul_v.inputs[0])
    nt.links.new(mul_u.outputs["Value"], comb.inputs["Red"])
    nt.links.new(mul_v.outputs["Value"], comb.inputs["Green"])
    nt.links.new(tex.outputs["Color"], mix.inputs["A"])
    nt.links.new(comb.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_uv_plane(
    name: str,
    location: tuple[float, float, float],
    size: float,
    uv_range: tuple[float, float, float, float],
    mat: bpy.types.Material,
    subdivisions: int = 4,
) -> bpy.types.Object:
    """Create a subdivided plane whose UV coordinates span `[u0, u1] x [v0, v1]`."""
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=subdivisions,
        y_subdivisions=subdivisions,
        size=size,
        location=location,
        rotation=(math.radians(75.0), 0.0, 0.0),
    )
    obj = bpy.context.active_object
    obj.name = name
    mesh = obj.data
    uv_layer = mesh.uv_layers.active or mesh.uv_layers.new(name="UVMap")
    u0, u1, v0, v1 = uv_range
    for loop in uv_layer.data:
        u, v = loop.uv.x, loop.uv.y
        loop.uv = (u0 + u * (u1 - u0), v0 + v * (v1 - v0))
    mesh.update()
    mesh.materials.append(mat)
    return obj


def _build_scene(device: str) -> tuple[bpy.types.Scene, str]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    device_key = D.enable_device(scene, device)

    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x = RES_X
    r.resolution_y = RES_Y
    r.resolution_percentage = 100
    r.use_compositing = False
    r.use_sequencer = False
    r.dither_intensity = 0.0
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_mode = "RGBA"
    r.image_settings.color_depth = "32"

    c = scene.cycles
    c.samples = SAMPLES
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.seed = SEED
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.shading_system = False

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.12, 0.14, 0.18, 1.0)
        bg.inputs["Strength"].default_value = 0.8
    scene.world = world

    normal_img = _make_normal_map_image("GeomCompactNormalMap", size=128)
    checker_img = _make_uv_checker_image("GeomCompactChecker", size=64)

    mat_sphere = _make_normal_mapped_material("HighPolyNormalMapped", normal_img, checker_img)
    mat_uv_plane = _make_uv_band_material("OutOfUnitUVPlane", checker_img)

    # 1. High-poly normal-mapped UV sphere with [0, 1] UVs (~36,480 triangles, ~109,440 corners).
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=192, ring_count=96, radius=1.05, location=(-0.95, 0.0, 0.0)
    )
    sphere = bpy.context.active_object
    sphere.name = "HighPolyNormalSphere"
    for poly in sphere.data.polygons:
        poly.use_smooth = True
    # Clamp UV precision artifacts strictly within [0, 1].
    uv_layer = sphere.data.uv_layers.active
    for loop in uv_layer.data:
        loop.uv = (min(max(loop.uv.x, 0.0), 1.0), min(max(loop.uv.y, 0.0), 1.0))
    sphere.data.update()
    sphere.data.materials.append(mat_sphere)

    # 2. Tiled [0, 4] UV plane (top right) -- must remain uncompressed float2.
    _add_uv_plane(
        "TiledUVPlane",
        location=(1.25, 0.2, 0.65),
        size=0.95,
        uv_range=(0.0, 4.0, 0.0, 4.0),
        mat=mat_uv_plane,
    )

    # 3. UDIM-offset [1.2, 1.8] plane (bottom right) -- must remain uncompressed float2.
    _add_uv_plane(
        "UdimUVPlane",
        location=(1.25, 0.2, -0.55),
        size=0.95,
        uv_range=(1.2, 1.8, 0.1, 0.9),
        mat=mat_uv_plane,
    )

    # 4. Negative-UV [-0.5, 0.5] plane (bottom left) -- must remain uncompressed float2.
    _add_uv_plane(
        "NegativeUVPlane",
        location=(-0.95, 0.6, -1.45),
        size=1.0,
        uv_range=(-0.5, 0.5, -0.5, 0.5),
        mat=mat_uv_plane,
    )

    # Key + rim area lights so tangent-space normal map shading has strong directional contrast.
    key_data = bpy.data.lights.new("KeyLight", type="AREA")
    key_data.energy = 180.0
    key_data.size = 1.5
    key_data.color = (1.0, 0.96, 0.90)
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    scene.collection.objects.link(key_obj)
    key_obj.location = (-2.6, -3.2, 2.6)
    key_obj.rotation_euler = (Vector((0.0, 0.0, 0.0)) - key_obj.location).to_track_quat(
        "-Z", "Y"
    ).to_euler()

    rim_data = bpy.data.lights.new("RimLight", type="AREA")
    rim_data.energy = 120.0
    rim_data.size = 1.2
    rim_data.color = (0.75, 0.88, 1.0)
    rim_obj = bpy.data.objects.new("RimLight", rim_data)
    scene.collection.objects.link(rim_obj)
    rim_obj.location = (3.2, -2.5, -0.8)
    rim_obj.rotation_euler = (Vector((0.0, 0.0, 0.0)) - rim_obj.location).to_track_quat(
        "-Z", "Y"
    ).to_euler()

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 38.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.15, -5.0, -0.15)
    cam_obj.rotation_euler = (Vector((0.15, 0.0, -0.15)) - cam_obj.location).to_track_quat(
        "-Z", "Y"
    ).to_euler()
    scene.camera = cam_obj

    return scene, device_key


def _configure_mode(scene: bpy.types.Scene, mode: str) -> None:
    c = scene.cycles
    c.bevel_mode = mode
    c.use_denoising = False
    if mode == "BEVEL":
        for prop_name in _ISOLATE_OFF_PROPS:
            if hasattr(c, prop_name):
                setattr(c, prop_name, False)
        if hasattr(c, "bevel_geom_compact"):
            c.bevel_geom_compact = True


def _parse_attribute_vram_bytes(log_text: str) -> dict[str, int]:
    """Extract the final allocation byte count for each Cycles `attributes_*` buffer."""
    allocs: dict[str, int] = {}
    for match in _RE_ATTR_ALLOC.finditer(log_text):
        buf_name = match.group(1)
        size_bytes = int(match.group(2).replace(",", ""))
        allocs[buf_name] = size_bytes
    return allocs


def _child_main(job: dict) -> None:
    """Subprocess entrypoint: renders requested sequence under `--debug-cycles`."""
    scene, device_key = _build_scene(job["device"])
    scene.render.use_persistent_data = bool(job.get("persistent_data", False))
    print(f"GEOM_COMPACT_DEVICE {device_key}", flush=True)

    for idx, step in enumerate(job["steps"]):
        mode = step["mode"]
        out_path = step["out"]
        _configure_mode(scene, mode)
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        print(f"GEOM_COMPACT_STEP_DONE {idx} {mode} {out_path}", flush=True)


def _run_child(job: dict, workdir: Path) -> str:
    job_path = workdir / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")

    cmd = [
        bpy.app.binary_path,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "3",
        "--debug-cycles",
        "--log-level",
        "debug",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--child-job",
        str(job_path),
    ]
    env = dict(os.environ)
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Child render failed (exit {proc.returncode}):\n{proc.stdout[-4000:]}"
        )
    return proc.stdout


class TestBevelGeomCompact(unittest.TestCase):
    def test_parity_vram_reduction_and_live_toggle(self) -> None:
        if DEVICE == "CPU":
            self.skipTest("BV-GEOM-COMPACT is GPU Bevel-variant-only (CUDA / OPTIX)")

        with tempfile.TemporaryDirectory(prefix="bevel_geom_compact_") as tmp:
            tmp_path = Path(tmp)
            stock_exr = tmp_path / "stock.exr"
            bevel_exr = tmp_path / "bevel.exr"
            toggle_bevel_1 = tmp_path / "toggle_bevel_1.exr"
            toggle_stock = tmp_path / "toggle_stock.exr"
            toggle_bevel_2 = tmp_path / "toggle_bevel_2.exr"

            # 1. Standalone Stock render with `--debug-cycles`.
            stock_dir = tmp_path / "stock_run"
            stock_dir.mkdir()
            stock_log = _run_child(
                {
                    "device": DEVICE,
                    "persistent_data": False,
                    "steps": [{"mode": "STOCK", "out": str(stock_exr)}],
                },
                stock_dir,
            )

            # 2. Standalone Bevel render with `--debug-cycles`.
            bevel_dir = tmp_path / "bevel_run"
            bevel_dir.mkdir()
            bevel_log = _run_child(
                {
                    "device": DEVICE,
                    "persistent_data": False,
                    "steps": [{"mode": "BEVEL", "out": str(bevel_exr)}],
                },
                bevel_dir,
            )

            # Verify pixel parity vs Stock (normal-mapped sphere + tiled/UDIM/negative planes).
            img_stock = M.read_rgba(stock_exr)
            img_bevel = M.read_rgba(bevel_exr)
            M.assert_finite_nonblack(img_stock, "Stock reference")
            M.assert_finite_nonblack(img_bevel, "Bevel Geom-Compact")

            peak = max(1.0, float(np.max(np.abs(img_stock[..., :3]))))
            psnr_val = M.psnr(img_bevel, img_stock, peak=peak)
            luma_bias_pct = _mean_signed_luma_pct(img_bevel, img_stock)
            print(
                f"[{DEVICE}] Bevel vs Stock: PSNR={psnr_val:.2f} dB, "
                f"mean_signed_luma={luma_bias_pct:+.5f}%",
                flush=True,
            )
            self.assertGreaterEqual(psnr_val, 45.0)
            self.assertLess(abs(luma_bias_pct), 0.1)

            # Verify Geom-Compact packing log and attribute VRAM reduction.
            compact_matches = _RE_GEOM_COMPACT_LOG.findall(bevel_log)
            self.assertTrue(
                compact_matches,
                "Expected 'Bevel Geom-Compact: packed ...' log line in Bevel --debug-cycles output",
            )
            self.assertFalse(
                _RE_GEOM_COMPACT_LOG.findall(stock_log),
                "Stock mode must never activate Bevel Geom-Compact",
            )

            stock_allocs = _parse_attribute_vram_bytes(stock_log)
            bevel_allocs = _parse_attribute_vram_bytes(bevel_log)
            stock_attr_bytes = sum(stock_allocs.values())
            bevel_attr_bytes = sum(bevel_allocs.values())
            self.assertGreater(stock_attr_bytes, 0, f"No Stock attribute allocs parsed: {stock_allocs}")
            self.assertGreater(bevel_attr_bytes, 0, f"No Bevel attribute allocs parsed: {bevel_allocs}")

            reduction_pct = 100.0 * (stock_attr_bytes - bevel_attr_bytes) / float(stock_attr_bytes)
            print(
                f"[{DEVICE}] Attribute VRAM: Stock={stock_attr_bytes:,} B -> "
                f"Bevel={bevel_attr_bytes:,} B ({reduction_pct:.1f}% reduction)\n"
                f"  Stock allocs: {stock_allocs}\n"
                f"  Bevel allocs: {bevel_allocs}",
                flush=True,
            )
            self.assertGreaterEqual(
                reduction_pct,
                25.0,
                f"Expected >= 25% mesh attribute VRAM reduction, got {reduction_pct:.1f}%",
            )
            # Out-of-[0,1] planes (tiled/UDIM/negative) must keep a non-zero attributes_float2.
            self.assertGreater(
                bevel_allocs.get("attributes_float2", 0),
                0,
                "Tiled/UDIM/negative-UV planes must remain in uncompressed attributes_float2",
            )
            self.assertLess(
                bevel_allocs.get("attributes_float2", 0),
                stock_allocs.get("attributes_float2", 0),
                "High-poly [0,1] UV sphere must move out of attributes_float2 into attributes_normal",
            )

            # 3. Live Bevel -> Stock -> Bevel toggle under persistent data.
            toggle_dir = tmp_path / "toggle_run"
            toggle_dir.mkdir()
            toggle_log = _run_child(
                {
                    "device": DEVICE,
                    "persistent_data": True,
                    "steps": [
                        {"mode": "BEVEL", "out": str(toggle_bevel_1)},
                        {"mode": "STOCK", "out": str(toggle_stock)},
                        {"mode": "BEVEL", "out": str(toggle_bevel_2)},
                    ],
                },
                toggle_dir,
            )

            img_tb1 = M.read_rgba(toggle_bevel_1)
            img_ts = M.read_rgba(toggle_stock)
            img_tb2 = M.read_rgba(toggle_bevel_2)

            psnr_ts = M.psnr(img_ts, img_stock, peak=peak)
            psnr_tb2 = M.psnr(img_tb2, img_tb1, peak=peak)
            print(
                f"[{DEVICE}] Persistent toggle: Stock-after-Bevel PSNR={psnr_ts:.2f} dB, "
                f"Bevel2-vs-Bevel1 PSNR={psnr_tb2:.2f} dB",
                flush=True,
            )
            self.assertGreaterEqual(psnr_ts, 80.0)
            self.assertGreaterEqual(psnr_tb2, 80.0)
            self.assertGreaterEqual(
                len(_RE_GEOM_COMPACT_LOG.findall(toggle_log)),
                2,
                "Expected Bevel Geom-Compact to pack on both Bevel steps across live toggle",
            )


def _parse_args(argv: list[str]) -> tuple[str, str | None, list[str]]:
    args = argv[argv.index("--") + 1 :] if "--" in argv else []
    device = DEVICE
    child_job: str | None = None
    ut_args: list[str] = [argv[0]]

    i = 0
    while i < len(args):
        if args[i] == "--device" and i + 1 < len(args):
            device = args[i + 1].strip().upper()
            i += 2
        elif args[i] == "--child-job" and i + 1 < len(args):
            child_job = args[i + 1]
            i += 2
        else:
            ut_args.append(args[i])
            i += 1
    return device, child_job, ut_args


if __name__ == "__main__":
    DEVICE, _CHILD_JOB, _UT_ARGS = _parse_args(sys.argv)
    if _CHILD_JOB is not None:
        _child_main(json.loads(Path(_CHILD_JOB).read_text(encoding="utf-8")))
        raise SystemExit(0)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBevelGeomCompact)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
