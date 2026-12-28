# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: Phase 3C
"""End-to-end Blender Python verification suite for Phase 3C Packed Mip Streaming.

Builds a synthetic multi-texture packed scene (6 unique 2048x2048 RGBA/BYTE4 color packed PNGs
+ 2 unique 2048x2048 opaque grayscale packed PNG roughness maps exercising BV-P1-1 1-ch BYTE
compatibility + 1 small 128x128 packed RGBA PNG that must stay full-res; ~104-128 MB full-res),
mapped onto meshes at varying distances and oblique angles, and verifies:

1. Pressure-Triggered VRAM Reduction & Visual Parity (OPTIX + CUDA):
   - Renders `BEVEL_PACKED_STREAM=off` (full-res baseline) vs `BEVEL_PACKED_STREAM=always`
     (forced streaming) AND `BEVEL_PACKED_STREAM=auto` + `BEVEL_PACKED_STREAM_HEADROOM_MB=64`
     (VRAM pressure trigger).
   - Verifies >= 50% total image VRAM reduction.
   - Verifies visual parity: `PSNR >= 34 dB`, `|luma_bias| <= 1.0%`, zero NaN/Inf, and exact
     Y-orientation via a 4-quadrant color hero texture (Blue/Yellow top, Red/Green bottom).
   - Verifies the small 128x128 texture stays full-res (listed under `Full Images:`, not
     promoted to `Tiled Images:`).
2. Zero Overhead When Ample VRAM (`BEVEL_PACKED_STREAM=auto` on normal scene):
   - Verifies streaming does NOT trigger (`promoted == 0`, `Tiled image memory == 0`),
     producing bit-clean output vs `BEVEL_PACKED_STREAM=off`.
3. Persistent Data Multi-Frame Reuse (`use_persistent_data=True`):
   - Renders 2 camera-moved frames with `BEVEL_PACKED_STREAM=always` in one persistent session;
     verifies zero crash, finite non-black distinct frames, and resident tile reuse across frames.
4. Stock Mode Bit-Identity (`bevel_mode='STOCK'`):
   - Even with `BEVEL_PACKED_STREAM=always` and `bevel_packed_mip_streaming=True`, Stock mode
     completely ignores packed streaming (`max_abs == 0.0` on CPU, `PSNR >= 95 dB` on GPU).

Run:
    bevel -b --factory-startup --disable-autoexec --python tests/python/bevel/test_bevel_packed_mip_streaming.py -- [--device OPTIX|CUDA|CPU] [-v]
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402

import bevel_device_check  # noqa: E402
import bevel_metrics as M  # noqa: E402

REQUESTED_DEVICES: list[str] = []

HIGH_RES = 2048
SMALL_RES = 128
NUM_BG_PANELS = 5

RE_TOTAL_IMAGE_MEM = re.compile(r"Total image memory:\s*[^\n]*?\(([\d,]+)\)")
RE_FULL_IMAGE_MEM = re.compile(r"Full image memory:\s*[^\n]*?\(([\d,]+)\)")
RE_TILED_IMAGE_MEM = re.compile(r"Tiled image memory:\s*[^\n]*?\(([\d,]+)\)")
RE_PROMOTED = re.compile(
    r"Bevel\s+Packed\s+Mip\s+Streaming[^\n]*?\bpromoted\s+(\d+)",
    re.IGNORECASE,
)
RE_TILES_LOADED = re.compile(r"Tiles:\s*\n\s*Loaded:\s*(\d+)")
RE_CHILD_END = re.compile(r"^P3C_RENDER_END$", re.MULTILINE)
RE_FRAME_MARKER = re.compile(r"^P3C_FRAME_DONE (\d+)$", re.MULTILINE)


# --------------------------------------------------------------------------------------------
# Synthetic packed texture generation (cached once per test class).


def _write_png_u8(path: Path, rgba_u8: np.ndarray) -> None:
    """Write an HxWx4 uint8 array (top-row-first) to PNG quickly via OIIO, falling back to bpy."""
    arr = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
    h, w, c = arr.shape
    try:
        import OpenImageIO as oiio

        spec = oiio.ImageSpec(w, h, c, oiio.UINT8)
        spec.attribute("png:compressionLevel", 1)
        out = oiio.ImageOutput.create(str(path))
        if out is not None and out.open(str(path), spec):
            try:
                if out.write_image(arr):
                    return
            finally:
                out.close()
    except Exception:
        pass

    import bpy

    # bpy.types.Image.pixels is bottom-row-first float32.
    flipped = np.ascontiguousarray(arr[::-1, :, :], dtype=np.float32) / 255.0
    img = bpy.data.images.new("_p3c_tmp", width=w, height=h, alpha=(c == 4))
    try:
        img.pixels.foreach_set(flipped.ravel())
        img.filepath_raw = str(path)
        img.file_format = 'PNG'
        img.save()
    finally:
        bpy.data.images.remove(img)


def _generate_texture_set(tex_dir: Path) -> None:
    """Create 6 unique 2048x2048 RGBA color PNGs, 2 unique 2048x2048 grayscale roughness PNGs,
    and 1 small 128x128 RGBA PNG."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    sentinel = tex_dir / ".ready"
    if sentinel.exists():
        return

    # 1. Hero 2048x2048 4-quadrant orientation texture (top-row-first for PNG):
    #    Top-Left  (v > 0.5, u < 0.5): Blue
    #    Top-Right (v > 0.5, u >= 0.5): Yellow
    #    Bot-Left  (v < 0.5, u < 0.5): Red
    #    Bot-Right (v < 0.5, u >= 0.5): Green
    # Smooth transitions avoid high-frequency Moire so mip parity is clean, while any Y-flip
    # swaps Blue<->Red and Yellow<->Green (instant failure).
    yy = np.linspace(0.0, 1.0, HIGH_RES, dtype=np.float32)[:, None]  # 0=top, 1=bottom
    xx = np.linspace(0.0, 1.0, HIGH_RES, dtype=np.float32)[None, :]  # 0=left, 1=right

    sx = np.clip((xx - 0.48) / 0.04, 0.0, 1.0)
    sy = np.clip((yy - 0.48) / 0.04, 0.0, 1.0)

    c_tl = np.array([0.12, 0.22, 0.86], dtype=np.float32)  # Blue
    c_tr = np.array([0.88, 0.82, 0.14], dtype=np.float32)  # Yellow
    c_bl = np.array([0.86, 0.14, 0.12], dtype=np.float32)  # Red
    c_br = np.array([0.14, 0.78, 0.20], dtype=np.float32)  # Green

    top = c_tl[None, None, :] * (1.0 - sx[..., None]) + c_tr[None, None, :] * sx[..., None]
    bot = c_bl[None, None, :] * (1.0 - sx[..., None]) + c_br[None, None, :] * sx[..., None]
    hero_rgb = top * (1.0 - sy[..., None]) + bot * sy[..., None]
    wave = 0.04 * np.sin(2.0 * math.pi * (xx * 3.0 + yy * 2.0))[..., None]
    hero_rgb = np.clip(hero_rgb + wave, 0.0, 1.0)
    hero_u8 = np.empty((HIGH_RES, HIGH_RES, 4), dtype=np.uint8)
    hero_u8[..., :3] = np.round(hero_rgb * 255.0).astype(np.uint8)
    hero_u8[..., 3] = 255
    _write_png_u8(tex_dir / "hero_quadrant_2k.png", hero_u8)

    # 2. Five unique 2048x2048 color panels with distinct palettes and smooth low-freq patterns.
    palettes = (
        ((0.78, 0.34, 0.18), (0.20, 0.44, 0.72), 2.0, 3.0),
        ((0.22, 0.68, 0.56), (0.76, 0.28, 0.52), 3.0, 2.0),
        ((0.64, 0.58, 0.20), (0.24, 0.28, 0.76), 2.5, 4.0),
        ((0.72, 0.22, 0.36), (0.30, 0.72, 0.28), 4.0, 2.5),
        ((0.36, 0.52, 0.80), (0.80, 0.54, 0.22), 3.5, 3.5),
    )
    for idx, (col_a, col_b, fx, fy) in enumerate(palettes, start=1):
        t = 0.5 + 0.45 * np.sin(2.0 * math.pi * (xx * fx + yy * fy + 0.17 * idx))
        ca = np.array(col_a, dtype=np.float32)[None, None, :]
        cb = np.array(col_b, dtype=np.float32)[None, None, :]
        rgb = np.clip(ca * (1.0 - t[..., None]) + cb * t[..., None], 0.0, 1.0)
        buf = np.empty((HIGH_RES, HIGH_RES, 4), dtype=np.uint8)
        buf[..., :3] = np.round(rgb * 255.0).astype(np.uint8)
        buf[..., 3] = 255
        _write_png_u8(tex_dir / f"panel_{idx}_2k.png", buf)

    # 3. Two unique 2048x2048 opaque grayscale roughness maps (R == G == B, A == 255) for BV-P1-1.
    for name, freq_x, freq_y, phase in (
        ("rough_near_2k.png", 3.0, 2.0, 0.0),
        ("rough_far_2k.png", 2.0, 4.0, 1.1),
    ):
        g = np.clip(
            0.48 + 0.28 * np.cos(2.0 * math.pi * (xx * freq_x - yy * freq_y) + phase),
            0.12,
            0.88,
        )
        g_u8 = np.round(g * 255.0).astype(np.uint8)
        buf = np.empty((HIGH_RES, HIGH_RES, 4), dtype=np.uint8)
        buf[..., 0] = g_u8
        buf[..., 1] = g_u8
        buf[..., 2] = g_u8
        buf[..., 3] = 255
        _write_png_u8(tex_dir / name, buf)

    # 4. Small 128x128 packed RGBA texture that must stay full-res (below streaming threshold).
    sy_s = np.linspace(0.0, 1.0, SMALL_RES, dtype=np.float32)[:, None]
    sx_s = np.linspace(0.0, 1.0, SMALL_RES, dtype=np.float32)[None, :]
    small = np.empty((SMALL_RES, SMALL_RES, 4), dtype=np.uint8)
    small[..., 0] = np.round(np.clip(0.20 + 0.70 * sx_s, 0.0, 1.0) * 255.0).astype(np.uint8)
    small[..., 1] = np.round(np.clip(0.80 - 0.55 * sy_s, 0.0, 1.0) * 255.0).astype(np.uint8)
    small[..., 2] = np.round(
        np.clip(0.45 + 0.35 * np.sin(2.0 * math.pi * (sx_s + sy_s)), 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    small[..., 3] = 255
    _write_png_u8(tex_dir / "small_128.png", small)

    sentinel.write_text("ok", encoding="utf-8")


# --------------------------------------------------------------------------------------------
# Child Blender process.


def _load_packed_image(tex_dir: Path, filename: str, name: str, colorspace: str = "sRGB"):
    import bpy

    img = bpy.data.images.load(str(tex_dir / filename), check_existing=False)
    img.name = name
    img.colorspace_settings.name = colorspace
    img.pack()
    return img


def _make_uv_plane(scene, name: str, location, rotation_euler, scale_xy: tuple[float, float]):
    import bpy

    sx, sy = scale_xy
    mesh = bpy.data.meshes.new(name)
    # Upright plane in XZ facing -Y (towards camera at -Y looking +Y).
    # Bottom-left -> (0,0), Bottom-right -> (1,0), Top-right -> (1,1), Top-left -> (0,1).
    verts = [
        (-sx, 0.0, -sy),
        (sx, 0.0, -sy),
        (sx, 0.0, sy),
        (-sx, 0.0, sy),
    ]
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for idx, co in enumerate(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        uv.data[idx].uv = co
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation_euler
    scene.collection.objects.link(obj)
    return obj, mesh


def _make_textured_material(name: str, color_img, rough_img=None):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.55
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25

    tex_c = nt.nodes.new("ShaderNodeTexImage")
    tex_c.image = color_img
    nt.links.new(tex_c.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_img is not None:
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.image = rough_img
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_scene(tex_dir: Path):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # World: uniform soft neutral fill so all planes have clean well-lit luminance.
    world = bpy.data.worlds.new("P3CWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.30, 0.32, 0.36, 1.0)
        bg.inputs[1].default_value = 0.65
    scene.world = world

    # Load packed textures.
    hero_img = _load_packed_image(tex_dir, "hero_quadrant_2k.png", "hero_quadrant_2k", "sRGB")
    rough_near = _load_packed_image(tex_dir, "rough_near_2k.png", "rough_near_2k", "Non-Color")
    rough_far = _load_packed_image(tex_dir, "rough_far_2k.png", "rough_far_2k", "Non-Color")
    small_img = _load_packed_image(tex_dir, "small_128.png", "small_128", "sRGB")
    panel_imgs = [
        _load_packed_image(tex_dir, f"panel_{i}_2k.png", f"panel_{i}_2k", "sRGB")
        for i in range(1, NUM_BG_PANELS + 1)
    ]

    # Hero quadrant plane centered in foreground so quadrants are unambiguous in rendered image.
    _, hero_mesh = _make_uv_plane(
        scene,
        "hero_quadrant",
        location=(0.0, 0.0, 0.0),
        rotation_euler=(0.0, 0.0, 0.0),
        scale_xy=(0.90, 0.90),
    )
    hero_mesh.materials.append(_make_textured_material("mat_hero", hero_img, rough_near))

    # Small 128x128 plaque in lower-left foreground (must stay full-res).
    _, small_mesh = _make_uv_plane(
        scene,
        "small_plaque",
        location=(-1.40, -0.35, -0.70),
        rotation_euler=(0.0, 0.0, math.radians(-12.0)),
        scale_xy=(0.35, 0.35),
    )
    small_mesh.materials.append(_make_textured_material("mat_small", small_img))

    # Five distant/angled 2K panels at receding depth so mip streaming loads coarse tiles.
    placements = (
        ((-2.2, 4.5, 0.7), (0.0, 0.0, math.radians(-22.0)), (0.85, 0.85)),
        ((2.3, 5.5, 0.5), (0.0, 0.0, math.radians(26.0)), (0.85, 0.85)),
        ((-2.8, 9.0, -0.6), (0.0, 0.0, math.radians(-35.0)), (1.05, 1.05)),
        ((2.9, 11.5, -0.5), (0.0, 0.0, math.radians(38.0)), (1.10, 1.10)),
        ((0.0, 15.0, 1.9), (math.radians(18.0), 0.0, 0.0), (1.35, 0.95)),
    )
    for idx, (img, (loc, rot, sc)) in enumerate(zip(panel_imgs, placements), start=1):
        _, mesh = _make_uv_plane(scene, f"panel_{idx}", loc, rot, sc)
        r_map = rough_far if idx == 2 else None
        mesh.materials.append(_make_textured_material(f"mat_panel_{idx}", img, r_map))

    # Perspective camera at -Y looking +Y towards origin.
    cam_data = bpy.data.cameras.new("P3CCam")
    cam_data.lens = 38.0
    cam_obj = bpy.data.objects.new("P3CCam", cam_data)
    cam_obj.location = (0.0, -4.4, 0.0)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Directional sun light from camera-side upper left.
    sun_data = bpy.data.lights.new("P3CSun", type='SUN')
    sun_data.energy = 2.6
    sun_obj = bpy.data.objects.new("P3CSun", sun_data)
    sun_obj.rotation_euler = (math.radians(52.0), math.radians(-18.0), math.radians(15.0))
    scene.collection.objects.link(sun_obj)

    return scene, cam_obj


def _isolate_bevel_settings(scene, mode: str, packed_stream_prop: bool) -> None:
    c = scene.cycles
    c.bevel_mode = mode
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
            "bevel_lt03_glass_shadows",
            "bevel_mat08_round_edges",
            "bevel_shadow_direct",
            "bevel_perceptual_as",
            "bevel_optix_opaque",
        ):
            if hasattr(c, attr):
                setattr(c, attr, False)
    assert hasattr(c, "bevel_packed_mip_streaming"), (
        "Expected CyclesRenderSettings.bevel_packed_mip_streaming RNA property"
    )
    c.bevel_packed_mip_streaming = bool(packed_stream_prop)


def child_main(job: dict) -> None:
    import bpy
    import _cycles

    _cycles.enable_print_stats()

    tex_dir = Path(job["tex_dir"])
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = job["device"]
    mode = job["mode"]
    packed_stream_prop = bool(job.get("packed_stream_prop", True))
    persistent = bool(job.get("persistent", False))
    res = int(job.get("res", 256))
    samples = int(job.get("samples", 16))
    frames = int(job.get("frames", 1))

    scene, cam_obj = _build_scene(tex_dir)
    bevel_device_check.enable_device(scene, device)

    r, c = scene.render, scene.cycles
    r.engine = 'CYCLES'
    r.resolution_x = res
    r.resolution_y = res
    r.resolution_percentage = 100
    r.use_persistent_data = persistent
    r.use_compositing = False
    r.use_sequencer = False
    if device == "CPU":
        r.threads_mode = 'FIXED'
        r.threads = 1

    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_mode = 'RGBA'
    r.image_settings.color_depth = '32'

    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.use_fast_gi = False
    c.seed = 42
    c.use_animated_seed = False
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 4
    c.volume_bounces = 0
    c.shading_system = False

    _isolate_bevel_settings(scene, mode, packed_stream_prop)

    cam_poses = (
        ((0.0, -4.4, 0.0), (math.radians(90.0), 0.0, 0.0)),
        ((0.55, -3.5, 0.22), (math.radians(87.0), 0.0, math.radians(8.0))),
    )
    for f_idx in range(frames):
        loc, rot = cam_poses[min(f_idx, len(cam_poses) - 1)]
        cam_obj.location = loc
        cam_obj.rotation_euler = rot
        scene.frame_set(f_idx + 1)
        r.filepath = str(out_dir / f"frame_{f_idx}.exr")
        bpy.ops.render.render(write_still=True)
        print(f"P3C_FRAME_DONE {f_idx}", flush=True)

    print("P3C_RENDER_END", flush=True)


# --------------------------------------------------------------------------------------------
# Parent helpers & log parsers.


def _available_devices(candidates: list[str]) -> list[str]:
    import bpy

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


def _run_child(
    root: Path,
    job: dict,
    extra_env: dict[str, str] | None = None,
    timeout: int = 360,
) -> str:
    import bpy

    env = dict(os.environ)
    for key in (
        "BEVEL_PACKED_STREAM",
        "BEVEL_PACKED_STREAM_HEADROOM_MB",
        "BEVEL_DISABLE_CUDA_SPEC",
    ):
        env.pop(key, None)
    # Disable async CUDA spec in child runs so test timing & determinism isolate Phase 3C.
    env["BEVEL_DISABLE_CUDA_SPEC"] = "1"
    for key, sub in (
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
    ):
        d = root / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    if extra_env:
        env.update(extra_env)

    cmd = [
        bpy.app.binary_path,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "3",
        "--debug-cycles",
        "--log-level",
        "info",
    ]
    if job.get("device") == "CPU":
        cmd.extend(["--threads", "1"])
    cmd.extend([
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--child",
        json.dumps(job),
    ])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
    )
    text = proc.stdout
    if proc.returncode != 0 or not RE_CHILD_END.search(text):
        raise AssertionError(
            f"child failed (rc={proc.returncode}) for job={job} env={extra_env}:\n{text[-5000:]}"
        )
    return text


def _parse_last_bytes(pattern: re.Pattern[str], text: str, label: str, required: bool = True) -> int:
    matches = pattern.findall(text)
    if not matches:
        if required:
            raise AssertionError(f"Missing '{label}' in Cycles output:\n{text[-3000:]}")
        return 0
    return int(matches[-1].replace(",", ""))


def _parse_all_bytes(pattern: re.Pattern[str], text: str) -> list[int]:
    return [int(m.replace(",", "")) for m in pattern.findall(text)]


def _parse_promoted_total(text: str) -> int:
    return sum(int(m) for m in RE_PROMOTED.findall(text))


def _parse_image_sections(text: str) -> tuple[str, str]:
    """Extract the last `Full Images:` and `Tiled Images:` blocks from Cycles render stats."""
    full_block = ""
    tiled_block = ""
    idx_full = text.rfind("Full Images:")
    if idx_full != -1:
        end_full = text.find("Tiled Images:", idx_full)
        end_sum = text.find("Full image memory:", idx_full)
        ends = [pos for pos in (end_full, end_sum) if pos != -1]
        full_block = text[idx_full : min(ends)] if ends else text[idx_full : idx_full + 2000]

    idx_tiled = text.rfind("Tiled Images:")
    if idx_tiled != -1:
        ends = [
            pos
            for pos in (
                text.find("Full image memory:", idx_tiled),
                text.find("Tiled image memory:", idx_tiled),
                text.find("Total image memory:", idx_tiled),
            )
            if pos != -1
        ]
        tiled_block = text[idx_tiled : min(ends)] if ends else text[idx_tiled : idx_tiled + 4000]

    return full_block, tiled_block


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _assert_hero_quadrant_orientation(img: np.ndarray, label: str) -> None:
    """Verify the centered hero quadrant plane is upright (not Y-flipped):
    Top-Left = Blue (B > R), Top-Right = Yellow (R > B & G > B),
    Bottom-Left = Red (R > B & R > G), Bottom-Right = Green (G > R & G > B)."""
    h, w, _ = img.shape
    # Hero plane sits centered in the frame (~35%..65% of image). Sample interior patches well
    # away from the center seam so mip filtering cannot blur across quadrants.
    tl = img[int(h * 0.38) : int(h * 0.45), int(w * 0.38) : int(w * 0.45), :3].mean(axis=(0, 1))
    tr = img[int(h * 0.38) : int(h * 0.45), int(w * 0.55) : int(w * 0.62), :3].mean(axis=(0, 1))
    bl = img[int(h * 0.55) : int(h * 0.62), int(w * 0.38) : int(w * 0.45), :3].mean(axis=(0, 1))
    br = img[int(h * 0.55) : int(h * 0.62), int(w * 0.55) : int(w * 0.62), :3].mean(axis=(0, 1))

    if not (tl[2] > tl[0] * 1.5 and tl[2] > tl[1] * 1.3):
        raise AssertionError(f"{label}: Top-Left quadrant should be Blue, got RGB={tl}")
    if not (tr[0] > tr[2] * 1.5 and tr[1] > tr[2] * 1.4):
        raise AssertionError(f"{label}: Top-Right quadrant should be Yellow, got RGB={tr}")
    if not (bl[0] > bl[1] * 1.5 and bl[0] > bl[2] * 1.5):
        raise AssertionError(f"{label}: Bottom-Left quadrant should be Red, got RGB={bl}")
    if not (br[1] > br[0] * 1.5 and br[1] > br[2] * 1.4):
        raise AssertionError(f"{label}: Bottom-Right quadrant should be Green, got RGB={br}")


# --------------------------------------------------------------------------------------------
# Test Suite.


class PackedMipStreamingTest(unittest.TestCase):
    root: Path
    tex_dir: Path
    gpu_devices: list[str]
    all_devices: list[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(tempfile.mkdtemp(prefix="bevel_packed_mip_stream_"))
        cls.tex_dir = cls.root / "textures"
        _generate_texture_set(cls.tex_dir)

        gpu_candidates = (
            [d for d in REQUESTED_DEVICES if d in ("OPTIX", "CUDA")]
            if REQUESTED_DEVICES
            else ["OPTIX", "CUDA"]
        )
        all_candidates = REQUESTED_DEVICES or ["CPU", "OPTIX", "CUDA"]
        cls.gpu_devices = _available_devices(gpu_candidates)
        cls.all_devices = _available_devices(all_candidates)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root, ignore_errors=True)

    def _run(
        self,
        tag: str,
        *,
        device: str,
        mode: str = "BEVEL",
        packed_stream_prop: bool = True,
        persistent: bool = False,
        res: int = 256,
        samples: int = 16,
        frames: int = 1,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[str, list[np.ndarray]]:
        out_dir = self.root / tag
        job = {
            "tex_dir": str(self.tex_dir),
            "out_dir": str(out_dir),
            "device": device,
            "mode": mode,
            "packed_stream_prop": packed_stream_prop,
            "persistent": persistent,
            "res": res,
            "samples": samples,
            "frames": frames,
        }
        text = _run_child(self.root, job, extra_env=extra_env)
        imgs = [M.read_rgba(out_dir / f"frame_{i}.exr") for i in range(frames)]
        return text, imgs

    def test_01_pressure_vram_reduction_and_visual_parity(self) -> None:
        if not self.gpu_devices:
            self.skipTest("No OPTIX or CUDA device available")

        for dev in self.gpu_devices:
            with self.subTest(device=dev):
                base_text, [base_img] = self._run(
                    f"t1_base_{dev}",
                    device=dev,
                    mode="BEVEL",
                    extra_env={"BEVEL_PACKED_STREAM": "off"},
                )
                M.assert_finite_nonblack(base_img, f"baseline_{dev}")
                _assert_hero_quadrant_orientation(base_img, f"baseline_{dev}")
                base_total = _parse_last_bytes(RE_TOTAL_IMAGE_MEM, base_text, "Total image memory")
                self.assertEqual(
                    _parse_last_bytes(RE_TILED_IMAGE_MEM, base_text, "Tiled image memory", False),
                    0,
                    f"{dev}: BEVEL_PACKED_STREAM=off must not tile packed images",
                )
                self.assertGreaterEqual(
                    base_total,
                    90 * 1024 * 1024,
                    f"{dev}: expected >= 90 MiB full-res baseline image memory, got {base_total}",
                )

                for variant, env_vars in (
                    ("always", {"BEVEL_PACKED_STREAM": "always"}),
                    (
                        "auto_pressure",
                        {
                            "BEVEL_PACKED_STREAM": "auto",
                            "BEVEL_PACKED_STREAM_HEADROOM_MB": "64",
                        },
                    ),
                ):
                    with self.subTest(device=dev, variant=variant):
                        stream_text, [stream_img] = self._run(
                            f"t1_{variant}_{dev}",
                            device=dev,
                            mode="BEVEL",
                            extra_env=env_vars,
                        )
                        M.assert_finite_nonblack(stream_img, f"{variant}_{dev}")
                        _assert_hero_quadrant_orientation(stream_img, f"{variant}_{dev}")

                        stream_total = _parse_last_bytes(
                            RE_TOTAL_IMAGE_MEM, stream_text, "Total image memory"
                        )
                        stream_tiled = _parse_last_bytes(
                            RE_TILED_IMAGE_MEM, stream_text, "Tiled image memory", required=False
                        )
                        promoted = _parse_promoted_total(stream_text)
                        self.assertGreater(
                            promoted,
                            0,
                            f"{dev}/{variant}: expected Bevel Packed Mip Streaming promotions > 0",
                        )
                        self.assertGreater(
                            stream_tiled,
                            0,
                            f"{dev}/{variant}: expected non-zero Tiled image memory",
                        )

                        reduction_pct = 100.0 * (1.0 - (stream_total / float(base_total)))
                        self.assertGreaterEqual(
                            reduction_pct,
                            50.0,
                            f"{dev}/{variant}: expected >= 50% image VRAM reduction, got "
                            f"{reduction_pct:.1f}% (base={base_total:,} B, streamed={stream_total:,} B)",
                        )

                        psnr_val = M.psnr(base_img, stream_img)
                        luma_bias = _mean_signed_luma_pct(stream_img, base_img)
                        self.assertGreaterEqual(
                            psnr_val,
                            34.0,
                            f"{dev}/{variant}: PSNR {psnr_val:.2f} dB < 34.0 dB vs full-res",
                        )
                        self.assertLessEqual(
                            abs(luma_bias),
                            1.0,
                            f"{dev}/{variant}: |luma_bias| {abs(luma_bias):.3f}% > 1.0%",
                        )

                        # Small 128x128 texture must stay full-res (not promoted to tiled).
                        full_block, tiled_block = _parse_image_sections(stream_text)
                        self.assertIn(
                            "small_128",
                            full_block,
                            f"{dev}/{variant}: small_128 must remain in Full Images:\n{full_block}",
                        )
                        self.assertNotIn(
                            "small_128",
                            tiled_block,
                            f"{dev}/{variant}: small_128 must NOT be promoted to Tiled Images:\n{tiled_block}",
                        )

    def test_02_zero_overhead_when_ample_vram(self) -> None:
        if not self.gpu_devices:
            self.skipTest("No OPTIX or CUDA device available")

        for dev in self.gpu_devices:
            with self.subTest(device=dev):
                off_text, [off_img] = self._run(
                    f"t2_off_{dev}",
                    device=dev,
                    mode="BEVEL",
                    extra_env={"BEVEL_PACKED_STREAM": "off"},
                )
                auto_text, [auto_img] = self._run(
                    f"t2_auto_{dev}",
                    device=dev,
                    mode="BEVEL",
                    extra_env={"BEVEL_PACKED_STREAM": "auto"},
                )

                self.assertEqual(
                    _parse_promoted_total(auto_text),
                    0,
                    f"{dev}: BEVEL_PACKED_STREAM=auto must not promote when VRAM headroom is ample",
                )
                self.assertEqual(
                    _parse_last_bytes(RE_TILED_IMAGE_MEM, auto_text, "Tiled image memory", False),
                    0,
                    f"{dev}: BEVEL_PACKED_STREAM=auto with ample VRAM must have 0 tiled image bytes",
                )
                off_total = _parse_last_bytes(RE_TOTAL_IMAGE_MEM, off_text, "Total image memory")
                auto_total = _parse_last_bytes(RE_TOTAL_IMAGE_MEM, auto_text, "Total image memory")
                self.assertEqual(
                    auto_total,
                    off_total,
                    f"{dev}: auto (ample VRAM) image bytes {auto_total:,} != off {off_total:,}",
                )

                psnr_val = M.psnr(off_img, auto_img)
                self.assertGreaterEqual(
                    psnr_val,
                    95.0,
                    f"{dev}: auto (ample VRAM) differed from off (PSNR={psnr_val:.2f} dB)",
                )

    def test_03_persistent_data_multiframe_reuse(self) -> None:
        if not self.gpu_devices:
            self.skipTest("No OPTIX or CUDA device available")

        for dev in self.gpu_devices:
            with self.subTest(device=dev):
                text, imgs = self._run(
                    f"t3_persist_{dev}",
                    device=dev,
                    mode="BEVEL",
                    persistent=True,
                    frames=2,
                    extra_env={"BEVEL_PACKED_STREAM": "always"},
                )
                self.assertEqual(len(imgs), 2)
                for idx, img in enumerate(imgs):
                    M.assert_finite_nonblack(img, f"persistent_{dev}_frame_{idx}")

                # Camera moved between frames, so the two rendered frames must differ.
                frame_delta = M.max_abs(imgs[0], imgs[1])
                self.assertGreater(
                    frame_delta,
                    0.05,
                    f"{dev}: persistent camera-moved frames unexpectedly identical ({frame_delta})",
                )

                # Verify both frames completed and tiled memory stayed resident across frames.
                markers = RE_FRAME_MARKER.findall(text)
                self.assertEqual(markers, ["0", "1"], f"{dev}: missing frame markers: {markers}")

                tiled_per_frame = _parse_all_bytes(RE_TILED_IMAGE_MEM, text)
                self.assertGreaterEqual(
                    len(tiled_per_frame),
                    2,
                    f"{dev}: expected per-frame Tiled image memory stats for both frames",
                )
                self.assertGreater(tiled_per_frame[0], 0)
                self.assertGreater(tiled_per_frame[1], 0)

                # Persistent data must not re-promote the textures from scratch on frame 2.
                promo_matches = [int(m) for m in RE_PROMOTED.findall(text)]
                self.assertEqual(
                    len(promo_matches),
                    1,
                    f"{dev}: expected promotion once on frame 1 (reused on frame 2), got {promo_matches}",
                )

                loaded_counts = [int(m) for m in RE_TILES_LOADED.findall(text)]
                if len(loaded_counts) >= 2:
                    self.assertGreater(loaded_counts[0], 0)
                    self.assertGreaterEqual(
                        loaded_counts[1],
                        loaded_counts[0],
                        f"{dev}: tile load counter regressed across persistent frames: {loaded_counts}",
                    )

    def test_04_stock_mode_bit_identity(self) -> None:
        if not self.all_devices:
            self.skipTest("No render devices available")

        for dev in self.all_devices:
            with self.subTest(device=dev):
                res = 128 if dev == "CPU" else 256
                samples = 4 if dev == "CPU" else 16

                stock_off_text, [stock_off_img] = self._run(
                    f"t4_stock_off_{dev}",
                    device=dev,
                    mode="STOCK",
                    packed_stream_prop=False,
                    res=res,
                    samples=samples,
                    extra_env={"BEVEL_PACKED_STREAM": "off"},
                )
                stock_on_text, [stock_on_img] = self._run(
                    f"t4_stock_always_{dev}",
                    device=dev,
                    mode="STOCK",
                    packed_stream_prop=True,
                    res=res,
                    samples=samples,
                    extra_env={"BEVEL_PACKED_STREAM": "always"},
                )

                M.assert_finite_nonblack(stock_off_img, f"stock_off_{dev}")
                M.assert_finite_nonblack(stock_on_img, f"stock_always_{dev}")

                self.assertEqual(
                    _parse_promoted_total(stock_on_text),
                    0,
                    f"{dev}: STOCK mode must never promote packed textures even with BEVEL_PACKED_STREAM=always",
                )
                self.assertEqual(
                    _parse_last_bytes(
                        RE_TILED_IMAGE_MEM, stock_on_text, "Tiled image memory", required=False
                    ),
                    0,
                    f"{dev}: STOCK mode must have 0 tiled image memory",
                )

                if dev == "CPU":
                    diff = M.max_abs(stock_off_img, stock_on_img)
                    self.assertEqual(
                        diff,
                        0.0,
                        f"CPU STOCK mode was not bit-identical (max_abs={diff})",
                    )
                else:
                    psnr_val = M.psnr(stock_off_img, stock_on_img)
                    self.assertGreaterEqual(
                        psnr_val,
                        95.0,
                        f"{dev} STOCK mode deviated (PSNR={psnr_val:.2f} dB < 95 dB)",
                    )


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if argv[:1] == ["--child"]:
        child_main(json.loads(argv[1]))
        return

    unit_argv: list[str] = [sys.argv[0]]
    idx = 0
    while idx < len(argv):
        if argv[idx] == "--device" and idx + 1 < len(argv):
            REQUESTED_DEVICES.append(argv[idx + 1].upper())
            idx += 2
        else:
            unit_argv.append(argv[idx])
            idx += 1

    unittest.main(argv=unit_argv, exit=True)


if __name__ == "__main__":
    main()
