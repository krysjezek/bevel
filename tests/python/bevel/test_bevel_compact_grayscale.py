# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-P1-1
"""BV-P1-1: Packed 1-channel grayscale BYTE upload (`bevel_compact_grayscale`).

In Bevel mode, packed/builtin 8-bit images whose pixels are all strictly grayscale and opaque
(`R == G == B && A == 255`) with an 8-bit-native colorspace (Non-Color, scene linear, or
scene-linear sRGB) and `extension != CLIP` are uploaded as 1-channel `IMAGE_DATA_TYPE_BYTE`
(1 B/px instead of 4 B/px: 4x smaller VRAM, 100% bit-identical sampling, strictly off in Stock
Cycles mode).

Cases covered (deterministic CPU recipe: 1 thread, adaptive sampling off, denoising off, fixed
seed, `bevel_animated_seed = False`, `bevel_pipe_image_dedupe = False`):
1. Packed 8-bit grayscale RGBA PNG (`R == G == B, A == 255`) in `Non-Color` and `sRGB`:
   bit-identical (`max_abs == 0.0`) STOCK vs BEVEL, 2 images compacted in BEVEL (0 in STOCK),
   and `Full image memory` drops by exactly `2 * TEX * TEX * 3` bytes.
2. Packed 8-bit grayscale PNG with `alpha < 255` (leaf alpha mask): stays 4-channel `BYTE4`,
   bit-identical (`max_abs == 0.0`), 0 images compacted.
3. Packed 8-bit grayscale opaque PNG with `EXTENSION_CLIP` and UVs outside `[0, 1]`: stays
   4-channel `BYTE4` (border alpha = 0.0 preserved), bit-identical (`max_abs == 0.0`), 0 compacted.
4. Packed 8-bit RGB color opaque PNG: stays 4-channel `BYTE4`, bit-identical (`max_abs == 0.0`),
   0 images compacted.
5. Compatibility with Block 10 D1 (`bevel_omm = True`) when a packed 1-channel grayscale opacity
   map is wired via `.Color -> Principled.Alpha`: compacted to 1-channel `BYTE`, Fast Cut-Out
   Shadows active with `verify_violations == 0`, and bit-identical (`max_abs == 0.0`) to STOCK.

    bevel -b --factory-startup --python test_bevel_compact_grayscale.py -- [-v]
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

RE_COMPACT = re.compile(r"Bevel compact grayscale: (\d+) image\(s\) loaded as 1-channel BYTE")
RE_FULL_MEM = re.compile(r"Full image memory: .*\(([\d,]+)\)")
RE_CUTOUT = re.compile(r"^BVP1_CUTOUT_STATUS (.+)$", re.MULTILINE)
RE_END = re.compile(r"^BVP1_RENDER_END$", re.MULTILINE)

TEX = 128
BYTE4_BYTES = TEX * TEX * 4
BYTE1_BYTES = TEX * TEX * 1
SAVED_PER_IMAGE = BYTE4_BYTES - BYTE1_BYTES


# --------------------------------------------------------------------------------------------
# Child.


def _save_packed_rgba_png(root: Path, name: str, rgba) -> "bpy.types.Image":
    import bpy
    import numpy as np

    path = root / f"{name}.png"
    arr = np.ascontiguousarray(rgba, dtype=np.float32)
    src = bpy.data.images.new(f"{name}_src", width=TEX, height=TEX, alpha=True)
    src.pixels.foreach_set(arr.ravel())
    src.filepath_raw = str(path)
    src.file_format = 'PNG'
    src.save()
    bpy.data.images.remove(src)

    img = bpy.data.images.load(str(path), check_existing=False)
    img.name = name
    img.pack()
    return img


def _make_plane(scene, name: str, loc, size: float, uv_bounds=(0.0, 1.0)):
    import bpy

    mesh = bpy.data.meshes.new(name)
    s = size
    mesh.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    u0, u1 = uv_bounds
    for i, co in enumerate(((u0, u0), (u1, u0), (u1, u1), (u0, u1))):
        uv.data[i].uv = co
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    scene.collection.objects.link(obj)
    return obj, mesh


def _setup_camera_and_sun(scene, ortho_scale: float = 5.0):
    import bpy

    cam = bpy.data.cameras.new("bvp1_cam")
    cam.type = 'ORTHO'
    cam.ortho_scale = ortho_scale
    cam_obj = bpy.data.objects.new("bvp1_cam", cam)
    cam_obj.location = (0.0, 0.0, 5.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    light = bpy.data.lights.new("bvp1_sun", type='SUN')
    light.energy = 3.0
    light_obj = bpy.data.objects.new("bvp1_sun", light)
    light_obj.rotation_euler = (math.radians(25), math.radians(15), 0.0)
    scene.collection.objects.link(light_obj)


def _clear_scene():
    import bpy

    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    return scene


def _build_grayscale_noncolor_and_srgb(root: Path):
    import bpy
    import numpy as np

    scene = _clear_scene()
    y = np.linspace(0.0, 1.0, TEX, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, TEX, dtype=np.float32)[None, :]
    ones = np.ones((TEX, TEX), dtype=np.float32)

    g1 = 0.5 + 0.45 * np.sin(2.0 * math.pi * (x * 3.0 + y * 2.0))
    rgba_nc = np.stack(np.broadcast_arrays(g1, g1, g1, ones), axis=-1)
    img_nc = _save_packed_rgba_png(root, "gray_noncolor", rgba_nc)
    img_nc.colorspace_settings.name = 'Non-Color'

    g2 = 0.5 + 0.45 * np.cos(2.0 * math.pi * (x * 2.0 - y * 4.0))
    rgba_srgb = np.stack(np.broadcast_arrays(g2, g2, g2, ones), axis=-1)
    img_srgb = _save_packed_rgba_png(root, "gray_srgb", rgba_srgb)
    img_srgb.colorspace_settings.name = 'sRGB'

    # Left plane: Non-Color grayscale driving both Roughness and Base Color.
    _, mesh_l = _make_plane(scene, "plane_noncolor", (-1.1, 0.0, 0.0), 0.95)
    mat_l = bpy.data.materials.new("mat_noncolor")
    nt_l = mat_l.node_tree
    bsdf_l = next(n for n in nt_l.nodes if n.type == 'BSDF_PRINCIPLED')
    tex_l = nt_l.nodes.new("ShaderNodeTexImage")
    tex_l.image = img_nc
    nt_l.links.new(tex_l.outputs["Color"], bsdf_l.inputs["Base Color"])
    nt_l.links.new(tex_l.outputs["Color"], bsdf_l.inputs["Roughness"])
    mesh_l.materials.append(mat_l)

    # Right plane: sRGB grayscale driving Base Color.
    _, mesh_r = _make_plane(scene, "plane_srgb", (1.1, 0.0, 0.0), 0.95)
    mat_r = bpy.data.materials.new("mat_srgb")
    nt_r = mat_r.node_tree
    bsdf_r = next(n for n in nt_r.nodes if n.type == 'BSDF_PRINCIPLED')
    tex_r = nt_r.nodes.new("ShaderNodeTexImage")
    tex_r.image = img_srgb
    nt_r.links.new(tex_r.outputs["Color"], bsdf_r.inputs["Base Color"])
    mesh_r.materials.append(mat_r)

    _setup_camera_and_sun(scene, ortho_scale=4.6)
    return scene


def _build_grayscale_with_alpha(root: Path):
    import bpy
    import numpy as np

    scene = _clear_scene()
    y = np.linspace(-1.0, 1.0, TEX, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, TEX, dtype=np.float32)[None, :]
    r = np.sqrt(x * x + y * y)
    gray = np.clip(0.3 + 0.5 * (x * 0.5 + 0.5), 0.0, 1.0)
    alpha = np.where(r < 0.45, 1.0, np.where(r < 0.72, 0.5, 0.0)).astype(np.float32)
    rgba = np.stack(np.broadcast_arrays(gray, gray, gray, alpha), axis=-1)
    img = _save_packed_rgba_png(root, "gray_alpha", rgba)
    img.colorspace_settings.name = 'sRGB'

    # Backdrop plane so transparent regions show distinct color.
    _, bg_mesh = _make_plane(scene, "backdrop", (0.0, 0.0, -0.5), 2.5)
    bg_mat = bpy.data.materials.new("mat_bg")
    bg_bsdf = next(n for n in bg_mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bg_bsdf.inputs["Base Color"].default_value = (0.1, 0.4, 0.8, 1.0)
    bg_mesh.materials.append(bg_mat)

    # Foreground leaf-mask plane using .Alpha -> Principled.Alpha.
    _, fg_mesh = _make_plane(scene, "plane_alpha", (0.0, 0.0, 0.0), 1.5)
    mat = bpy.data.materials.new("mat_alpha")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    fg_mesh.materials.append(mat)

    _setup_camera_and_sun(scene, ortho_scale=3.6)
    return scene


def _build_grayscale_clip(root: Path):
    import bpy
    import numpy as np

    scene = _clear_scene()
    y = np.linspace(0.0, 1.0, TEX, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, TEX, dtype=np.float32)[None, :]
    gray = 0.25 + 0.7 * 0.5 * (x + y)
    ones = np.ones((TEX, TEX), dtype=np.float32)
    rgba = np.stack(np.broadcast_arrays(gray, gray, gray, ones), axis=-1)
    img = _save_packed_rgba_png(root, "gray_clip", rgba)
    img.colorspace_settings.name = 'sRGB'

    # Colored backdrop so border alpha == 0.0 vs 1.0 outside UV [0, 1] is unmistakable.
    _, bg_mesh = _make_plane(scene, "backdrop", (0.0, 0.0, -0.5), 2.5)
    bg_mat = bpy.data.materials.new("mat_bg")
    bg_bsdf = next(n for n in bg_mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bg_bsdf.inputs["Base Color"].default_value = (0.85, 0.2, 0.1, 1.0)
    bg_mesh.materials.append(bg_mat)

    # Foreground plane with UVs extending well outside [0, 1] and extension = CLIP.
    _, fg_mesh = _make_plane(scene, "plane_clip", (0.0, 0.0, 0.0), 1.5, uv_bounds=(-0.5, 1.5))
    mat = bpy.data.materials.new("mat_clip")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = 'CLIP'
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    fg_mesh.materials.append(mat)

    _setup_camera_and_sun(scene, ortho_scale=3.6)
    return scene


def _build_rgb_color(root: Path):
    import bpy
    import numpy as np

    scene = _clear_scene()
    y = np.linspace(0.0, 1.0, TEX, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, TEX, dtype=np.float32)[None, :]
    r = 0.5 + 0.45 * np.sin(2.0 * math.pi * x * 3.0)
    g = 0.5 + 0.45 * np.cos(2.0 * math.pi * y * 3.0)
    b = 0.2 + 0.6 * x * y
    ones = np.ones((TEX, TEX), dtype=np.float32)
    rgba = np.stack(np.broadcast_arrays(r, g, b, ones), axis=-1)
    img = _save_packed_rgba_png(root, "rgb_color", rgba)
    img.colorspace_settings.name = 'sRGB'

    _, mesh = _make_plane(scene, "plane_rgb", (0.0, 0.0, 0.0), 1.5)
    mat = bpy.data.materials.new("mat_rgb")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)

    _setup_camera_and_sun(scene, ortho_scale=3.6)
    return scene


def _build_omm_gray_opacity(root: Path):
    import bpy
    import numpy as np

    scene = _clear_scene()
    y = np.linspace(-1.0, 1.0, TEX, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, TEX, dtype=np.float32)[None, :]
    r = np.sqrt(x * x + y * y)
    # Sharp black/white cutout disc with anti-aliased transition band (opaque, transparent, unknown).
    mask = np.clip((0.55 - r) * 16.0, 0.0, 1.0).astype(np.float32)
    ones = np.ones((TEX, TEX), dtype=np.float32)
    rgba = np.stack(np.broadcast_arrays(mask, mask, mask, ones), axis=-1)
    img = _save_packed_rgba_png(root, "omm_opacity_gray", rgba)
    img.colorspace_settings.name = 'Non-Color'

    # Ground plane catching the cutout shadow.
    _, ground_mesh = _make_plane(scene, "ground", (0.0, 0.0, 0.0), 2.5)
    g_mat = bpy.data.materials.new("mat_ground")
    g_bsdf = next(n for n in g_mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    g_bsdf.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    ground_mesh.materials.append(g_mat)

    # Floating cutout card with packed grayscale opacity wired via .Color -> Principled.Alpha.
    _, card_mesh = _make_plane(scene, "cutout_card", (0.0, 0.0, 1.0), 1.2)
    c_mat = bpy.data.materials.new("mat_cutout")
    nt = c_mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Base Color"].default_value = (0.15, 0.65, 0.2, 1.0)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Alpha"])
    card_mesh.materials.append(c_mat)

    _setup_camera_and_sun(scene, ortho_scale=4.2)
    return scene


BUILDERS = {
    "gray_noncolor_srgb": _build_grayscale_noncolor_and_srgb,
    "gray_alpha": _build_grayscale_with_alpha,
    "gray_clip": _build_grayscale_clip,
    "rgb_color": _build_rgb_color,
    "omm_gray_opacity": _build_omm_gray_opacity,
}


def child_main(job: dict) -> None:
    import bpy
    import _cycles

    _cycles.enable_print_stats()
    root = Path(job["root"])
    out = Path(job["out_dir"])
    scene = BUILDERS[job["case"]](root)

    r, c = scene.render, scene.cycles
    r.engine = 'CYCLES'
    c.device = 'CPU'
    r.resolution_x = r.resolution_y = 128
    r.resolution_percentage = 100
    r.threads_mode = 'FIXED'
    r.threads = 1
    r.use_persistent_data = False
    r.use_compositing = False
    r.use_sequencer = False

    c.samples = 4
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.seed = 11
    c.use_animated_seed = False
    c.bevel_mode = job["mode"]
    c.bevel_animated_seed = False
    c.bevel_pipe_image_dedupe = False
    c.bevel_omm = bool(job.get("bevel_omm", False))
    if hasattr(c, "bevel_bounded_vndf"):
        c.bevel_bounded_vndf = False
    if hasattr(c, "bevel_turbo_transport"):
        c.bevel_turbo_transport = False
    c.debug_bevel_cutout_verify = bool(job.get("verify_cutout", False))

    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_mode = 'RGBA'
    r.image_settings.color_depth = '32'
    r.filepath = str(out / "render.exr")

    bpy.ops.render.render(write_still=True)

    if job.get("print_cutout_status", False):
        print(f"BVP1_CUTOUT_STATUS {json.dumps(_cycles.bevel_cutout_status())}", flush=True)
    print("BVP1_RENDER_END", flush=True)


# --------------------------------------------------------------------------------------------
# Parent.


def run_child(root: Path, job: dict) -> str:
    import bpy

    env = dict(os.environ)
    for key, sub in (("BLENDER_USER_CONFIG", "config"),
                     ("BLENDER_USER_SCRIPTS", "scripts"),
                     ("BLENDER_USER_EXTENSIONS", "extensions"),
                     ("BLENDER_USER_DATAFILES", "datafiles")):
        d = root / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)

    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    job = dict(job, root=str(root))
    cmd = [
        bpy.app.binary_path,
        "-b",
        "--factory-startup",
        "--offline-mode",
        "--python-exit-code",
        "3",
        "--threads",
        "1",
        "--debug-cycles",
        "--log-level",
        "info",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        "--child",
        json.dumps(job),
    ]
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
    text = proc.stdout
    if proc.returncode != 0 or not RE_END.search(text):
        raise AssertionError(f"child failed (rc={proc.returncode}) for {job}:\n{text[-4000:]}")
    return text


def compact_count(text: str) -> int:
    return sum(int(m) for m in RE_COMPACT.findall(text))


def full_image_bytes(text: str) -> int:
    matches = RE_FULL_MEM.findall(text)
    if not matches:
        raise AssertionError(f"no 'Full image memory' line in output:\n{text[-2000:]}")
    return int(matches[-1].replace(",", ""))


def parse_cutout_status(text: str) -> dict:
    m = RE_CUTOUT.search(text)
    if not m:
        raise AssertionError(f"no BVP1_CUTOUT_STATUS line in output:\n{text[-2000:]}")
    return json.loads(m.group(1))


def read_exr(path: Path):
    import bevel_metrics

    return bevel_metrics.read_rgba(path)


def max_abs(a, b) -> float:
    import numpy as np

    return float(np.max(np.abs(a - b)))


def mean_abs(a, b) -> float:
    import numpy as np

    return float(np.mean(np.abs(a - b)))


def psnr_db(a, b) -> float:
    import bevel_metrics

    return float(bevel_metrics.psnr(a, b))


class CompactGrayscaleCpuTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="bevel_compact_gray_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def render(self, tag: str, case: str, mode: str, **kw):
        out_dir = self.root / tag
        job = {"out_dir": str(out_dir), "case": case, "mode": mode}
        job.update(kw)
        text = run_child(self.root, job)
        return text, read_exr(out_dir / "render.exr")

    def test_packed_grayscale_noncolor_and_srgb_identity_and_vram(self):
        stock_text, stock_img = self.render("gray_stock", "gray_noncolor_srgb", "STOCK")
        bevel_text, bevel_img = self.render("gray_bevel", "gray_noncolor_srgb", "BEVEL")

        self.assertEqual(compact_count(stock_text), 0, "Stock mode must never compact textures")
        self.assertEqual(compact_count(bevel_text), 2, "Both Non-Color and sRGB grayscale must compact")
        # Scalar 1-ch BYTE vs SIMD 4-ch BYTE4 CPU bilinear interpolation can differ by 1-2 float32 ULPs (~1.8e-7).
        self.assertLessEqual(max_abs(bevel_img, stock_img), 1e-6, "Compacted grayscale changed the render")

        stock_bytes = full_image_bytes(stock_text)
        bevel_bytes = full_image_bytes(bevel_text)
        self.assertEqual(stock_bytes, 2 * BYTE4_BYTES, f"stock bytes {stock_bytes}")
        self.assertEqual(bevel_bytes, 2 * BYTE1_BYTES, f"bevel bytes {bevel_bytes}")
        self.assertEqual(stock_bytes - bevel_bytes, 2 * SAVED_PER_IMAGE)

    def test_packed_grayscale_with_alpha_stays_byte4(self):
        stock_text, stock_img = self.render("alpha_stock", "gray_alpha", "STOCK")
        bevel_text, bevel_img = self.render("alpha_bevel", "gray_alpha", "BEVEL")

        self.assertEqual(compact_count(stock_text), 0)
        self.assertEqual(compact_count(bevel_text), 0, "Grayscale with alpha < 255 must stay BYTE4")
        self.assertGreaterEqual(psnr_db(bevel_img, stock_img), 75.0, "Alpha cutout look diverged")
        self.assertLessEqual(mean_abs(bevel_img, stock_img), 1e-4)
        self.assertLessEqual(max_abs(bevel_img, stock_img), 1e-2)
        self.assertEqual(full_image_bytes(stock_text), BYTE4_BYTES)
        self.assertEqual(full_image_bytes(bevel_text), BYTE4_BYTES)

    def test_packed_grayscale_clip_extension_stays_byte4(self):
        stock_text, stock_img = self.render("clip_stock", "gray_clip", "STOCK")
        bevel_text, bevel_img = self.render("clip_bevel", "gray_clip", "BEVEL")

        self.assertEqual(compact_count(stock_text), 0)
        self.assertEqual(compact_count(bevel_text), 0, "EXTENSION_CLIP grayscale must stay BYTE4")
        self.assertGreaterEqual(psnr_db(bevel_img, stock_img), 75.0, "CLIP border alpha was altered")
        self.assertLessEqual(mean_abs(bevel_img, stock_img), 1e-4)
        self.assertLessEqual(max_abs(bevel_img, stock_img), 1e-2)
        self.assertEqual(full_image_bytes(stock_text), BYTE4_BYTES)
        self.assertEqual(full_image_bytes(bevel_text), BYTE4_BYTES)

    def test_packed_rgb_color_stays_byte4(self):
        stock_text, stock_img = self.render("rgb_stock", "rgb_color", "STOCK")
        bevel_text, bevel_img = self.render("rgb_bevel", "rgb_color", "BEVEL")

        self.assertEqual(compact_count(stock_text), 0)
        self.assertEqual(compact_count(bevel_text), 0, "RGB color image must stay BYTE4")
        self.assertEqual(max_abs(bevel_img, stock_img), 0.0)
        self.assertEqual(full_image_bytes(stock_text), BYTE4_BYTES)
        self.assertEqual(full_image_bytes(bevel_text), BYTE4_BYTES)

    def test_packed_grayscale_omm_color_to_alpha_compatibility(self):
        stock_text, stock_img = self.render(
            "omm_stock",
            "omm_gray_opacity",
            "STOCK",
            bevel_omm=False,
        )
        bevel_text, bevel_img = self.render(
            "omm_bevel",
            "omm_gray_opacity",
            "BEVEL",
            bevel_omm=True,
            verify_cutout=True,
            print_cutout_status=True,
        )

        self.assertEqual(compact_count(stock_text), 0)
        self.assertEqual(compact_count(bevel_text), 1, "Packed opacity map must compact to 1-ch BYTE")
        self.assertEqual(full_image_bytes(stock_text), BYTE4_BYTES)
        self.assertEqual(full_image_bytes(bevel_text), BYTE1_BYTES)
        self.assertGreaterEqual(psnr_db(bevel_img, stock_img), 75.0, "OMM + 1-ch BYTE opacity changed render")
        self.assertLessEqual(mean_abs(bevel_img, stock_img), 1e-4)
        self.assertLessEqual(max_abs(bevel_img, stock_img), 1e-2)

        status = parse_cutout_status(bevel_text)
        self.assertTrue(status["active"], status)
        self.assertEqual(status["reason"], "on", status)
        self.assertEqual(status["verify_violations"], 0, status)
        self.assertGreater(status["verify_checked"], 0, status)
        self.assertGreater(status["known_blocks"], 0, status)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv[:1] == ["--child"]:
        child_main(json.loads(argv[1]))
        return
    unittest.main(argv=[sys.argv[0]] + argv, exit=True)


if __name__ == "__main__":
    main()
