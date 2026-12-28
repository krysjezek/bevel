# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-B9-3: exact image dedupe (`bevel_pipe_image_dedupe`).

Byte-identical full images that the stock image manager loads separately (different files with the
same content, or different packed datablocks) share one
device copy. A hit needs the same key (storage type and size, interpolation, extension, channels,
colourspace, alpha handling) and `memcmp` equality with the resident copy, so the render is
unchanged: CPU `max_abs == 0` against dedupe off.

The scene is built procedurally in the child: six planes, each with its own Image datablock,
all made from one 256x256 PNG written by the test:
- `file_a`, `file_b`: two files with the same bytes (the stock manager keys files by path, so it
  loads both)
- `packed_a`, `packed_b`: two packed datablocks with the same PNG bytes (Blender loader)
- `noncolor`: a third file copy, Non-Color colourspace (never shares)
- `closest`: a fourth file copy, Closest interpolation (never shares)

Expected hits: the file pair (1), the packed pair (1), and the packed copies against the file copy
when the two loaders produce the same bytes and alpha flags (`EXPECTED_HITS`, measured, see there).

Deterministic CPU recipe: 1 thread, adaptive sampling off, denoising off, fixed seed, 128x128.

Cycles' log (`--debug-cycles --log-level info`): `Bevel image dedupe: <n> image(s) share a device
copy`, per scene update with hits. Render statistics (`_cycles.enable_print_stats()`):
`Full image memory: ... (<bytes>)`.

    bevel -b --factory-startup --python test_bevel_pipe_dedupe.py -- [-v]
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

RE_HITS = re.compile(r"Bevel image dedupe: (\d+) image\(s\) share a device copy")
RE_FULL_MEM = re.compile(r"Full image memory: .*\(([\d,]+)\)")
RE_END = re.compile(r"^B9T7_RENDER_END (\d+)", re.MULTILINE)

TEX = 256
IMAGE_BYTES = TEX * TEX * 4  # BYTE4
PLANES = ("file_a", "file_b", "packed_a", "packed_b", "noncolor", "closest")
# Deterministic load order: the packed copies load first, in `device_load_builtin` (one inserts,
# the other hits: 1), then the files in `device_update` (both hit that entry: 2), whatever the
# order inside each pass; Non-Color and Closest never hit (key). It relies on the Blender loader and
# OIIO producing the same BYTE4 pixels and alpha flags for this opaque RGBA PNG.
EXPECTED_HITS = 3
HITS_MESSAGE = ("expected 3 hits: if this fails with 1, the Blender loader (packed) and OIIO (file) no "
                "longer give identical bytes/alpha flags for the same PNG; anything else is a bug")
# Owner candidates (the packed copies load first) and a duplicate.
REMOVE_EDITS = ("remove_packed_a", "remove_packed_b", "remove_file_a")


# --------------------------------------------------------------------------------------------
# Child.


def _write_png(path: Path, invert: bool = False) -> None:
    import bpy
    import numpy as np
    y = np.linspace(0.0, 1.0, TEX, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, TEX, dtype=np.float32)[None, :]
    r = 0.5 + 0.45 * np.sin(6.2831853 * x * 4.0)
    g = 0.5 + 0.45 * np.cos(6.2831853 * y * 3.0)
    b = 0.2 + 0.6 * x * y
    a = np.ones((TEX, TEX), dtype=np.float32)
    rgba = np.stack(np.broadcast_arrays(r, g, b, a), axis=-1).astype(np.float32)
    if invert:
        rgba[..., :3] = 1.0 - rgba[..., :3]
    img = bpy.data.images.new("b9t7_src", width=TEX, height=TEX, alpha=True)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def _image(name: str, root: Path):
    import bpy
    src = root / "b9t7_src.png"
    if name in ("packed_a", "packed_b"):
        img = bpy.data.images.load(str(src), check_existing=False)
        img.name = name
        img.pack()
        return img
    path = root / f"b9t7_{name}.png"
    if not path.exists():
        shutil.copyfile(src, path)
    img = bpy.data.images.load(str(path), check_existing=False)
    img.name = name
    if name == "noncolor":
        img.colorspace_settings.name = 'Non-Color'
    return img


def _plane(scene, name: str, x: float, y: float, img):
    import bpy
    mesh = bpy.data.meshes.new(name)
    s = 0.9
    mesh.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for i, co in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[i].uv = co
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (x, y, 0.0)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = "b9t7_tex"
    tex.image = img
    if name == "closest":
        tex.interpolation = 'Closest'
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)


def build_scene(root: Path):
    import bpy
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj)
    if not (root / "b9t7_src.png").exists():
        _write_png(root / "b9t7_src.png")
    for i, name in enumerate(PLANES):
        _plane(scene, name, (i % 3) * 2.0 - 2.0, (i // 3) * 2.0 - 1.0, _image(name, root))
    cam = bpy.data.cameras.new("b9t7_cam")
    cam.type = 'ORTHO'
    cam.ortho_scale = 6.4
    cam_obj = bpy.data.objects.new("b9t7_cam", cam)
    cam_obj.location = (0.0, 0.0, 5.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    light = bpy.data.lights.new("b9t7_sun", type='SUN')
    light.energy = 3.0
    light_obj = bpy.data.objects.new("b9t7_sun", light)
    light_obj.rotation_euler = (math.radians(20), 0.0, 0.0)
    scene.collection.objects.link(light_obj)
    return scene


def child_main(job: dict) -> None:
    import bpy
    import _cycles
    _cycles.enable_print_stats()
    root = Path(job["root"])
    out = Path(job["out_dir"])
    scene = build_scene(root)
    r, c = scene.render, scene.cycles
    r.engine = 'CYCLES'
    device = job.get("device", "CPU")
    if device == "CPU":
        c.device = 'CPU'
    else:
        import bevel_gate_bench as gb
        gb._enable_device(scene, device)
    r.resolution_x = r.resolution_y = 128
    r.resolution_percentage = 100
    r.threads_mode = 'FIXED'
    r.threads = 1
    r.use_persistent_data = bool(job.get("persistent", False))
    r.use_compositing = False
    r.use_sequencer = False
    c.samples = 4
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.seed = 11
    c.use_animated_seed = False
    c.bevel_mode = job.get("mode", "BEVEL")
    c.bevel_pipe_image_dedupe = bool(job["dedupe"])
    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_depth = '32'
    for i, edit in enumerate(job.get("renders", [None])):
        if i > 0 and "dedupe_later" in job:
            c.bevel_pipe_image_dedupe = bool(job["dedupe_later"])
        if edit == "add_copy":
            # Another file copy of the source PNG (would share with dedupe on).
            _plane(scene, "copy", 2.0, 2.2, _image("copy", root))
        elif edit is not None and edit.startswith("remove_"):
            mat = bpy.data.materials[edit.split("remove_")[1]]
            mat.node_tree.nodes.remove(mat.node_tree.nodes["b9t7_tex"])
            # A new image of the same size, loaded in the same update right after the free: a slot
            # freed while still shared would likely hand its memory to it (CPU and GPU), which an
            # identical render cannot show otherwise (freed memory keeps its pixels).
            new_png = root / "b9t7_new.png"
            if not new_png.exists():
                _write_png(new_png, invert=True)
            new_img = bpy.data.images.load(str(new_png), check_existing=False)
            new_img.name = "new_image"  # A file image: loaded by `device_update` after its frees.
            _plane(scene, "new_image", 0.0, 2.2, new_img)
        r.filepath = str(out / f"render_{i}.exr")
        bpy.ops.render.render(write_still=True)
        print(f"B9T7_RENDER_END {i}", flush=True)


# --------------------------------------------------------------------------------------------
# Parent.


def run_child(root: Path, job: dict) -> str:
    import bpy
    env = dict(os.environ)
    for key, sub in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                     ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles")):
        d = root / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    job = dict(job, root=str(root))
    cmd = [bpy.app.binary_path, "-b", "--factory-startup", "--offline-mode", "--python-exit-code", "3",
           "--threads", "1", "--debug-cycles", "--log-level", "info",
           "-P", str(Path(__file__).resolve()), "--", "--child", json.dumps(job)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", env=env, timeout=900)
    text = proc.stdout
    n = len(job.get("renders", [None]))
    if proc.returncode != 0 or len(RE_END.findall(text)) != n:
        raise AssertionError(f"child failed (rc={proc.returncode}) for {job}:\n{text[-4000:]}")
    return text


def _verdict():
    import bevel_gate_verdict
    return bevel_gate_verdict


def hits(text: str) -> int:
    return sum(int(m) for m in RE_HITS.findall(text))


def full_image_bytes(text: str) -> list[int]:
    return [int(m.replace(",", "")) for m in RE_FULL_MEM.findall(text)]


def read(path: Path):
    import bevel_metrics
    return bevel_metrics.read_rgba(path)


def max_abs(a, b) -> float:
    import numpy as np
    return float(np.max(np.abs(a - b)))


class PipeDedupeCpuTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="bevel_pipe_dedupe_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def render(self, name: str, **kw) -> tuple[str, list]:
        job = {"out_dir": str(self.root / name), "dedupe": False}
        job.update(kw)
        text = run_child(self.root, job)
        n = len(job.get("renders", [None]))
        return text, [read(self.root / name / f"render_{i}.exr") for i in range(n)]

    def test_stock_repeatable_first(self):
        _, a = self.render("stock_a", mode="STOCK")
        _, b = self.render("stock_b", mode="STOCK")
        self.assertEqual(max_abs(a[0], b[0]), 0.0, "the CPU recipe is not repeatable")

    def test_dedupe_identity_cpu(self):
        off_text, off = self.render("off", dedupe=False)
        on_text, on = self.render("on", dedupe=True)
        self.assertEqual(hits(off_text), 0)
        self.assertEqual(hits(on_text), EXPECTED_HITS, HITS_MESSAGE)
        self.assertEqual(max_abs(on[0], off[0]), 0.0, "dedupe changed the image")

    def test_dedupe_stock_mode_off(self):
        text, _ = self.render("stock_on", mode="STOCK", dedupe=True)
        self.assertEqual(hits(text), 0, "Stock mode reached the dedupe")

    def test_dedupe_remove_owner_keeps_duplicate(self):
        # The packed copies load first (`device_load_builtin`), in parallel, so either packed copy
        # owns the shared slot: remove each, and a file duplicate.
        for edit in REMOVE_EDITS:
            with self.subTest(edit=edit):
                text, got = self.render(f"pd_{edit}", dedupe=True, persistent=True,
                                        renders=[None, edit])
                self.assertGreater(hits(text), 0)
                _, fresh = self.render(f"fresh_{edit}", dedupe=False, renders=[edit])
                self.assertEqual(max_abs(got[1], fresh[0]), 0.0,
                                 f"{edit}: the duplicate lost its pixels")

    def test_dedupe_persistent_rerender_identical(self):
        text, got = self.render("pd_rerender", dedupe=True, persistent=True, renders=[None, None])
        _, off = self.render("pd_off", dedupe=False)
        self.assertEqual(hits(text), EXPECTED_HITS, "a re-render loaded the images again")
        self.assertEqual(max_abs(got[1], off[0]), 0.0)

    def test_dedupe_turned_off_mid_session(self):
        # Turning dedupe off between two Persistent Data renders: the new copy loaded by the second
        # render does not share; the slots shared by the first stay (identical bytes), and the image
        # equals a fresh render of the edited scene.
        text, got = self.render("mid_off", dedupe=True, persistent=True, renders=[None, "add_copy"],
                                dedupe_later=False)
        self.assertEqual(hits(text), EXPECTED_HITS, "a load after the switch went off shared")
        _, fresh = self.render("mid_fresh", dedupe=False, renders=["add_copy"])
        self.assertEqual(max_abs(got[1], fresh[0]), 0.0)
        # Positive control: left on, the new copy shares.
        text_on, _ = self.render("mid_on", dedupe=True, persistent=True, renders=[None, "add_copy"],
                                 dedupe_later=True)
        self.assertEqual(hits(text_on), EXPECTED_HITS + 1)

    def test_dedupe_stats_count_once(self):
        off_text, _ = self.render("stats_off", dedupe=False)
        on_text, _ = self.render("stats_on", dedupe=True)
        off_b, on_b = full_image_bytes(off_text), full_image_bytes(on_text)
        self.assertTrue(off_b and on_b, "no render statistics")
        self.assertEqual(off_b[-1] - on_b[-1], EXPECTED_HITS * IMAGE_BYTES,
                         f"full image memory off {off_b[-1]} on {on_b[-1]}")


class PipeDedupeGpuTest(unittest.TestCase):
    """GPU (`-- --gpu`, ctest label `bevel_gpu`). On the GPU a slot freed while shared is a
    destroyed device texture, which the CPU cannot show (a freed host buffer still holds its
    pixels)."""

    def setUp(self):
        if not OPTS["gpu"]:
            self.skipTest("GPU cases run with -- --gpu (ctest label bevel_gpu)")
        self.root = Path(tempfile.mkdtemp(prefix="bevel_pipe_dedupe_gpu_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def render(self, name: str, **kw):
        job = {"out_dir": str(self.root / name), "dedupe": False, "device": OPTS["device"]}
        job.update(kw)
        text = run_child(self.root, job)
        n = len(job.get("renders", [None]))
        return text, [read(self.root / name / f"render_{i}.exr") for i in range(n)]

    def test_dedupe_remove_owner_keeps_duplicate_gpu(self):
        import bevel_metrics
        for edit in REMOVE_EDITS:
            with self.subTest(edit=edit):
                text, got = self.render(f"pd_{edit}", dedupe=True, persistent=True,
                                        renders=[None, edit])
                self.assertEqual(hits(text), EXPECTED_HITS)
                _, fresh = self.render(f"fresh_{edit}", dedupe=False, renders=[edit])
                _, fresh2 = self.render(f"fresh2_{edit}", dedupe=False, renders=[edit])
                floor = bevel_metrics.psnr(fresh[0], fresh2[0])
                psnr = bevel_metrics.psnr(got[1], fresh[0])
                print(f"B9T7_GPU {edit}: psnr {psnr:.2f} dB, floor {floor:.2f} dB", flush=True)
                # The gate's shared identity rule (floor - 6 dB, capped at 74 dB): at 160+ dB the
                # floor itself is single-sample noise; a lost slot reads far below 74 dB.
                self.assertGreaterEqual(psnr, _verdict().identity_threshold_db(floor),
                                        f"{edit}: below the repeat floor")

    def test_dedupe_identity_gpu(self):
        import bevel_metrics
        on_text, on = self.render("gpu_on", dedupe=True)
        _, off = self.render("gpu_off", dedupe=False)
        _, off2 = self.render("gpu_off2", dedupe=False)
        self.assertEqual(hits(on_text), EXPECTED_HITS)
        floor = bevel_metrics.psnr(off[0], off2[0])
        psnr = bevel_metrics.psnr(on[0], off[0])
        print(f"B9T7_GPU identity: psnr {psnr:.2f} dB, floor {floor:.2f} dB", flush=True)
        self.assertGreaterEqual(psnr, _verdict().identity_threshold_db(floor))


OPTS = {"gpu": False, "device": "OPTIX"}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv[:1] == ["--child"]:
        child_main(json.loads(argv[1]))
        return
    rest = [sys.argv[0]]
    i = 0
    while i < len(argv):
        if argv[i] == "--gpu":
            OPTS["gpu"] = True
        elif argv[i] == "--device":
            i += 1
            OPTS["device"] = argv[i]
        else:
            rest.append(argv[i])
        i += 1
    unittest.main(argv=rest, exit=True)


if __name__ == "__main__":
    main()
