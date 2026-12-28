# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-B9-2: F12 / rendered-viewport auto-evict (`bevel_pipe_auto_evict`).

An idle F12 render session kept by Persistent Data holds its scene on the GPU. When a rendered
viewport becomes active on the same discrete-VRAM device (CUDA/OptiX), the session arbiter parks
the F12 session (frees its scene device data and transient buffers, keeps the denoiser and the CPU
scene); the next F12 resumes it (re-uploads). A session is parked only when it has finished a frame,
is idle for at least 2 s, no render job runs (`G.is_rendering`) and it holds no pending work.

The tests need no UI: each child Blender runs with `--debug-value 9191`, which registers the debug
operator `cycles.bevel_debug_arbiter_viewport_active`; it asks the arbiter to park as a rendered
viewport becoming active would. Cycles' log (`--debug-cycles --log-level info`) carries:
- `Bevel arbiter: registered F12 session` / `registered viewport session`
- `Bevel arbiter: parked idle F12 session` and `Bevel arbiter: resumed parked F12 session`

Cases:
- `test_metal_cpu_noop` (CPU, ctest label `bevel`): nothing registers, nothing parks.
- `test_debug_operator_needs_debug_value` (CPU): without 9191 the operator does not exist.
- `test_resume_matches_unparked` (GPU, `bevel_gpu`): F12, park, F12: parked 1, resumed 1, and the
  second render is at the repeat floor of an un-parked run's second render.
- `test_no_park_during_animation` (GPU): Ctrl+F12 of 4 frames, the operator fired (after the grace)
  between frames: parked 0 until the job ends, then 1.
- `test_park_then_file_grows` (GPU): the texture file is overwritten with a 2x image while parked;
  the resume renders the new file without stale metadata or overflow.

    bevel -b --factory-startup --python test_bevel_pipe_evict.py -- [--gpu] [--device OPTIX] [-v]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

DEBUG_VALUE = 9191
# The arbiter's idle grace (BEVEL_ARBITER_IDLE_GRACE_S) plus a margin.
GRACE_WAIT_S = 2.3

RE_REGISTERED = re.compile(r"Bevel arbiter: registered (F12|viewport) session")
RE_PARKED = re.compile(r"Bevel arbiter: parked idle F12 session")
RE_RESUMED = re.compile(r"Bevel arbiter: resumed parked F12 session")
RE_DEAD = re.compile(r"Bevel arbiter: skipped (\d+) dead parked images")
RE_NOT_DISCRETE = re.compile(r"Bevel arbiter: .* has no discrete VRAM, auto-evict does nothing")
RE_MARK = re.compile(r"^B9T6_(\w+)(.*)$", re.MULTILINE)
RE_PARK_LINE = re.compile(r"Bevel arbiter: parked idle F12 session \(freed (\d+) MiB of device "
                          r"memory: (\d+) images \((\d+) packed/generated, (\d+) tiled; (\d+) tile "
                          r"descriptors\)")
RE_ALLOC_FAIL = re.compile(r"System is out of GPU|failed, out of device|CUDA_ERROR_OUT_OF_MEMORY|"
                           r"Out of GPU memory")

OPTS = {"gpu": False, "device": "OPTIX", "keep": False}


# --------------------------------------------------------------------------------------------
# Child: runs inside the child Blender.


def _texture_png(path: Path, size: int = 512, variant: int = 0) -> None:
    """A size x size byte texture written to disk, so the park frees (and the resume re-reads) a
    file-backed image, not a builtin one. `variant` 1 is another pattern (the re-exported file)."""
    import bpy
    import numpy as np
    w = h = size
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    if variant:
        x, y = y * 3.0, x * 2.0
    r = 0.5 + 0.45 * np.sin(6.2831853 * x * 5.0)
    g = 0.5 + 0.45 * np.cos(6.2831853 * y * 7.0)
    b = 0.3 + 0.4 * (x * y) / (6.0 if variant else 1.0)
    a = np.ones((h, w), dtype=np.float32)
    rgba = np.stack(np.broadcast_arrays(r, g, b, a), axis=-1).astype(np.float32)
    img = bpy.data.images.new("b9t6_tex", width=w, height=h, alpha=True)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def _add_textured_plane(scene, tex_path: Path) -> None:
    import bpy
    mesh = bpy.data.meshes.new("b9t6_plane")
    mesh.from_pydata([(-3, -3, -0.01), (3, -3, -0.01), (3, 3, -0.01), (-3, 3, -0.01)], [],
                     [(0, 1, 2, 3)])
    mesh.uv_layers.new(name="UVMap")
    obj = bpy.data.objects.new("b9t6_plane", mesh)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new("b9t6_tex_mat")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(tex_path), check_existing=False)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)


def _textured_world(scene, tex_path: Path) -> None:
    """An environment texture, so the scene has a background importance map (the park frees it
    and the resume must rebuild it)."""
    import bpy
    world = bpy.data.worlds.new("b9t6_world")
    nt = world.node_tree
    bg = next(n for n in nt.nodes if n.type == 'BACKGROUND')
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(tex_path), check_existing=True)
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.5
    scene.world = world


def _add_packed_plane(scene, tex_path: Path) -> None:
    """A packed image: the park frees it too and the resume re-reads
    it from Blender's packed data."""
    import bpy
    img = bpy.data.images.load(str(tex_path), check_existing=False)
    img.name = "b9t6_packed"
    img.pack()
    mesh = bpy.data.meshes.new("b9t6_packed_plane")
    mesh.from_pydata([(1.0, 1.0, 0.3), (2.5, 1.0, 0.3), (2.5, 2.5, 0.3), (1.0, 2.5, 0.3)], [],
                     [(0, 1, 2, 3)])
    mesh.uv_layers.new(name="UVMap")
    obj = bpy.data.objects.new("b9t6_packed_plane", mesh)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new("b9t6_packed_mat")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.5
    mesh.materials.append(mat)


GEN_SIZE = 128


def _add_generated_plane(scene) -> None:
    """A generated image (Blender loader, never packed nor saved): the park frees it, the resume
    re-reads Blender's buffer, which may hold unsaved paint."""
    import bpy
    img = bpy.data.images.new("b9t6_gen", width=GEN_SIZE, height=GEN_SIZE, alpha=True)
    img.generated_type = 'COLOR_GRID'
    mesh = bpy.data.meshes.new("b9t6_gen_plane")
    mesh.from_pydata([(-2.5, 1.0, 0.3), (-1.0, 1.0, 0.3), (-1.0, 2.5, 0.3), (-2.5, 2.5, 0.3)], [],
                     [(0, 1, 2, 3)])
    mesh.uv_layers.new(name="UVMap")
    obj = bpy.data.objects.new("b9t6_gen_plane", mesh)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new("b9t6_gen_mat")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.5
    mesh.materials.append(mat)


def _add_udim_plane(scene) -> None:
    """A generated UDIM image whose tile handles outlive the shader's."""
    import bpy
    img = bpy.data.images.new("b9t6_udim", width=GEN_SIZE, height=GEN_SIZE, alpha=True, tiled=True)
    img.generated_type = 'UV_GRID'
    mesh = bpy.data.meshes.new("b9t6_udim_plane")
    mesh.from_pydata([(1.0, -2.5, 0.3), (2.5, -2.5, 0.3), (2.5, -1.0, 0.3), (1.0, -1.0, 0.3)], [],
                     [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for i, co in enumerate(((0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95))):
        uv.data[i].uv = co
    obj = bpy.data.objects.new("b9t6_udim_plane", mesh)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new("b9t6_udim_mat")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.5
    mesh.materials.append(mat)


def _paint_pixels():
    """New pixels for the generated image (a plain gradient), as a flat RGBA list."""
    import numpy as np
    y = np.linspace(0.0, 1.0, GEN_SIZE, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, GEN_SIZE, dtype=np.float32)[None, :]
    rgba = np.stack(np.broadcast_arrays(x, 1.0 - y, 0.25 + 0.0 * x, 1.0 + 0.0 * x), axis=-1)
    return rgba.astype(np.float32)


def _apply_edit(edit: str, job: dict | None = None) -> None:
    """The user's edit between F12 renders (after the park when there is one)."""
    import bpy
    import numpy as np
    if edit == "grow_file":
        # The file-backed texture is re-exported at twice its size (another
        # pattern) on disk; Blender's image datablocks are not touched.
        _texture_png(Path(job.get("tex_dir") or job["root"]) / "b9t6_tex.png", size=1024, variant=1)
        print("B9T6_EDIT grow_file", flush=True)
    elif edit == "remove_udim":
        # Delete and purge a parked UDIM image's Blender ID.
        bpy.data.images.remove(bpy.data.images["b9t6_udim"])
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        print("B9T6_EDIT remove_udim", flush=True)
    elif edit == "remove_packed":
        # Delete and purge the parked image's Blender ID.
        bpy.data.images.remove(bpy.data.images["b9t6_packed"])
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        print("B9T6_EDIT remove_packed", flush=True)
    elif edit == "paint_generated":
        # Unsaved paint on the generated image (pixels set without an update()).
        img = bpy.data.images["b9t6_gen"]
        img.pixels.foreach_set(_paint_pixels().ravel())
        print("B9T6_EDIT paint_generated dirty=%s" % img.is_dirty, flush=True)


def _paint_check() -> None:
    """After the render: the generated image still holds the paint and is still dirty."""
    import bpy
    import numpy as np
    img = bpy.data.images["b9t6_gen"]
    got = np.empty(GEN_SIZE * GEN_SIZE * 4, dtype=np.float32)
    img.pixels.foreach_get(got)
    want = _paint_pixels().ravel()
    err = float(np.max(np.abs(got - want)))
    print("B9T6_PAINT_CHECK " + json.dumps({"dirty": bool(img.is_dirty), "max_err": err}), flush=True)


def _add_volume_and_displacement(scene) -> None:
    """A volume cube and a displaced, subdivided plane: the park frees the volume
    meshes and octree; the resume must rebuild them and must not displace twice."""
    import bpy
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(-1.5, 0.5, 0.8))
    cube = bpy.context.active_object
    vol = bpy.data.materials.new("b9t6_volume")
    nt = vol.node_tree
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    for n in list(nt.nodes):
        if n.type == 'BSDF_PRINCIPLED':
            nt.nodes.remove(n)
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Density"].default_value = 2.0
    noise = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(noise.outputs["Fac"], pv.inputs["Density"])
    nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])
    cube.data.materials.append(vol)

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(1.2, -1.0, 0.05))
    plane = bpy.context.active_object
    mod = plane.modifiers.new("subd", 'SUBSURF')
    mod.subdivision_type = 'SIMPLE'
    mod.levels = mod.render_levels = 6
    disp = bpy.data.materials.new("b9t6_displace")
    disp.displacement_method = 'DISPLACEMENT'
    nt = disp.node_tree
    out = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    dnode = nt.nodes.new("ShaderNodeDisplacement")
    dnode.inputs["Scale"].default_value = 0.3
    nt.links.new(noise.outputs["Fac"], dnode.inputs["Height"])
    nt.links.new(dnode.outputs["Displacement"], out.inputs["Displacement"])
    plane.data.materials.append(disp)


def _setup_scene(job: dict):
    import bpy
    import bevel_gate_bench as gb
    import bevel_gate_scenes as gs

    scene = gs.build_alu(res_x=job["res"][0], res_y=job["res"][1], samples=job["spp"],
                         use_denoising=job["denoise"])
    # `tex_dir`: a texture of this child only (a test that rewrites the file on disk).
    tex_path = Path(job.get("tex_dir") or job["root"]) / "b9t6_tex.png"
    if not tex_path.exists():
        _texture_png(tex_path)
    _add_textured_plane(scene, tex_path)
    _textured_world(scene, tex_path)
    _add_packed_plane(scene, tex_path)
    _add_generated_plane(scene)
    if job.get("udim"):
        _add_udim_plane(scene)
    if job.get("volume_displacement"):
        _add_volume_and_displacement(scene)
    if job.get("tx_cache"):
        # Stock texture cache with auto-generated `.tx` into a scratch folder: the plane's image
        # becomes tiled.
        tx_dir = Path(job["root"]) / "txcache"
        tx_dir.mkdir(exist_ok=True)
        bpy.context.preferences.filepaths.texture_cache_directory = str(tx_dir)
        scene.render.use_texture_cache = True
        scene.render.use_auto_generate_texture_cache = True
    c, r = scene.cycles, scene.render
    r.use_border = False
    r.use_compositing = False
    r.use_sequencer = False
    r.use_persistent_data = True
    r.threads_mode = 'FIXED'
    r.threads = 16
    c.samples = job["spp"]
    c.use_adaptive_sampling = False
    c.seed = 7
    c.use_animated_seed = False
    c.time_limit = 0.0
    c.bevel_mode = job.get("mode", "BEVEL")
    c.bevel_pipe_auto_evict = bool(job["evict"])
    if job.get("osl"):
        c.shading_system = True  # OSL keeps image handles until the scene is freed.
    if job.get("print_stats"):
        import _cycles
        _cycles.enable_print_stats()  # Render statistics inspect every image's loader.
    c.bevel_pipe_image_dedupe = bool(job.get("dedupe", False))  # BEVEL: BV-B9-3
    used = gb._enable_device(scene, job["device"])
    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_depth = '32'
    print("B9T6_APPLIED " + json.dumps({"device": used, "evict": c.bevel_pipe_auto_evict,
                                        "mode": c.bevel_mode}), flush=True)
    return scene


def _viewport_active(action: str = 'ACTIVE') -> int:
    import bpy
    op = bpy.ops.cycles.bevel_debug_arbiter_viewport_active
    result = op() if action == 'ACTIVE' else op(action=action)
    marker = "B9T6_OPERATOR" if action == 'ACTIVE' else f"B9T6_OP_{action}"
    print(marker + " " + json.dumps(sorted(result)), flush=True)
    return 0


def _render(scene, out: Path, i: int) -> None:
    import bpy
    scene.render.filepath = str(out / f"render_{i}.exr")
    print(f"B9T6_RENDER_BEGIN {i}", flush=True)
    bpy.ops.render.render(write_still=True, scene=scene.name)
    print(f"B9T6_RENDER_END {i}", flush=True)


def child_main(job: dict) -> None:
    import bpy
    kind = job["kind"]
    if kind == "has_operator":
        has = "bevel_debug_arbiter_viewport_active" in dir(bpy.ops.cycles)
        print("B9T6_HAS_OPERATOR " + json.dumps(has), flush=True)
        return
    scene = _setup_scene(job)
    out = Path(job["out_dir"])
    if kind == "stills":
        # F12, [park], [edit], F12. `edit_first`: the edit before the first render (the reference
        # of what the second render must show).
        if job.get("edit_first"):
            _apply_edit(job["edit_first"], job)
        for i in range(2):
            if i == 1 and job["park"]:
                time.sleep(GRACE_WAIT_S)
                _viewport_active()
            if i == 1 and job.get("edit"):
                _apply_edit(job["edit"], job)
            r = scene.render
            r.filepath = str(out / f"render_{i}.exr")
            print(f"B9T6_RENDER_BEGIN {i}", flush=True)
            bpy.ops.render.render(write_still=True, scene=scene.name)
            print(f"B9T6_RENDER_END {i}", flush=True)
        if "paint_generated" in (job.get("edit"), job.get("edit_first")):
            _paint_check()
        return
    if kind == "cycles":
        # F12 then (park, F12) x `parks`.
        _render(scene, out, 0)
        for i in range(1, job["parks"] + 1):
            time.sleep(GRACE_WAIT_S)
            _viewport_active()
            _render(scene, out, i)
        return
    if kind == "deferred":
        # A viewport syncs right after F12 (inside the grace: refused), then only redraws.
        _render(scene, out, 0)
        _viewport_active('REGISTER')
        time.sleep(GRACE_WAIT_S)
        _viewport_active('DRAW')
        _viewport_active('UNREGISTER')
        _render(scene, out, 1)
        return
    if kind == "animation":
        scene.frame_start = 1
        scene.frame_end = job["frames"]
        r = scene.render
        r.filepath = str(out / "anim_")
        r.image_settings.file_format = 'PNG'

        def between_frames(sc, *_args):
            # Inside the render job: the frame is finished and idle past the grace, the job is not.
            print(f"B9T6_FRAME_DONE {sc.frame_current}", flush=True)
            time.sleep(GRACE_WAIT_S)
            _viewport_active()

        bpy.app.handlers.render_post.append(between_frames)
        bpy.ops.render.render(animation=True, scene=scene.name)
        bpy.app.handlers.render_post.remove(between_frames)
        print("B9T6_JOB_END", flush=True)
        time.sleep(GRACE_WAIT_S)
        _viewport_active()
        return
    raise ValueError(kind)


# --------------------------------------------------------------------------------------------
# Parent.


def _isolated_env(root: Path) -> dict:
    env = dict(os.environ)
    for key, sub in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                     ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles")):
        d = root / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    return env


def run_child(root: Path, job: dict, *, debug_value: bool = True) -> str:
    import bpy
    job = dict(job, root=str(root))
    cmd = [bpy.app.binary_path, "-b", "--factory-startup", "--offline-mode", "--python-exit-code", "3",
           "--debug-cycles", "--log-level", "info"]
    if debug_value:
        cmd += ["--debug-value", str(DEBUG_VALUE)]
    cmd += ["-P", str(Path(__file__).resolve()), "--", "--child", json.dumps(job)]
    # One stream, so the arbiter's log lines and the child's markers keep their order.
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", env=_isolated_env(root), timeout=1800)
    text = proc.stdout
    if proc.returncode != 0:
        raise AssertionError(f"child failed (rc={proc.returncode}) for {job}:\n{text[-4000:]}")
    return text


def full_image_entries(stats_block: str) -> list[str]:
    """Names under "Full Images:" in one block of Cycles' render statistics (the column before
    the size)."""
    names = []
    lines = stats_block.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == "Full Images:")
    except StopIteration:
        return names
    for ln in lines[start + 1:]:
        m = re.match(r"^\s{4,}(.*?)\s+[0-9.]+[KMGT]?B? \(", ln)
        if not m:
            break
        names.append(m.group(1).strip())
    return names


def count(regex, text: str) -> int:
    return len(regex.findall(text))


def events(text: str) -> list[str]:
    """The child's markers and the arbiter's park/resume lines, in log order."""
    out = []
    for line in text.splitlines():
        if line.startswith("B9T6_"):
            out.append(line.split(" ")[0])
        elif RE_PARKED.search(line):
            out.append("PARKED")
        elif RE_RESUMED.search(line):
            out.append("RESUMED")
    return out


class _Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="bevel_pipe_evict_"))

    def tearDown(self):
        if OPTS["keep"]:
            print(f"kept {self.root}")
        else:
            shutil.rmtree(self.root, ignore_errors=True)

    def job(self, name: str, **kw) -> dict:
        out = self.root / name
        out.mkdir(exist_ok=True)
        job = {"res": [320, 180], "spp": 16, "denoise": False, "evict": True, "park": True,
               "device": "CPU", "out_dir": str(out), "kind": "stills"}
        job.update(kw)
        return job


class PipeEvictCpuTest(_Base):
    """CPU device: not discrete VRAM, so the arbiter never registers and never parks."""

    def test_metal_cpu_noop(self):
        text = run_child(self.root, self.job("cpu"))
        self.assertIn("B9T6_OPERATOR", text, "the debug operator did not run")
        self.assertEqual(count(RE_REGISTERED, text), 0, "a CPU session registered with the arbiter")
        self.assertEqual(count(RE_PARKED, text), 0)
        self.assertEqual(count(RE_RESUMED, text), 0)
        # Not vacuous: the switch was read as on and the device check fell through (logged once).
        self.assertEqual(count(RE_NOT_DISCRETE, text), 1)

    def test_stock_mode_no_hook(self):
        text = run_child(self.root, self.job("stock", mode="STOCK"))
        self.assertEqual(count(RE_NOT_DISCRETE, text), 0, "Stock mode reached the auto-evict hook")
        self.assertEqual(count(RE_REGISTERED, text), 0)

    def test_debug_operator_needs_debug_value(self):
        with_value = run_child(self.root, {"kind": "has_operator"})
        without = run_child(self.root, {"kind": "has_operator"}, debug_value=False)
        self.assertIn("B9T6_HAS_OPERATOR true", with_value)
        self.assertIn("B9T6_HAS_OPERATOR false", without)


class PipeEvictGpuTest(_Base):
    """GPU (CUDA/OptiX): alu 320x180 with a file-backed texture, Persistent Data."""

    def setUp(self):
        if not OPTS["gpu"]:
            self.skipTest("GPU cases run with -- --gpu (ctest label bevel_gpu)")
        super().setUp()

    def assert_resume_matches_unparked(self, tag: str, **kw):
        import bevel_metrics
        names = [f"{tag}_parked", f"{tag}_ref", f"{tag}_ref2"]
        parked = run_child(self.root, self.job(names[0], device=OPTS["device"], denoise=True, **kw))
        ref = run_child(self.root, self.job(names[1], device=OPTS["device"], denoise=True, park=False,
                                            **kw))
        run_child(self.root, self.job(names[2], device=OPTS["device"], denoise=True, park=False, **kw))
        print(f"B9T6_EVENTS {tag} " + json.dumps(events(parked)), flush=True)
        # Verify the park freed device memory, images included (file plane, world, and
        # packed plane).
        lines = RE_PARK_LINE.findall(parked)
        print(f"B9T6_PARK_LINE {tag} " + json.dumps(lines), flush=True)
        self.assertEqual(len(lines), 1, "no park line")
        freed_mib, images, builtin = int(lines[0][0]), int(lines[0][1]), int(lines[0][2])
        self.assertGreater(freed_mib, 0, "the park freed nothing")
        self.assertGreaterEqual(images, 1, "the park freed no image")
        self.assertGreaterEqual(builtin, 1, "the packed image stayed on the GPU")
        self.assertEqual(count(RE_ALLOC_FAIL, parked), 0, "allocation failure")
        self.assertEqual(count(RE_PARKED, parked), 1, "parked 1")
        self.assertEqual(count(RE_RESUMED, parked), 1, "resumed 1")
        self.assertEqual(events(parked), ["B9T6_APPLIED", "B9T6_RENDER_BEGIN", "B9T6_RENDER_END", "PARKED",
                                          "B9T6_OPERATOR", "B9T6_RENDER_BEGIN", "RESUMED",
                                          "B9T6_RENDER_END"])
        self.assertEqual(count(RE_PARKED, ref), 0)
        img = [[bevel_metrics.read_rgba(self.root / name / f"render_{i}.exr") for i in range(2)]
               for name in names]
        for i in range(2):
            floor = bevel_metrics.psnr(img[1][i], img[2][i])
            got = bevel_metrics.psnr(img[0][i], img[1][i])
            print(f"B9T6_REPEAT {tag} render {i}: psnr(parked, ref) {got:.2f} dB, floor {floor:.2f} dB",
                  flush=True)
            if floor == float("inf"):
                self.assertEqual(got, float("inf"), f"render {i}: refs repeat exactly, parked differs")
            else:
                self.assertGreaterEqual(got, floor - 1.0, f"render {i}: below the repeat floor")

    def test_resume_matches_unparked(self):
        self.assert_resume_matches_unparked("alu")

    def test_resume_volume_displacement(self):
        # Volumes (meshes and octree rebuilt) and displacement (not applied twice).
        self.assert_resume_matches_unparked("vd", volume_displacement=True)

    def assert_edit_after_park(self, tag: str, edit: str, ref_kw: dict, **scene_kw):
        """F12, park, `edit`, F12 (parked) against an un-parked run made with `ref_kw`; both second
        renders must agree at the repeat floor. `scene_kw` (udim, osl) applies to the parked run."""
        import bevel_metrics
        names = [f"{tag}_parked", f"{tag}_ref", f"{tag}_ref2"]
        parked = run_child(self.root, self.job(names[0], device=OPTS["device"], edit=edit, **scene_kw))
        for name in names[1:]:
            run_child(self.root, self.job(name, device=OPTS["device"], park=False, **ref_kw))
        print(f"B9T6_EVENTS {tag} " + json.dumps(events(parked)), flush=True)
        self.assertEqual(count(RE_ALLOC_FAIL, parked), 0, "allocation failure")
        self.assertEqual(count(RE_PARKED, parked), 1)
        self.assertEqual(count(RE_RESUMED, parked), 1)
        img = [bevel_metrics.read_rgba(self.root / name / "render_1.exr") for name in names]
        floor = bevel_metrics.psnr(img[1], img[2])
        got = bevel_metrics.psnr(img[0], img[1])
        print(f"B9T6_REPEAT {tag} render 1: psnr(parked, ref) {got:.2f} dB, floor {floor:.2f} dB",
              flush=True)
        if floor == float("inf"):
            self.assertEqual(got, float("inf"))
        else:
            self.assertGreaterEqual(got, floor - 1.0)
        return parked

    def assert_dead_skipped(self, text: str) -> None:
        # The resume found the parked image's Blender data gone and skipped it explicitly.
        dead = [int(n) for n in RE_DEAD.findall(text)]
        print("B9T6_DEAD " + json.dumps(dead), flush=True)
        self.assertTrue(dead and max(dead) >= 1, "no dead parked image skipped")

    def test_park_then_remove_image(self):
        # The parked packed image's ID is deleted and purged before the next F12: the
        # resume must not load it (its Blender data is gone), and the render is the edited scene.
        text = self.assert_edit_after_park("rm", "remove_packed", {"edit": "remove_packed"})
        self.assert_dead_skipped(text)

    def test_park_then_remove_udim(self):
        # Same as above for a UDIM image, whose tile handles outlive the shader's.
        text = self.assert_edit_after_park("rmudim", "remove_udim", {"edit": "remove_udim", "udim": True},
                                           udim=True)
        self.assert_dead_skipped(text)

    def test_park_then_remove_image_osl(self):
        # With OSL, image handles stay until the scene is freed, so the dead image stays listed;
        # with render statistics on, the second render's statistics must not read it.
        text = self.assert_edit_after_park("rmosl", "remove_packed", {"edit": "remove_packed", "osl": True},
                                           osl=True, print_stats=True)
        self.assert_dead_skipped(text)
        # Cycles prints the statistics through C stdio (buffered): split by block, not by marker.
        blocks = text.split("Render statistics:")
        self.assertGreaterEqual(len(blocks), 3, "no statistics for both renders: the test proves nothing")
        first, second = full_image_entries(blocks[1]), full_image_entries(blocks[2])
        print("B9T6_STATS_IMAGES " + json.dumps([first, second]), flush=True)
        self.assertIn("b9t6_packed", first, "positive control: the first render lists the image")
        # The dead image is not listed at all: neither under its name nor under whatever its freed
        # loader would read (every named entry of the second render is a live image of the first;
        # the node left without an image lists as an empty 0-byte entry).
        self.assertNotIn("b9t6_packed", second)
        named = {n for n in second if n}
        self.assertLessEqual(named, set(first) - {"b9t6_packed"},
                             "the second render's statistics read a dead parked image")
        # And by count (a freed name could read back empty): the first render's images less the
        # deleted one, plus the one empty entry of the node left without an image.
        self.assertEqual(len(second), len(first), second)
        self.assertEqual(second.count(""), 1, second)

    def test_park_then_paint_generated(self):
        # Unsaved paint on a parked generated image survives the resume (the reload
        # must not free Blender's dirty buffer) and the render shows it.
        text = self.assert_edit_after_park("paint", "paint_generated",
                                           {"edit_first": "paint_generated"})
        m = re.search(r"B9T6_PAINT_CHECK (\{.*\})", text)
        self.assertIsNotNone(m, "no paint check")
        check = json.loads(m.group(1))
        self.assertTrue(check["dirty"], "the generated image lost its dirty state")
        # The generated image is 8-bit: what was set comes back quantized (<= 0.5/255).
        self.assertLess(check["max_err"], 1.0 / 255.0, "the generated image lost its paint")

    def test_park_then_file_grows(self):
        # The texture file is overwritten with an image twice the size while
        # the session is parked. The resume must re-read its size (stale metadata overflowed the
        # pixel buffer) and render the new file, as an un-parked run that had the new file from
        # its first render does. Each child gets its own copy of the file.
        tag = "grow"
        names = [f"{tag}_parked", f"{tag}_ref", f"{tag}_ref2"]
        tex = {name: str(self.root / name) for name in names}
        import bevel_metrics
        parked = run_child(self.root, self.job(names[0], device=OPTS["device"], edit="grow_file",
                                               tex_dir=tex[names[0]]))
        for name in names[1:]:
            run_child(self.root, self.job(name, device=OPTS["device"], park=False,
                                          edit_first="grow_file", tex_dir=tex[name]))
        print(f"B9T6_EVENTS {tag} " + json.dumps(events(parked)), flush=True)
        self.assertEqual(count(RE_ALLOC_FAIL, parked), 0, "allocation failure")
        self.assertEqual(count(RE_PARKED, parked), 1)
        self.assertEqual(count(RE_RESUMED, parked), 1)
        self.assertNotIn("changed since its metadata was read", parked, "the load hit the size guard")
        self.assertNotRegex(parked, r"Failed to load \d+ image", "the resume lost an image")
        img = [bevel_metrics.read_rgba(self.root / name / "render_1.exr") for name in names]
        first = bevel_metrics.read_rgba(self.root / names[0] / "render_0.exr")
        floor = bevel_metrics.psnr(img[1], img[2])
        got = bevel_metrics.psnr(img[0], img[1])
        before = bevel_metrics.psnr(first, img[1])
        print(f"B9T6_REPEAT {tag} render 1: psnr(parked, ref) {got:.2f} dB, floor {floor:.2f} dB, "
              f"old file vs ref {before:.2f} dB", flush=True)
        # Not vacuous: the new file changes the image well beyond the repeat floor.
        self.assertLess(before, floor - 10.0, "the new file did not change the render")
        if floor == float("inf"):
            self.assertEqual(got, float("inf"))
        else:
            self.assertGreaterEqual(got, floor - 1.0)

    def test_resume_with_dedupe(self):
        # BV-B9-3: the packed plane and the file plane/world share one slot; the park releases both
        # references and frees it, the resume shares it again.
        self.assert_resume_matches_unparked("dd", dedupe=True)

    def test_deferred_park_on_redraw(self):
        # The viewport syncs inside the grace (refused), then only redraws: parked after
        # the grace, by the redraw.
        text = run_child(self.root, self.job("deferred", device=OPTS["device"], kind="deferred"))
        ev = events(text)
        print("B9T6_EVENTS deferred " + json.dumps(ev), flush=True)
        self.assertEqual(count(RE_ALLOC_FAIL, text), 0, "allocation failure")
        self.assertEqual(ev, ["B9T6_APPLIED", "B9T6_RENDER_BEGIN", "B9T6_RENDER_END",
                              "B9T6_OP_REGISTER", "PARKED", "B9T6_OP_DRAW", "B9T6_OP_UNREGISTER",
                              "B9T6_RENDER_BEGIN", "RESUMED", "B9T6_RENDER_END"])

    def test_tx_descriptors_constant_over_cycles(self):
        # Three park/resume cycles of a tiled (`.tx`) image keep the descriptor array's
        # size.
        parks = 3
        text = run_child(self.root, self.job("tx", device=OPTS["device"], kind="cycles", parks=parks,
                                             tx_cache=True))
        lines = RE_PARK_LINE.findall(text)
        print("B9T6_PARK_LINE tx " + json.dumps(lines), flush=True)
        self.assertEqual(count(RE_ALLOC_FAIL, text), 0, "allocation failure")
        self.assertEqual(len(lines), parks)
        self.assertEqual(count(RE_RESUMED, text), parks)
        self.assertTrue(all(int(x[3]) >= 1 for x in lines), "no tiled image parked: not a .tx test")
        descriptors = [int(x[4]) for x in lines]
        self.assertEqual(len(set(descriptors)), 1, f"descriptor array grew: {descriptors}")

    def test_no_park_during_animation(self):
        frames = 4
        text = run_child(self.root, self.job("anim", device=OPTS["device"], kind="animation",
                                             frames=frames))
        ev = events(text)
        print("B9T6_EVENTS anim " + json.dumps(ev), flush=True)
        self.assertEqual(count(RE_ALLOC_FAIL, text), 0, "allocation failure")
        self.assertEqual(ev.count("B9T6_FRAME_DONE"), frames)
        # The operator ran between every frame (inside the job) and once after it.
        self.assertEqual(ev.count("B9T6_OPERATOR"), frames + 1)
        job_end = ev.index("B9T6_JOB_END")
        self.assertNotIn("PARKED", ev[:job_end], "parked during the render job")
        self.assertEqual(ev[job_end:].count("PARKED"), 1, "not parked once the job ended")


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
        elif argv[i] == "--keep":
            OPTS["keep"] = True
        else:
            rest.append(argv[i])
        i += 1
    unittest.main(argv=rest, exit=True)


if __name__ == "__main__":
    main()
