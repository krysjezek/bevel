# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-B1-4: the enlarged GPU path-state pool shrinks between chunks when another process takes VRAM.

E2 (Block 9 experiments, 2026-12-10): a second process took about 3.2 GB of VRAM right after the
pool was sized. The driver over-committed the device and every sample of the tile ran 56-120x
slower, because the pool was only re-checked at the next tile reset (23 minutes later). The fix
re-checks the pool for pressure between every two chunks (`render_samples` calls) and shrinks it
there; it never grows between chunks.

GPU case (ctest label `bevel_gpu`, CUDA/OptiX, run on the secondary GPU node with `-- --gpu`):
- a child Bevel renders the procedural `alu` scene at 1920x1080 as a single tile, denoiser off
  (so the pool is enlarged), Bevel defaults, with a time limit;
- once the pool is sized and two chunks have rendered, a pre-armed VRAM hog (a second Blender in this
  file's `--hog` mode) fills the device until `nvidia-smi` reports about 512 MiB free, which leaves
  the pool short of its 1 GiB frame reserve;
- expected: a `Bevel path pool: re-sizing under VRAM pressure between chunks` line before the tile
  ends, and no chunk after it above 3x the pre-hog seconds per sample.

Host RAM: the hog needs about 7 GB of system memory (24 float and 16 byte 4096x4096 images plus their
source array) on top of the child render.

`--overcommit-gb G` makes the hog take G GB more than is free (the E2 situation, driver
over-commit). It is for manual runs: the chunk during which the hog arrives can be very slow.

The log parser has CPU unit tests (ctest label `bevel`).

    bevel -b --factory-startup --python test_bevel_path_pool_pressure.py -- [--gpu] [--device OPTIX]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

RE_POOL_SIZED = re.compile(r"Bevel path pool: concurrent states (\d+) -> (\d+)")
RE_CHUNK = re.compile(r"Rendered (\d+) samples in ([0-9.eE+-]+) seconds \(([0-9.eE+-]+) seconds per sample\)")
RE_PRESSURE_RESIZE = re.compile(
    r"Bevel path pool: re-sizing under VRAM pressure between chunks, concurrent states (\d+) -> (\d+)")
RE_RENDER_END = re.compile(r"^BV_POOL_RENDER_END ([0-9.]+)", re.MULTILINE)

OPTS = {"gpu": False, "device": "OPTIX", "overcommit_gb": 0.0, "keep": False, "child_log_level": "info"}

# Hog target: free VRAM left once the hog is in place (below the pool's 1 GiB frame reserve).
HOG_TARGET_FREE_MIB = 512
# Limits for one test run.
RENDER_TIME_LIMIT_S = 150.0
CHILD_TIMEOUT_S = 15 * 60
SLOWDOWN_LIMIT = 3.0


# --------------------------------------------------------------------------------------------
# Log analysis (pure, unit tested on the CPU).


def analyze(events: list[tuple[float, str]], hog_ready_t: float | None) -> dict:
    """`events` are (time, line) of the child's output in order; `hog_ready_t` is when the hog
    reported its target. Returns the pool sizing, the chunks before the hog and after the
    pressure re-size, and the re-size itself."""
    sized = None
    resize = None
    resize_t = None
    pre = []
    post = []
    end_t = None
    for t, line in events:
        m = RE_POOL_SIZED.search(line)
        if m and sized is None:
            sized = (int(m.group(1)), int(m.group(2)))
            continue
        m = RE_PRESSURE_RESIZE.search(line)
        if m and resize is None:
            resize = (int(m.group(1)), int(m.group(2)))
            resize_t = t
            continue
        m = RE_CHUNK.search(line)
        if m:
            chunk = {"t": t, "samples": int(m.group(1)), "seconds": float(m.group(2)),
                     "per_sample": float(m.group(3))}
            if resize_t is not None:
                post.append(chunk)
            elif hog_ready_t is None or t < hog_ready_t:
                pre.append(chunk)
            continue
        if line.startswith("BV_POOL_RENDER_END") and end_t is None:
            end_t = t
    # The first chunk includes kernel warm-up; it is the reference only when it is the only one.
    reference = [c["per_sample"] for c in (pre[1:] or pre)]
    ref = statistics.median(reference) if reference else None
    worst = max((c["per_sample"] for c in post), default=None)
    return {"sized": sized, "resize": resize, "resize_t": resize_t, "end_t": end_t,
            "pre": pre, "post": post, "ref_per_sample": ref, "worst_post_per_sample": worst,
            "ratio": (worst / ref) if (worst is not None and ref) else None}


def verdict(a: dict) -> list[str]:
    """Failure messages for an analysis (empty when it passes)."""
    problems = []
    if a["sized"] is None or a["sized"][1] <= a["sized"][0]:
        problems.append(f"the pool was not enlarged (sizing {a['sized']}), the test proves nothing")
        return problems
    if a["resize"] is None:
        problems.append("no 'Bevel path pool: re-sizing under VRAM pressure between chunks' line")
        return problems
    if a["resize"][1] >= a["resize"][0]:
        problems.append(f"the pressure re-size did not shrink the pool: {a['resize']}")
    if a["end_t"] is not None and a["resize_t"] is not None and a["resize_t"] > a["end_t"]:
        problems.append("the pressure re-size came after the tile ended")
    if len(a["post"]) < 1:
        # Without a chunk after the re-size the slowdown check would be skipped silently.
        problems.append("no chunk rendered after the pressure re-size, the slowdown is unchecked")
    if a["ratio"] is not None and a["ratio"] > SLOWDOWN_LIMIT:
        problems.append(f"a chunk after the re-size ran {a['ratio']:.1f}x the pre-hog seconds per sample "
                        f"(limit {SLOWDOWN_LIMIT}x)")
    return problems


# --------------------------------------------------------------------------------------------
# Child render (inside a child Blender).


def child_main(job: dict) -> None:
    import bpy
    import bevel_gate_bench as gb
    import bevel_gate_scenes as gs

    scene = gs.build_alu(res_x=job["res"][0], res_y=job["res"][1], samples=job["spp"],
                         use_denoising=False)
    c, r = scene.cycles, scene.render
    r.use_border = False
    r.use_compositing = False
    r.use_sequencer = False
    r.use_persistent_data = False
    c.samples = job["spp"]
    c.use_adaptive_sampling = False
    c.time_limit = job["time_limit"]
    c.use_denoising = False
    for vl in scene.view_layers:
        vl.cycles.use_denoising = False
    c.tile_size = 2048
    c.use_auto_tile = True
    c.bevel_mode = 'BEVEL'
    used = gb._enable_device(scene, job["device"])
    print("BV_POOL_APPLIED " + json.dumps({"device": used, "path_pool": bool(c.bevel_path_pool)}),
          flush=True)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=False, scene=scene.name)
    print("BV_POOL_RENDER_END %.3f" % (time.perf_counter() - t0), flush=True)


# --------------------------------------------------------------------------------------------
# VRAM hog (inside a second Blender).


def nvidia_smi_free_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def hog_main(job: dict) -> None:
    """A VRAM hog that is armed before the render starts: it builds its images in RAM, prints
    HOG_ARMED, waits for `job["trigger"]` to exist, then adds images to a tiny Persistent Data render
    (256 MiB float images while far from the target, 64 MiB byte images near it) until `nvidia-smi`
    reports `target_free_mib` free, takes `overcommit_gb` more, prints HOG_READY and holds the
    memory until killed."""
    import bpy
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    c = s.cycles
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = job["device"]
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == job["device"])
    c.device = 'GPU'
    c.samples = 1
    c.use_denoising = False
    c.use_adaptive_sampling = False
    c.bevel_mode = 'STOCK'
    s.render.resolution_x = 32
    s.render.resolution_y = 32
    s.render.resolution_percentage = 100
    s.render.use_persistent_data = True
    bpy.ops.mesh.primitive_plane_add(size=2)
    plane = bpy.context.object
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    cam.location = (0, 0, 3)
    s.camera = cam
    mat = bpy.data.materials.new("hog")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    em.inputs["Strength"].default_value = 0.01
    plane.data.materials.append(mat)
    bpy.ops.render.render(write_still=False)  # Device, kernels, stock pool: allocated before arming.

    side = 4096
    rng = np.random.default_rng(1)
    pixels = rng.random(side * side * 4, dtype=np.float32)
    pools = {"float": [], "byte": []}
    for kind, count in (("float", int(job.get("float_images", 24))), ("byte", int(job.get("byte_images", 16)))):
        for i in range(count):
            im = bpy.data.images.new("hog_%s_%02d" % (kind, i), side, side, alpha=True,
                                     float_buffer=(kind == "float"))
            im.pixels.foreach_set(pixels)
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = im
            tn.interpolation = 'Closest'
            pools[kind].append(tn)
    del pixels
    state = {"prev": None, "n": 0}

    def use(kind: str, count: int) -> int:
        added = 0
        while added < count and pools[kind]:
            tn = pools[kind].pop()
            if state["prev"] is None:
                state["prev"] = tn.outputs["Color"]
            else:
                mx = nt.nodes.new("ShaderNodeMix")
                mx.data_type = 'RGBA'
                mx.blend_type = 'ADD'
                mx.inputs[0].default_value = 1.0
                nt.links.new(state["prev"], mx.inputs[6])
                nt.links.new(tn.outputs["Color"], mx.inputs[7])
                state["prev"] = mx.outputs[2]
            added += 1
            state["n"] += 1
        if added:
            nt.links.new(state["prev"], em.inputs["Color"])
            bpy.ops.render.render(write_still=False)
        return added

    print("HOG_ARMED t=%.3f" % time.time(), flush=True)
    trigger = Path(job["trigger"])
    while not trigger.exists():
        time.sleep(0.05)

    target = int(job["target_free_mib"])
    for _ in range(200):
        free = nvidia_smi_free_mib()
        if free is None or free <= target:
            break
        gap = free - target
        if gap > 384 and pools["float"]:
            n = use("float", max(1, min(4, (gap - 128) // 256)))
        else:
            n = use("byte", max(1, min(4, gap // 64)))
        if n == 0:
            break
    extra = int(round(float(job.get("overcommit_gb", 0.0)) * 1024 / 256))
    if extra > 0:
        use("float", extra)
    print("HOG_READY images=%d free_mib=%s t=%.3f" % (state["n"], nvidia_smi_free_mib(), time.time()),
          flush=True)
    while True:
        time.sleep(5)


# --------------------------------------------------------------------------------------------
# Parent.


def _isolated_env(root: Path) -> dict:
    env = dict(os.environ)
    for key, sub in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                     ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles")):
        d = root / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    env.pop("CYCLES_CONCURRENT_STATES_FACTOR", None)
    return env


def _blender_cmd(mode: str, job: dict, log_level: str) -> list[str]:
    import bpy
    debug = ["--debug-cycles"] if mode == "--child" else []
    return [bpy.app.binary_path, "-b", "--factory-startup", "--offline-mode", "--python-exit-code", "3",
            *debug, "--log-level", log_level, "-P", str(Path(__file__).resolve()), "--", mode,
            json.dumps(job)]


def _reader(stream, q: queue.Queue) -> None:
    with stream:
        for line in iter(stream.readline, ""):
            q.put((time.time(), line.rstrip("\n")))
    q.put((time.time(), None))


def _drain(q: queue.Queue, sink: list, timeout: float = 0.0):
    """Moves queued (t, line) to `sink`; returns False once the stream ended."""
    alive = True
    deadline = time.time() + timeout
    while True:
        try:
            t, line = q.get(timeout=max(0.0, deadline - time.time())) if timeout else q.get_nowait()
        except queue.Empty:
            return alive
        if line is None:
            return False
        sink.append((t, line))
        if timeout:
            return alive


def run_pressure(root: Path, device: str, overcommit_gb: float) -> tuple[dict, list[tuple[float, str]]]:
    env = _isolated_env(root)
    trigger = root / "hog_go"
    hog_job = {"device": device, "target_free_mib": HOG_TARGET_FREE_MIB, "overcommit_gb": overcommit_gb,
               "trigger": str(trigger)}
    hog = subprocess.Popen(_blender_cmd("--hog", hog_job, "warning"), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
    hog_q: queue.Queue = queue.Queue()
    threading.Thread(target=_reader, args=(hog.stdout, hog_q), daemon=True).start()
    hog_lines: list[tuple[float, str]] = []
    child = None
    events: list[tuple[float, str]] = []
    t_start = time.time()
    try:
        # Arm the hog first (Blender start-up, images built in RAM), so it fills VRAM in seconds.
        while not any(line.startswith("HOG_ARMED") for _, line in hog_lines):
            if not _drain(hog_q, hog_lines, timeout=1.0) or time.time() - t_start > 600:
                raise AssertionError("the hog did not arm:\n" + "\n".join(l for _, l in hog_lines[-20:]))
        job = {"device": device, "res": [1920, 1080], "spp": 1 << 16, "time_limit": RENDER_TIME_LIMIT_S}
        child = subprocess.Popen(_blender_cmd("--child", job, OPTS["child_log_level"]), stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                 env=env)
        q: queue.Queue = queue.Queue()
        threading.Thread(target=_reader, args=(child.stdout, q), daemon=True).start()
        sized = False
        chunks = 0
        alive = True
        while alive:
            if time.time() - t_start > CHILD_TIMEOUT_S:
                raise AssertionError("child render timed out")
            n0 = len(events)
            alive = _drain(q, events, timeout=0.5)
            for _, line in events[n0:]:
                if RE_POOL_SIZED.search(line):
                    sized = True
                if RE_CHUNK.search(line):
                    chunks += 1
            # Release the hog once the pool is sized and two chunks have rendered (buffers allocated;
            # the second chunk, past the kernel warm-up, is the seconds-per-sample reference).
            if not trigger.exists() and sized and chunks >= 2:
                trigger.write_text("go", encoding="utf-8")
            n0 = len(hog_lines)
            _drain(hog_q, hog_lines)
            for t, line in hog_lines[n0:]:
                if line.startswith("HOG_READY"):
                    events.append((t, line))
        child.wait(timeout=60)
    finally:
        if child is not None and child.poll() is None:
            child.kill()
        if hog.poll() is None:
            hog.kill()
        hog.wait(timeout=60)
    if child.returncode != 0:
        tail = "\n".join(line for _, line in events[-60:])
        raise AssertionError(f"child failed (rc={child.returncode}):\n{tail}")
    events.sort(key=lambda e: e[0])
    hog_ready_t = next((t for t, line in events if line.startswith("HOG_READY")), None)
    a = analyze(events, hog_ready_t)
    a["hog_ready_t"] = hog_ready_t
    a["hog_lines"] = [line for _, line in hog_lines if line.startswith("HOG_")][-3:]
    a["t_start"] = t_start
    return a, events


class PathPoolPressureParseTest(unittest.TestCase):
    """CPU: the log analysis on synthetic lines."""

    def _events(self, lines):
        return [(float(i), line) for i, line in enumerate(lines)]

    def test_pass_and_fail(self):
        lines = [
            "Bevel path pool: concurrent states 1671168 -> 6684672 (factor 4, ...)",
            "Rendered 8 samples in 1.0 seconds (0.125 seconds per sample), occupancy: 0.9",
            "Rendered 16 samples in 2.0 seconds (0.125 seconds per sample), occupancy: 0.9",
            "HOG_READY images=20 free_mib=500 t=0",
            "Rendered 16 samples in 30.0 seconds (1.875 seconds per sample), occupancy: 0.9",
            "Bevel path pool: re-sizing under VRAM pressure between chunks, concurrent states 6684672 -> 1671168 (...)",
            "Rendered 16 samples in 2.4 seconds (0.15 seconds per sample), occupancy: 0.9",
            "BV_POOL_RENDER_END 40.0",
        ]
        ev = self._events(lines)
        a = analyze(ev, hog_ready_t=3.0)
        self.assertEqual(a["sized"], (1671168, 6684672))
        self.assertEqual(a["resize"], (6684672, 1671168))
        self.assertAlmostEqual(a["ref_per_sample"], 0.125)
        self.assertAlmostEqual(a["worst_post_per_sample"], 0.15)
        self.assertEqual(verdict(a), [])
        # A slow chunk after the re-size fails.
        slow = lines[:-1] + ["Rendered 16 samples in 8.0 seconds (0.5 seconds per sample), occupancy: 0.9",
                             lines[-1]]
        self.assertTrue(any("3.0x" in p for p in verdict(analyze(self._events(slow), 3.0))))
        # No re-size fails.
        no_resize = [line for line in lines if "re-sizing" not in line]
        self.assertTrue(verdict(analyze(self._events(no_resize), 3.0)))
        # A stock-size pool proves nothing.
        stock = ["Bevel path pool: concurrent states 1671168 -> 1671168 (factor 4, ...)"] + lines[1:]
        self.assertIn("not enlarged", verdict(analyze(self._events(stock), 3.0))[0])
        # A re-size on the last chunk (no chunk after it) fails instead of skipping the check.
        last = [line for line in lines if not line.startswith("Rendered 16 samples in 2.4")]
        self.assertTrue(any("no chunk rendered after" in p for p in verdict(analyze(self._events(last), 3.0))))


class PathPoolPressureGpuTest(unittest.TestCase):
    """GPU (secondary GPU node): the pool shrinks between chunks after a VRAM hog arrives."""

    def setUp(self):
        if not OPTS["gpu"]:
            self.skipTest("GPU cases run with -- --gpu (ctest label bevel_gpu)")
        if nvidia_smi_free_mib() is None:
            self.skipTest("nvidia-smi not available (the hog needs it)")
        self.root = Path(tempfile.mkdtemp(prefix="bevel_pool_pressure_"))

    def tearDown(self):
        if hasattr(self, "root") and not OPTS["keep"]:
            shutil.rmtree(self.root, ignore_errors=True)

    def test_pool_shrinks_between_chunks_under_pressure(self):
        a, events = run_pressure(self.root, OPTS["device"], OPTS["overcommit_gb"])
        summary = {k: a[k] for k in ("sized", "resize", "ref_per_sample", "worst_post_per_sample", "ratio")}
        summary["pre_chunks"] = len(a["pre"])
        summary["post_chunks"] = len(a["post"])
        summary["hog_ready_s"] = (a["hog_ready_t"] - a["t_start"]) if a["hog_ready_t"] else None
        summary["resize_s"] = (a["resize_t"] - a["t_start"]) if a["resize_t"] else None
        summary["hog"] = a["hog_lines"]
        print("BV_POOL_PRESSURE " + json.dumps(summary), flush=True)
        if OPTS["keep"]:
            (self.root / "child.log").write_text(
                "\n".join("%.3f %s" % (t - a["t_start"], line) for t, line in events), encoding="utf-8")
            print("BV_POOL_PRESSURE_LOG " + str(self.root / "child.log"), flush=True)
        self.assertIsNotNone(a["hog_ready_t"], f"the hog never reached its target: {a['hog_lines']}")
        problems = verdict(a)
        self.assertEqual(problems, [], "; ".join(problems))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv[:1] == ["--child"]:
        child_main(json.loads(argv[1]))
        return
    if argv[:1] == ["--hog"]:
        hog_main(json.loads(argv[1]))
        return
    rest = [sys.argv[0]]
    i = 0
    while i < len(argv):
        if argv[i] == "--gpu":
            OPTS["gpu"] = True
        elif argv[i] == "--device":
            i += 1
            OPTS["device"] = argv[i]
        elif argv[i] == "--overcommit-gb":
            i += 1
            OPTS["overcommit_gb"] = float(argv[i])
        elif argv[i] == "--keep":
            OPTS["keep"] = True
        elif argv[i] == "--child-log-level":
            i += 1
            OPTS["child_log_level"] = argv[i]
        else:
            rest.append(argv[i])
        i += 1
    unittest.main(argv=rest, exit=True)


if __name__ == "__main__":
    main()
