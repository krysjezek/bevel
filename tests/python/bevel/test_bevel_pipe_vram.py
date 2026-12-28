# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-B9-1: Persistent Data VRAM hygiene keeps the denoiser (the 4.5 % denoiser tax fix).

The Phase 0 hygiene reset `PathTrace::denoiser_` after every Persistent Data render, so every render
re-created the OIDN/OptiX denoiser. The rebuilt hygiene frees only transient buffers, only under
VRAM pressure, and never the denoiser. `BEVEL_PIPE_HYGIENE_ALWAYS=1` forces the free on every frame
end so the tests exercise it without real pressure.

Each case renders the gate scene `alu` (procedural, `bevel_gate_scenes.build_alu`) several times in
one child Blender process with Persistent Data, and reads Cycles' log:
- `Bevel: denoiser created (#n)`: the counter in `PathTrace::set_denoiser_params`
- `Bevel VRAM hygiene: freed`: the frame-end free acted (GPU only; CPU devices are not discrete VRAM)
- Cycles' render statistics: the Denoiser phase time

BV-B9-1 Part 1b/1c (host reclaim with the shared frame reserve), GPU cases on the production scene
`interior_a` (its `.blend` comes from the uncommitted `gate_scenes.local.json`, or `--scenes-json`; the
cases skip without it) and a second Blender as the VRAM hog (`test_bevel_path_pool_pressure.py`'s
`--hog` mode, about 7 GB of host RAM):
- `test_reclaim_roundtrip_identical`: interior_a at 1080p with Persistent Data; the hog arrives while the
  first render runs and fills the device (as in E2: a hog that is already there when the render
  starts is paged out by Windows instead, and Cycles never spills), so the render spills; the hog is
  killed, the next render promotes the spilled data back (`Bevel VRAM reclaim: promoted`), the images
  are at the repeat floor of two hog-free runs and the frames after the first post-hog one are within
  3 % of their time (that first one also pays Windows paging the render's memory back in).
- `test_reclaim_latch_under_hog`: a hog arrives during every other render and is killed before the
  next one; the latch disables at most once, never promotes after that, and nothing fails.
- `test_pool_size_stable_without_pressure`: 6 frames of interior_a 4K with hygiene on and no hog: the
  frame end never frees and the path pool has the same size from frame 2 on.

CPU cases (ctest label `bevel`): run by default (including the log parser of the GPU cases).
GPU cases (ctest label `bevel_gpu`): run with `-- --gpu [--device OPTIX|CUDA]`, on the secondary GPU node.

    bevel -b --factory-startup --python test_bevel_pipe_vram.py -- [--gpu] [--device OPTIX]
        [--scenes-json PATH] [--keep] [-v]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

RE_CREATED = re.compile(r"Bevel: denoiser created \(#(\d+)\)")
RE_FREED = re.compile(r"Bevel VRAM hygiene: freed")
RE_DENOISER_PHASE = re.compile(r"\|\s+Denoiser\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$", re.MULTILINE)
RE_RENDER_END = re.compile(r"^B9T4_RENDER_END (\d+) ([0-9.]+)", re.MULTILINE)
# BEVEL: BV-B9-1 (Part 1b/1c): host reclaim lines and the production-scene child's markers.
RE_PROMOTED = re.compile(r"Bevel VRAM reclaim: promoted (\d+) MiB in (\d+) allocations")
RE_RECLAIM_DISABLED = re.compile(r"Bevel VRAM reclaim: spill after a promotion")
RE_SPILL = re.compile(r"Move memory from device to host: |Buffer allocate: .* in host memory")
RE_ALLOC_FAIL = re.compile(r"System is out of GPU|failed, out of device|CUDA_ERROR_OUT_OF_MEMORY|"
                           r"Out of GPU memory")
RE_HOST_MAPPED = re.compile(r"host-mapped (\d+) MiB")
RE_POOL_STATES = re.compile(r"Bevel path pool: concurrent states (\d+) -> (\d+)")
RE_SCENE_BEGIN = re.compile(r"^B9T5_RENDER_BEGIN (\d+)")
RE_SCENE_END = re.compile(r"^B9T5_RENDER_END (\d+) ([0-9.]+)")

# Gate time tolerance (`bevel_gate_verdict.time_tolerance`): max(2 %, 2 x the reference's CV).
TIME_TOL_FLOOR = 0.02

OPTS = {"gpu": False, "device": "OPTIX", "scenes_json": None, "keep": False}

# Part 1b GPU cases.
HOG_FREE_MIB = 256           # the hog fills the device to this (it arrives during a render)
RECOVERY_TOL = 0.03          # frame time after the hog left vs the hog-free run
SCENE_RES_1080 = (1920, 1080)
SCENE_RES_4K = (3840, 2160)
SCENE_FRAME = 10
# The hog arrives this long after a render started (the scene is on the device by then), and the
# renders it lands in are long enough for their later allocations to meet the full device.
HOG_DELAY_S = 3.0
ROUNDTRIP_SPP = [256, 64, 64, 64]
# Every latch render runs at 256 spp (with `write_still=False`, the session keeps its initial
# sample count across renders).
LATCH_SPP = [256] * 6


# --------------------------------------------------------------------------------------------
# Child: runs inside the child Blender.


def child_main(job: dict) -> None:
    import bpy
    import bevel_gate_bench as gb
    import bevel_gate_scenes as gs

    scene = gs.build_alu(res_x=job["res"][0], res_y=job["res"][1], samples=job["spp"],
                         use_denoising=True)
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
    c.use_denoising = True
    for vl in scene.view_layers:
        vl.cycles.use_denoising = True
    denoiser = job["denoiser"]
    if denoiser.startswith("OIDN"):
        c.denoiser = 'OPENIMAGEDENOISE'
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        c.denoising_prefilter = 'ACCURATE'
        c.denoising_use_gpu = (denoiser == "OIDN_GPU")
    else:
        c.denoiser = 'OPTIX'
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.bevel_mode = 'BEVEL'
    c.bevel_pipe_vram_hygiene = bool(job["hygiene"])
    used = gb._enable_device(scene, job["device"])
    print("B9T4_APPLIED " + json.dumps({"device": used, "denoiser": denoiser,
                                        "hygiene": c.bevel_pipe_vram_hygiene}), flush=True)

    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_depth = '32'
    out_dir = job.get("out_dir")
    for i in range(job["nrender"]):
        if out_dir:
            r.filepath = str(Path(out_dir) / f"render_{i}.exr")
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=bool(out_dir), scene=scene.name)
        print("B9T4_RENDER_END %d %.4f" % (i, time.perf_counter() - t0), flush=True)


# --------------------------------------------------------------------------------------------
# Parent.


def _isolated_env(root: Path, always: bool) -> dict:
    env = dict(os.environ)
    for key, sub in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                     ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles")):
        d = root / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    if always:
        env["BEVEL_PIPE_HYGIENE_ALWAYS"] = "1"
    else:
        env.pop("BEVEL_PIPE_HYGIENE_ALWAYS", None)
    return env


def run_child(root: Path, *, device: str, denoiser: str, hygiene: bool, always: bool, nrender: int,
              res: tuple[int, int], spp: int, out_dir: Path | None = None) -> str:
    """Runs one child Blender; returns its merged stdout/stderr."""
    import bpy
    job = {"device": device, "denoiser": denoiser, "hygiene": hygiene, "nrender": nrender,
           "res": list(res), "spp": spp, "out_dir": str(out_dir) if out_dir else None}
    cmd = [bpy.app.binary_path, "-b", "--factory-startup", "--offline-mode", "--python-exit-code", "3",
           "--debug-cycles", "--log-level", "info",
           "-P", str(Path(__file__).resolve()), "--", "--child", json.dumps(job)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=_isolated_env(root, always), timeout=3600)
    text = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise AssertionError(f"child failed (rc={proc.returncode}) for {job}:\n{text[-4000:]}")
    ends = RE_RENDER_END.findall(text)
    if len(ends) != nrender:
        raise AssertionError(f"child rendered {len(ends)} of {nrender} times for {job}:\n{text[-4000:]}")
    return text


def created_count(text: str) -> int:
    return len(RE_CREATED.findall(text))


def freed_count(text: str) -> int:
    return len(RE_FREED.findall(text))


def denoiser_phase_times(text: str) -> list[float]:
    """Denoiser phase time of each render (Cycles' render statistics, `--debug-cycles`)."""
    return [float(m.group(1)) for m in RE_DENOISER_PHASE.finditer(text)]


def read_renders(out_dir: Path, n: int):
    import bevel_metrics
    return [bevel_metrics.read_rgba(out_dir / f"render_{i}.exr") for i in range(n)]


class _Base(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="bevel_pipe_vram_"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)


class PipeVramCpuTest(_Base):
    """CPU, OIDN CPU, 64 px. The hook is a no-op on the CPU (not discrete VRAM)."""

    RES = (64, 64)
    SPP = 4

    def test_denoiser_created_once_persistent(self):
        text = run_child(self.root, device="CPU", denoiser="OIDN_CPU", hygiene=True, always=True,
                         nrender=4, res=self.RES, spp=self.SPP)
        self.assertEqual(created_count(text), 1, "OIDN CPU denoiser must be created once per session")
        self.assertEqual(freed_count(text), 0, "the frame-end free must not act on the CPU")

    def test_hygiene_cpu_identity(self):
        renders = {}
        for name, hygiene in (("on", True), ("off", False)):
            out = self.root / name
            out.mkdir()
            run_child(self.root, device="CPU", denoiser="OIDN_CPU", hygiene=hygiene, always=hygiene,
                      nrender=2, res=self.RES, spp=self.SPP, out_dir=out)
            renders[name] = read_renders(out, 2)
        import numpy as np
        for i, (a, b) in enumerate(zip(renders["on"], renders["off"])):
            self.assertEqual(float(np.max(np.abs(a - b))), 0.0, f"render {i}: hygiene on != off on CPU")


class PipeVramGpuTest(_Base):
    """GPU (secondary GPU node): alu 1080p, 4 renders, Persistent Data, `BEVEL_PIPE_HYGIENE_ALWAYS=1`."""

    RES = (1920, 1080)
    SPP = 64
    NRENDER = 4

    def setUp(self):
        if not OPTS["gpu"]:
            self.skipTest("GPU cases run with -- --gpu (ctest label bevel_gpu)")
        super().setUp()

    def test_denoiser_created_once_gpu(self):
        for denoiser in ("OIDN_GPU", "OPTIX"):
            with self.subTest(denoiser=denoiser):
                text = run_child(self.root, device=OPTS["device"], denoiser=denoiser, hygiene=True,
                                 always=True, nrender=self.NRENDER, res=self.RES, spp=self.SPP)
                self.assertEqual(created_count(text), 1, f"{denoiser}: created more than once")
                # The free acted at every frame end, so the test is not vacuous.
                self.assertEqual(freed_count(text), self.NRENDER, f"{denoiser}: free did not act")

    def test_hygiene_gpu_repeat_floor(self):
        import bevel_metrics
        n = 2
        renders = {}
        for name, hygiene in (("off", False), ("on", True), ("off2", False)):
            out = self.root / name
            out.mkdir()
            run_child(self.root, device=OPTS["device"], denoiser="OIDN_GPU", hygiene=hygiene,
                      always=hygiene, nrender=n, res=self.RES, spp=self.SPP, out_dir=out)
            renders[name] = read_renders(out, n)
        for i in range(n):
            floor = bevel_metrics.psnr(renders["off"][i], renders["off2"][i])
            got = bevel_metrics.psnr(renders["on"][i], renders["off"][i])
            print(f"B9T4_REPEAT render {i}: psnr(on, off) {got:.2f} dB, floor psnr(off, off2) {floor:.2f} dB")
            if floor == float("inf"):
                self.assertEqual(got, float("inf"), f"render {i}: off repeats exactly but on differs")
            else:
                self.assertGreaterEqual(got, floor - 1.0, f"render {i}: below the repeat floor")

    def test_denoise_phase_no_tax(self):
        results = {}
        for denoiser in ("OIDN_GPU", "OPTIX"):
            times = {"off": [], "on": []}
            for rep in range(2):
                order = (("off", False), ("on", True)) if rep == 0 else (("on", True), ("off", False))
                for name, hygiene in order:
                    text = run_child(self.root, device=OPTS["device"], denoiser=denoiser, hygiene=hygiene,
                                     always=hygiene, nrender=self.NRENDER, res=self.RES, spp=self.SPP)
                    phase = denoiser_phase_times(text)
                    self.assertEqual(len(phase), self.NRENDER, f"{denoiser} {name}: no Denoiser phase time")
                    # Render 0 creates the denoiser in both configurations; the tax was on renders 1+.
                    times[name] += phase[1:]
            med_off = statistics.median(times["off"])
            med_on = statistics.median(times["on"])
            cv_off = statistics.pstdev(times["off"]) / statistics.mean(times["off"])
            tol = max(TIME_TOL_FLOOR, 2 * cv_off)
            results[denoiser] = {"off": times["off"], "on": times["on"], "median_off": med_off,
                                 "median_on": med_on, "tol": tol}
            print("B9T4_DENOISE_PHASE " + json.dumps({denoiser: results[denoiser]}))
            # The gate rule, no extra slack.
            self.assertLessEqual(med_on, med_off * (1 + tol),
                                 f"{denoiser}: Denoiser phase {med_on:.4f}s vs {med_off:.4f}s off")


# --------------------------------------------------------------------------------------------
# BV-B9-1 Part 1b/1c: host reclaim on the production scene `interior_a` (GPU, secondary GPU node).


def scene_child_main(job: dict) -> None:
    """Inside a child Blender started on interior_a.blend (`--disable-autoexec`, never saved): renders the
    same frame `nrender` times with Persistent Data. With `sync_dir` it waits for `go_<i>` before
    render i, so the parent can start or kill the VRAM hog between renders."""
    import bpy
    import bevel_gate_bench as gb

    scene = bpy.context.scene
    c, r = scene.cycles, scene.render
    r.resolution_x, r.resolution_y = job["res"]
    r.resolution_percentage = 100
    r.use_border = False
    r.use_compositing = False
    r.use_sequencer = False
    r.use_persistent_data = True
    r.threads_mode = 'FIXED'
    r.threads = 16
    if job.get("spp"):
        c.samples = int(job["spp"])
    c.bevel_mode = 'BEVEL'
    c.bevel_pipe_vram_hygiene = bool(job["hygiene"])
    used = gb._enable_device(scene, job["device"])
    scene.frame_set(int(job["frame"]))
    print("B9T5_APPLIED " + json.dumps({"device": used, "hygiene": c.bevel_pipe_vram_hygiene,
                                        "samples": c.samples, "res": list(job["res"]),
                                        "build_hash": str(bpy.app.build_hash)}), flush=True)
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = 'IMAGE'  # The scene may save multilayer EXR.
    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_mode = 'RGBA'
    r.image_settings.color_depth = '32'
    out_dir = job.get("out_dir")
    sync = Path(job["sync_dir"]) if job.get("sync_dir") else None
    for i in range(int(job["nrender"])):
        if sync is not None:
            print("B9T5_WAIT %d" % i, flush=True)
            while not (sync / f"go_{i}").exists():
                time.sleep(0.05)
        if job.get("spp_list"):
            c.samples = int(job["spp_list"][i])
        if out_dir:
            r.filepath = str(Path(out_dir) / f"render_{i}.exr")
        print("B9T5_RENDER_BEGIN %d" % i, flush=True)
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=bool(out_dir), scene=scene.name)
        print("B9T5_RENDER_END %d %.4f" % (i, time.perf_counter() - t0), flush=True)


def parse_scene_log(text: str) -> list[dict]:
    """Per render of a production-scene child: wall seconds, spill lines, promoted MiB and allocations, latch
    disables, allocation failures, path-pool sizings, hygiene frees and the reclaim lines. Lines
    belong to the render whose BEGIN/END markers enclose them (the reclaim runs in the scene update
    of that render)."""
    renders: list[dict] = []
    cur = None
    for line in text.splitlines():
        m = RE_SCENE_BEGIN.match(line)
        if m:
            cur = {"index": int(m.group(1)), "seconds": None, "spill_lines": 0, "promoted_mib": 0,
                   "promoted_allocs": 0, "disabled": 0, "alloc_failures": 0, "pool_states": [],
                   "freed": 0, "reclaim_lines": []}
            renders.append(cur)
            continue
        m = RE_SCENE_END.match(line)
        if m and cur is not None and int(m.group(1)) == cur["index"]:
            cur["seconds"] = float(m.group(2))
            cur = None
            continue
        if cur is None:
            continue
        if RE_SPILL.search(line):
            cur["spill_lines"] += 1
        m = RE_PROMOTED.search(line)
        if m:
            cur["promoted_mib"] += int(m.group(1))
            cur["promoted_allocs"] += int(m.group(2))
        if "Bevel VRAM reclaim:" in line:
            cur["reclaim_lines"].append(line.strip()[-220:])
        if RE_RECLAIM_DISABLED.search(line):
            cur["disabled"] += 1
        if RE_ALLOC_FAIL.search(line):
            cur["alloc_failures"] += 1
        m = RE_POOL_STATES.search(line)
        if m:
            cur["pool_states"].append(int(m.group(2)))
        if RE_FREED.search(line):
            cur["freed"] += 1
    return renders


def _scene_blend() -> str | None:
    import bevel_gate_scenes as gs
    path = Path(OPTS["scenes_json"]) if OPTS["scenes_json"] else _HERE / "gate_scenes.local.json"
    spec = gs.load_production(path).get("interior_a")
    if spec is None or not Path(spec.blend).exists():
        return None
    return spec.blend


class _Hog:
    """A second Blender holding VRAM (`test_bevel_path_pool_pressure.py --hog`): armed first (images
    built in RAM), then `fill()` takes VRAM until `nvidia-smi` shows `target_free_mib` free."""

    def __init__(self, root: Path, device: str, target_free_mib: int, tag: str):
        import threading
        import test_bevel_path_pool_pressure as pp
        self.pp = pp
        self.trigger = root / f"hog_go_{tag}"
        # Up to 8 GiB of float and 1 GiB of byte images: enough to bring an idle 10 GB card down to
        # the target before the render's session exists.
        job = {"device": device, "target_free_mib": int(target_free_mib), "overcommit_gb": 0.0,
               "trigger": str(self.trigger), "float_images": 32, "byte_images": 16}
        self.lines: list[str] = []
        self.proc = subprocess.Popen(pp._blender_cmd("--hog", job, "warning"), stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace", env=pp._isolated_env(root))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        with self.proc.stdout:
            for line in iter(self.proc.stdout.readline, ""):
                self.lines.append(line.rstrip("\n"))

    def _wait_for(self, prefix: str, timeout: float) -> str:
        t0 = time.time()
        while time.time() - t0 < timeout:
            for line in list(self.lines):
                if line.startswith(prefix):
                    return line
            if self.proc.poll() is not None:
                break
            time.sleep(0.2)
        raise AssertionError(f"hog: no {prefix} line:\n" + "\n".join(self.lines[-20:]))

    def arm(self, timeout: float = 600) -> None:
        self._wait_for("HOG_ARMED", timeout)

    def fill(self, timeout: float = 600) -> str:
        self.trigger.write_text("go", encoding="utf-8")
        return self._wait_for("HOG_READY", timeout)

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=60)
        # The driver returns the memory within a few seconds; wait until free VRAM stops rising.
        last = None
        for _ in range(60):
            free = self.pp.nvidia_smi_free_mib()
            if free is not None and last is not None and free <= last + 16:
                break
            last = free
            time.sleep(1.0)


def run_scene(root: Path, *, res: tuple[int, int], nrender: int, hygiene: bool, out_dir: Path | None,
              before_render=None, on_render_begin=None, spp_list: list[int] | None = None,
              log_level: str = "info", timeout: float = 3000) -> str:
    """Runs a production-scene child. `before_render(i)` runs in the parent before render i is released (the
    child waits); `on_render_begin(i)` runs once render i has started (the child keeps rendering,
    so it must not block for long). `spp_list` sets the samples per render."""
    import threading
    import bpy
    blend = _scene_blend()
    sync = root / "sync"
    sync.mkdir(exist_ok=True)
    for f in sync.glob("go_*"):
        f.unlink()
    job = {"device": OPTS["device"], "res": list(res), "frame": SCENE_FRAME, "nrender": nrender,
           "hygiene": hygiene, "out_dir": str(out_dir) if out_dir else None, "sync_dir": str(sync),
           "spp_list": spp_list}
    cmd = [bpy.app.binary_path, "-b", "--disable-autoexec", blend, "--offline-mode",
           "--python-exit-code", "3", "--debug-cycles", "--log", "cycles", "--log-level", log_level,
           "-P", str(Path(__file__).resolve()), "--", "--scene-child", json.dumps(job)]
    env = _isolated_env(root, always=False)
    env.pop("CYCLES_CONCURRENT_STATES_FACTOR", None)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", env=env)
    lines: list[str] = []

    def read():
        with proc.stdout:
            for line in iter(proc.stdout.readline, ""):
                lines.append(line.rstrip("\n"))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    t0 = time.time()
    released = 0
    begun = 0
    try:
        while proc.poll() is None:
            if time.time() - t0 > timeout:
                raise AssertionError("scene child timed out")
            waiting = [int(line.split()[1]) for line in list(lines) if line.startswith("B9T5_WAIT ")]
            if waiting and waiting[-1] == released:
                if before_render is not None:
                    before_render(released)
                (sync / f"go_{released}").write_text("go", encoding="utf-8")
                released += 1
            started = [int(line.split()[1]) for line in list(lines) if line.startswith("B9T5_RENDER_BEGIN ")]
            if started and started[-1] == begun:
                if on_render_begin is not None:
                    on_render_begin(begun)
                begun += 1
            time.sleep(0.1)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=60)
        reader.join(timeout=30)
    text = "\n".join(lines)
    if OPTS["keep"]:
        keep = root / f"scene_child_{int(t0)}.log"
        keep.write_text(text, encoding="utf-8")
        print("B9T5_LOG " + str(keep), flush=True)
    if proc.returncode != 0:
        raise AssertionError(f"scene child failed (rc={proc.returncode}):\n{text[-4000:]}")
    ends = [line for line in lines if RE_SCENE_END.match(line)]
    if len(ends) != nrender:
        raise AssertionError(f"scene child rendered {len(ends)} of {nrender} times:\n{text[-4000:]}")
    return text


class PipeVramParseTest(unittest.TestCase):
    """CPU: the production-scene child log parser on synthetic lines."""

    def test_parse_scene_log(self):
        text = "\n".join([
            "B9T5_APPLIED {}",
            "B9T5_RENDER_BEGIN 0",
            "I1210 cycles | Bevel path pool: concurrent states 1671168 -> 1671168 (factor 4, ...)",
            "D1210 cycles | Buffer allocate: full_image_byte4_015, 67,108,864 bytes. (64.00M) in host memory",
            "D1210 cycles | Move memory from device to host: full_image_byte4_007",
            "B9T5_RENDER_END 0 12.5",
            "B9T5_WAIT 1",
            "B9T5_RENDER_BEGIN 1",
            "I1210 cycles | Bevel VRAM reclaim: promoted 1600 MiB in 25 allocations back to VRAM "
            "(host-mapped 1664 -> 64 MiB, allowance 5000 MiB, floor 2600 MiB)",
            "I1210 cycles | Bevel path pool: concurrent states 1671168 -> 6684672 (factor 4, ...)",
            "B9T5_RENDER_END 1 10.25",
            "B9T5_RENDER_BEGIN 2",
            "I1210 cycles | Bevel VRAM reclaim: spill after a promotion (host-mapped 64 -> 128 MiB), "
            "reclaim disabled for this session",
            "E1210 cycles | System is out of GPU memory",
            "I1210 cycles | Bevel VRAM hygiene: freed 900 MiB of transient buffers (...)",
            "B9T5_RENDER_END 2 11.0",
        ])
        r = parse_scene_log(text)
        self.assertEqual([x["index"] for x in r], [0, 1, 2])
        self.assertEqual(r[0]["spill_lines"], 2)
        self.assertEqual(r[0]["seconds"], 12.5)
        self.assertEqual(r[0]["pool_states"], [1671168])
        self.assertEqual((r[1]["promoted_mib"], r[1]["promoted_allocs"]), (1600, 25))
        self.assertEqual(r[1]["pool_states"], [6684672])
        self.assertEqual(r[1]["spill_lines"], 0)
        self.assertEqual((r[2]["disabled"], r[2]["alloc_failures"], r[2]["freed"]), (1, 1, 1))
        self.assertEqual(r[2]["promoted_mib"], 0)


class PipeVramReclaimGpuTest(_Base):
    """GPU (secondary GPU node): host reclaim on `interior_a` with a second Blender as the VRAM hog."""

    def setUp(self):
        if not OPTS["gpu"]:
            self.skipTest("GPU cases run with -- --gpu (ctest label bevel_gpu)")
        import test_bevel_path_pool_pressure as pp
        if pp.nvidia_smi_free_mib() is None:
            self.skipTest("nvidia-smi not available (the hog needs it)")
        if _scene_blend() is None:
            self.skipTest("interior_a.blend not configured (gate_scenes.local.json or --scenes-json)")
        super().setUp()

    def tearDown(self):
        if OPTS["keep"]:
            print("B9T5_KEEP " + str(self.root), flush=True)
            return
        super().tearDown()

    def test_reclaim_roundtrip_identical(self):
        import threading
        import bevel_metrics
        n = len(ROUNDTRIP_SPP)
        refs = {}
        ref_logs = {}
        for name in ("ref_a", "ref_b"):
            out = self.root / name
            out.mkdir()
            ref_logs[name] = parse_scene_log(run_scene(self.root, res=SCENE_RES_1080, nrender=n, hygiene=True,
                                                       out_dir=out, spp_list=ROUNDTRIP_SPP, log_level="debug"))
            refs[name] = read_renders(out, n)
        hog_out = self.root / "hog"
        hog_out.mkdir()
        hog = _Hog(self.root, OPTS["device"], HOG_FREE_MIB, "rt")
        hog.arm()
        events = []
        filler = {}

        def on_begin(i):
            # Like E2: the hog arrives while the render is running, so the render's own allocations
            # (adaptive sampling, the first denoise) find the device full and spill.
            if i == 0:
                def fill():
                    time.sleep(HOG_DELAY_S)
                    events.append(hog.fill())
                filler["t"] = threading.Thread(target=fill, daemon=True)
                filler["t"].start()

        def before(i):
            if i == 1:
                filler["t"].join(timeout=900)
                hog.kill()
                events.append("hog killed")

        try:
            text = run_scene(self.root, res=SCENE_RES_1080, nrender=n, hygiene=True, out_dir=hog_out,
                             before_render=before, on_render_begin=on_begin, spp_list=ROUNDTRIP_SPP,
                             log_level="debug")
        finally:
            hog.kill()
        got = parse_scene_log(text)
        hogs = read_renders(hog_out, n)
        floor = [bevel_metrics.psnr(refs["ref_a"][i], refs["ref_b"][i]) for i in range(n)]
        psnr = [bevel_metrics.psnr(hogs[i], refs["ref_a"][i]) for i in range(n)]
        ref_s = [statistics.median([ref_logs["ref_a"][i]["seconds"], ref_logs["ref_b"][i]["seconds"]])
                 for i in range(n)]
        summary = {"hog": events, "spp": ROUNDTRIP_SPP,
                   "ref_seconds": [[x["seconds"] for x in ref_logs[k]] for k in ("ref_a", "ref_b")],
                   "hog_seconds": [x["seconds"] for x in got],
                   "spill_lines": [x["spill_lines"] for x in got],
                   "promoted_mib": [x["promoted_mib"] for x in got],
                   "promoted_allocs": [x["promoted_allocs"] for x in got],
                   "disabled": [x["disabled"] for x in got],
                   "pool_states": [x["pool_states"] for x in got],
                   "ref_pool_states": [x["pool_states"] for x in ref_logs["ref_a"]],
                   "reclaim_lines": [x["reclaim_lines"] for x in got],
                   "psnr_vs_ref": psnr, "repeat_floor_psnr": floor}
        print("B9T5_ROUNDTRIP " + json.dumps(summary), flush=True)
        self.assertEqual(sum(x["alloc_failures"] for x in got), 0, "allocation failure")
        self.assertGreater(got[0]["spill_lines"], 0, "the hog did not make interior_a spill: test proves nothing")
        self.assertGreater(got[1]["promoted_mib"], 0, "no 'Bevel VRAM reclaim: promoted' after the hog left")
        self.assertEqual(sum(x["disabled"] for x in got), 0, "latch disabled without a ping-pong")
        for i in range(1, n):
            if floor[i] == float("inf"):
                self.assertEqual(psnr[i], float("inf"), f"render {i}: refs repeat exactly, reclaim differs")
            else:
                self.assertGreaterEqual(psnr[i], floor[i] - 1.0, f"render {i}: below the repeat floor")
        # The frames after the promotion are back at the hog-free speed. Render 1 is reported, not
        # judged: its first chunk also pays Windows paging the render's own memory back in (the hog
        # had it demoted while it held the device; 3.5 s on the RTX 3080), which no reclaim can
        # avoid. The stock ratchet is about every frame after that (E2: +46 % for good).
        for i in range(2, n):
            self.assertLessEqual(got[i]["seconds"], ref_s[i] * (1 + RECOVERY_TOL),
                                 f"render {i} {got[i]['seconds']:.2f}s vs hog-free {ref_s[i]:.2f}s")

    def test_reclaim_latch_under_hog(self):
        import threading
        n = len(LATCH_SPP)
        hogs: dict = {}
        fillers: dict = {}
        events = []

        def before(i):
            if i % 2 == 0:
                # The next hog: armed while the child waits, filled once render i runs.
                hog = _Hog(self.root, OPTS["device"], HOG_FREE_MIB, f"latch{i}")
                hog.arm()
                hogs[i] = hog
            else:
                fillers[i - 1].join(timeout=900)
                hogs[i - 1].kill()
                events.append((i, "hog killed"))

        def on_begin(i):
            if i % 2 == 0:
                def fill(i=i):
                    time.sleep(HOG_DELAY_S)
                    events.append((i, hogs[i].fill()))
                fillers[i] = threading.Thread(target=fill, daemon=True)
                fillers[i].start()

        try:
            text = run_scene(self.root, res=SCENE_RES_1080, nrender=n, hygiene=True, out_dir=None,
                             before_render=before, on_render_begin=on_begin, spp_list=LATCH_SPP,
                             log_level="debug")
        finally:
            for hog in hogs.values():
                hog.kill()
        got = parse_scene_log(text)
        disabled_at = [x["index"] for x in got if x["disabled"]]
        promoted_at = [x["index"] for x in got if x["promoted_mib"] > 0]
        summary = {"hog": events, "spp": LATCH_SPP, "seconds": [x["seconds"] for x in got],
                   "spill_lines": [x["spill_lines"] for x in got],
                   "promoted_mib": [x["promoted_mib"] for x in got], "disabled_at": disabled_at,
                   "promoted_at": promoted_at, "reclaim_lines": [x["reclaim_lines"] for x in got]}
        print("B9T5_LATCH " + json.dumps(summary), flush=True)
        self.assertEqual(sum(x["alloc_failures"] for x in got), 0, "allocation failure")
        self.assertLessEqual(sum(x["disabled"] for x in got), 1, "latch disabled more than once")
        # Ensure the reclaim actually promoted once before any latch disable.
        self.assertTrue(promoted_at, "the reclaim never promoted: the latch was not exercised")
        if disabled_at:
            self.assertLess(promoted_at[0], disabled_at[0], "disabled before any promotion")
            self.assertFalse([i for i in promoted_at if i > disabled_at[0]],
                             "promoted after the latch disabled the reclaim")

    def test_pool_size_stable_without_pressure(self):
        n = 6
        got = parse_scene_log(run_scene(self.root, res=SCENE_RES_4K, nrender=n, hygiene=True, out_dir=None))
        summary = {"seconds": [x["seconds"] for x in got], "pool_states": [x["pool_states"] for x in got],
                   "freed": [x["freed"] for x in got], "promoted_mib": [x["promoted_mib"] for x in got]}
        print("B9T5_POOL " + json.dumps(summary), flush=True)
        self.assertEqual(sum(x["freed"] for x in got), 0, "the frame end freed without pressure")
        self.assertEqual(sum(x["alloc_failures"] for x in got), 0, "allocation failure")
        # Frame 1 sizes before the denoiser is resident; from frame 2 on every frame is the same.
        sizes = [tuple(x["pool_states"]) for x in got[1:]]
        self.assertTrue(all(sizes), f"no pool sizing logged: {sizes}")
        self.assertEqual(len(set(sizes)), 1, f"pool size changed between frames: {sizes}")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if argv[:1] == ["--child"]:
        child_main(json.loads(argv[1]))
        return
    if argv[:1] == ["--scene-child"]:
        scene_child_main(json.loads(argv[1]))
        return
    rest = [sys.argv[0]]
    i = 0
    while i < len(argv):
        if argv[i] == "--gpu":
            OPTS["gpu"] = True
        elif argv[i] == "--device":
            i += 1
            OPTS["device"] = argv[i]
        elif argv[i] == "--scenes-json":
            i += 1
            OPTS["scenes_json"] = argv[i]
        elif argv[i] == "--keep":
            OPTS["keep"] = True
        else:
            rest.append(argv[i])
        i += 1
    unittest.main(argv=rest, exit=True)


if __name__ == "__main__":
    main()
