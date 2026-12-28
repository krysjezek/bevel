# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Second-process VRAM hog for the Block 9 gate (BEVEL: BV-B9-0); the in-Blender child:

    <exe> -b --factory-startup --offline-mode --python bevel_vram_hog.py -- --mb <MB> --device OPTIX

Builds a generated scene in memory (never saved): `image_count(mb)` byte images of 6144x6144 (144 MiB
each, random pixels) in one emission shader on one plane, renders it once with Persistent Data
(32x32 px, 1 spp) so the images stay on the GPU, prints

    HOG_READY <MB of images> t=<epoch>

and sleeps until killed, until its parent (`--parent-pid`, the orchestrator) is gone, or for at most
`--max-minutes` (default 70), so an orchestrator that dies never leaves it holding the GPU.
The whole process holds about the image bytes plus the device context.

`command()` builds the command line for the orchestrator (`bevel_gate_vram.py --hog-*`).
"""

from __future__ import annotations

import sys
import time

SIDE = 6144
IMAGE_MIB = SIDE * SIDE * 4 // (1 << 20)  # 144
MAX_MINUTES = 70.0


def image_count(mb: int) -> int:
    return max(1, int(round(mb / IMAGE_MIB)))


def command(exe: str, mb: int, device: str, script: str, parent_pid: int | None = None,
            max_minutes: float = MAX_MINUTES, parent_created: float | None = None) -> list[str]:
    cmd = [exe, "-b", "--factory-startup", "--offline-mode", "--python-exit-code", "1",
           "--python", script, "--", "--mb", str(int(mb)), "--device", device]
    if parent_pid is not None:
        cmd += ["--parent-pid", str(int(parent_pid)), "--max-minutes", str(float(max_minutes))]
        if parent_created is not None:
            cmd += ["--parent-created", str(float(parent_created))]
    return cmd


def parse_args(argv: list[str]) -> dict:
    out = {"mb": 3072, "device": "OPTIX", "parent_pid": None, "max_minutes": MAX_MINUTES,
           "parent_created": None}
    i = 0
    while i < len(argv):
        if argv[i] == "--mb":
            out["mb"] = int(argv[i + 1])
            i += 1
        elif argv[i] == "--device":
            out["device"] = argv[i + 1]
            i += 1
        elif argv[i] == "--parent-pid":
            out["parent_pid"] = int(argv[i + 1])
            i += 1
        elif argv[i] == "--max-minutes":
            out["max_minutes"] = float(argv[i + 1])
            i += 1
        elif argv[i] == "--parent-created":
            out["parent_created"] = float(argv[i + 1])
            i += 1
        i += 1
    return out


def process_creation_time(pid: int) -> float | None:
    """The process's creation time (seconds since the epoch), or None when it is not running or not
    readable. Distinguishes a reused PID from the original process."""
    if pid is None or pid <= 0:
        return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel32.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
                return None
            ft = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
            return ft / 1e7 - 11644473600.0
        finally:
            kernel32.CloseHandle(handle)
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8") as f:
            return float(f.read().rsplit(")", 1)[1].split()[19])  # start time in clock ticks
    except OSError:
        return None if not process_alive(pid) else 0.0


def parent_alive(pid: int | None, created: float | None) -> bool:
    """The parent still runs, and is the same process (same creation time) when that is known."""
    if pid is None:
        return True
    if not process_alive(pid):
        return False
    if created is None:
        return True
    now_created = process_creation_time(pid)
    return now_created is not None and abs(now_created - created) < 1.0


def process_alive(pid: int) -> bool:
    """Whether process `pid` still runs (Windows: OpenProcess + WaitForSingleObject; POSIX: kill 0).
    Never signals the process."""
    if pid is None or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            WAIT_TIMEOUT = 0x102
            return kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def should_exit(now: float, start: float, max_minutes: float, parent_alive: bool) -> bool:
    return (not parent_alive) or (now - start) > max_minutes * 60.0


def parse_ready(line: str) -> int | None:
    """The MB a `HOG_READY` line reports, or None for any other line."""
    parts = line.split()
    if len(parts) >= 2 and parts[0] == "HOG_READY":
        try:
            return int(parts[1])
        except ValueError:
            return None
    return None


def main() -> None:
    import bpy
    import numpy as np

    args = parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    start = time.time()
    _start_watchdog(args, start)  # From the start: also bounds a hang in the build or the render.
    n = image_count(args["mb"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    c = scene.cycles
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = args["device"]
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == args["device"])
    c.device = 'GPU'
    c.samples = 1
    c.use_denoising = False
    c.use_adaptive_sampling = False
    if hasattr(c, "bevel_mode"):
        c.bevel_mode = 'STOCK'  # A plain second application: no Bevel behaviour in the hog.
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True

    bpy.ops.mesh.primitive_plane_add(size=2)
    plane = bpy.context.object
    cam = bpy.data.objects.new("hog_cam", bpy.data.cameras.new("hog_cam"))
    scene.collection.objects.link(cam)
    cam.location = (0, 0, 3)
    scene.camera = cam
    mat = bpy.data.materials.new("hog")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    pixels = np.random.default_rng(1).random(SIDE * SIDE * 4, dtype=np.float32)
    prev = None
    for i in range(n):
        im = bpy.data.images.new("hog%02d" % i, SIDE, SIDE, alpha=False, float_buffer=False)
        im.pixels.foreach_set(pixels)
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = im
        tn.interpolation = 'Closest'
        if prev is None:
            prev = tn.outputs["Color"]
        else:
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type = 'RGBA'
            mx.blend_type = 'ADD'
            mx.inputs[0].default_value = 1.0
            nt.links.new(prev, mx.inputs[6])
            nt.links.new(tn.outputs["Color"], mx.inputs[7])
            prev = mx.outputs[2]
    nt.links.new(prev, em.inputs["Color"])
    em.inputs["Strength"].default_value = 0.01
    plane.data.materials.append(mat)
    del pixels
    print("HOG_BUILT images=%d" % n, flush=True)
    bpy.ops.render.render(write_still=False)
    print("HOG_READY %d t=%.3f" % (n * IMAGE_MIB, time.time()), flush=True)
    while True:
        time.sleep(5)  # The watchdog thread ends the process.


def _start_watchdog(args: dict, start: float) -> None:
    """A daemon thread that ends the process once the parent is gone (or replaced by a reused PID)
    or after `max_minutes`, measured from process start."""
    import os
    import threading

    def watch():
        while True:
            alive = parent_alive(args["parent_pid"], args["parent_created"])
            if should_exit(time.time(), start, args["max_minutes"], alive):
                print("HOG_EXIT parent_alive=%s t=%.3f" % (alive, time.time()), flush=True)
                os._exit(0)  # No Blender shutdown: nothing to save; release the GPU now.
            time.sleep(2)

    threading.Thread(target=watch, daemon=True).start()


if __name__ == "__main__":
    main()
