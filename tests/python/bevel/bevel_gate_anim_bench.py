# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Animation-gate render child (BEVEL: BV-B5-0); runs inside Blender/Bevel:

    <exe> -b [--disable-autoexec <blend> | --factory-startup] --debug-cycles
          -P bevel_gate_anim_bench.py -- --job <job.json> [--keep]

Renders frames `job["frames"] = [a, b]` of one scene in one configuration with a real
`bpy.ops.render.render(animation=True)` (the path a user's animation render takes, handlers and file
writes included). The job applies the gate configuration (`bevel_gate_bench._apply_config`, the same
grammar as the still gate) and writes to `<out_dir>/<frame:04d>.<ext>` in the job's `format`:
`exr_ml_half_zip` (multilayer half EXR, ZIP), `png16` (16-bit PNG) or `owner` (the scene's own output
settings; only the path is redirected).

Registers `render_init/pre/post/write/stats/complete/cancel` handlers that log
`(event, frame_current, perf_counter, size of that frame's file or -1)`; after the render each frame
gets one extra `("final", frame, perf_counter, size)` event (the file's final size). Prints one line

    ANIM_JSON {events, files: {frame: sha256}, files_raw, wall, ...}

Each `render_pre` / `render_post` also prints a live marker (BV-B9-0, `frame_marker`) with the epoch
time, so a watcher can act between frames (the Block 9 VRAM gate starts and kills its second-process
hog on them) and align the frames with an `nvidia-smi` log:

    GATE_FRAME <event> <frame> <epoch seconds>

`files` hashes the file with the volatile EXR header attributes (Date, RenderTime, the cycles render /
synchronization / total times) zeroed, so equal pixels and equal layout give equal hashes (a raw hash can
never match: two renders of one frame differ in those timestamps); `files_raw` is the plain SHA-256.

then deletes the output files unless `--keep` / `job["keep"]`. `job["verify_dir"]` names a directory
of a previous kept run (same file names): the result then carries `verify: {frame: bool}`.
Nothing is saved to the .blend.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

try:
    import bpy
except ImportError:  # Plain Python (unit tests import the module only).
    bpy = None

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bevel_gate_scenes as S
import bevel_gate_bench as B  # _build, _enable_device, _apply_config, _apply_denoise

FORMATS = ("exr_ml_half_zip", "png16", "owner")
MARKER_EVENTS = ("render_pre", "render_post")  # BEVEL: BV-B9-0
EVENTS = ("render_init", "render_pre", "render_stats", "render_post", "render_write", "render_complete",
          "render_cancel")


# BEVEL: BV-B9-0 begin
def frame_marker(event: str, frame: int, epoch: float) -> str:
    """The live per-frame line (parsed by `bevel_gate_vram.parse_frame_marker`)."""
    return f"GATE_FRAME {event} {int(frame)} {epoch:.3f}"
# BEVEL: BV-B9-0 end


def _job() -> dict:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return json.loads(Path(argv[argv.index("--job") + 1]).read_text(encoding="utf-8"))


def _keep() -> bool:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return "--keep" in argv


EXR_MAGIC = b"v/1\x01"
# Header attributes Blender stamps with the wall clock or the render's own timings; they differ between two
# runs of the same render, the pixel data does not.
EXR_VOLATILE = ("Date", "RenderTime")
EXR_VOLATILE_SUFFIXES = (".render_time", ".synchronization_time", ".total_time")


def exr_normalized(data: bytes) -> bytes:
    """`data` with the volatile header attributes (date, render times) overwritten by zeros of the same
    length, so two EXRs with identical pixels hash alike. Non-EXR data and a header this cannot parse
    come back unchanged. The pixel chunks are never touched."""
    if data[:4] != EXR_MAGIC:
        return data
    buf = bytearray(data)
    multipart = bool(buf[5] & 0x10)  # version flag bit 12
    p = 8
    try:
        while True:  # one header (single-part) or several (multi-part), each ended by an empty name
            while buf[p] != 0:
                e = buf.index(b"\0", p)
                name = bytes(buf[p:e]).decode("latin-1")
                p = buf.index(b"\0", e + 1) + 1  # skip the type name
                n = int.from_bytes(buf[p:p + 4], "little")
                p += 4
                if name in EXR_VOLATILE or name.endswith(EXR_VOLATILE_SUFFIXES):
                    buf[p:p + n] = bytes(n)
                p += n
            p += 1
            if not multipart or p >= len(buf) or buf[p] == 0:
                break
    except (IndexError, ValueError):
        return data
    return bytes(buf)


def sha256_file(path: Path, normalize: bool = True) -> str | None:
    """SHA-256 of the file (EXR volatile header attributes zeroed first when `normalize`)."""
    if not path.is_file():
        return None
    if normalize:
        return hashlib.sha256(exr_normalized(path.read_bytes())).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_format(scene, fmt: str) -> None:
    img = scene.render.image_settings
    if fmt == "owner":
        return
    if fmt == "exr_ml_half_zip":
        if hasattr(img, "media_type"):
            img.media_type = 'MULTI_LAYER_IMAGE'
        img.file_format = 'OPEN_EXR_MULTILAYER'
        img.color_depth = '16'
        img.exr_codec = 'ZIP'
    elif fmt == "png16":
        if hasattr(img, "media_type"):
            img.media_type = 'IMAGE'
        img.file_format = 'PNG'
        img.color_depth = '16'
        img.color_mode = 'RGB'
    else:
        raise ValueError(f"unknown format {fmt!r} (known: {', '.join(FORMATS)})")


class EventLog:
    """Handlers that log (event, frame_current, perf_counter, size of the frame's file or -1)."""

    def __init__(self, scene):
        self.scene = scene
        self.events: list[list] = []
        self._registered: list[tuple] = []

    def _size(self, frame: int) -> int:
        try:
            p = self.scene.render.frame_path(frame=frame)
            return os.path.getsize(p) if os.path.isfile(p) else -1
        except Exception:
            return -1

    def _make(self, name: str):
        def handler(*_args):
            frame = int(self.scene.frame_current)
            # Size only where a file may exist; render_init / render_complete / render_cancel have no frame.
            size = self._size(frame) if name in ("render_post", "render_write", "render_stats") else -1
            ev = [name, frame, time.perf_counter(), size]
            if name == "render_stats" and self.events and self.events[-1][:2] == [name, frame]:
                self.events[-1] = ev  # stats fire many times a frame: keep the last of each run
            else:
                self.events.append(ev)
            if name in MARKER_EVENTS:  # BEVEL: BV-B9-0
                print(frame_marker(name, frame, time.time()), flush=True)
        handler.__name__ = f"bevel_gate_anim_{name}"
        return handler

    def register(self) -> None:
        for name in EVENTS:
            h = self._make(name)
            getattr(bpy.app.handlers, name).append(h)
            self._registered.append((name, h))

    def unregister(self) -> None:
        for name, h in self._registered:
            try:
                getattr(bpy.app.handlers, name).remove(h)
            except ValueError:
                pass
        self._registered.clear()


def main() -> None:
    job = _job()
    spec = job["scene"]
    scene = B._build(job)
    c, r = scene.cycles, scene.render
    a, b = int(job["frames"][0]), int(job["frames"][1])
    if spec.get("frames_from_scene"):  # BV-B5-0: first N frames of the scene's own range
        a, b = S.resolve_scene_range(scene.frame_start, int(spec["frames_from_scene"]))
        if b > scene.frame_end:
            raise RuntimeError(f"scene range {scene.frame_start}..{scene.frame_end} is shorter than "
                               f"{spec['frames_from_scene']} frames")
    if a > b:
        raise RuntimeError(f"frames {a}..{b}")

    if spec.get("res"):  # BV-B5-0: a shot's `res` sets the frame size (seq_a 3840 x 2160)
        r.resolution_x, r.resolution_y = int(spec["res"][0]), int(spec["res"][1])
    if spec.get("pct") is not None:
        r.resolution_percentage = int(spec["pct"])
    if job.get("res_div"):
        r.resolution_x = max(1, r.resolution_x // int(job["res_div"]))
        r.resolution_y = max(1, r.resolution_y // int(job["res_div"]))
    border = spec.get("border")
    if border is not None:
        r.use_border = True
        r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = border
        r.use_crop_to_border = True
    if job.get("threads"):
        r.threads_mode = 'FIXED'
        r.threads = int(job["threads"])
    c.samples = int(job["spp"])
    c.use_preview_adaptive_sampling = False
    if job.get("adaptive") is not None:
        c.use_adaptive_sampling = bool(job["adaptive"])
    B._apply_denoise(scene, job.get("denoise"))
    c.seed = int(job["seed"])
    c.use_animated_seed = True
    c.time_limit = 0.0

    bevel_state = B._apply_config(c, job["config"], feat=job.get("feat"))
    dev_name = B._enable_device(scene, job["device"])

    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_format(scene, job.get("format", "exr_ml_half_zip"))
    scene.frame_start, scene.frame_end, scene.frame_step = a, b, 1
    r.filepath = str(out_dir / "####")
    r.use_file_extension = True
    r.use_overwrite = True
    r.use_placeholder = False

    log = EventLog(scene)
    log.register()
    print("GATE_RENDER_BEGIN 0", flush=True)
    t0 = time.perf_counter()
    try:
        res = bpy.ops.render.render(animation=True, scene=scene.name)
    finally:
        wall = time.perf_counter() - t0
        log.unregister()
    print(f"GATE_RENDER_END 0 {wall:.4f}", flush=True)
    if 'FINISHED' not in res:
        raise RuntimeError(f"animation render did not finish: {res}")

    frames = list(range(a, b + 1))
    paths = {f: Path(r.frame_path(frame=f)) for f in frames}
    now = time.perf_counter()
    for f in frames:
        p = paths[f]
        log.events.append(["final", f, now, os.path.getsize(p) if p.is_file() else -1])
    files = {f: sha256_file(paths[f]) for f in frames}  # pixel-data hash: EXR date / timings zeroed
    files_raw = {f: sha256_file(paths[f], normalize=False) for f in frames}
    missing = [f for f, h in files.items() if h is None]
    verify = None
    if job.get("verify_dir"):
        vdir = Path(job["verify_dir"])
        verify = {f: (files[f] is not None and files[f] == sha256_file(vdir / paths[f].name)) for f in frames}
    if not (_keep() or job.get("keep")):
        for p in paths.values():
            try:
                p.unlink()
            except OSError:
                pass
    if missing:
        raise RuntimeError(f"no output file for frames {missing}")

    git_hash = bpy.app.build_hash
    git_hash = git_hash.decode() if isinstance(git_hash, bytes) else str(git_hash)
    result = {
        "tag": job.get("tag"),
        "config": job["config"],
        "frames": [a, b],
        "format": job.get("format", "exr_ml_half_zip"),
        "ext": paths[a].suffix,
        "device": dev_name,
        "git_build_hash": git_hash,
        "is_bevel_build": hasattr(c, "bevel_mode"),
        "res": [r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100],
        "spp": c.samples,
        "seed": c.seed,
        "threads": r.threads if r.threads_mode == 'FIXED' else None,
        "denoise": [c.use_denoising, c.denoiser],
        "bevel": bevel_state,
        "events": log.events,
        # BEVEL: BV-B9-0: epoch = perf_counter + this, for the event times.
        "epoch_minus_perf": time.time() - time.perf_counter(),
        "files": files,
        "files_raw": files_raw,
        "verify": verify,
        "wall": round(wall, 4),
    }
    print("ANIM_JSON " + json.dumps(result, default=str), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        print("GATE_FAILED", flush=True)
        sys.exit(3)
