# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Sequence-gate render child; runs inside Blender/Bevel:

    <exe> -b [--disable-autoexec <blend> | --factory-startup] --debug-cycles
          -P bevel_gate_temporal_bench.py -- --job <job.json>

Renders a frame range of one shot in one configuration and writes one multilayer half-float EXR
per frame at `<out_dir>/<tag>/<frame:04d>.exr` (border crop, every pass the analysis needs:
Combined, Noisy Image and denoising data when denoised, Depth, Vector, Glossy/Transmission
Direct/Indirect/Color). Per-frame configs render frame by frame between `GATE_RENDER_BEGIN` /
`GATE_RENDER_END` markers; `temporal*` configs call the Block 3 operator
`bpy.ops.bevel.render_temporal_animation` once over the scored range (halo frames come from the
scene range, which is widened to include them) and time the whole call. Prints one
`GATE_JSON {...}` line. Nothing is saved to the .blend.
"""

from __future__ import annotations

import json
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

import bevel_gate_bench as B  # _enable_device, _apply_config, _apply_denoise (still gate child)

TEMPORAL_OP = "render_temporal_animation"  # bpy.ops.bevel.<TEMPORAL_OP>


def _job() -> dict:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return json.loads(Path(argv[argv.index("--job") + 1]).read_text(encoding="utf-8"))


def _build(job: dict):
    shot = job["shot"]
    if not shot.get("builder"):
        return bpy.context.scene
    for extra in job.get("sys_path", []):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    import bevel_gate_scenes

    return getattr(bevel_gate_scenes, shot["builder"])(**shot.get("builder_kwargs", {}))


def camera_timeline(scene, a: int, b: int) -> list[tuple[int, str]]:
    """(frame, active camera name) for every frame of a..b, marker-resolved (`frame_set` applies
    the timeline markers' camera binds). The current frame is restored."""
    keep = scene.frame_current
    try:
        out = []
        for f in range(int(a), int(b) + 1):
            scene.frame_set(f)
            out.append((f, scene.camera.name if scene.camera else ""))
        return out
    finally:
        scene.frame_set(keep)


def check_single_camera(scene, a: int, b: int, halo: int = 0) -> str | None:
    """A reason string when the active camera changes inside [a - halo, b + halo] (a camera cut
    breaks temporal accumulation), else None."""
    line = camera_timeline(scene, a - halo, b + halo)
    for (f0, c0), (f1, c1) in zip(line, line[1:]):
        if c0 != c1:
            return f"camera changes from {c0!r} to {c1!r} at frame {f1} (range {line[0][0]}..{line[-1][0]})"
    return None


def lock_camera(scene, frame: int) -> dict:
    """`lock:<frame>`: freeze the camera active at `frame` in memory. The camera is resolved after
    `frame_set` (a timeline marker may bind another camera than `scene.camera` had), every marker's
    camera bind is cleared so the lock holds on all frames, then animation, drivers, constraints
    and parent are cleared with the world matrix and lens kept. Everything else keeps animating."""
    scene.frame_set(frame)
    cam = scene.camera
    if cam is None:
        raise RuntimeError("camera lock: scene has no camera")
    unbound = 0
    for marker in scene.timeline_markers:
        if marker.camera is not None:
            marker.camera = None
            unbound += 1
    scene.camera = cam
    matrix = cam.matrix_world.copy()
    lens = getattr(cam.data, "lens", None)
    info = {"camera": cam.name, "frame": frame, "had_action": cam.animation_data is not None,
            "constraints": len(cam.constraints), "parent": cam.parent.name if cam.parent else None,
            "markers_unbound": unbound}
    cam.animation_data_clear()
    if cam.data.animation_data is not None:
        cam.data.animation_data_clear()
    while cam.constraints:
        cam.constraints.remove(cam.constraints[0])
    cam.parent = None
    cam.matrix_world = matrix
    if lens is not None:
        cam.data.lens = lens
    return info


def _check_mode_enum(c, feat: dict | None, config: str) -> None:
    """A `bevel_temporal_mode` value the build's enum lacks (e.g. BOTH) is a clear error."""
    mode = (feat or {}).get("bevel_temporal_mode")
    if mode is None:
        return
    prop = c.bl_rna.properties.get("bevel_temporal_mode")
    if prop is None:
        raise RuntimeError(f"config {config!r}: this build has no bevel_temporal_mode")
    items = [i.identifier for i in prop.enum_items]
    if mode not in items:
        raise RuntimeError(f"config {config!r}: bevel_temporal_mode has no {mode!r} (this build offers "
                           f"{', '.join(items)})")


def _view_layer(scene):
    """Render only the first enabled view layer (the analysis reads one layer's passes)."""
    layers = [vl for vl in scene.view_layers if vl.use]
    if not layers:
        raise RuntimeError("no enabled view layer")
    for vl in layers[1:]:
        vl.use = False
    return layers[0]


def _enable_passes(scene, vl, denoised: bool) -> list[str]:
    on = []
    for name in ("use_pass_z", "use_pass_vector", "use_pass_glossy_direct", "use_pass_glossy_indirect",
                 "use_pass_glossy_color", "use_pass_transmission_direct", "use_pass_transmission_indirect",
                 "use_pass_transmission_color"):
        setattr(vl, name, True)
        on.append(name)
    if denoised:
        vl.cycles.denoising_store_passes = True
        vl.cycles.denoising_store_motion_passes = True
        on += ["denoising_store_passes", "denoising_store_motion_passes"]
    return on


def _output(scene, path: str | None = None) -> None:
    img = scene.render.image_settings
    if hasattr(img, "media_type"):
        img.media_type = 'MULTI_LAYER_IMAGE'
    img.file_format = 'OPEN_EXR_MULTILAYER'
    img.color_depth = '16'
    img.exr_codec = 'ZIP'
    if path is not None:
        scene.render.filepath = path
        scene.render.use_file_extension = True


def main() -> None:
    job = _job()
    shot = job["shot"]
    scene = _build(job)
    c, r = scene.cycles, scene.render

    if job.get("camera_lock") is not None:
        lock = lock_camera(scene, int(job["camera_lock"]))
    else:
        lock = None
        a, b = int(job["scored"][0]), int(job["scored"][-1])
        reason = check_single_camera(scene, a, b, int(shot.get("halo") or 0))
        if reason:
            raise RuntimeError(f"shot {shot['name']!r} crosses a camera cut: {reason}")
    if shot.get("pct") is not None:
        r.resolution_percentage = int(shot["pct"])
    border = shot.get("border")
    r.use_border = border is not None
    if border is not None:
        r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = border
        r.use_crop_to_border = True
    r.use_compositing = False
    r.use_sequencer = False
    r.use_persistent_data = True
    motion_blur_was = r.use_motion_blur
    r.use_motion_blur = False  # Vector pass needs it off (temporal refuses motion blur anyway).
    if job.get("threads"):
        r.threads_mode = 'FIXED'
        r.threads = int(job["threads"])

    c.samples = int(job["spp"])
    c.use_preview_adaptive_sampling = False
    if job.get("adaptive") is not None:
        c.use_adaptive_sampling = bool(job["adaptive"])
    B._apply_denoise(scene, job.get("denoise"))
    c.seed = int(job["seed"])
    c.use_animated_seed = bool(job.get("animated_seed", True))
    c.time_limit = 0.0

    if job.get("temporal") and (bpy.ops.bevel is None or TEMPORAL_OP not in dir(bpy.ops.bevel)):
        raise RuntimeError(f"config {job['config']!r} needs a Block 3 build "
                           f"(bpy.ops.bevel.{TEMPORAL_OP} not found)")
    _check_mode_enum(c, job.get("feat"), job["config"])
    bevel_state = B._apply_config(c, job["bevel_config"], feat=job.get("feat"))
    dev_name = B._enable_device(scene, job["device"])
    vl = _view_layer(scene)
    passes = _enable_passes(scene, vl, bool(c.use_denoising))

    out_dir = Path(job["out_dir"]) / job["tag"]
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = [int(f) for f in job["frames"]]
    scored = [int(f) for f in job["scored"]]
    times = []
    if job.get("temporal"):
        scene.frame_start, scene.frame_end = frames[0], frames[-1]
        _output(scene, str(out_dir / "####"))
        print("GATE_RENDER_BEGIN 0", flush=True)
        t0 = time.perf_counter()
        res = getattr(bpy.ops.bevel, TEMPORAL_OP)(frame_start=scored[0], frame_end=scored[-1])
        dt = time.perf_counter() - t0
        print(f"GATE_RENDER_END 0 {dt:.4f}", flush=True)
        if 'FINISHED' not in res:
            raise RuntimeError(f"temporal render did not finish: {res}")
        times.append(round(dt, 4))
    else:
        _output(scene)
        for i, f in enumerate(frames):
            scene.frame_set(f)
            print(f"GATE_RENDER_BEGIN {i}", flush=True)
            t0 = time.perf_counter()
            res = bpy.ops.render.render(write_still=False, scene=scene.name)
            dt = time.perf_counter() - t0
            print(f"GATE_RENDER_END {i} {dt:.4f}", flush=True)
            if 'FINISHED' not in res:
                raise RuntimeError(f"frame {f} did not finish: {res}")
            times.append(round(dt, 4))
            bpy.data.images['Render Result'].save_render(str(out_dir / f"{f:04d}.exr"), scene=scene)
    expected = scored if job.get("temporal") else frames
    missing = [f for f in expected if not (out_dir / f"{f:04d}.exr").exists()]
    if missing:
        raise RuntimeError(f"no output EXR for frames {missing}")

    git_hash = bpy.app.build_hash
    git_hash = git_hash.decode() if isinstance(git_hash, bytes) else str(git_hash)
    result = {
        "tag": job["tag"],
        "config": job["config"],
        "frames": frames,
        "scored": scored,
        "exr_dir": str(out_dir),
        "device": dev_name,
        "build_hash": job.get("build_hash") or git_hash,
        "git_build_hash": git_hash,
        "is_bevel_build": hasattr(c, "bevel_mode"),
        "res": [r.resolution_x * r.resolution_percentage // 100, r.resolution_y * r.resolution_percentage // 100],
        "border": list(border) if border is not None else None,
        "view_layer": vl.name,
        "spp": c.samples,
        "seed": c.seed,
        "animated_seed": c.use_animated_seed,
        "threads": r.threads if r.threads_mode == 'FIXED' else None,
        "adaptive": [c.use_adaptive_sampling, round(c.adaptive_threshold, 5), c.adaptive_min_samples],
        "denoise": [c.use_denoising, c.denoiser, c.denoising_input_passes, c.denoising_prefilter,
                    c.denoising_quality],
        "motion_blur_forced_off": bool(motion_blur_was),
        "camera_lock": lock,
        "passes": passes,
        "bevel": bevel_state,
        "wall_times": times,
    }
    print("GATE_JSON " + json.dumps(result, default=str), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        print("GATE_FAILED", flush=True)
        sys.exit(3)
