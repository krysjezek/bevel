# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: Apache-2.0

"""BEVEL: BV-B3-7 -- Render Temporal Animation: operator, command line, farm ranges and cleanup.

Temporal denoising renders an animation in two stages. The bake renders every frame as usual
(per-frame seed) and keeps one record per (frame, view layer, view) in the cache folder; the replay
renders the frames again from those records, blended over the frames around each one, through
Blender's own output path (compositor, colour management, image sequence or video). Both stages are
animation renders run by this module with the process stage set (`_cycles.bevel_temporal_stage`).

- ALL, whole range (chunk 0): checks the requirements and the free disk space, bakes the frames plus
  the radius on each side (within the scene range), replays the frames in one animation render with
  the user's output settings, then deletes the cache (unless kept, or on failure: then the command
  that resumes is printed).
- ALL, chunk N > 0 (image sequences only): bakes N frames at a time, replays every frame whose
  frames around it are baked, and deletes the records no later frame needs. A failed run resumes
  from the first frame it did not replay.
- BAKE / REPLAY: one stage over the given frames, for render farms (`farm=True`: nothing is
  deleted, and a replay needs every frame around each of its frames baked).
- CLEAN: deletes the cache.

The cache folder is `bevel_temporal_cache_dir` when set, else `.bevel_temporal/<blend>_<scene>/` in
the folder of the render output: one folder per .blend file (its name without extension) and scene,
so files and scenes rendering into one output folder never share records. The manifest records the
.blend file and scene, and every stage refuses a cache of another file or scene (and never deletes
or overwrites anything in it).

Farm bakes (`farm=True`) each write their own manifest, `manifest_<first>_<last>.json`, beside the
records, so bakes of several nodes into one cache never rewrite each other's; a replay reads the
union of the cache's manifests. Farm bake ranges should not overlap: two nodes baking the same frame
at the same time write the same record files.

A bake resumes only a run that did not finish. Every bake writes its run marker (`"run": {"id",
"finished": false}`) into the manifest it updates, and the marker is set finished once the whole
operation (ALL, or BAKE alone) succeeded. A bake that finds its manifest finished (a cache kept
with `bevel_temporal_keep_cache`, a farm range baked before) or without a marker deletes the
records that manifest lists and the manifest, and bakes every frame again: the settings hash and
the file date cannot see a texture or video replaced on disk, a linked library edited, or a
material changed by a script. A bake that finds an unfinished run resumes it: frames whose records
are complete and match the current settings (the manifest calls them complete and their headers
carry the hash of a record this run has just written) are kept, and only the others are rendered.
When nothing is missing, one frame is rendered to check the settings. A bake keeps records only
when the .blend file is saved, has no unsaved changes and is the file the records were baked from
(its date, or a date a save during this run gave it).

Mode BOTH (BV-B3-10) replays in one stage, in memory: each output frame is the STABLE blend of the
accumulated and denoised views of the frames around it (each view the ACCUMULATE replay of its frame),
and nothing but the bake's records is written to the cache. ALL bakes R frames on each side, as in
the other modes, so the outermost frames of a range get a shorter accumulate window; a frame reads
baked frames up to 2R around it, so a chunked run replays a frame once the frames up to 2R after it
are baked (or the bake has ended) and keeps the frames from 2R before the next one, and a farm replay
needs every frame within 2R baked.

Cleanup deletes only what the cache owns (manifests, the records they list, temporary files of both,
the bake's preview frames) and the folder once it is empty, so a cache folder shared with other files
is safe; a folder without a manifest is never touched.

The stages run as a generator of render requests (`temporal_run`). The command line and Python
callers render them synchronously (`render_temporal_animation`); the Render Temporal Animation
button runs them as render jobs (`TemporalJob`), one after the other, so Blender stays responsive,
shows the render window and progress, and Esc cancels. While a button run is active, a save of the
.blend (Ctrl+S, Save As, Save Copy, the startup file) writes the user's output settings, not the
bake's temporary ones: a `save_pre` handler restores them (once the render job is inside the
engine, so the job never reads them) and `save_post` puts the bake's back. Such a save does not
count as a scene change for this run. Loading a file ends the run in the operator's `cancel()`, which
Blender calls after it has stopped the render job and before it frees the old scene; nothing is
done earlier (at `load_pre` the job still runs, so restoring the user's output settings or changing
the stage then would change where and what its next frame writes).

The command line runs the same from a background Blender:
`blender -b scene.blend --python-expr "from cycles import bevel_temporal; bevel_temporal.cli()"
-- --frames 364 387 --stage ALL`
"""

from __future__ import annotations

import argparse
import json
import math  # BEVEL: BV-B5-7
import os
import re
import shutil
import sys
import threading
import time
from typing import NamedTuple
import uuid

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, IntProperty
from bpy.types import Operator

CACHE_DIR_NAME = ".bevel_temporal"
PREVIEW_DIR_NAME = "_preview"
MANIFEST_NAME = "manifest.json"
# The manifest of a farm bake of frames first..last (canonical integers).
RANGE_MANIFEST_NAME = re.compile(r"^manifest_(-?(?:0|[1-9]\d*))_(-?(?:0|[1-9]\d*))\.json$")
# Temporary file of a manifest write (C++ `bevel_temporal_manifest_write`), left by a crash.
MANIFEST_TMP_NAME = re.compile(r"^manifest(?:_-?\d+_-?\d+)?\.json\.[A-Za-z0-9]+\.tmp$")
STAGES = ("ALL", "BAKE", "REPLAY", "CLEAN")
# Free space kept on the cache drive beyond the cache itself.
DISK_RESERVE_BYTES = 2 * 1024 ** 3
# Uncompressed record bytes per pixel of the default record (Combined both slots, Vector, Depth,
# denoising albedo / normal / depth, share, Backward Motion .z), measured by the bake test.
# BEVEL: BV-B3-9 (back_z: 48 -> 50)
RECORD_BASE_BYTES_PER_PIXEL = 50
# Bytes per pixel of a bake preview frame (8-bit RGBA PNG, uncompressed), per view.
PREVIEW_BYTES_PER_PIXEL = 4
# Files the cache owns (cleanup deletes nothing else): the manifests, which mark themselves with
# MANIFEST_MARKER; the records of the (layer, view, frame) they list, named by the C++ record path;
# their temporary files `<record stem>.<random>.tmp.exr` and `<manifest>.<random>.tmp`; and the
# bake's preview frames.
MANIFEST_MARKER = "bevel_temporal_manifest"
PREVIEW_NAME = re.compile(r"^(-?\d+)(_[A-Za-z0-9]+)?\.png$")
VIDEO_MEDIA_TYPE = 'VIDEO'
CLI_EXPR = "from cycles import bevel_temporal; bevel_temporal.cli()"
EMPTY_OUTPUT = "set an output path or a cache folder"

# Status of the last run in this session, shown in the Bevel panel (never saved).
last_status: str = ""


def _free_bytes(path: str) -> int:
    """Free bytes on the drive holding `path` (its nearest existing folder)."""
    probe = os.path.abspath(path)
    while not os.path.isdir(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return shutil.disk_usage(probe).free


# -- scene facts ----------------------------------------------------------------------------------

def rendered_view_layers(scene) -> list:
    """The view layers an animation render of `scene` renders."""
    if scene.render.use_single_layer:
        layer = bpy.context.view_layer
        if layer is None or scene.view_layers.get(layer.name) != layer:
            layer = scene.view_layers[0]
        return [layer]
    return [layer for layer in scene.view_layers if layer.use]


def rendered_view_count(scene) -> int:
    render = scene.render
    if not render.use_multiview:
        return 1
    if render.views_format == 'STEREO_3D':
        return 2
    return max(1, sum(1 for view in render.views if view.use))


def _cameras(scene) -> list:
    """The scene camera and every camera a timeline marker switches to."""
    cameras = [scene.camera] if scene.camera is not None else []
    for marker in scene.timeline_markers:
        if marker.camera is not None and marker.camera not in cameras:
            cameras.append(marker.camera)
    return cameras


def is_video(scene) -> bool:
    return scene.render.image_settings.media_type == VIDEO_MEDIA_TYPE


def _safe_name(name: str) -> str:
    """A file name part: letters, digits, '-', '.' and '_' stay, anything else becomes '_'."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def run_folder_name(scene) -> str:
    """`<.blend file name without extension>_<scene>` ("untitled" for an unsaved file)."""
    stem = os.path.splitext(os.path.basename(bpy.data.filepath))[0] or "untitled"
    return _safe_name(stem) + "_" + _safe_name(scene.name)


def cache_dir(scene) -> str:
    """Absolute path of the temporal cache folder.

    `bevel_temporal_cache_dir` when set, else `.bevel_temporal/<blend>_<scene>` in the folder of
    the render output. Raises ValueError without an output path, or when the path is relative to an
    unsaved .blend file."""
    custom = scene.cycles.bevel_temporal_cache_dir
    raw = custom or scene.render.filepath
    if not raw:
        raise ValueError(EMPTY_OUTPUT)
    if raw.startswith("//") and not bpy.data.filepath:
        raise ValueError("output path is relative and the .blend file is not saved")
    path = bpy.path.abspath(raw)
    if custom:
        return os.path.abspath(path)
    # The folder of the output: `//render/` is the folder `render`, `//render/shot_` too.
    folder = os.path.abspath(os.path.dirname(path) or ".")
    return os.path.join(folder, CACHE_DIR_NAME, run_folder_name(scene))


def _both(scene) -> bool:
    return scene.cycles.bevel_temporal_mode == 'BOTH'


def halo(scene) -> int:
    """Frames ALL bakes on each side of the requested ones: the radius, in every mode (BV-B3-10)."""
    return scene.cycles.bevel_temporal_radius


def reach(scene) -> int:
    """BV-B3-10: baked frames a replayed frame reads on each side: the radius, twice it in mode
    BOTH (R for the accumulated views it blends, R more for theirs)."""
    radius = scene.cycles.bevel_temporal_radius
    return 2 * radius if _both(scene) else radius


# -- manifests and ownership ----------------------------------------------------------------------

def manifest_paths(cache: str) -> list[str]:
    """The cache's manifests: `manifest.json` (when present) first, then the farm bakes' range
    manifests in name order (as the C++ `bevel_temporal_manifest_files`)."""
    paths = []
    main = os.path.join(cache, MANIFEST_NAME)
    if os.path.isfile(main):
        paths.append(main)
    try:
        names = sorted(os.listdir(cache))
    except OSError:
        names = []
    paths += [os.path.join(cache, name) for name in names if RANGE_MANIFEST_NAME.match(name)]
    return paths


def bake_manifest_path(cache: str, frames: tuple[int, int], farm: bool) -> str:
    """The manifest a bake of `frames` writes: its own range manifest on a farm (one writer per
    file), else `manifest.json`."""
    if farm:
        return os.path.join(cache, f"manifest_{frames[0]}_{frames[1]}.json")
    return os.path.join(cache, MANIFEST_NAME)


def _read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _read_manifest(cache: str) -> dict | None:
    return _read_json(os.path.join(cache, MANIFEST_NAME))


def _is_manifest(manifest) -> bool:
    return isinstance(manifest, dict) and manifest.get(MANIFEST_MARKER) == 1


def _owned_manifest(cache: str) -> dict | None:
    """The cache's `manifest.json` when it is a Bevel temporal cache manifest, else None."""
    manifest = _read_manifest(cache)
    return manifest if _is_manifest(manifest) else None


def _owned_manifests(cache: str) -> list[tuple[str, dict]]:
    """(path, manifest) of every Bevel temporal manifest of the cache."""
    result = []
    for path in manifest_paths(cache):
        manifest = _read_json(path)
        if _is_manifest(manifest):
            result.append((path, manifest))
    return result


def _unfinished(manifest: dict) -> bool:
    """The manifest's run marker is of a run that did not finish (only such a bake resumes)."""
    run = manifest.get("run")
    return isinstance(run, dict) and run.get("finished") is False


def _owner_problem(scene, manifest: dict) -> str:
    """"" when the manifest belongs to this .blend file and scene, else why not (the C++ stages
    compare the same strings)."""
    blend = manifest.get("blend_path", "")
    owner_scene = manifest.get("scene")
    if blend == bpy.data.filepath and owner_scene == scene.name:
        return ""
    return (f"belongs to {blend or 'an unsaved file'}, scene \"{owner_scene or '?'}\", not "
            f"{bpy.data.filepath or 'an unsaved file'}, scene \"{scene.name}\"")


def _foreign_owner(scene, cache: str) -> str:
    """Why the cache is not this file's and scene's ("" when it is, or holds no manifest)."""
    for _path, manifest in _owned_manifests(cache):
        problem = _owner_problem(scene, manifest)
        if problem:
            return (f"the temporal cache in {cache} {problem}; delete it from that file or "
                    "choose another cache folder")
    return ""


def _union_status(cache: str) -> dict:
    """Frame (text) -> status over the cache's manifests, as the replay reads them: complete when
    any manifest says so."""
    status = {}
    for _path, manifest in _owned_manifests(cache):
        frames = manifest.get("frames")
        if not isinstance(frames, dict):
            continue
        for frame, value in frames.items():
            if value == "complete" or frame not in status:
                status[frame] = str(value)
    return status


def _frame_status(manifest: dict | None, frame: int) -> str:
    if not manifest:
        return "not baked"
    return str(manifest.get("frames", {}).get(str(frame), "not baked"))


def check_requirements(scene) -> list[str]:
    """Reasons the scene cannot render with temporal denoising, in a fixed order ([] = OK)."""
    reasons = []
    render = scene.render
    cscene = getattr(scene, "cycles", None)
    if render.engine != 'CYCLES' or cscene is None:
        return ["render engine is not Cycles"]
    if cscene.bevel_mode != 'BEVEL':
        reasons.append("stock mode")
    if not cscene.bevel_temporal:
        reasons.append("temporal denoising is off")
    layers = rendered_view_layers(scene)
    if not layers:
        reasons.append("no view layer to render")
    if not cscene.use_denoising:
        reasons.append("denoising off")
    else:
        off = [layer.name for layer in layers if not layer.cycles.use_denoising]
        if off:
            reasons.append("denoising off (view layer " + ", ".join(off) + ")")
    cameras = _cameras(scene)
    if not cameras:
        reasons.append("no camera")
    elif any(cam.type == 'CAMERA' and cam.data.type == 'PANO' for cam in cameras):
        reasons.append("panoramic camera")
    if scene.frame_step != 1:
        reasons.append("frame step is not 1")
    catcher = [layer.name for layer in layers if layer.cycles.use_pass_shadow_catcher]
    if catcher:
        reasons.append("shadow catcher pass on (view layer " + ", ".join(catcher) + ")")
    if cscene.bevel_temporal_chunk > 0 and is_video(scene):
        reasons.append("video output needs chunk 0 (the whole range is baked first)")
    try:
        cache = cache_dir(scene)
    except ValueError as ex:
        reasons.append(str(ex))
    else:
        # Never overwrite (or later delete) a manifest.json that is not a temporal cache's.
        if os.path.exists(os.path.join(cache, MANIFEST_NAME)) and _owned_manifest(cache) is None:
            reasons.append(f"the cache folder holds a {MANIFEST_NAME} that is not a Bevel "
                           "temporal cache's")
        # Never use, overwrite or delete the cache of another .blend file or scene.
        foreign_owner = _foreign_owner(scene, cache)
        if foreign_owner:
            reasons.append(foreign_owner)
    return reasons


# Extra record bytes per pixel for user passes (half RGBA / RGB / value, float where records keep
# float). A conservative estimate: records are written zip compressed.
_LAYER_PASS_BYTES = {
    "use_pass_mist": 2, "use_pass_normal": 6, "use_pass_position": 12, "use_pass_uv": 6,
    "use_pass_object_index": 4, "use_pass_material_index": 4, "use_pass_diffuse_direct": 6,
    "use_pass_diffuse_indirect": 6, "use_pass_diffuse_color": 6, "use_pass_glossy_direct": 6,
    "use_pass_glossy_indirect": 6, "use_pass_glossy_color": 6, "use_pass_transmission_direct": 6,
    "use_pass_transmission_indirect": 6, "use_pass_transmission_color": 6,
    "use_pass_emit": 6, "use_pass_environment": 6, "use_pass_ambient_occlusion": 6,
    "use_pass_shadow": 6,
}
_CYCLES_LAYER_PASS_BYTES = {
    "use_pass_volume_direct": 6, "use_pass_volume_indirect": 6, "use_pass_shadow_catcher": 8,
    "denoising_store_passes": 0,
}


def _layer_bytes_per_pixel(layer) -> int:
    total = RECORD_BASE_BYTES_PER_PIXEL
    for prop, size in _LAYER_PASS_BYTES.items():
        if getattr(layer, prop, False):
            total += size
    for prop, size in _CYCLES_LAYER_PASS_BYTES.items():
        if getattr(layer.cycles, prop, False):
            total += size
    crypto = sum(1 for prop in ("use_pass_cryptomatte_object", "use_pass_cryptomatte_material",
                                "use_pass_cryptomatte_asset") if getattr(layer, prop, False))
    # Each level pair is one float RGBA channel set.
    total += crypto * ((layer.pass_cryptomatte_depth + 1) // 2) * 16
    total += 8 * len(layer.lightgroups)
    return total


def estimate_record_bytes(scene) -> int:
    """Uncompressed cache bytes of one frame: the records of all rendered view layers and views,
    and the bake's preview frame."""
    render = scene.render
    width = render.resolution_x * render.resolution_percentage // 100
    height = render.resolution_y * render.resolution_percentage // 100
    if render.use_border:
        width = max(1, int(round(width * (render.border_max_x - render.border_min_x))))
        height = max(1, int(round(height * (render.border_max_y - render.border_min_y))))
    per_pixel = sum(_layer_bytes_per_pixel(layer) for layer in rendered_view_layers(scene))
    per_pixel += PREVIEW_BYTES_PER_PIXEL
    return int(width) * int(height) * per_pixel * rendered_view_count(scene)


def _gb(n: int) -> str:
    return f"{n / 1024 ** 3:.2f} GB"


# BEVEL: BV-B5-7 begin
OVERLAP_DIR_NAME = "_overlap"
# A finished frame the overlap worker keeps: the blend (RGB) and, in BOTH, the DENOISED-mode passes
# (Combined, plus the Shadow Catcher passes with a shadow catcher in the scene). The C++ disk guard
# checks each spill again (free space >= its size + 2 GB), so this estimate is approximate.
OVERLAP_BYTES_PER_PIXEL = 7 * 4
OVERLAP_SHADOW_CATCHER_BYTES_PER_PIXEL = 2 * 4 * 4
# Test hook: the worker's memory budget in KiB (0: the default 4 GB).
overlap_test_budget_kib = 0
# The worker's status after the last run with the switch on.
last_overlap_status: dict | None = None


# The worker holds about 9 GB more system memory (4K BOTH): under 48 GB installed the switch acts
# as off. The OS reports less than is installed (Linux leaves out kernel and firmware reservations,
# a 48 GB machine reads 46.8-47.4 GiB; Windows leaves out hardware-reserved memory), so the test
# is against 44 GiB, which every 48 GB machine clears and no 32, 36 or 40 GB machine reaches.
OVERLAP_MIN_SYSTEM_MEMORY_GB = 48
OVERLAP_MIN_SYSTEM_MEMORY_BYTES = 44 * 1024 ** 3
# Test hook: fakes the system memory figure, in GB (inherited by child processes). Values that
# are not a number >= 0 are ignored with a warning; 0 fakes an unknown figure.
OVERLAP_TEST_MEMORY_ENV = "BEVEL_TEST_SYSTEM_MEMORY_GB"
# Why the last run with the switch on did not arm the worker ("" when it did, or was not asked to).
last_overlap_skip = ""
_memory_env_warned = ""


def system_memory_bytes() -> int:
    """Total physical system memory the OS reports, in bytes (Cycles' `system_physical_ram()`); 0
    when unknown."""
    global _memory_env_warned
    fake = os.environ.get(OVERLAP_TEST_MEMORY_ENV, "").strip()
    if fake:
        try:
            gb = float(fake)
            if not (gb >= 0.0 and math.isfinite(gb)):
                raise ValueError(fake)
            return int(gb * 1024 ** 3)
        except ValueError:
            if _memory_env_warned != fake:
                _memory_env_warned = fake
                print(f"Bevel temporal: warning: ignoring {OVERLAP_TEST_MEMORY_ENV}={fake!r} "
                      "(not a number of GB)")
    import _cycles
    return int(_cycles.bevel_system_memory())


def system_memory_gb() -> int:
    """`system_memory_bytes` in whole GB (GiB, rounded) for display; 0 when unknown."""
    return int(round(system_memory_bytes() / 1024 ** 3))


def system_memory_text() -> str:
    gb = system_memory_gb()
    return f"{gb} GB" if gb > 0 else "unknown"


def overlap_memory_skip() -> str:
    """The reason the overlap worker is not armed on this machine, or "" when it may be."""
    total = system_memory_bytes()
    if total >= OVERLAP_MIN_SYSTEM_MEMORY_BYTES:
        return ""
    if total <= 0:
        return "Blend During the Bake skipped: system memory unknown"
    # One decimal: the guard is on the reported bytes, so a rounded figure could read 44 or 48.
    return (f"Blend During the Bake skipped: {total / 1024 ** 3:.1f} GB system memory "
            f"(< {OVERLAP_MIN_SYSTEM_MEMORY_GB} GB installed)")


def _overlap_on(scene, stage: str, chunk: int, farm: bool) -> bool:
    return (stage == "ALL" and chunk <= 0 and not farm
            and getattr(scene.cycles, "bevel_temporal_overlap", False))


def estimate_overlap_bytes(scene, frames: int) -> int:
    """Worst case of the overlap worker's spill files: every output frame spilled."""
    render = scene.render
    width = render.resolution_x * render.resolution_percentage // 100
    height = render.resolution_y * render.resolution_percentage // 100
    per_pixel = OVERLAP_BYTES_PER_PIXEL
    if any(getattr(ob, "is_shadow_catcher", False) for ob in scene.objects):
        per_pixel += OVERLAP_SHADOW_CATCHER_BYTES_PER_PIXEL
    per_frame = (int(width) * int(height) * per_pixel *
                 len(rendered_view_layers(scene)) * rendered_view_count(scene))
    return per_frame * frames


def _overlap_text(status: dict) -> str:
    return (f"{status.get('done', 0)} frames blended during the bake, {status.get('taken', 0)} "
            f"used, {status.get('spilled', 0)} spilled"
            + (f", paused at frame {status['paused_at']}" if status.get('paused_at') else "")
            + (f", stopped: {status['error']}" if status.get('error') else ""))
# BEVEL: BV-B5-7 end


def _disk_refusal(scene, cache: str, frames_held: int, extra: int = 0) -> str:
    per_frame = estimate_record_bytes(scene)
    need = per_frame * frames_held + DISK_RESERVE_BYTES + extra
    free = _free_bytes(cache)
    if free >= need:
        return ""
    held = f"{per_frame / 1024 ** 2:.1f} MB x {frames_held} frames"
    if extra:  # BEVEL: BV-B5-7
        held += f" + {_gb(extra)} for frames blended during the bake"
    return (f"not enough free disk space for the temporal cache in {cache}: needs {_gb(need)} "
            f"({held} + {_gb(DISK_RESERVE_BYTES)} reserve), {_gb(free)} free")


# -- stages ---------------------------------------------------------------------------------------

class TemporalError(Exception):
    pass


class RenderRequest(NamedTuple):
    """One animation render a temporal stage needs: frames `frame_start`..`frame_end` of
    `scene`, with the process stage already set."""
    scene: object
    frame_start: int
    frame_end: int


def _set_stage(stage: str, manifest: str, farm: bool, run_id: str = "") -> None:
    import _cycles
    _cycles.bevel_temporal_stage(stage, manifest, bool(farm), run_id)


def _owned_records(cache: str, manifest: dict, listed_only: bool = False) -> dict[str, int]:
    """File name -> frame of every record the manifest's cache can hold: its (layer, view) pairs
    over its frame range and every frame it lists (`listed_only`: the frames it lists only; a
    farm range manifest's range is the scene's, so other nodes' frames are in it)."""
    import _cycles
    frames = set()
    if not listed_only:
        try:
            frames.update(range(int(manifest["frame_start"]), int(manifest["frame_end"]) + 1))
        except (KeyError, TypeError, ValueError):
            pass
    for key in manifest.get("frames", {}):
        try:
            frames.add(int(key))
        except ValueError:
            pass
    owned = {}
    for pair in _record_pairs(manifest):
        for frame in frames:
            path = _cycles.bevel_temporal_record_path(cache, pair[0], pair[1], frame)
            owned[os.path.basename(path)] = frame
    return owned


def _record_pairs(manifest: dict) -> list[tuple[str, str]]:
    """The manifest's (view layer, view) pairs."""
    return [(pair[0], pair[1]) for pair in manifest.get("records", [])
            if isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)]


def _delete_owned_records(cache: str, manifest: dict, last_frame: int | None = None,
                          listed_only: bool = False) -> None:
    """Deletes the records the manifest owns (of frames <= `last_frame` when given; of the frames
    it lists only with `listed_only`) and their temporary files."""
    owned = _owned_records(cache, manifest, listed_only)
    stems = {name[:-len(".exr")]: frame for name, frame in owned.items()}
    for name in os.listdir(cache):
        frame = owned.get(name)
        if frame is None and name.endswith(".tmp.exr"):
            stem, _, middle = name[:-len(".tmp.exr")].rpartition(".")
            if middle and "." not in middle:
                frame = stems.get(stem)
        if frame is not None and (last_frame is None or frame <= last_frame):
            _remove(os.path.join(cache, name))


# Set first when restoring: changing them resets or limits the other settings.
_FIRST_PROPS = ("media_type", "file_format", "format", "codec")


def settings_snapshot(struct, depth: int = 3) -> list:
    """Writable values of an RNA struct and of its nested structs (colour management, stereo,
    curves...), not of the data-blocks it points to: [(name, value | nested snapshot)], the
    format-defining properties first."""
    plain, nested = [], []
    for prop in struct.bl_rna.properties:
        name = prop.identifier
        if name == "rna_type" or prop.type == 'COLLECTION':
            continue
        if prop.type == 'POINTER':
            sub = getattr(struct, name, None)
            if depth > 0 and sub is not None and not isinstance(sub, bpy.types.ID):
                nested.append((name, settings_snapshot(sub, depth - 1)))
            continue
        if prop.is_readonly:
            continue
        value = getattr(struct, name)
        if not isinstance(value, (bool, int, float, str, set)):
            value = tuple(value)
        plain.append((name, value))
    plain.sort(key=lambda item: (item[0] not in _FIRST_PROPS,
                                 _FIRST_PROPS.index(item[0]) if item[0] in _FIRST_PROPS else 0))
    return plain + nested


def settings_restore(struct, values) -> None:
    """Restores a `settings_snapshot`."""
    for name, value in values:
        try:
            if isinstance(value, list):
                settings_restore(getattr(struct, name), value)
                continue
            current = getattr(struct, name)
            if isinstance(value, tuple):
                current = tuple(current)
            if current != value:
                setattr(struct, name, value)
        except (AttributeError, TypeError, ValueError):
            pass


class _BakeOutput:
    """During the bake the frames go to `<cache>/_preview/` as 8-bit PNG, without compositor or
    sequencer, overwriting earlier previews; everything is restored afterwards."""

    RENDER_PROPS = ("filepath", "use_compositing", "use_sequencer", "use_overwrite",
                    "use_placeholder", "use_file_extension")

    def __init__(self, scene, cache: str):
        self.scene = scene
        self.cache = cache

    def __enter__(self):
        render = self.scene.render
        self.render_values = [(name, getattr(render, name)) for name in self.RENDER_PROPS]
        # The whole output format, its colour management included, and the video settings.
        self.image_values = settings_snapshot(render.image_settings)
        self.ffmpeg_values = settings_snapshot(render.ffmpeg)
        self.apply()
        _active_outputs.append(self)
        return self

    def apply(self) -> None:
        """The bake's output settings (again after a save put the user's back)."""
        render = self.scene.render
        img = render.image_settings
        render.filepath = os.path.join(self.cache, PREVIEW_DIR_NAME, "")
        render.use_compositing = False
        render.use_sequencer = False
        render.use_overwrite = True
        render.use_placeholder = False
        render.use_file_extension = True
        img.media_type = 'IMAGE'
        img.file_format = 'PNG'
        img.color_mode = 'RGBA'
        img.color_depth = '8'

    def restore(self) -> None:
        """The user's output settings."""
        render = self.scene.render
        settings_restore(render.image_settings, self.image_values)
        settings_restore(render.ffmpeg, self.ffmpeg_values)
        settings_restore(render, self.render_values)

    def __exit__(self, *exc):
        if self in _active_outputs:
            _active_outputs.remove(self)
        try:
            self.restore()
        except ReferenceError:
            # The scene is gone (a file was loaded): nothing to restore.
            pass
        return False


# BV-B3-7: the bake outputs in effect (innermost last), whose scene renders into a cache: a save
# during a button run writes the user's settings instead (`_on_save_pre`).
_active_outputs: list[_BakeOutput] = []


def _render_animation(scene, frame_start: int, frame_end: int):
    """Generator: one animation render of the frames, made by the driver of the run (synchronous
    or a render job), which throws the render's failure back in here."""
    yield RenderRequest(scene, frame_start, frame_end)


def _runs(frames) -> list[tuple[int, int]]:
    """Sorted frames as contiguous (first, last) runs."""
    runs = []
    for f in sorted(set(frames)):
        if runs and f == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], f)
        else:
            runs.append((f, f))
    return runs


def _blend_mtime() -> int | None:
    """Date (whole seconds) of the saved .blend file, None when there is none."""
    if not bpy.data.filepath:
        return None
    try:
        return int(os.stat(bpy.data.filepath).st_mtime)
    except OSError:
        return None


def _same_path(a: str, b: str) -> bool:
    return bool(a) and bool(b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(
        os.path.abspath(b))


class _RunState:
    """BV-B3-7: one temporal run: its id (the run marker the bake writes into the manifests), the
    bake manifests it wrote (set finished once the whole run succeeded), and the dates the .blend
    file had during the run (at the start, and after each save made during it): a save during a
    button run is not a scene change for this run."""

    def __init__(self):
        self.id = uuid.uuid4().hex
        self.blend = bpy.data.filepath
        self.manifests: list[str] = []
        self.mtimes: set[int] = set()
        mtime = _blend_mtime()
        if mtime is not None:
            self.mtimes.add(mtime)

    def note_save(self, filepath: str) -> None:
        """A save during the run: the date it gave the run's .blend file is the run's own."""
        if _same_path(filepath, self.blend) and _same_path(bpy.data.filepath, self.blend):
            mtime = _blend_mtime()
            if mtime is not None:
                self.mtimes.add(mtime)

    def own_dates(self, baked_mtime, mtime) -> bool:
        """Both dates are the .blend file's during this run (no save from outside it)."""
        return baked_mtime in self.mtimes and mtime in self.mtimes


# BV-B3-7: runs in progress (a save during one is not a scene change for it).
_active_runs: list[_RunState] = []


def _bake_frames(scene, manifest: str, frames, farm: bool, run_id: str = ""):
    """Generator: renders `frames` with the bake stage set, one animation render per contiguous
    run; the bake writes `run_id` into the manifest as its run marker."""
    for start, end in _runs(frames):
        _set_stage("BAKE", manifest, farm, run_id)
        try:
            yield from _render_animation(scene, start, end)
        finally:
            _set_stage("NONE", "", False)


def _blend_unchanged_since(manifest: dict, run: _RunState | None = None) -> bool:
    """The .blend file is saved, has no unsaved changes and is the file (by date) the manifest's
    records were baked from (or has a date a save during `run` gave it)."""
    if not bpy.data.filepath or bpy.data.is_dirty:
        return False
    mtime = _blend_mtime()
    if mtime is None:
        return False
    baked = manifest.get("blend_mtime")
    return baked == mtime or (run is not None and run.own_dates(baked, mtime))


def _reset_finished(scene, cache: str, manifest_path: str) -> None:
    """A bake never resumes a finished run (nor one without a run marker): the records the
    manifest lists and the manifest are deleted, and every frame is baked again. Only an owned
    manifest of this file and scene is touched (and only the records it lists)."""
    manifest = _read_json(manifest_path)
    if not _is_manifest(manifest) or _owner_problem(scene, manifest) or _unfinished(manifest):
        return
    print("Bevel temporal: the cache's last bake finished: every frame is baked again")
    _delete_owned_records(cache, manifest, listed_only=True)
    _remove(manifest_path)


def _resumable(scene, cache: str, manifest_path: str, frame_start: int, frame_end: int,
               run: _RunState | None = None) -> set:
    """Frames of the range a resumed bake may keep: the manifest (of this file and scene, of a run
    that did not finish, baked from the saved file as it is now) calls them complete and every
    record it lists is on disk. Their headers are checked once a frame of this run is written
    (`_stale`)."""
    manifest = _read_json(manifest_path)
    if not _is_manifest(manifest) or _owner_problem(scene, manifest) or not _unfinished(manifest):
        return set()
    frames = manifest.get("frames")
    pairs = _record_pairs(manifest)
    if not isinstance(frames, dict) or not pairs:
        return set()
    complete = [f for f in range(frame_start, frame_end + 1) if frames.get(str(f)) == "complete"]
    if not complete:
        return set()
    if not _blend_unchanged_since(manifest, run):
        print("Bevel temporal: the .blend file is not saved, has unsaved changes or changed since "
              "the bake: every frame is baked again")
        return set()
    import _cycles
    return {f for f in complete
            if all(os.path.exists(_cycles.bevel_temporal_record_path(cache, layer, view, f))
                   for layer, view in pairs)}


def _record_hashes(cache: str, manifest_path: str, frames, hashes: dict) -> None:
    """Adds to `hashes` the record hash of each (layer, view) of the manifest from the first of
    `frames` (written by this run) whose record of it is complete."""
    import _cycles
    manifest = _read_json(manifest_path)
    if not _is_manifest(manifest):
        return
    for layer, view in _record_pairs(manifest):
        if (layer, view) in hashes:
            continue
        for f in sorted(frames):
            info = _cycles.bevel_temporal_record_info(
                _cycles.bevel_temporal_record_path(cache, layer, view, f))
            if info and info["complete"] and info["frame"] == f and info["samples"] > 0:
                hashes[(layer, view)] = info["settings_hash"]
                break


def _stale(cache: str, manifest_path: str, kept: set, hashes: dict) -> set:
    """Kept frames that must be baked after all: the manifest no longer calls them complete (a
    bake of other settings reset it), or a record of theirs is missing, incomplete or of another
    hash than this run's (`BevelTemporalCache::missing`)."""
    import _cycles
    manifest = _read_json(manifest_path) or {}
    frames = manifest.get("frames") if isinstance(manifest.get("frames"), dict) else {}
    stale = {f for f in kept if frames.get(str(f)) != "complete"}
    first, last = min(kept), max(kept)
    for (layer, view), settings_hash in hashes.items():
        missing = _cycles.bevel_temporal_cache_missing(cache, layer, view, settings_hash, first,
                                                       last)
        stale.update(f for f in missing if f in kept)
    return stale


def _bake(scene, cache: str, frame_start: int, frame_end: int, farm: bool,
          hashes: dict | None = None, run: _RunState | None = None):
    """Generator: bakes the frames. An unfinished run's records that are complete and of the
    current settings are kept (only the others are rendered; with nothing missing, one frame
    checks the settings); a finished run's are deleted and every frame is baked. `hashes`: the
    record hash of each (layer, view) written by this run so far, shared by the chunks of a run (a
    checked run needs no extra frame). `run`: its id is the run marker of the manifest."""
    os.makedirs(cache, exist_ok=True)
    manifest = bake_manifest_path(cache, (frame_start, frame_end), farm)
    if hashes is None:
        hashes = {}
    run_id = ""
    if run is not None:
        run_id = run.id
        if manifest not in run.manifests:
            run.manifests.append(manifest)
    _reset_finished(scene, cache, manifest)
    kept = _resumable(scene, cache, manifest, frame_start, frame_end, run)
    todo = [f for f in range(frame_start, frame_end + 1) if f not in kept]
    if kept and not todo and not hashes:
        todo = [frame_start]
        kept.discard(frame_start)
    if kept:
        print(f"Bevel temporal: resuming the bake, {len(kept)} frames kept")
    with _BakeOutput(scene, cache):
        yield from _bake_frames(scene, manifest, todo, farm, run_id)
        _record_hashes(cache, manifest, todo, hashes)
        if kept and hashes:
            again = _stale(cache, manifest, kept, hashes)
            yield from _bake_frames(scene, manifest, again, farm, run_id)
    status = _read_json(manifest)
    failed = [f for f in range(frame_start, frame_end + 1)
              if _frame_status(status, f) != "complete"]
    if failed:
        raise TemporalError("frames not baked: " + ", ".join(
            f"{f} ({_frame_status(status, f)})" for f in failed))


def _scene_changed(cache: str, run: _RunState | None = None) -> bool:
    """The saved .blend changed since the bake (its file is newer; a save during `run` does not
    count)."""
    manifest = _read_manifest(cache)
    if manifest is None:
        manifests = _owned_manifests(cache)
        manifest = manifests[0][1] if manifests else None
    blend = bpy.data.filepath
    if not manifest or not blend or not manifest.get("blend_path"):
        return False
    if os.path.normcase(os.path.abspath(manifest["blend_path"])) != os.path.normcase(
            os.path.abspath(blend)):
        return False
    try:
        mtime = int(os.stat(blend).st_mtime)
    except OSError:
        return False
    baked = int(manifest.get("blend_mtime", mtime))
    if run is not None and run.own_dates(baked, mtime):
        return False
    return mtime != baked


def _replay(scene, cache: str, frame_start: int, frame_end: int, farm: bool,
            run: _RunState | None = None):
    """Generator: replays the frames into the user's output (in mode BOTH as one fused replay,
    BV-B3-10). The C++ replay reads the union of the cache's manifests from the folder of the
    manifest path."""
    manifest = os.path.join(cache, MANIFEST_NAME)
    if not _owned_manifests(cache):
        raise TemporalError(f"no temporal cache at {cache} — bake first")
    if _scene_changed(cache, run):
        raise TemporalError("scene changed since bake — bake again")
    _set_stage("REPLAY", manifest, farm)
    try:
        yield from _render_animation(scene, frame_start, frame_end)
    finally:
        _set_stage("NONE", "", False)


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _delete_records_upto(cache: str, last_frame: int) -> None:
    """Deletes the records of frames <= `last_frame` (no later replay needs them)."""
    for _path, manifest in _owned_manifests(cache):
        _delete_owned_records(cache, manifest, last_frame)


def _delete_overlap(cache: str) -> None:
    """BEVEL: BV-B5-7 -- deletes the overlap worker's spill folder."""
    folder = os.path.join(cache, OVERLAP_DIR_NAME)
    if os.path.isdir(folder):
        shutil.rmtree(folder, ignore_errors=True)


def _delete_previews(cache: str) -> None:
    """Deletes the bake's preview frames (and their folder once empty)."""
    preview = os.path.join(cache, PREVIEW_DIR_NAME)
    if not os.path.isdir(preview):
        return
    for name in os.listdir(preview):
        if PREVIEW_NAME.match(name):
            _remove(os.path.join(preview, name))
    try:
        os.rmdir(preview)
    except OSError:
        pass


def _delete_manifest_temporaries(folder: str) -> None:
    """Deletes the temporary files of manifest writes a crash left (`<manifest>.<random>.tmp`);
    called only on a folder that holds an owned manifest."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        if MANIFEST_TMP_NAME.match(name):
            _remove(os.path.join(folder, name))


def delete_cache(cache: str) -> tuple[bool, str]:
    """Deletes what the cache owns: its manifests, the records they list (and the temporary files
    of both) and the preview frames; the folder itself only if it is then empty (and the
    `.bevel_temporal` folder holding it, once empty too). Nothing else in the folder is touched,
    and nothing at all without a Bevel temporal manifest. Returns (deleted, why not)."""
    if not os.path.isdir(cache):
        return False, f"no temporal cache in {cache}"
    manifests = _owned_manifests(cache)
    if not manifests:
        return False, (f"{cache} has no Bevel temporal {MANIFEST_NAME}, so it is not a temporal "
                       "cache; nothing deleted")
    for _path, manifest in manifests:
        _delete_owned_records(cache, manifest)
    _delete_previews(cache)
    _delete_overlap(cache)  # BEVEL: BV-B5-7
    for path, _manifest in manifests:
        _remove(path)
    _delete_manifest_temporaries(cache)
    try:
        os.rmdir(cache)
    except OSError:
        pass
    parent = os.path.dirname(cache)
    if os.path.basename(parent) == CACHE_DIR_NAME:
        try:
            os.rmdir(parent)
        except OSError:
            pass
    return True, ""


def resume_command(frames: tuple[int, int], stage: str, farm: bool) -> str:
    blend = bpy.data.filepath or "scene.blend"
    line = (f'blender -b "{blend}" --python-expr "{CLI_EXPR}" -- --frames {frames[0]} {frames[1]} '
            f'--stage {stage}')
    return line + (" --farm" if farm else "")


def _status_text(result: dict) -> str:
    frames = result["frames"]
    span = f"{frames[0]}-{frames[1]}"
    if result["status"] == 'FINISHED':
        # BEVEL: BV-B5-7 -- and why Blend During the Bake did not run.
        skipped = result.get("overlap_skipped")
        return f"{result['stage']} {span} finished" + (f" ({skipped})" if skipped else "")
    if result["status"] == 'REFUSED':
        return "Refused: " + "; ".join(result["reasons"])
    return f"{result['stage']} {span} failed: {result['error']}"


def _finish_manifests(run: _RunState) -> None:
    """BV-B3-7: the whole operation succeeded: the bake manifests of the run are marked finished
    (a later bake bakes every frame again instead of resuming)."""
    import _cycles
    for path in run.manifests:
        if os.path.isfile(path) and not _cycles.bevel_temporal_manifest_finish(path, run.id):
            print(f"Bevel temporal: could not mark {path} finished; the next bake resumes it")


def temporal_run(scene, *, frames=None, stage="ALL", farm=False):
    """Generator of a temporal run: yields a `RenderRequest` for each animation render it needs
    and returns the result dict of `render_temporal_animation`. Its driver renders each request
    and sends None back, or throws the render's failure (`TemporalError` or `RuntimeError`) in."""
    run = _RunState()
    _active_runs.append(run)
    try:
        return (yield from _temporal_run(scene, run, frames=frames, stage=stage, farm=farm))
    finally:
        if run in _active_runs:
            _active_runs.remove(run)


def _temporal_run(scene, run: _RunState, *, frames=None, stage="ALL", farm=False):
    global last_overlap_skip  # BEVEL: BV-B5-7
    last_overlap_skip = ""
    stage = stage.upper()
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    if frames is None:
        frames = (scene.frame_start, scene.frame_end)
    frames = (int(frames[0]), int(frames[1]))
    result = {"status": 'FINISHED', "stage": stage, "frames": frames, "cache": "", "reasons": [],
              "error": "", "baked": None, "replayed": [], "cache_deleted": False, "resume": ""}

    def finish(status: str) -> dict:
        global last_status
        result["status"] = status
        last_status = _status_text(result)
        print("Bevel temporal: " + last_status)
        return result

    if stage == "CLEAN":
        try:
            result["cache"] = cache_dir(scene)
        except ValueError as ex:
            result["reasons"] = [str(ex)]
            return finish('REFUSED')
        if not os.path.isdir(result["cache"]):
            return finish('FINISHED')
        foreign_owner = _foreign_owner(scene, result["cache"])
        if foreign_owner:
            result["reasons"] = [foreign_owner]
            return finish('REFUSED')
        result["cache_deleted"], why = delete_cache(result["cache"])
        if not result["cache_deleted"]:
            result["reasons"] = [why]
            return finish('REFUSED')
        return finish('FINISHED')

    reasons = check_requirements(scene)
    if frames[0] > frames[1] or frames[0] < scene.frame_start or frames[1] > scene.frame_end:
        reasons.append(f"frames {frames[0]}-{frames[1]} are not inside the scene range "
                       f"{scene.frame_start}-{scene.frame_end}")
    if reasons:
        result["reasons"] = reasons
        return finish('REFUSED')

    cache = cache_dir(scene)
    result["cache"] = cache
    # BEVEL: BV-B3-10 -- ALL bakes R around the frames in every mode; a replayed frame reads baked
    # frames up to `ready` around it (2R in mode BOTH).
    margin = halo(scene)
    ready = reach(scene)
    chunk = scene.cycles.bevel_temporal_chunk if stage == "ALL" else 0
    if stage == "ALL":
        bake_range = (max(scene.frame_start, frames[0] - margin),
                      min(scene.frame_end, frames[1] + margin))
    else:
        bake_range = frames
    # BEVEL: BV-B5-7 -- the one place that decides whether this run arms the overlap worker: the
    # switch on, a whole-range run (not farm or chunked) and 48 GB of system memory or more.
    overlap = _overlap_on(scene, stage, chunk, farm)
    if overlap:
        last_overlap_skip = overlap_memory_skip()
        if last_overlap_skip:
            overlap = False
            result["overlap_skipped"] = last_overlap_skip
            print("Bevel temporal: " + last_overlap_skip)
    # Chunks delete what no later frame needs, unless the cache is kept or the run is a farm's.
    delete_old = stage == "ALL" and not (farm or scene.cycles.bevel_temporal_keep_cache)
    if stage in {"ALL", "BAKE"}:
        chunked = chunk > 0 and delete_old
        total = bake_range[1] - bake_range[0] + 1
        # Chunks keep the frames from `ready` before the next replayed frame to `ready` after it.
        held = min(total, chunk + 2 * ready + 1) if chunked else total
        # BEVEL: BV-B5-7: plus the overlap worker's spill files, at worst every output frame.
        spill = estimate_overlap_bytes(scene, frames[1] - frames[0] + 1) if overlap else 0
        refusal = _disk_refusal(scene, cache, held, spill)
        if refusal:
            result["reasons"] = [refusal]
            return finish('REFUSED')

    failed_stage = stage
    # The first frame not yet replayed (chunks: where a failed run resumes).
    next_frame = frames[0]
    try:
        if stage == "BAKE":
            yield from _bake(scene, cache, *frames, farm, run=run)
            result["baked"] = list(frames)
        elif stage == "REPLAY":
            yield from _replay(scene, cache, *frames, farm, run=run)
            result["replayed"].append(frames)
        elif chunk <= 0:
            failed_stage = "ALL"
            # BEVEL: BV-B5-7 -- the replay's computation runs during the bake (whole-range runs
            # only, never farm or chunked; `overlap` is decided above).
            if overlap:
                import _cycles
                _cycles.bevel_temporal_overlap_arm(frames[0], frames[1], bake_range[0],
                                                   bake_range[1], overlap_test_budget_kib)
            try:
                yield from _bake(scene, cache, *bake_range, farm, run=run)
                result["baked"] = list(bake_range)
                if overlap:
                    _cycles.bevel_temporal_overlap_bake_finished()
                failed_stage = "REPLAY"
                yield from _replay(scene, cache, *frames, farm, run=run)
                result["replayed"].append(frames)
            finally:
                if overlap:
                    import _cycles
                    global last_overlap_status
                    last_overlap_status = dict(_cycles.bevel_temporal_overlap_status())
                    print("Bevel temporal: overlap " + _overlap_text(last_overlap_status))
                    # Results, spill files and the worker go, success or not (Esc, failure).
                    _cycles.bevel_temporal_overlap_discard()
        else:
            failed_stage = "ALL"
            # The record hashes this run has written: a chunk of kept records needs no frame to
            # check the settings once an earlier chunk has written one.
            hashes = {}
            for start in range(bake_range[0], bake_range[1] + 1, chunk):
                end = min(start + chunk - 1, bake_range[1])
                yield from _bake(scene, cache, start, end, farm, hashes, run)
                result["baked"] = [bake_range[0], end]
                if delete_old:
                    _delete_previews(cache)
                # Frames whose frames around them (within the scene range) are all baked.
                upto = frames[1] if end >= bake_range[1] else min(frames[1], end - ready)
                if upto >= next_frame:
                    failed_stage = "REPLAY"
                    yield from _replay(scene, cache, next_frame, upto, farm, run)
                    result["replayed"].append((next_frame, upto))
                    failed_stage = "ALL"
                    next_frame = upto + 1
                    if delete_old:
                        # The next frame reads baked frames from upto + 1 - `ready` (in BOTH: its
                        # accumulated views from upto + 1 - R read them from upto + 1 - 2R).
                        _delete_records_upto(cache, upto - ready)
    except (TemporalError, RuntimeError) as ex:
        result["error"] = str(ex).strip()
        if run.blend != bpy.data.filepath:
            result["error"] += " (the .blend file was saved under another name during the run)"
        resume_frames = frames
        if failed_stage == "REPLAY" and result["replayed"]:
            resume_frames = (result["replayed"][-1][1] + 1, frames[1])
        if chunk > 0:
            # A chunked run resumes from the first frame it did not replay: the records the
            # frames around it need are kept or baked again, the rest of the bake resumes.
            failed_stage = "ALL"
            resume_frames = (next_frame, frames[1])
        result["resume"] = resume_command(resume_frames, failed_stage, farm)
        print("Bevel temporal: the cache is kept in " + cache)
        print("Bevel temporal: resume with: " + result["resume"])
        return finish('FAILED')

    if stage in {"ALL", "BAKE"}:
        _finish_manifests(run)
    if delete_old:
        result["cache_deleted"], why = delete_cache(cache)
        if why:
            print("Bevel temporal: " + why)
    return finish('FINISHED')


def _render_sync(request: RenderRequest) -> None:
    """Renders a request with the exec form of the render operator (blocking)."""
    result = bpy.ops.render.render(animation=True, frame_start=request.frame_start,
                                   frame_end=request.frame_end, scene=request.scene.name)
    if 'FINISHED' not in result:
        raise TemporalError("render cancelled")


def drive(run, render=_render_sync) -> dict:
    """Runs a `temporal_run` generator to its end, rendering each request with `render` (which
    raises `TemporalError` or `RuntimeError` on failure; the failure goes back into the run)."""
    try:
        request = next(run)
        while True:
            try:
                render(request)
            except (TemporalError, RuntimeError) as ex:
                request = run.throw(ex)
            else:
                request = run.send(None)
    except StopIteration as stop:
        return stop.value


def render_temporal_animation(scene, *, frames=None, stage="ALL", farm=False) -> dict:
    """Runs a temporal stage over `frames` (start, end), default the scene range, rendering
    synchronously.

    Returns {"status": 'FINISHED' | 'REFUSED' | 'FAILED', "stage", "frames", "cache", "reasons",
    "error", "baked": [start, end] or None, "replayed": list of (start, end), "cache_deleted",
    "resume"}. `farm=True` never deletes anything and a replay needs every frame around each of its
    frames baked."""
    return drive(temporal_run(scene, frames=frames, stage=stage, farm=farm))


# -- render jobs (the button) ---------------------------------------------------------------------

JOB_CANCELLED = "render cancelled"


class TemporalJob:
    """Runs a `temporal_run` as render jobs, one at a time: `start` launches the first request,
    the render_complete / render_cancel handlers (`on_render_complete`, `on_render_cancel`) note
    how the running job ended, and `poll` (from a timer) moves the run on once the job is over:
    the next request is launched, or the failure goes into the run, which restores the stage and
    the output settings and keeps the cache. `done` and `result` once the run has returned.

    `launch(request) -> bool` starts a render job (False: it did not start); `job_running() ->
    bool` tells whether one is still running. Both are passed in, so the state machine runs
    without a window (tests simulate the handlers)."""

    def __init__(self, run, launch, job_running):
        self.run = run
        self.launch = launch
        self.job_running = job_running
        self.request: RenderRequest | None = None
        self.outcome: str | None = None
        self.result: dict | None = None
        self.done = False

    def start(self) -> None:
        self._step(lambda: next(self.run))

    def on_render_complete(self, *_args) -> None:
        if self.request is not None:
            self.outcome = 'COMPLETE'

    def on_render_cancel(self, *_args) -> None:
        if self.request is not None:
            self.outcome = 'CANCEL'

    def poll(self) -> None:
        """Moves the run on when the running job is over."""
        if self.done or self.request is None or self.job_running():
            return
        # A job that ends without either handler (it never started) counts as cancelled.
        outcome = self.outcome or 'CANCEL'
        self.request = None
        self.outcome = None
        if outcome == 'COMPLETE':
            self._step(lambda: self.run.send(None))
        else:
            self._step(lambda: self.run.throw(TemporalError(JOB_CANCELLED)))

    def _step(self, advance) -> None:
        while True:
            try:
                request = advance()
            except StopIteration as stop:
                self.result = stop.value
                self.done = True
                return
            self.request = request
            self.outcome = None
            try:
                started = self.launch(request)
                error = None if started else TemporalError("the render job did not start")
            except (TemporalError, RuntimeError) as ex:
                error = ex
            if error is None:
                return
            self.request = None
            advance = (lambda ex=error: self.run.throw(ex))


def _launch_render_job(request: RenderRequest) -> bool:
    """Starts the render of a request as a render job (render window, progress, Esc cancels)."""
    result = bpy.ops.render.render('INVOKE_DEFAULT', animation=True,
                                   frame_start=request.frame_start, frame_end=request.frame_end,
                                   scene=request.scene.name)
    return 'RUNNING_MODAL' in result


def _render_job_running() -> bool:
    return bpy.app.is_job_running('RENDER')


# -- saving and loading during a button run (BV-B3-7) ---------------------------------------------

# Longest wait of a save for the render job to be inside the engine (it is there for all but the
# moments between two frames).
SAVE_WAIT_SECONDS = 10.0
# Longest wait of the engine for a save to end (a save always ends; this only keeps a render from
# hanging on a bug).
ENGINE_WAIT_SECONDS = 300.0


class _SaveGate:
    """Keeps a save during a button run away from the render job's reads of the output settings.

    The render job reads the scene's output settings (path, format, compositor and sequencer,
    overwrite and placeholder) outside the engine: before each frame and when it writes it. A save
    restores the user's settings (`save_pre`) and puts the bake's back (`save_post`); the job must
    not read them in between. So the save waits until the job is inside the engine's render (or
    no render job runs), and the engine does not return while the save runs. Off (`active`
    False, one attribute read per render) outside button runs."""

    def __init__(self):
        self.active = False
        self._cond = threading.Condition()
        self._in_engine = 0
        self._saving = False

    def engine_enter(self, final_render: bool = True) -> bool:
        """The engine starts rendering (job thread). Returns whether it counted."""
        if not (self.active and final_render):
            return False
        with self._cond:
            self._in_engine += 1
            self._cond.notify_all()
        return True

    def engine_leave(self, entered: bool) -> None:
        """The engine is done (job thread): waits while a save runs."""
        if not entered:
            return
        with self._cond:
            deadline = time.monotonic() + ENGINE_WAIT_SECONDS
            while self._saving and time.monotonic() < deadline:
                self._cond.wait(deadline - time.monotonic())
            self._in_engine -= 1

    def begin_save(self, job_running) -> None:
        """A save starts (main thread): waits until the render job is in the engine, or none
        runs."""
        with self._cond:
            deadline = time.monotonic() + SAVE_WAIT_SECONDS
            while self._in_engine == 0 and job_running():
                left = deadline - time.monotonic()
                if left <= 0:
                    print("Bevel temporal: the render job did not reach the engine in "
                          f"{SAVE_WAIT_SECONDS:.0f} s; saving anyway")
                    break
                self._cond.wait(min(left, 0.05))
            self._saving = True

    def end_save(self) -> None:
        with self._cond:
            self._saving = False
            self._cond.notify_all()


save_gate = _SaveGate()
# Whether the running save restored the user's settings (and holds the gate).
_save_swapped = False


@persistent
def _on_save_pre(*_args):
    """A save during a button run writes the user's output settings, not the bake's."""
    global _save_swapped
    if not _active_outputs:
        return
    save_gate.begin_save(_render_job_running)
    _save_swapped = True
    for output in reversed(_active_outputs):
        try:
            output.restore()
        except ReferenceError:
            pass


def _after_save():
    global _save_swapped
    if not _save_swapped:
        return
    try:
        for output in _active_outputs:
            try:
                output.apply()
            except ReferenceError:
                pass
    finally:
        _save_swapped = False
        save_gate.end_save()


@persistent
def _on_save_post(filepath="", *_args):
    """The bake's output settings again; the date the save gave the .blend is the run's own."""
    try:
        _after_save()
    finally:
        for run in _active_runs:
            run.note_save(filepath or "")


@persistent
def _on_save_post_fail(*_args):
    _after_save()


# TemporalJob of each button run in progress.
_button_runs: list[TemporalJob] = []


def _run_handlers(job: TemporalJob) -> tuple:
    handlers = bpy.app.handlers
    return ((handlers.render_complete, job.on_render_complete),
            (handlers.render_cancel, job.on_render_cancel))


def _save_handlers() -> tuple:
    handlers = bpy.app.handlers
    return ((handlers.save_pre, _on_save_pre), (handlers.save_post, _on_save_post),
            (handlers.save_post_fail, _on_save_post_fail))


def button_run_begin(job: TemporalJob) -> None:
    """Registers a button run's handlers: render complete / cancel for its job, and (once for all
    runs) save pre / post / post fail. No load handler: a file load ends the run in the
    operator's `cancel()`, after Blender has stopped the render job (see the module notes)."""
    for handlers, fn in _run_handlers(job) + _save_handlers():
        if fn not in handlers:
            handlers.append(fn)
    _button_runs.append(job)
    save_gate.active = True


def button_run_end(job: TemporalJob) -> None:
    """Ends a button run on every exit path (finished, failed, cancelled, a file loads, Blender
    quits): removes its handlers (and the save handlers after the last run) and closes
    the run when it is not done, which restores the stage and the output settings. Never
    raises: a failure to close is printed."""
    for handlers, fn in _run_handlers(job):
        if fn in handlers:
            handlers.remove(fn)
    if job in _button_runs:
        _button_runs.remove(job)
    if not _button_runs:
        save_gate.active = False
        for handlers, fn in _save_handlers():
            if fn in handlers:
                handlers.remove(fn)
    if not job.done:
        job.done = True
        try:
            job.run.close()
        except Exception as ex:  # The scene may be gone already (a file was loaded).
            print(f"Bevel temporal: the run could not close cleanly: {ex}")


# -- command line ---------------------------------------------------------------------------------

def cli(argv: list[str] | None = None) -> int:
    """Command line entry: the arguments after "--" of the Blender command.

    `--frames A B --stage ALL|BAKE|REPLAY|CLEAN [--farm] [--mode STABLE|ACCUMULATE|BOTH]`.
    Farm nodes bake disjoint ranges (`--stage BAKE --farm`, each writes its own manifest), then
    replay theirs (`--stage REPLAY --farm`). Returns 0 on success; from the command line (no
    `argv`) a failure also exits Blender with that code."""
    from_command_line = argv is None
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        prog="bevel_temporal", description="Render Temporal Animation",
        epilog="Farm: bake disjoint frame ranges on the nodes (--stage BAKE --farm; each writes "
        "its own manifest into the shared cache), then replay (--stage REPLAY --farm). A failed "
        "bake resumes: run the printed command, records already baked are kept.")
    parser.add_argument("--frames", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--stage", default="ALL", choices=STAGES, type=str.upper)
    parser.add_argument("--farm", action="store_true")
    parser.add_argument("--mode", type=str.upper)
    try:
        args = parser.parse_args(argv)
    except SystemExit as ex:
        code = int(ex.code or 0)
        if from_command_line and code:
            sys.exit(code)
        return code

    scene = bpy.context.scene
    if args.mode:
        try:
            scene.cycles.bevel_temporal_mode = args.mode
        except TypeError:
            print(f"Bevel temporal: unknown mode {args.mode}")
            if from_command_line:
                sys.exit(2)
            return 2
    result = render_temporal_animation(scene, frames=tuple(args.frames) if args.frames else None,
                                       stage=args.stage, farm=args.farm)
    code = 0 if result["status"] == 'FINISHED' else 1
    if from_command_line and code:
        sys.exit(code)
    return code


# -- operators ------------------------------------------------------------------------------------

class BEVEL_OT_render_temporal_animation(Operator):
    """Render the animation with temporal denoising: bake the frames, then blend each with its
    neighbours into the output"""

    bl_idname = "bevel.render_temporal_animation"
    bl_label = "Render Temporal Animation"
    bl_options = {'REGISTER'}

    frame_start: IntProperty(name="Start", description="First frame (default: scene start)")
    frame_end: IntProperty(name="End", description="Last frame (default: scene end)")
    stage: EnumProperty(
        name="Stage",
        items=(
            ('ALL', "All", "Bake, replay and clean up"),
            ('BAKE', "Bake", "Bake the frames only"),
            ('REPLAY', "Replay", "Replay baked frames only"),
            ('CLEAN', "Clean", "Delete the temporal cache"),
        ),
        default='ALL',
    )
    farm: BoolProperty(
        name="Farm",
        description="Part of a farm job: never delete the cache; a replay needs every frame "
        "around its frames baked (twice the radius in mode Both)",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        if context.scene is None or context.engine != 'CYCLES':
            return False
        # One render job at a time.
        return bpy.app.background or not bpy.app.is_job_running('RENDER')

    def _frames(self, scene) -> tuple[int, int]:
        start = self.frame_start if self.properties.is_property_set("frame_start") else \
            scene.frame_start
        end = self.frame_end if self.properties.is_property_set("frame_end") else scene.frame_end
        return start, end

    def _report(self, result: dict) -> set:
        if result["status"] == 'FINISHED':
            self.report({'INFO'}, "Bevel temporal: " + last_status)
            return {'FINISHED'}
        self.report({'ERROR'}, "Bevel temporal: " + last_status)
        return {'CANCELLED'}

    def execute(self, context):
        """Synchronous (scripts, the command line): Blender waits for the whole run."""
        scene = context.scene
        result = render_temporal_animation(scene, frames=self._frames(scene), stage=self.stage,
                                           farm=self.farm)
        return self._report(result)

    def invoke(self, context, event):
        """The button: the stages run as render jobs (render window, progress, Esc cancels)."""
        if bpy.app.background or context.window is None or self.stage == 'CLEAN':
            return self.execute(context)
        scene = context.scene
        self._job = TemporalJob(temporal_run(scene, frames=self._frames(scene), stage=self.stage,
                                             farm=self.farm),
                                _launch_render_job, _render_job_running)
        self._timer = None
        button_run_begin(self._job)
        try:
            self._job.start()
        except Exception:
            self._cleanup(context)
            raise
        if self._job.done:  # refused, or nothing to render
            return self._finish(context)
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.25, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'TIMER':
            try:
                self._job.poll()
            except Exception:
                self._cleanup(context)
                raise
            if self._job.done:
                return self._finish(context)
        return {'PASS_THROUGH'}

    def cancel(self, context):
        self._cleanup(context)

    def _cleanup(self, context):
        timer, self._timer = getattr(self, "_timer", None), None
        if timer is not None:
            try:
                context.window_manager.event_timer_remove(timer)
            except (ReferenceError, AttributeError, RuntimeError):
                pass  # The window manager went with a loaded file.
        # The operator may end early (Blender quits, a file loads): the run is closed, which
        # restores the stage and the output settings.
        button_run_end(self._job)

    def _finish(self, context):
        self._cleanup(context)
        for area in context.screen.areas if context.screen else ():
            area.tag_redraw()
        if self._job.result is None:  # closed early (a file was loaded)
            return {'CANCELLED'}
        return self._report(self._job.result)


class BEVEL_OT_temporal_clean_cache(Operator):
    """Delete the temporal denoising cache of this scene"""

    bl_idname = "bevel.temporal_clean_cache"
    bl_label = "Delete Temporal Cache"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.scene is not None and context.engine == 'CYCLES'

    def execute(self, context):
        result = render_temporal_animation(context.scene, stage="CLEAN")
        if result["status"] != 'FINISHED':
            self.report({'ERROR'}, "Bevel temporal: " + last_status)
            return {'CANCELLED'}
        self.report({'INFO'}, "Bevel temporal: cache deleted" if result["cache_deleted"] else
                    "Bevel temporal: no cache to delete")
        return {'FINISHED'}


classes = (
    BEVEL_OT_render_temporal_animation,
    BEVEL_OT_temporal_clean_cache,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
