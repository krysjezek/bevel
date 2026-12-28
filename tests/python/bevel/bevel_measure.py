# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Command-line measurement harness for Bevel 1.0."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

_SCRIPT_DIR_PATH = Path(__file__).resolve().parent
_SCRIPT_DIR = str(_SCRIPT_DIR_PATH)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RENDER_DIR = Path(__file__).resolve().parents[2] / "files" / "render"

import bevel_data
import bevel_metrics as M

_DIFF_EXTS = {".exr", ".png"}
_DISPLAY_EXTS = {".png", ".tif", ".tiff"}
_OSL_SUPPORTED_DEVICES = frozenset({"CPU", "OPTIX"})

_WHITE = (1.0, 1.0, 1.0)
FURNACE_SET: tuple[tuple[str, dict[str, object]], ...] = (
    ("diffuse_r05", {"Base Color": _WHITE, "Roughness": 0.5}),
    ("diffuse_r1", {"Base Color": _WHITE, "Roughness": 1.0, "Diffuse Roughness": 1.0}),
    ("coat", {"Base Color": _WHITE, "Roughness": 0.5, "Coat Weight": 1.0, "Coat Roughness": 0.1}),
    ("fuzz", {"Base Color": _WHITE, "Roughness": 0.5, "Sheen Weight": 1.0, "Sheen Tint": _WHITE, "Sheen Roughness": 0.5}),
    ("metal_r03", {"Base Color": _WHITE, "Metallic": 1.0, "Roughness": 0.3}),
    ("metal_r08", {"Base Color": _WHITE, "Metallic": 1.0, "Roughness": 0.8}),
    ("glass_r0", {"Base Color": _WHITE, "Transmission Weight": 1.0, "Roughness": 0.0}),
    ("glass_r03", {"Base Color": _WHITE, "Transmission Weight": 1.0, "Roughness": 0.3}),
    ("sss", {
        "Base Color": _WHITE,
        "Subsurface Weight": 1.0,
        "Subsurface Radius": (1.0, 1.0, 1.0),
        "Subsurface Scale": 0.1,
        "Roughness": 0.4,
    }),
    ("thinwall_glass", {"Base Color": _WHITE, "Transmission Weight": 1.0, "Roughness": 0.0, "Thin Wall": True}),
    ("thinfilm", {"Base Color": _WHITE, "Roughness": 0.4, "Thin Film Thickness": 400.0, "Thin Film IOR": 1.4}),
    ("coat_fuzz", {
        "Base Color": _WHITE,
        "Roughness": 0.4,
        "Coat Weight": 1.0,
        "Coat Roughness": 0.2,
        "Sheen Weight": 0.5,
        "Sheen Tint": _WHITE,
    }),
    ("stack", {
        "Base Color": _WHITE,
        "Roughness": 0.4,
        "Coat Weight": 1.0,
        "Coat Roughness": 0.2,
        "Sheen Weight": 0.5,
        "Sheen Tint": _WHITE,
        "Thin Film Thickness": 400.0,
    }),
)


def default_cpu_threads() -> int:
    """Return CPU thread cap: BEVEL_CPU_THREADS env var or 60% of logical CPUs."""
    raw = os.environ.get("BEVEL_CPU_THREADS", "").strip()
    if raw:
        val = int(raw)
        if val > 0:
            return val
    return max(1, int((os.cpu_count() or 1) * 0.6))


def _emit(payload: dict) -> None:
    print("BEVEL_RESULT " + json.dumps(payload, allow_nan=False), flush=True)


def _collect_dir_images(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in _DIFF_EXTS:
            found[p.relative_to(root).as_posix()] = p
    return found


def _cmd_diff(args: argparse.Namespace) -> int:
    pa = Path(args.a)
    pb = Path(args.b)
    if not pa.exists():
        raise FileNotFoundError(f"Path not found: {pa}")
    if not pb.exists():
        raise FileNotFoundError(f"Path not found: {pb}")

    if pa.is_dir() != pb.is_dir():
        raise ValueError(f"Cannot compare directory with file: {pa} vs {pb}")

    if pa.is_dir():
        fa = _collect_dir_images(pa)
        fb = _collect_dir_images(pb)
        only_a = sorted(set(fa) - set(fb))
        only_b = sorted(set(fb) - set(fa))
        if (only_a or only_b) and not args.common_only:
            parts = []
            if only_a:
                parts.append(f"missing in {pb}: {', '.join(only_a)}")
            if only_b:
                parts.append(f"missing in {pa}: {', '.join(only_b)}")
            raise ValueError("; ".join(parts))
        common = sorted(set(fa) & set(fb))
        if not common:
            raise ValueError(f"No common image pairs found between {pa} and {pb}")
        pairs = [(fa[k], fb[k]) for k in common]
    else:
        pairs = [(pa, pb)]

    failed = False
    for a_path, b_path in pairs:
        ia = M.read_rgba(a_path)
        ib = M.read_rgba(b_path)
        M.assert_finite_nonblack(ia, str(a_path))
        M.assert_finite_nonblack(ib, str(b_path))
        st = M.diff_stats(ia, ib)
        row: dict[str, object] = {
            "a": str(a_path),
            "b": str(b_path),
            "psnr_db": st["psnr_db"],
            "max_abs": st["max_abs"],
            "mean_ratio": st["mean_ratio"],
        }
        if args.flip:
            flip_res = M.flip(ia, ib, dynamic_range="HDR" if a_path.suffix.lower() == ".exr" else "LDR")
            row["flip"] = flip_res
        _emit(row)
        if args.max_abs_zero and st["max_abs"] > 0.0:
            failed = True
        if args.fail_below is not None and st["psnr_db"] is not None and st["psnr_db"] < args.fail_below:
            failed = True

    return 1 if failed else 0


def _parse_box(box_str: str, h: int, w: int) -> tuple[int, int, int, int]:
    parts = box_str.split(",")
    if len(parts) != 4:
        raise ValueError(f"Invalid --box '{box_str}': expected x0,y0,x1,y1")
    try:
        x0, y0, x1, y1 = (int(v.strip()) for v in parts)
    except ValueError as exc:
        raise ValueError(f"Invalid --box '{box_str}': expected 4 integers") from exc
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"Box ({x0},{y0},{x1},{y1}) out of bounds for image {w}x{h}")
    return x0, y0, x1, y1


def _cmd_detail_signal(args: argparse.Namespace) -> int:
    pa = Path(args.a)
    pb = Path(args.b) if args.b is not None else None

    for p in ([pa, pb] if pb is not None else [pa]):
        if p.suffix.lower() not in _DISPLAY_EXTS:
            raise ValueError(f"{p}: needs display-referred PNG/TIFF")

    ia = M.read_rgba(pa)
    M.assert_finite_nonblack(ia, str(pa))
    la = M.luma601(ia).astype(np.float64) * 255.0
    h, w = la.shape

    if args.box is not None:
        x0, y0, x1, y1 = _parse_box(args.box, h, w)
        la = la[y0:y1, x0:x1]

    if pb is not None:
        ib = M.read_rgba(pb)
        M.assert_finite_nonblack(ib, str(pb))
        lb = M.luma601(ib).astype(np.float64) * 255.0
        if args.box is not None:
            x0, y0, x1, y1 = _parse_box(args.box, lb.shape[0], lb.shape[1])
            lb = lb[y0:y1, x0:x1]
        res = M.detail_signal(la, lb, sigma=args.sigma)
        _emit(res)
    else:
        _emit({
            "mean": float(la.mean()),
            "highpass_rms": M.highpass_rms(la, sigma=args.sigma),
        })
    return 0


def _parse_crop_spec(spec: str) -> tuple[str, tuple[int, int, int, int]]:
    if "=" not in spec:
        raise ValueError(f"Invalid --crop '{spec}': expected name=y0,y1,x0,x1")
    name, coords = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Invalid --crop '{spec}': empty crop name")
    parts = coords.split(",")
    if len(parts) != 4:
        raise ValueError(f"Invalid --crop '{spec}': expected name=y0,y1,x0,x1")
    try:
        y0, y1, x0, x1 = (int(v.strip()) for v in parts)
    except ValueError as exc:
        raise ValueError(f"Invalid --crop '{spec}': coordinates must be integers") from exc
    if y0 >= y1 or x0 >= x1 or y0 < 0 or x0 < 0:
        raise ValueError(f"Invalid --crop '{spec}': bad bounds ({y0},{y1},{x0},{x1})")
    return name, (y0, y1, x0, x1)


def _format_frame_path(pattern: str, frame: int) -> Path:
    try:
        return Path(pattern % frame)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid printf pattern '{pattern}': {exc}") from exc


def _cmd_flicker(args: argparse.Namespace) -> int:
    vec_flags = (args.frames, args.vectors, args.first, args.last)
    has_any_vec = any(v is not None for v in vec_flags)

    if has_any_vec:
        if args.images:
            raise ValueError("Cannot combine positional image files with --frames/--vectors")
        if any(v is None for v in vec_flags):
            raise ValueError("Vector flicker mode requires --frames, --vectors, --first, and --last")
        first = args.first
        last = args.last
        if first >= last:
            raise ValueError(f"--first ({first}) must be less than --last ({last})")
        _format_frame_path(args.frames, first)
        _format_frame_path(args.vectors, first)

        cuts: set[int] = set()
        if args.cuts:
            try:
                cuts = {int(v.strip()) for v in args.cuts.split(",") if v.strip()}
            except ValueError as exc:
                raise ValueError(f"Invalid --cuts '{args.cuts}': expected comma-separated integers") from exc

        if args.crop:
            crops: list[tuple[str, tuple[int, int, int, int] | None]] = []
            seen_crops: set[str] = set()
            for c in args.crop:
                cname, cbox = _parse_crop_spec(c)
                if cname in seen_crops:
                    raise ValueError(f"Duplicate --crop name '{cname}'")
                seen_crops.add(cname)
                crops.append((cname, cbox))
        else:
            crops = [("all", None)]

        accum: dict[str, list[tuple[float, float, float]]] = {name: [] for name, _ in crops}
        prev = None
        for t in range(first, last + 1):
            fpath = _format_frame_path(args.frames, t)
            cur = M.read_rgba(fpath)
            M.assert_finite_nonblack(cur, str(fpath))
            if prev is not None and t not in cuts:
                vpath = _format_frame_path(args.vectors, t)
                passes = M.read_exr_passes(vpath)
                vec_layer = args.vector_channel
                if vec_layer not in passes:
                    raise ValueError(f"No '{vec_layer}' pass in {vpath}")
                vec = passes[vec_layer]
                if not np.all(np.isfinite(vec)):
                    raise ValueError(f"Non-finite '{vec_layer}' pass in {vpath}")
                fx, fy = M.step_flow(vec, -1)
                for name, cbox in crops:
                    r = M.warped_residual(prev, cur, fx, fy, crop=cbox)
                    accum[name].append((r["residual"], r["over5"], r["blotch"]))
            prev = cur

        for name, _ in crops:
            rows = accum[name]
            if not rows:
                raise ValueError(f"No frame transitions measured between {first} and {last}")
            arr = np.asarray(rows, dtype=np.float64)
            _emit({
                "crop": name,
                "residual": float(arr[:, 0].mean()),
                "over5": float(arr[:, 1].mean()),
                "blotch": float(arr[:, 2].mean()),
                "frames": len(rows),
            })
        return 0

    if args.crop or args.cuts is not None:
        raise ValueError("--crop and --cuts are only valid with --frames/--vectors")
    if len(args.images) < 2:
        raise ValueError("flicker requires at least 2 images (or --frames/--vectors)")
    imgs = []
    for p in args.images:
        img = M.read_rgba(Path(p))
        M.assert_finite_nonblack(img, str(p))
        imgs.append(img)
    _emit(M.flicker(imgs))
    return 0


def scene_file(key: str) -> str:
    """Convert a scene key ('bsdf/x', 'motion_blur/y#f2', or 'golden:foo') to a relative EXR path."""
    return key.replace("golden:", "golden/").replace("#", "__") + ".exr"


def _unset_bevel_props(group, prefix: str, unset: list[str]) -> None:
    if group is None:
        return
    bl_rna = getattr(group, "bl_rna", None)
    if bl_rna is None:
        return
    for prop in bl_rna.properties:
        prop_id = prop.identifier
        if prop_id.startswith("bevel_") and group.is_property_set(prop_id):
            group.property_unset(prop_id)
            unset.append(f"{prefix}.{prop_id}")


def reset_bevel_switches(scene, *, stock_mode: bool = True) -> list[str]:
    """Reset every set bevel_* RNA property in `scene` and optionally force STOCK mode."""
    unset: list[str] = []
    if hasattr(scene, "cycles"):
        _unset_bevel_props(scene.cycles, "scene.cycles", unset)
    for vl in scene.view_layers:
        if hasattr(vl, "cycles"):
            _unset_bevel_props(vl.cycles, f"view_layers[{vl.name!r}].cycles", unset)
    if scene.world is not None and hasattr(scene.world, "cycles"):
        _unset_bevel_props(scene.world.cycles, "world.cycles", unset)
    seen_mats: set[int] = set()
    for obj in scene.objects:
        if hasattr(obj, "cycles"):
            _unset_bevel_props(obj.cycles, f"objects[{obj.name!r}].cycles", unset)
        if obj.type == 'LIGHT' and obj.data is not None and hasattr(obj.data, "cycles"):
            _unset_bevel_props(obj.data.cycles, f"objects[{obj.name!r}].data.cycles", unset)
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or not hasattr(mat, "cycles"):
                continue
            ptr = mat.as_pointer()
            if ptr in seen_mats:
                continue
            seen_mats.add(ptr)
            _unset_bevel_props(mat.cycles, f"materials[{mat.name!r}].cycles", unset)

    if stock_mode and hasattr(scene, "cycles") and hasattr(scene.cycles, "bevel_mode"):
        scene.cycles.bevel_mode = 'STOCK'
    return unset


def _configure_exr_output(scene, out_exr: Path) -> None:
    out_exr.parent.mkdir(parents=True, exist_ok=True)
    if out_exr.exists():
        out_exr.unlink()
    img_settings = scene.render.image_settings
    if hasattr(img_settings, "media_type"):
        img_settings.media_type = 'IMAGE'
    img_settings.file_format = 'OPEN_EXR'
    img_settings.color_mode = 'RGBA'
    img_settings.color_depth = '32'
    img_settings.exr_codec = 'ZIP'
    scene.render.use_file_extension = False
    scene.render.filepath = str(out_exr)


def _run_bake_to_exr(scene, out_exr: Path) -> None:
    import bpy

    image = bpy.data.images.get("bake_result")
    if image is None:
        raise RuntimeError("bake scene missing 'bake_result' image datablock")

    for material in bpy.data.materials:
        nodetree = material.node_tree
        if nodetree:
            for node in nodetree.nodes:
                node.select = node.show_texture

    cscene = scene.cycles
    if scene.render.bake.target == 'VERTEX_COLORS':
        bpy.ops.object.bake(type=cscene.bake_type)
        scene.render.bake.target = 'IMAGE_TEXTURES'
        cscene.bake_type = 'COMBINED'

    if scene.render.bake.use_multires:
        bpy.ops.object.bake_image()
    else:
        bpy.ops.object.bake(type=cscene.bake_type)

    image.save_render(str(out_exr), scene=scene)
    if not out_exr.is_file() or out_exr.stat().st_size == 0:
        raise RuntimeError(f"bake did not produce output: {out_exr}")


def _cmd_render(args: argparse.Namespace) -> int:
    import bpy
    import bevel_device_check

    if args.scene is not None:
        if args.scene not in bpy.data.scenes:
            raise ValueError(f"Scene not found: {args.scene!r}")
        scene = bpy.data.scenes[args.scene]
    else:
        scene = bpy.context.scene

    reset_bevel_switches(scene, stock_mode=not args.keep_bevel_mode)
    key = bevel_device_check.enable_device(scene, args.device)

    if args.osl:
        scene.cycles.shading_system = True
    if args.percent is not None:
        scene.render.resolution_percentage = int(args.percent)
    if args.frame is not None:
        scene.frame_set(args.frame)
    if args.camera is not None:
        if args.camera not in bpy.data.objects:
            raise ValueError(f"Camera object not found: {args.camera!r}")
        scene.camera = bpy.data.objects[args.camera]

    out_exr = Path(args.out_exr).resolve()
    _configure_exr_output(scene, out_exr)

    if args.bake:
        _run_bake_to_exr(scene, out_exr)
    else:
        res = bpy.ops.render.render(write_still=True, scene=scene.name)
        if 'FINISHED' not in res or not out_exr.is_file() or out_exr.stat().st_size == 0:
            raise RuntimeError(f"render did not finish or produce output ({res}): {out_exr}")
    print(f"BEVEL_DEVICE {key}", flush=True)
    return 0


def _run_render_child(
    exe: Path | str,
    blend: Path | str,
    out_exr: Path | str,
    device: str,
    percent: int | None = None,
    frame: int | None = None,
    scene: str | None = None,
    camera: str | None = None,
    *,
    use_osl: bool = False,
    is_bake: bool = False,
) -> str:
    cmd = [str(exe), "-b"]
    if device == "CPU":
        cmd.extend(["-t", str(default_cpu_threads())])
    cmd.extend([
        "--factory-startup",
        "--enable-autoexec",
        str(blend),
        "--python-exit-code",
        "1",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "_render",
        str(out_exr),
        "--device",
        device,
    ])
    if percent is not None:
        cmd.extend(["--percent", str(percent)])
    if frame is not None:
        cmd.extend(["--frame", str(frame)])
    if scene is not None:
        cmd.extend(["--scene", scene])
    if camera is not None:
        cmd.extend(["--camera", camera])
    if use_osl:
        cmd.append("--osl")
    if is_bake:
        cmd.append("--bake")

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    device_key = None
    if proc.stdout:
        for line in proc.stdout.splitlines():
            if line.startswith("BEVEL_DEVICE "):
                device_key = line[len("BEVEL_DEVICE "):].strip()
    if proc.returncode != 0 or not device_key:
        err_lines = proc.stderr.splitlines() if proc.stderr else []
        if not err_lines and proc.stdout:
            err_lines = proc.stdout.splitlines()
        tail = "\n".join(err_lines[-40:])
        reason = f"rc={proc.returncode}" if proc.returncode != 0 else "missing BEVEL_DEVICE line"
        raise RuntimeError(f"render child failed ({reason}) for {blend} [{device}]:\n{tail}")
    return device_key


def _parse_devices(devices_str: str) -> list[str]:
    devices = [d.strip() for d in devices_str.split(",") if d.strip()]
    if not devices:
        raise ValueError("No devices specified")
    return devices


def _resolve_targets(
    scenes_mode: str,
    golden_file: str | None,
    golden_percent: int,
) -> list[tuple[str, Path, int | None, int | None, str | None, str | None]]:
    targets: list[tuple[str, Path, int | None, int | None, str | None, str | None]] = []
    if scenes_mode in ("tests", "all"):
        for stem in bevel_data.IDENTITY_SET:
            blend = _RENDER_DIR / (stem + ".blend")
            if not blend.exists():
                raise FileNotFoundError(f"Identity scene not found: {blend}")
            anim_frames = bevel_data.IDENTITY_ANIM_FRAMES.get(stem)
            if anim_frames is not None:
                for f in anim_frames:
                    targets.append((f"{stem}#f{f}", blend, None, f, None, None))
            else:
                targets.append((stem, blend, None, None, None, None))
    if scenes_mode in ("golden", "all"):
        if golden_file is not None:
            gpath = Path(golden_file)
            if not gpath.exists():
                raise FileNotFoundError(f"golden file not found: {gpath}")
        else:
            gpath = _SCRIPT_DIR_PATH / "golden_paths.local.json"
        golden = bevel_data.load_golden(gpath)
        if scenes_mode == "golden" and not golden:
            raise ValueError(f"No golden scenes found in {gpath}")
        for gkey, gspec in golden.items():
            targets.append((
                f"golden:{gkey}",
                gspec.blend,
                golden_percent,
                gspec.frame,
                gspec.scene,
                gspec.camera,
            ))
    return targets


def _default_blender_exe() -> str:
    import bpy
    return bpy.app.binary_path


def _blender_version_info(exe: Path | str) -> dict[str, str]:
    out = subprocess.check_output([str(exe), "--version"], text=True, encoding="utf-8", errors="replace")
    return bevel_data.parse_blender_version(out)


def _cmd_repeat_floor(args: argparse.Namespace) -> int:
    if args.repeats < 2:
        raise ValueError(f"--repeats must be >= 2, got {args.repeats}")
    out_dir = Path(args.out)
    bevel_data.check_out_dir_outside_repo(out_dir, _REPO_ROOT)

    exe = args.exe if args.exe is not None else _default_blender_exe()
    build_hash = _blender_version_info(exe)["build_hash"]
    write_path = Path(args.write) if args.write is not None else _SCRIPT_DIR_PATH / "repeat_floor.json"
    devices = _parse_devices(args.devices)
    targets = _resolve_targets(args.scenes, args.golden_file, args.golden_percent)

    floor = bevel_data.load_floor(write_path)
    for device in devices:
        pair_psnrs: dict[str, list[float | None]] = {}
        device_key: str | None = None
        for key, blend, percent, frame, scene, camera in targets:
            use_osl = bevel_data.is_osl_scene(key)
            if use_osl and device not in _OSL_SUPPORTED_DEVICES:
                print(
                    f"BEVEL_NOTE skipping OSL scene {key} on non-OSL device {device}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            is_bake = bevel_data.is_bake_scene(key)

            imgs: list[np.ndarray] = []
            for rep in range(1, args.repeats + 1):
                out_exr = out_dir / device / f"rep{rep}" / scene_file(key)
                k = _run_render_child(
                    exe, blend, out_exr, device,
                    percent=percent, frame=frame, scene=scene, camera=camera,
                    use_osl=use_osl, is_bake=is_bake,
                )
                if device_key is None:
                    device_key = k
                img = M.read_rgba(out_exr)
                M.assert_finite_nonblack(img, f"{device} {key} rep{rep}")
                imgs.append(img)

            psnrs: list[float | None] = []
            for i in range(len(imgs)):
                for j in range(i + 1, len(imgs)):
                    st = M.diff_stats(imgs[i], imgs[j])
                    if device_key.startswith("CPU@") and st["max_abs"] > 0.0:
                        if not key.startswith("golden:"):
                            raise RuntimeError(
                                f"CPU repeat not bit-identical: {key} (max_abs={st['max_abs']})"
                            )
                        psnr_str = f"{st['psnr_db']:.2f}" if st["psnr_db"] is not None else "inf"
                        print(
                            f"BEVEL_NOTE CPU multi-threaded non-determinism on {key}: "
                            f"psnr_db={psnr_str}, max_abs={st['max_abs']:g}",
                            file=sys.stderr,
                            flush=True,
                        )
                    psnrs.append(st["psnr_db"])
            pair_psnrs[key] = psnrs

        if device_key is None:
            continue
        entry = bevel_data.repeat_floor_entry(
            pair_psnrs, build_hash, args.repeats, floor_margin=args.floor_margin,
        )
        floor = bevel_data.merge_floor(floor, device_key, entry)
        bevel_data.save_floor(write_path, floor)
        _emit({"device": device_key, **entry})
    return 0


def _cmd_off_identity(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    bevel_data.check_out_dir_outside_repo(out_dir, _REPO_ROOT)

    stock_exe = args.stock
    fork_exe = args.fork if args.fork is not None else _default_blender_exe()
    stock_ver = _blender_version_info(stock_exe)
    fork_ver = _blender_version_info(fork_exe)
    bevel_data.check_comparable_builds(stock_ver, fork_ver)

    floor_path = Path(args.floor) if args.floor is not None else _SCRIPT_DIR_PATH / "repeat_floor.json"
    floor = bevel_data.load_floor(floor_path)
    devices = _parse_devices(args.devices)
    targets = _resolve_targets(args.scenes, args.golden_file, args.golden_percent)

    results: dict[str, dict[str, dict]] = {}
    all_pass = True
    for device in devices:
        device_results: dict[str, dict] = {}
        device_key: str | None = None
        for key, blend, percent, frame, scene, camera in targets:
            use_osl = bevel_data.is_osl_scene(key)
            if use_osl and device not in _OSL_SUPPORTED_DEVICES:
                print(
                    f"BEVEL_NOTE skipping OSL scene {key} on non-OSL device {device}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            is_bake = bevel_data.is_bake_scene(key)

            stock_exr = out_dir / device / "stock" / scene_file(key)
            fork_exr = out_dir / device / "fork" / scene_file(key)
            _run_render_child(
                stock_exe, blend, stock_exr, device,
                percent=percent, frame=frame, scene=scene, camera=camera,
                use_osl=use_osl, is_bake=is_bake,
            )
            fork_key = _run_render_child(
                fork_exe, blend, fork_exr, device,
                percent=percent, frame=frame, scene=scene, camera=camera,
                use_osl=use_osl, is_bake=is_bake,
            )
            if device_key is None:
                device_key = fork_key

            img_stock = M.read_rgba(stock_exr)
            img_fork = M.read_rgba(fork_exr)
            M.assert_finite_nonblack(img_stock, f"stock {device} {key}")
            M.assert_finite_nonblack(img_fork, f"fork {device} {key}")
            stats = M.diff_stats(img_stock, img_fork)
            if fork_key.startswith("CPU@"):
                cpu_entry = floor.get("devices", {}).get(fork_key)
                scene_min = (
                    cpu_entry.get("scenes", {}).get(key, {}).get("min_psnr_db")
                    if cpu_entry is not None
                    else None
                )
                if key.startswith("golden:") and scene_min is not None:
                    thresh = bevel_data.threshold_for(
                        floor, fork_key, key, floor_margin=args.floor_margin,
                    )
                    ok, reason = M.identity_verdict(fork_key, stats, thresh, allow_floor=True)
                else:
                    ok, reason = M.identity_verdict(fork_key, stats, None)
            else:
                thresh = bevel_data.threshold_for(
                    floor, fork_key, key, floor_margin=args.floor_margin,
                )
                ok, reason = M.identity_verdict(fork_key, stats, thresh)
            if not ok:
                all_pass = False
            row = {**stats, "pass": ok, "reason": reason}
            device_results[key] = row
            _emit({"device": fork_key, "scene": key, **row})

        if device_key is not None:
            results[device_key] = device_results

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "meta": {"stock": stock_ver, "fork": fork_ver},
        "results": results,
        "pass": all_pass,
    }
    (out_dir / "off_identity.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0 if all_pass else 1


def _app_str(val) -> str:
    return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)


def _build_furnace_scene(res: int, spp: int, bounces: int = 64):
    import bmesh
    import bpy

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)

    sc = bpy.context.scene
    sc.render.resolution_x = res
    sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "None"
    sc.render.engine = "CYCLES"

    c = sc.cycles
    c.samples = spp
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.seed = 1
    for attr in (
        "max_bounces",
        "diffuse_bounces",
        "glossy_bounces",
        "transmission_bounces",
        "volume_bounces",
        "transparent_max_bounces",
    ):
        setattr(c, attr, bounces)
    c.caustics_reflective = True
    c.caustics_refractive = True
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0

    world = bpy.data.worlds.new("BevelFurnaceWorld")
    sc.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    mesh = bpy.data.meshes.new("BevelFurnaceSphere")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=128, v_segments=64, radius=1.0)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    sphere_obj = bpy.data.objects.new("BevelFurnaceSphere", mesh)
    sphere_obj.location = (0.0, 0.0, 0.0)
    sc.collection.objects.link(sphere_obj)

    cam_data = bpy.data.cameras.new("BevelFurnaceCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 2.5
    cam_data.show_passepartout = True
    cam_data.passepartout_alpha = 1.0
    cam_obj = bpy.data.objects.new("BevelFurnaceCam", cam_data)
    cam_obj.location = (0.0, -10.0, 0.0)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj

    return sphere_obj


def _make_principled_material(name: str, params: dict[str, object]):
    import bpy

    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    sh = nt.nodes.new("ShaderNodeBsdfPrincipled")
    for k, v in params.items():
        sock = sh.inputs[k]
        if isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
            v = (*v, 1.0)
        sock.default_value = v
    nt.links.new(sh.outputs[0], out.inputs["Surface"])
    return mat


def _load_json_arms(arms_path: str | None) -> list[tuple[str, dict[str, object], dict[str, object]]]:
    """Load optional extra furnace arms from a JSON manifest (no dynamic code execution)."""
    if arms_path is None:
        return []
    path = Path(arms_path)
    if not path.is_file():
        raise FileNotFoundError(f"arms file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("furnace_arms", data) if isinstance(data, dict) else data
    if not isinstance(raw, list):
        raise ValueError(f"arms file must define a JSON list of arm specs: {path}")
    out: list[tuple[str, dict[str, object], dict[str, object]]] = []
    for item in raw:
        if not isinstance(item, dict) or "label" not in item or "inputs" not in item:
            raise ValueError(f"invalid arm spec in {path}: expected {{'label', 'inputs', ...}}")
        out.append((
            str(item["label"]),
            dict(item["inputs"]),
            dict(item.get("material_cycles", {})),
        ))
    return out


def _render_sphere_bench(
    out_dir: Path,
    prefix: str,
    device: str,
    spp: int,
    res: int,
    mat_set: list[tuple],
) -> tuple[dict, dict[str, dict]]:
    import bpy
    import bevel_device_check

    bevel_data.check_out_dir_outside_repo(out_dir, _REPO_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    sphere_obj = _build_furnace_scene(res, spp)
    scene = bpy.context.scene
    use_osl = device.endswith("_OSL")
    base_device = device[:-4] if use_osl else device
    if use_osl and base_device not in _OSL_SUPPORTED_DEVICES:
        raise ValueError(
            f"unsupported OSL device {device!r}; expected CPU_OSL or OPTIX_OSL"
        )
    device_key = bevel_device_check.enable_device(scene, base_device)
    scene.cycles.shading_system = use_osl
    if use_osl:
        device_key = device_key.replace(f"{base_device}@", f"{device}@", 1)
    if base_device == "CPU":
        scene.render.threads_mode = 'FIXED'
        scene.render.threads = default_cpu_threads()

    meta = {
        "version": bpy.app.version_string,
        "hash": _app_str(bpy.app.build_hash),
        "branch": _app_str(bpy.app.build_branch),
        "device_key": device_key,
        "spp": spp,
        "res": res,
    }

    r_px = res / 2.5
    cx = res / 2.0
    cy = res / 2.0
    results: dict[str, dict] = {}
    for item in mat_set:
        if len(item) == 3:
            label, params, mat_props = item
        else:
            label, params = item
            mat_props = {}
        mat = _make_principled_material(label, params)
        if mat_props:
            cmat = mat.cycles
            for prop_name, prop_val in mat_props.items():
                setattr(cmat, prop_name, prop_val)
        sphere_obj.data.materials.clear()
        sphere_obj.data.materials.append(mat)

        exr_path = out_dir / f"{prefix}__{device}__{label}.exr"
        _configure_exr_output(scene, exr_path)

        t0 = time.perf_counter()
        op_res = bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        if 'FINISHED' not in op_res or not exr_path.is_file() or exr_path.stat().st_size == 0:
            raise RuntimeError(f"render failed for {prefix} {device} {label}: {op_res}")

        px = M.read_rgba(exr_path)
        M.assert_finite_nonblack(px, f"{prefix} {device} {label}")
        st = M.sphere_stats(px, cx, cy, r_px)
        lum = {k: float(M.luma709(np.asarray(v, dtype=np.float32))) for k, v in st.items()}
        passed = M.furnace_pass(st)
        entry = {
            **st,
            "lum": lum,
            "pass": passed,
            "seconds": round(dt, 3),
        }
        results[label] = entry
        _emit({"cmd": prefix, "device": device_key, "label": label, **entry})

        sphere_obj.data.materials.clear()
        bpy.data.materials.remove(mat)

    return meta, results


def _cmd_furnace(args: argparse.Namespace) -> int:
    if args.spp <= 0:
        raise ValueError(f"--spp must be > 0, got {args.spp}")
    if args.res <= 0:
        raise ValueError(f"--res must be > 0, got {args.res}")
    if args.tolerance < 0:
        raise ValueError(f"--tolerance must be >= 0, got {args.tolerance}")

    out_dir = Path(args.out)
    bevel_data.check_out_dir_outside_repo(out_dir, _REPO_ROOT)

    mat_set: list[tuple] = list(FURNACE_SET)
    extra_arms = _load_json_arms(args.arms)
    if extra_arms:
        existing = {item[0] for item in mat_set}
        for arm in extra_arms:
            if arm[0] in existing:
                raise ValueError(f"duplicate furnace arm label: {arm[0]!r}")
            existing.add(arm[0])
        mat_set.extend(extra_arms)
    known_labels = {item[0] for item in mat_set}

    require_labels: list[str] = []
    if args.require_pass:
        require_labels = [s.strip() for s in args.require_pass.split(",") if s.strip()]
        unknown = [lbl for lbl in require_labels if lbl not in known_labels]
        if unknown:
            raise ValueError(f"unknown --require-pass label(s): {', '.join(unknown)}")

    ref_results: dict[str, dict] | None = None
    if args.compare is not None:
        ref_path = Path(args.compare)
        if not ref_path.is_file():
            raise FileNotFoundError(f"reference JSON not found: {ref_path}")
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_results = ref_data["results"] if isinstance(ref_data, dict) and "results" in ref_data else ref_data

    meta, results = _render_sphere_bench(
        out_dir,
        "furnace",
        args.device,
        args.spp,
        args.res,
        mat_set,
    )
    json_path = out_dir / f"furnace__{args.device}.json"
    json_path.write_text(
        json.dumps({"meta": meta, "results": results}, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    failed = False
    for lbl in require_labels:
        if not results[lbl]["pass"]:
            print(
                f"FURNACE_FAIL {lbl}: deg0={results[lbl]['deg0']} "
                f"deg60={results[lbl]['deg60']} deg80={results[lbl]['deg80']}",
                flush=True,
            )
            failed = True

    if ref_results is not None:
        diffs = M.compare_bench(results, ref_results, args.tolerance)
        for line in diffs:
            print(line, flush=True)
        if diffs:
            failed = True

    return 1 if failed else 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bevel_measure")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_diff = sub.add_parser("diff", help="Compare two images or two image directories.")
    p_diff.add_argument("a", help="Reference image or directory.")
    p_diff.add_argument("b", help="Test image or directory.")
    p_diff.add_argument("--max-abs-zero", action="store_true", help="Fail (exit 1) if any max_abs > 0.")
    p_diff.add_argument("--fail-below", type=float, default=None, help="Fail (exit 1) if any psnr_db < DB.")
    p_diff.add_argument("--common-only", action="store_true", help="Skip files present on only one side.")
    p_diff.add_argument("--flip", action="store_true", help="Include optional FLIP score when flip_evaluator is installed.")
    p_diff.set_defaults(func=_cmd_diff)

    p_det = sub.add_parser("detail_signal", help="Measure fine detail vs noise on display-referred images.")
    p_det.add_argument("a", help="Primary PNG/TIFF image.")
    p_det.add_argument("b", nargs="?", default=None, help="Optional second seed PNG/TIFF image.")
    p_det.add_argument("--box", default=None, help="Crop box x0,y0,x1,y1.")
    p_det.add_argument("--sigma", type=float, default=1.5, help="Gaussian sigma in pixels (default 1.5).")
    p_det.set_defaults(func=_cmd_detail_signal)

    p_flk = sub.add_parser("flicker", help="Measure seed flicker or vector-warped frame steadiness.")
    p_flk.add_argument("images", nargs="*", help="Two or more same-frame renders with different seeds.")
    p_flk.add_argument("--frames", default=None, help="Printf pattern for frame images (e.g. out.%%04d.png).")
    p_flk.add_argument("--vectors", default=None, help="Printf pattern for Vector EXRs (e.g. vec.%%04d.exr).")
    p_flk.add_argument("--vector-channel", default="Vector", help="EXR pass/layer prefix for 4-ch motion vectors (default 'Vector').")
    p_flk.add_argument("--first", type=int, default=None, help="First frame number.")
    p_flk.add_argument("--last", type=int, default=None, help="Last frame number (inclusive).")
    p_flk.add_argument("--crop", action="extend", nargs="+", default=[], help="Crop spec name=y0,y1,x0,x1.")
    p_flk.add_argument("--cuts", default=None, help="Comma-separated frame numbers that are scene cuts.")
    p_flk.set_defaults(func=_cmd_flicker)

    p_ren = sub.add_parser("_render", help="Internal child command to render one scene to 32-bit float EXR.")
    p_ren.add_argument("out_exr", help="Output EXR file path.")
    p_ren.add_argument("--device", required=True, help="Device type: CPU, CUDA, OPTIX, or METAL.")
    p_ren.add_argument("--percent", type=int, default=None, help="Resolution percentage.")
    p_ren.add_argument("--frame", type=int, default=None, help="Frame number to render.")
    p_ren.add_argument("--scene", default=None, help="Scene name (defaults to context scene).")
    p_ren.add_argument("--camera", default=None, help="Camera object name.")
    p_ren.add_argument("--osl", action="store_true", help="Enable OSL shading system.")
    p_ren.add_argument("--bake", action="store_true", help="Execute Cycles bake into 'bake_result' image.")
    p_ren.add_argument("--keep-bevel-mode", action="store_true", help="Do not force scene.cycles.bevel_mode = 'STOCK'.")
    p_ren.set_defaults(func=_cmd_render)

    p_rep = sub.add_parser("repeat_floor", help="Measure device repeat PSNR floor.")
    p_rep.add_argument("--out", required=True, help="Output directory (must be outside repo).")
    p_rep.add_argument("--exe", default=None, help="Blender/Bevel executable (defaults to current).")
    p_rep.add_argument("--devices", default="CPU,OPTIX,CUDA", help="Comma-separated devices (CPU,CUDA,OPTIX,METAL).")
    p_rep.add_argument("--repeats", type=int, default=3, help="Repeats per scene (default 3).")
    p_rep.add_argument("--scenes", choices=("tests", "golden", "all"), default="tests", help="Scene set.")
    p_rep.add_argument("--golden-file", default=None, help="Path to golden_paths.local.json.")
    p_rep.add_argument("--golden-percent", type=int, default=25, help="Resolution %% for golden scenes.")
    p_rep.add_argument("--write", default=None, help="Path to repeat_floor.json.")
    p_rep.add_argument(
        "--floor-margin",
        type=float,
        default=bevel_data.DEFAULT_FLOOR_MARGIN_DB,
        help=f"PSNR margin in dB below repeat floor (default {bevel_data.DEFAULT_FLOOR_MARGIN_DB}).",
    )
    p_rep.set_defaults(func=_cmd_repeat_floor)

    p_off = sub.add_parser("off_identity", help="Compare Bevel (STOCK mode) against stock 5.3 baseline.")
    p_off.add_argument("--stock", required=True, help="Stock Blender 5.3 executable.")
    p_off.add_argument("--out", required=True, help="Output directory (must be outside repo).")
    p_off.add_argument("--fork", default=None, help="Bevel executable (defaults to current).")
    p_off.add_argument("--devices", default="CPU,OPTIX,CUDA", help="Comma-separated devices (CPU,CUDA,OPTIX,METAL).")
    p_off.add_argument("--scenes", choices=("tests", "golden", "all"), default="tests", help="Scene set.")
    p_off.add_argument("--golden-file", default=None, help="Path to golden_paths.local.json.")
    p_off.add_argument("--golden-percent", type=int, default=25, help="Resolution %% for golden scenes.")
    p_off.add_argument("--floor", default=None, help="Path to repeat_floor.json.")
    p_off.add_argument(
        "--floor-margin",
        type=float,
        default=bevel_data.DEFAULT_FLOOR_MARGIN_DB,
        help=f"PSNR margin in dB below repeat floor (default {bevel_data.DEFAULT_FLOOR_MARGIN_DB}).",
    )
    p_off.set_defaults(func=_cmd_off_identity)

    p_fur = sub.add_parser("furnace", help="Run the Principled BSDF white-furnace energy conservation bench.")
    p_fur.add_argument("--out", required=True, help="Output directory (must be outside repo).")
    p_fur.add_argument("--device", required=True, help="Device type: CPU, CUDA, OPTIX, METAL, CPU_OSL, or OPTIX_OSL.")
    p_fur.add_argument("--arms", default=None, help="Optional JSON file defining extra furnace_arms to append.")
    p_fur.add_argument("--spp", type=int, default=512, help="Samples per pixel (default 512).")
    p_fur.add_argument("--res", type=int, default=512, help="Square resolution in pixels (default 512).")
    p_fur.add_argument("--require-pass", default=None, help="Comma-separated labels that must pass furnace_pass.")
    p_fur.add_argument("--compare", default=None, help="Optional reference bench JSON to compare against.")
    p_fur.add_argument("--tolerance", type=float, default=0.003, help="Channel tolerance for --compare (default 0.003).")
    p_fur.set_defaults(func=_cmd_furnace)

    return parser


def main(argv: list[str]) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2

    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"BEVEL_ERROR {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    _argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(_argv))
