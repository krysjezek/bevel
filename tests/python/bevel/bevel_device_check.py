# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Cycles device selection helper and cross-platform per-device smoke render check."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile
import time

import bpy

SUPPORTED_DEVICES = ("CPU", "CUDA", "OPTIX", "METAL")


def enable_device(scene: bpy.types.Scene, device: str) -> str:
    """Configure Cycles to render exclusively on `device` and return `<DEVICE>@<name(s)>`."""
    if device not in SUPPORTED_DEVICES:
        raise ValueError(
            f"unsupported device {device!r}; expected one of {', '.join(SUPPORTED_DEVICES)}"
        )

    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences

    if device == "CPU":
        entries = prefs.get_devices_for_type('CPU')
        selected = [entry for entry in entries if entry.type == 'CPU']
        if not selected:
            raise RuntimeError("no CPU device")
        prefs.compute_device_type = 'NONE'
        scene.cycles.device = 'CPU'
    else:
        try:
            prefs.compute_device_type = device
        except TypeError as exc:
            raise RuntimeError(f"no {device} device") from exc
        entries = prefs.get_devices_for_type(device)
        selected = [
            entry
            for entry in entries
            if entry.type == device and getattr(entry, "meets_driver_requirement", True)
        ]
        if not selected:
            raise RuntimeError(f"no {device} device")
        scene.cycles.device = 'GPU'

    selected_keys = {(entry.type, entry.id) for entry in selected}
    for entry in prefs.devices:
        entry.use = (entry.type, entry.id) in selected_keys

    names = "+".join(entry.name for entry in selected)
    return f"{device}@{names}"


def _verify_rendered_exr(path: Path) -> tuple[bool, str, float]:
    """Verify that rendered EXR exists, is non-empty, finite, and non-black."""
    if not path.is_file() or path.stat().st_size == 0:
        return False, f"render produced no output ({path})", 0.0

    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        pixels = list(img.pixels)
        if not pixels:
            return False, f"render output has no pixels ({path})", 0.0
        for value in pixels:
            if not math.isfinite(value):
                return False, f"render output contains non-finite value ({path})", 0.0
        max_rgb = 0.0
        for idx, value in enumerate(pixels):
            if idx % 4 != 3 and value > max_rgb:
                max_rgb = value
        if max_rgb <= 0.0:
            return False, f"render output is completely black ({path})", max_rgb
        return True, "ok", max_rgb
    finally:
        bpy.data.images.remove(img)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        script_args = argv[argv.index("--") + 1 :]
    else:
        script_args = []
    parser = argparse.ArgumentParser(description="Smoke-test Bevel Cycles render devices.")
    parser.add_argument(
        "--device",
        default=None,
        help="Single device to smoke-test (CPU, CUDA, OPTIX, METAL).",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="Comma-separated list of devices to smoke-test (e.g. CPU,CUDA,OPTIX).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output EXR file path (used with --device; directory or file).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=4,
        help="Render sample count for the smoke check (default: 4).",
    )
    return parser.parse_args(script_args)


def _run_smoke_render(scene: bpy.types.Scene, device: str, out_file: Path) -> bool:
    t0 = time.perf_counter()
    try:
        key = enable_device(scene, device)
    except (RuntimeError, ValueError) as exc:
        print(f"BEVEL_DEVICE_MISSING {device}: {exc}", flush=True)
        return False

    out_file.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_file)
    bpy.ops.render.render(write_still=True)

    ok, reason, max_rgb = _verify_rendered_exr(out_file)
    elapsed = time.perf_counter() - t0
    if not ok:
        print(f"BEVEL_DEVICE_FAIL {key}: {reason}", flush=True)
        return False

    print(f"BEVEL_DEVICE_OK {key} max={max_rgb:.4f} {elapsed:.1f}s", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv if argv is None else argv)

    if args.device and args.devices:
        print("BEVEL_DEVICE_ERROR: pass either --device or --devices, not both", file=sys.stderr)
        return 2

    if args.device:
        devices = [args.device.strip().upper()]
    elif args.devices:
        devices = [d.strip().upper() for d in args.devices.split(",") if d.strip()]
    else:
        devices = ["CPU", "CUDA", "OPTIX"]

    if not devices:
        print("BEVEL_DEVICE_ERROR: no devices specified", file=sys.stderr)
        return 2

    if args.out is not None and len(devices) > 1:
        print("BEVEL_DEVICE_ERROR: --out requires a single --device", file=sys.stderr)
        return 2

    scene = bpy.context.scene
    scene.render.resolution_x = 32
    scene.render.resolution_y = 32
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.cycles.samples = max(1, args.samples)
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False

    failed = False
    if args.out is not None:
        if not _run_smoke_render(scene, devices[0], args.out):
            failed = True
    else:
        with tempfile.TemporaryDirectory(prefix="bevel_device_check_") as tmpdir:
            tmp_path = Path(tmpdir)
            for device in devices:
                out_file = tmp_path / f"{device.lower()}.exr"
                if not _run_smoke_render(scene, device, out_file):
                    failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
