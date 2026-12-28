#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Audit a Bevel release directory or archive before publishing.

Fails loudly if any proprietary SDK binary, debug symbol, personal config dir,
or missing GPL license notice is found. Optionally generates SHA256SUMS.
"""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("NVIDIA DLSS binary/SDK", re.compile(r"(^|/)nvngx_dlss[^/]*", re.IGNORECASE)),
    ("NVIDIA RTXDI file", re.compile(r"(^|/)rtxdi", re.IGNORECASE)),
    ("OptiX SDK header", re.compile(r"(^|/)optix_[^/]*\.h$", re.IGNORECASE)),
    ("Debug symbol file", re.compile(r"\.pdb$", re.IGNORECASE)),
    ("Local portable config directory", re.compile(r"(^|/)portable(/|$)", re.IGNORECASE)),
    ("Local golden scene map", re.compile(r"golden_paths\.local\.json$", re.IGNORECASE)),
    ("Local gate scene map", re.compile(r"gate_scenes\.local\.json$", re.IGNORECASE)),
    ("Python bytecode cache", re.compile(r"(^|/)__pycache__(/|$)|\.pyc$", re.IGNORECASE)),
    ("Legacy rb_ test/file artifact", re.compile(r"(^|/)rb_", re.IGNORECASE)),
    ("Bevel NVRTC kernel cache", re.compile(r"\.bvcs$", re.IGNORECASE)),
    ("Bevel temporal render cache", re.compile(r"(^|/)\.bevel_temporal(/|$)", re.IGNORECASE)),
    ("Blender build tool binary", re.compile(r"(^|/)(?:makesdna|makesrna|datatoc|datatoc_icon|glsl_preprocess|smaa_areatex|shader_tool|zstd_compress|msgfmt)(?:\.exe)?$", re.IGNORECASE)),
]

# Detect embedded local developer paths inside shipped executables and OSL bytecode.
EMBEDDED_USER_PATH_RE = re.compile(
    rb"(?:[A-Za-z]:[/\\]Users[/\\][A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)[^\x00\r\n\"'<>]{0,120}"
)
# Known upstream Blender startup.blend / prebuilt-dependency buildbot strings embedded in stock binaries.
_UPSTREAM_BLENDER_EMBEDDED_PATH_MARKERS: tuple[bytes, ...] = (
    rb"Blender Institute\GPencil 2.8\Proposals\preview_grease_pencil",
    rb"AppData\Local\Temp\copybuffer.blend",
    b"/ho" + b"me/blender/",
    b"/Us" + b"ers/blender/",
)
USER_PATH_SCAN_NAMES = frozenset({"bevel.exe", "bevel", "blender.exe", "blender"})

# Proprietary NVIDIA NVRTC runtime libraries are blocked by default so pure-FOSS
# release zips never accidentally ship them; allowed only with `--allow-nvrtc`.
NVRTC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("NVIDIA NVRTC runtime DLL", re.compile(r"(^|/)nvrtc64_[^/]*\.dll$", re.IGNORECASE)),
    ("NVIDIA NVRTC builtins DLL", re.compile(r"(^|/)nvrtc-builtins64_[^/]*\.dll$", re.IGNORECASE)),
    ("NVIDIA NVRTC runtime shared library", re.compile(r"(^|/)libnvrtc\.so(?:\.[^/]*)?$", re.IGNORECASE)),
    ("NVIDIA NVRTC builtins shared library", re.compile(r"(^|/)libnvrtc-builtins\.so(?:\.[^/]*)?$", re.IGNORECASE)),
]

# Require a root/top-level GPL license file (depth <= 2 under archive root,
# or under a macOS .app bundle's Contents/Resources/text/ directory), so nested
# third-party files like 5.3/python/lib/LICENSE.txt cannot satisfy the GPL gate.
TOP_LEVEL_GPL_LICENSE_RE = re.compile(
    r"^(?:(?:[^/]+\.app/)?contents/resources/text/)?"
    r"(?:copying(?:\.txt)?|gpl[^/]*|license/(?:spdx/)?gpl[^/]*)$",
    re.IGNORECASE,
)

SPDX_GPL3_LICENSE_RE = re.compile(
    r"^(?:(?:[^/]+\.app/)?contents/resources/text/)?"
    r"license/spdx/gpl-3\.0-or-later\.txt$",
    re.IGNORECASE,
)

TOP_LEVEL_NOTICE_RE = re.compile(
    r"^(?:(?:[^/]+\.app/)?contents/resources/text/)?"
    r"notice(?:\.txt)?$",
    re.IGNORECASE,
)

# BEVEL: P0-OPTIX-OSL-PTX begin
PTX_VERSION_RE = re.compile(r"^\s*\.version\s+(\d+)\.(\d+)\b", re.MULTILINE)
MAX_COMPAT_PTX_VERSION: tuple[int, int] = (8, 9)
# BEVEL: P0-OPTIX-OSL-PTX end


def _strip_archive_root(norm_entries: list[str]) -> list[str]:
    if not norm_entries:
        return []
    split_entries = [e.split("/", 1) for e in norm_entries]
    if all(len(parts) == 2 for parts in split_entries):
        roots = {parts[0] for parts in split_entries}
        if len(roots) == 1:
            return [parts[1] for parts in split_entries]
    return norm_entries


def _normalized_rel_entries(entries: list[str]) -> list[str]:
    norm_entries = [e.replace("\\", "/").lstrip("./").lower() for e in entries if e]
    return _strip_archive_root(norm_entries)


def has_top_level_gpl_license(entries: list[str]) -> bool:
    rel_entries = _normalized_rel_entries(entries)
    return any(TOP_LEVEL_GPL_LICENSE_RE.match(e) is not None for e in rel_entries)


def has_spdx_gpl3_license(entries: list[str]) -> bool:
    rel_entries = _normalized_rel_entries(entries)
    return any(SPDX_GPL3_LICENSE_RE.match(e) is not None for e in rel_entries)


def has_top_level_notice(entries: list[str]) -> bool:
    rel_entries = _normalized_rel_entries(entries)
    return any(TOP_LEVEL_NOTICE_RE.match(e) is not None for e in rel_entries)


def list_entries(target: Path) -> list[str]:
    if target.is_dir():
        return sorted(
            p.relative_to(target).as_posix()
            for p in target.rglob("*")
            if p.is_file()
        )
    lower = target.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(target, "r") as zf:
            return sorted(i.filename.replace("\\", "/") for i in zf.infolist() if not i.is_dir())
    if lower.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
        with tarfile.open(target, "r:*") as tf:
            return sorted(m.name.replace("\\", "/").lstrip("./") for m in tf.getmembers() if m.isfile())
    raise ValueError(f"Unsupported release artifact format: {target}")


def audit_entries(
    entries: list[str],
    *,
    allow_nvrtc: bool = False,
    require_gpl3_and_notice: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not entries:
        return ["Release artifact is empty."]

    for entry in entries:
        for label, pat in FORBIDDEN_PATTERNS:
            if pat.search(entry):
                errors.append(f"Forbidden {label}: {entry}")
        if not allow_nvrtc:
            for label, pat in NVRTC_PATTERNS:
                if pat.search(entry):
                    errors.append(
                        f"Forbidden {label} (pass --allow-nvrtc only for intentional NVRTC-bundled packages): {entry}"
                    )

    if not has_top_level_gpl_license(entries):
        errors.append("Missing GPL license (top-level COPYING or license/GPL*) in release artifact.")

    if require_gpl3_and_notice:
        if not has_spdx_gpl3_license(entries):
            errors.append(
                "Missing explicit GPL v3 license text (license/spdx/GPL-3.0-or-later.txt) in release artifact."
            )
        if not has_top_level_notice(entries):
            errors.append("Missing top-level NOTICE file in release artifact.")

    return errors


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# BEVEL: P0-OPTIX-OSL-PTX begin
def _decompress_zstd_prefix(raw: bytes, max_bytes: int = 65536) -> bytes | None:
    """Decompress the leading header bytes of a .zst stream using stdlib, zstandard, or zstd CLI."""
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]
        return stdlib_zstd.decompress(raw)[:max_bytes]
    except Exception:
        pass

    try:
        import zstandard
        dctx = zstandard.ZstdDecompressor()
        with dctx.stream_reader(io.BytesIO(raw)) as reader:
            return reader.read(max_bytes)
    except Exception:
        pass

    zstd_exe = shutil.which("zstd")
    if zstd_exe:
        try:
            proc = subprocess.run(
                [zstd_exe, "-dc"],
                input=raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout[:max_bytes]
        except Exception:
            pass
    return None


def parse_ptx_version(ptx_text: str) -> tuple[int, int] | None:
    match = PTX_VERSION_RE.search(ptx_text)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _iter_ptx_payloads(target: Path):
    """Yield `(entry_name, raw_bytes, is_zst)` for every `*.ptx.zst` (or `*.ptx`) in target."""
    if target.is_dir():
        for p in sorted(target.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(target).as_posix()
            lower = rel.lower()
            if lower.endswith(".ptx.zst"):
                yield rel, p.read_bytes(), True
            elif lower.endswith(".ptx"):
                yield rel, p.read_bytes(), False
        return

    lower_target = target.name.lower()
    if lower_target.endswith(".zip"):
        with zipfile.ZipFile(target, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                rel = info.filename.replace("\\", "/")
                lower = rel.lower()
                if lower.endswith(".ptx.zst"):
                    yield rel, zf.read(info), True
                elif lower.endswith(".ptx"):
                    yield rel, zf.read(info), False
        return

    if lower_target.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
        with tarfile.open(target, "r:*") as tf:
            for member in sorted(tf.getmembers(), key=lambda m: m.name):
                if not member.isfile():
                    continue
                rel = member.name.replace("\\", "/").lstrip("./")
                lower = rel.lower()
                if lower.endswith(".ptx.zst") or lower.endswith(".ptx"):
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        yield rel, extracted.read(), lower.endswith(".ptx.zst")


def inspect_ptx_versions(target: Path) -> dict[str, object]:
    """Inspect all `*.ptx.zst` (and `*.ptx`) entries in `target` and summarize PTX `.version`."""
    versions: dict[str, tuple[int, int]] = {}
    unreadable: list[str] = []
    for rel, raw, is_zst in _iter_ptx_payloads(target):
        if is_zst:
            prefix = _decompress_zstd_prefix(raw)
            if prefix is None:
                unreadable.append(rel)
                continue
        else:
            prefix = raw[:65536]
        text = prefix.decode("utf-8", errors="ignore")
        ver = parse_ptx_version(text)
        if ver is None:
            unreadable.append(rel)
        else:
            versions[rel] = ver

    max_version = max(versions.values()) if versions else None
    incompatible = sorted(
        name for name, ver in versions.items() if ver > MAX_COMPAT_PTX_VERSION
    )
    return {
        "ptx_count": len(versions) + len(unreadable),
        "parsed_count": len(versions),
        "versions": versions,
        "max_version": max_version,
        "incompatible": incompatible,
        "unreadable": unreadable,
    }


def format_ptx_version(version: tuple[int, int] | None) -> str:
    if version is None:
        return "none"
    return f"{version[0]}.{version[1]}"
# BEVEL: P0-OPTIX-OSL-PTX end


def _is_user_path_scan_entry(rel: str) -> bool:
    lower = rel.lower()
    name = lower.rsplit("/", 1)[-1]
    return name in USER_PATH_SCAN_NAMES or lower.endswith(".oso")


def inspect_user_path_leaks(target: Path) -> list[str]:
    """Scan shipped executables and OSL bytecode in `target` for embedded local user paths."""
    leaks: list[str] = []

    def _check_bytes(rel: str, data: bytes) -> None:
        for m in EMBEDDED_USER_PATH_RE.finditer(data):
            raw = m.group(0)
            if any(marker in raw for marker in _UPSTREAM_BLENDER_EMBEDDED_PATH_MARKERS):
                continue
            sample = raw.decode("ascii", errors="replace")
            leaks.append(f"Embedded local user path in {rel}: {sample}")
            return

    if target.is_dir():
        for p in sorted(target.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(target).as_posix()
            if _is_user_path_scan_entry(rel):
                _check_bytes(rel, p.read_bytes())
        return leaks

    lower_target = target.name.lower()
    if lower_target.endswith(".zip"):
        with zipfile.ZipFile(target, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                rel = info.filename.replace("\\", "/")
                if _is_user_path_scan_entry(rel):
                    _check_bytes(rel, zf.read(info))
        return leaks

    if lower_target.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
        with tarfile.open(target, "r:*") as tf:
            for member in sorted(tf.getmembers(), key=lambda m: m.name):
                if not member.isfile():
                    continue
                rel = member.name.replace("\\", "/").lstrip("./")
                if _is_user_path_scan_entry(rel):
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        _check_bytes(rel, extracted.read())
    return leaks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Bevel release artifacts")
    parser.add_argument("target", type=Path, help="Release directory, .zip, or .tar.xz")
    parser.add_argument("--write-sha256", type=Path, help="Optional output path for SHA256SUMS line")
    parser.add_argument(
        "--allow-nvrtc",
        action="store_true",
        default=False,
        help="Allow optional bundled nvrtc64_*.dll / nvrtc-builtins64_*.dll runtime DLLs",
    )
    parser.add_argument(
        "--legacy-license-check",
        action="store_true",
        default=False,
        help="Skip strict V1.0 license/spdx/GPL-3.0-or-later.txt and NOTICE presence checks",
    )
    parser.add_argument(
        "--strict-ptx-compat",
        action="store_true",
        default=False,
        help=(
            "Fail if any packaged *.ptx.zst/*.ptx exceeds PTX 8.9 "
            "(R580-R595 OptiX OSL requires CUDA 12.9.x PTX <= 8.9)"
        ),
    )
    args = parser.parse_args(argv)

    entries = list_entries(args.target)
    errors = audit_entries(
        entries,
        allow_nvrtc=args.allow_nvrtc,
        require_gpl3_and_notice=not args.legacy_license_check,
    )
    errors.extend(inspect_user_path_leaks(args.target))

    ptx_info = inspect_ptx_versions(args.target)
    ptx_count = int(ptx_info["ptx_count"])
    max_ptx = ptx_info["max_version"]
    incompatible_ptx: list[str] = list(ptx_info["incompatible"])
    unreadable_ptx: list[str] = list(ptx_info["unreadable"])

    if incompatible_ptx:
        msg = (
            f"Packaged PTX max .version {format_ptx_version(max_ptx)} exceeds 8.9 "
            f"({len(incompatible_ptx)}/{ptx_count} file(s), e.g. {incompatible_ptx[0]}): "
            "R580-R595 OptiX OSL requires CUDA 12.9.x (PTX <= 8.9)."
        )
        if args.strict_ptx_compat:
            errors.append(msg)
        else:
            print(f"WARNING: {msg}", file=sys.stderr)
    elif unreadable_ptx:
        msg = (
            f"Unable to parse PTX .version for {len(unreadable_ptx)}/{ptx_count} file(s) "
            f"(e.g. {unreadable_ptx[0]})."
        )
        if args.strict_ptx_compat:
            errors.append(msg)
        else:
            print(f"WARNING: {msg}", file=sys.stderr)

    if errors:
        print(f"Release manifest audit FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    ptx_summary = (
        f", PTX={ptx_count} file(s) max .version {format_ptx_version(max_ptx)}"
        if ptx_count > 0
        else ""
    )
    print(f"Release manifest audit PASSED ({len(entries)} files checked{ptx_summary}).")
    if args.write_sha256 and args.target.is_file():
        digest = sha256_file(args.target)
        args.write_sha256.write_text(f"{digest}  {args.target.name}\n", encoding="utf-8")
        print(f"Wrote SHA256SUMS: {digest}  {args.target.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
