#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Build and audit portable zip packages for Bevel releases.

Builds a clean portable zip archive from ``<build_dir>/bin`` (or ``--install-dir``)
into an out-of-repo output directory, writes ``SHA256SUMS.txt`` alongside the
archive, and runs ``tools/bevel/verify_release_manifest.py`` as a mandatory final
gate. If any compliance, license, or forbidden-artifact check fails, the zip is
deleted immediately and packaging fails loudly with a non-zero exit code.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import subprocess
import sys
import zipfile

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BEVEL_TESTS_DIR = _REPO_ROOT / "tests" / "python" / "bevel"
_BEVEL_TOOLS_DIR = _REPO_ROOT / "tools" / "bevel"
for _extra_dir in (_BEVEL_TESTS_DIR, _BEVEL_TOOLS_DIR):
    if str(_extra_dir) not in sys.path:
        sys.path.insert(0, str(_extra_dir))

import bevel_data  # noqa: E402
import verify_release_manifest  # noqa: E402

_CMAKE_FIELD_MAP: tuple[tuple[str, str], ...] = (
    ("cuda_archs", "CYCLES_CUDA_BINARIES_ARCH"),
    ("cuda_nvcc", "CUDA_NVCC_EXECUTABLE"),
    ("optix_include", "OPTIX_INCLUDE_DIR"),
    ("cxx_compiler", "CMAKE_CXX_COMPILER"),
    ("with_dlss", "WITH_DLSS"),
)

_EXCLUDED_TOP_DIRS = frozenset({"tests", "portable"})
_EXCLUDED_ANY_DIRS = frozenset({"__pycache__", "portable"})
_EXCLUDED_SUFFIXES = (".pdb", ".pyc")
_EXCLUDED_TOP_SUFFIXES = (".lib", ".exp")
_EXCLUDED_BUILD_TOOLS = frozenset({
    "makesdna",
    "makesdna.exe",
    "makesrna",
    "makesrna.exe",
    "datatoc",
    "datatoc.exe",
    "datatoc_icon",
    "datatoc_icon.exe",
    "glsl_preprocess",
    "glsl_preprocess.exe",
    "smaa_areatex",
    "smaa_areatex.exe",
    "shader_tool",
    "shader_tool.exe",
    "zstd_compress",
    "zstd_compress.exe",
    "msgfmt",
    "msgfmt.exe",
})

_BEVEL_VERSION_RE = re.compile(
    r"""^\s*BEVEL_VERSION_STRING\s*(?::\s*str)?\s*=\s*["']([^"']+)["']""",
    re.MULTILINE,
)


def read_bevel_version(repo_root: Path) -> str | None:
    """Read ``BEVEL_VERSION_STRING`` from ``intern/cycles/blender/addon/bevel_engine.py``."""
    engine_py = Path(repo_root) / "intern" / "cycles" / "blender" / "addon" / "bevel_engine.py"
    if not engine_py.is_file():
        return None
    text = engine_py.read_text(encoding="utf-8", errors="replace")
    m = _BEVEL_VERSION_RE.search(text)
    return m.group(1).strip() if m else None


class ReleaseAuditError(RuntimeError):
    """Raised when ``verify_release_manifest`` rejects a staged release archive."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        joined = "\n".join(f"  - {err}" for err in self.errors)
        super().__init__(f"Release manifest audit FAILED ({len(self.errors)} error(s)):\n{joined}")


def detect_platform() -> str:
    """Return a normalized platform tag such as ``windows-x64`` or ``macos-arm64``."""
    raw_sys = sys.platform.lower()
    if raw_sys.startswith("win"):
        os_tag = "windows"
    elif raw_sys == "darwin":
        os_tag = "macos"
    elif raw_sys.startswith("linux"):
        os_tag = "linux"
    else:
        os_tag = raw_sys

    raw_arch = platform.machine().lower()
    if raw_arch in ("amd64", "x86_64", "x64"):
        arch_tag = "x64"
    elif raw_arch in ("arm64", "aarch64"):
        arch_tag = "arm64"
    elif raw_arch:
        arch_tag = raw_arch
    else:
        arch_tag = "unknown"

    return f"{os_tag}-{arch_tag}"


def find_executable(install_dir: Path) -> Path:
    """Locate the Bevel or Blender executable inside *install_dir*.

    Supports both branded (``bevel.exe`` / ``bevel`` / ``Bevel.app``) and
    unbranded (``blender.exe`` / ``blender`` / ``Blender.app``) layouts.
    """
    root = Path(install_dir)
    if sys.platform == "win32":
        candidates = ("bevel.exe", "blender.exe", "bevel", "blender")
    elif sys.platform == "darwin":
        candidates = (
            "Bevel.app/Contents/MacOS/Bevel",
            "Bevel.app/Contents/MacOS/Blender",
            "Blender.app/Contents/MacOS/Blender",
            "bevel",
            "blender",
            "bevel.exe",
            "blender.exe",
        )
    else:
        candidates = ("bevel", "blender", "bevel.exe", "blender.exe")

    for rel in candidates:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No bevel or blender executable found in install directory: {root}"
    )


def package_manifest(install_dir: Path) -> list[Path]:
    """Return sorted relative file paths under *install_dir* for packaging.

    Excludes ``portable/`` directories, top-level ``tests/``, ``*.pdb`` debug
    symbols, ``__pycache__/`` directories, ``*.pyc`` bytecode files, and
    Blender build tools (``makesdna``, ``makesrna``, ``datatoc``, ``msgfmt``
    with or without ``.exe``).

    Forbidden proprietary artifacts (such as ``nvngx_dlss*`` or ``rtxdi*``) are
    intentionally NOT silently filtered here so that the mandatory
    ``verify_release_manifest`` gate catches them and fails loudly.
    """
    root = Path(install_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"install directory not found: {root}")
    items: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        is_top = cur == root
        kept_dirs: list[str] = []
        for d in dirnames:
            d_lower = d.lower()
            if d_lower in _EXCLUDED_ANY_DIRS or (is_top and d_lower in _EXCLUDED_TOP_DIRS):
                continue
            d_path = cur / d
            if d_path.is_symlink():
                # Preserve directory symlinks (e.g. macOS framework links) as symlink entries.
                items.append(d_path.relative_to(root))
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in filenames:
            fname_lower = fname.lower()
            if (
                fname_lower.endswith(_EXCLUDED_SUFFIXES)
                or (is_top and fname_lower.endswith(_EXCLUDED_TOP_SUFFIXES))
                or fname_lower in _EXCLUDED_BUILD_TOOLS
            ):
                continue
            items.append((cur / fname).relative_to(root))
    items.sort(key=lambda p: p.as_posix())
    return items


def license_entries(
    repo_root: Path,
    existing_rel_posix: set[str],
) -> list[tuple[Path, Path]]:
    """Return fallback ``(source, dest_rel)`` license/notice files to include in package root.

    Always ensures ``COPYING``, ``NOTICE`` (when present in *repo_root*), and
    ``license/spdx/GPL-3.0-or-later.txt`` (from ``release/license/spdx/`` when
    present in *repo_root*) are placed in the packaged root if not already
    present in *install_dir*, and adds ``license/GPL-license.txt`` from
    ``doc/license/`` if no license directory/files exist in *install_dir*.
    """
    root = Path(repo_root)
    lower_existing = {p.lower() for p in existing_rel_posix}
    entries: list[tuple[Path, Path]] = []

    has_root_copying = any(p == "copying" for p in lower_existing)
    if not has_root_copying:
        repo_copying = root / "COPYING"
        if repo_copying.is_file():
            entries.append((repo_copying, Path("COPYING")))

    has_root_notice = any(p == "notice" for p in lower_existing)
    if not has_root_notice:
        repo_notice = root / "NOTICE"
        if repo_notice.is_file():
            entries.append((repo_notice, Path("NOTICE")))

    has_spdx_gpl3 = any(p == "license/spdx/gpl-3.0-or-later.txt" for p in lower_existing)
    if not has_spdx_gpl3:
        repo_gpl3 = root / "release" / "license" / "spdx" / "GPL-3.0-or-later.txt"
        if repo_gpl3.is_file():
            entries.append((repo_gpl3, Path("license") / "spdx" / "GPL-3.0-or-later.txt"))

    has_license_docs = any(
        p.startswith("license/") or "gpl" in p for p in lower_existing
    )
    if not has_license_docs:
        for fname in ("GPL-license.txt", "GPL3-license.txt"):
            candidate = root / "doc" / "license" / fname
            if candidate.is_file():
                entries.append((candidate, Path("license") / fname))

    entries.sort(key=lambda pair: pair[1].as_posix())
    return entries


def tools_manifest(
    repo_root: Path,
    *,
    include_identity_scenes: bool = False,
) -> list[tuple[Path, Path]]:
    """Return ``(source, dest_under_bevel_tools)`` pairs for release verification tools.

    Bundles ``tests/python/bevel/`` (excluding ``__pycache__/``, ``*.pyc``,
    ``*.pdb``, and ``golden_paths.local.json``) and
    ``tools/bevel/verify_release_manifest.py``. When *include_identity_scenes*
    is True, also includes ``tests/files/render/<category>/`` for scenes in
    ``bevel_data.IDENTITY_SET`` (excluding ``*_renders/``).
    """
    root = Path(repo_root)
    if not root.is_dir():
        raise FileNotFoundError(f"repository root not found: {root}")
    bevel_tests_dir = root / "tests" / "python" / "bevel"
    if not bevel_tests_dir.is_dir():
        raise FileNotFoundError(f"bevel tools directory not found: {bevel_tests_dir}")

    pairs: list[tuple[Path, Path]] = []

    for dirpath, dirnames, filenames in os.walk(bevel_tests_dir):
        dirnames[:] = [
            d for d in dirnames if d.lower() not in _EXCLUDED_ANY_DIRS
        ]
        cur = Path(dirpath)
        for fname in filenames:
            lower = fname.lower()
            if lower.endswith(_EXCLUDED_SUFFIXES) or lower == "golden_paths.local.json":
                continue
            src = cur / fname
            pairs.append((src, src.relative_to(root)))

    audit_script = root / "tools" / "bevel" / "verify_release_manifest.py"
    if audit_script.is_file():
        pairs.append((audit_script, audit_script.relative_to(root)))

    if include_identity_scenes:
        categories = sorted({entry.split("/", 1)[0] for entry in bevel_data.IDENTITY_SET})
        render_root = root / "tests" / "files" / "render"
        for category in categories:
            cat_dir = render_root / category
            if not cat_dir.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(cat_dir):
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not d.endswith("_renders") and d.lower() not in _EXCLUDED_ANY_DIRS
                ]
                cur = Path(dirpath)
                for fname in filenames:
                    if fname.lower().endswith(_EXCLUDED_SUFFIXES):
                        continue
                    src = cur / fname
                    pairs.append((src, src.relative_to(root)))

    pairs.sort(key=lambda pair: pair[1].as_posix())
    return pairs


def _parse_cmake_cache(cmake_cache: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    text = Path(cmake_cache).read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        if "=" not in line:
            continue
        lhs, _, val = line.partition("=")
        key, _, _ = lhs.partition(":")
        entries[key.strip()] = val.strip()
    return entries


_CMAKE_FALSE = frozenset({"OFF", "0", "FALSE", "NO", "N", "IGNORE", "NOTFOUND", ""})


def check_cuda_build_serial(cmake_cache: Path) -> None:
    """Raise ``RuntimeError`` when *cmake_cache* has ``WITH_CYCLES_CUDA_BUILD_SERIAL`` off.

    # BEVEL: BUILD-SERIAL -- with serial off Cycles compiles every CUDA/OptiX kernel with
    ``nvcc --split-compile``, which changes kernel codegen and made a 4K product benchmark ~3 % slower; a
    build dir configured before ``bevel_developer.cmake`` forced it ON keeps the cached OFF.
    A cache without the key (CUDA kernels not configured) is accepted.
    """
    entries = _parse_cmake_cache(Path(cmake_cache))
    value = entries.get("WITH_CYCLES_CUDA_BUILD_SERIAL")
    if value is None:
        return
    upper = value.strip().upper()
    if upper in _CMAKE_FALSE or upper.endswith("-NOTFOUND"):
        raise RuntimeError(
            f"Refusing to package: {cmake_cache} has WITH_CYCLES_CUDA_BUILD_SERIAL={value} "
            "(nvcc --split-compile kernels, slower codegen). Reconfigure the build dir with "
            "build_files/cmake/config/bevel_developer.cmake (BEVEL_CMAKE_ARGS) and rebuild."
        )


def git_is_dirty(repo_root: Path) -> bool:
    """Return True if *repo_root* is a git worktree with uncommitted changes."""
    root = Path(repo_root)
    if not (root / ".git").exists():
        return False
    proc = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    return bool(proc.stdout.strip())


def git_short_sha(repo_root: Path) -> str | None:
    """Return the 12-char git HEAD commit hash of *repo_root* (or None)."""
    root = Path(repo_root)
    if not (root / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return None


_CUDA_VER_RE = re.compile(r"(?:^|/)(?:v|cuda[-_])(\d+\.\d+(?:\.\d+)?)(?:/|$)", re.IGNORECASE)

_PLATFORM_LIB_SUBDIRS: dict[str, tuple[str, ...]] = {
    "windows_x64": ("windows_x64", "win64_vc15"),
    "windows_arm64": ("windows_arm64",),
    "macos_arm64": ("macos_arm64",),
    "macos_x64": ("macos_x64",),
    "linux_x64": ("linux_x64", "linux_centos7_x86_64"),
    "linux_arm64": ("linux_arm64",),
}


def _basename_any_os(raw_path: str) -> str:
    return PurePosixPath(raw_path.replace("\\", "/")).name


def _sanitize_cmake_field(
    field: str,
    raw: str | None,
    entries: dict[str, str],
) -> str | None:
    """Sanitize CMakeCache values so absolute host/user paths never enter build info."""
    if raw is not None:
        raw = raw.strip()
        if not raw or raw.upper().endswith("-NOTFOUND") or raw.upper() == "NOTFOUND":
            raw = None

    if field == "cxx_compiler":
        comp_id = entries.get("CMAKE_CXX_COMPILER_ID", "").strip()
        comp_ver = entries.get("CMAKE_CXX_COMPILER_VERSION", "").strip()
        if comp_id:
            return f"{comp_id} {comp_ver}".strip()
        return _basename_any_os(raw) if raw else None

    if field == "cuda_nvcc":
        if not raw:
            return None
        base = _basename_any_os(raw)
        cuda_ver = entries.get("CMAKE_CUDA_COMPILER_VERSION", "").strip()
        if not cuda_ver:
            m = _CUDA_VER_RE.search(raw.replace("\\", "/"))
            if m:
                cuda_ver = m.group(1)
        return f"{base} ({cuda_ver})" if cuda_ver else base

    if field == "optix_include":
        return "configured" if raw else None

    return raw


def detect_lib_revision(repo_root: Path, platform_tag: str | None = None) -> str | None:
    """Return the git HEAD revision of ``lib/<platform>`` matching *platform_tag*."""
    lib_root = Path(repo_root) / "lib"
    if not lib_root.is_dir():
        return None
    norm_plat = (platform_tag or detect_platform()).lower().replace("-", "_")
    candidates = _PLATFORM_LIB_SUBDIRS.get(norm_plat, (norm_plat,))
    for subdir_name in candidates:
        lib_dir = lib_root / subdir_name
        if not lib_dir.is_dir():
            continue
        if (lib_dir / ".git").exists():
            proc = subprocess.run(
                ["git", "-C", str(lib_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        deps_md = lib_dir / "deps.md"
        if deps_md.is_file():
            lines = deps_md.read_text(encoding="utf-8", errors="replace").splitlines()
            if lines:
                return lines[0].strip()
    return None


def build_info(
    version: dict[str, str],
    cmake_cache: Path | None,
    name: str = "bevel",
    *,
    bevel_version: str | None = None,
    platform_tag: str | None = None,
    executable: str | None = None,
    dirty: bool = False,
    lib_revision: str | None = None,
    include_tools: bool = False,
    nvrtc_bundled: bool = False,
) -> dict:
    """Build the ``bevel_build_info.json`` metadata dictionary."""
    cmake_vals: dict[str, str | None] = {field: None for field, _ in _CMAKE_FIELD_MAP}
    if cmake_cache is not None:
        cache_path = Path(cmake_cache)
        if not cache_path.is_file():
            raise FileNotFoundError(f"CMakeCache.txt not found: {cache_path}")
        entries = _parse_cmake_cache(cache_path)
        for field, cmake_key in _CMAKE_FIELD_MAP:
            cmake_vals[field] = _sanitize_cmake_field(field, entries.get(cmake_key), entries)

    return {
        "name": name,
        "version": version["version"],
        "bevel_version": bevel_version,
        "blender_base_version": version["version"],
        "build_hash": version["build_hash"],
        "build_branch": version["build_branch"],
        "build_date": version["build_date"],
        "platform": platform_tag or detect_platform(),
        "executable": executable,
        "cuda_archs": cmake_vals["cuda_archs"],
        "cuda_nvcc": cmake_vals["cuda_nvcc"],
        "optix_include": cmake_vals["optix_include"],
        "cxx_compiler": cmake_vals["cxx_compiler"],
        "with_dlss": cmake_vals["with_dlss"],
        "dirty": bool(dirty),
        "lib_revision": lib_revision,
        "include_tools": bool(include_tools),
        "nvrtc_bundled": bool(nvrtc_bundled),
        "created": datetime.now(timezone.utc).isoformat(),
    }


def _write_path_to_zip(zf: zipfile.ZipFile, src: Path, arcname: str) -> None:
    """Write *src* to *zf*, preserving POSIX file/directory symlinks via ZipInfo."""
    if src.is_symlink():
        target = os.readlink(src)
        zi = zipfile.ZipInfo(arcname)
        zi.create_system = 3  # Unix / POSIX
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zi.compress_type = zipfile.ZIP_STORED
        zf.writestr(zi, target.encode("utf-8"))
        return
    zf.write(src, arcname=arcname)


def resolve_build_install_dir(build_dir: Path) -> Path:
    """Resolve the installed binary directory from a CMake build directory.

    Uses ``<build_dir>/bin`` when it contains an executable, falling back to
    multi-config ``<build_dir>/bin/Release`` (e.g. Visual Studio / Xcode).
    """
    bin_dir = Path(build_dir) / "bin"
    try:
        find_executable(bin_dir)
        return bin_dir
    except FileNotFoundError:
        release_dir = bin_dir / "Release"
        if release_dir.is_dir():
            try:
                find_executable(release_dir)
                return release_dir
            except FileNotFoundError:
                pass
    return bin_dir


def verify_archive(
    zip_path: Path,
    *,
    require_gpl3_and_notice: bool = False,
) -> list[str]:
    """Run ``verify_release_manifest`` against *zip_path* and return any errors."""
    target = Path(zip_path)
    entries = verify_release_manifest.list_entries(target)
    errors = verify_release_manifest.audit_entries(
        entries,
        allow_nvrtc=False,
        require_gpl3_and_notice=require_gpl3_and_notice,
    )
    errors.extend(verify_release_manifest.inspect_user_path_leaks(target))
    return errors


def write_sha256sums(
    zip_path: Path,
    sums_path: Path | None = None,
    *,
    extra_archives: list[Path] | None = None,
) -> Path:
    """Compute SHA-256 of *zip_path* (and any *extra_archives*) and write ``SHA256SUMS.txt``."""
    archive = Path(zip_path)
    out_sums = Path(sums_path) if sums_path is not None else archive.parent / "SHA256SUMS.txt"
    archives = [archive] + [Path(p) for p in (extra_archives or [])]
    lines = [
        f"{verify_release_manifest.sha256_file(p)}  {p.name}\n"
        for p in archives
    ]
    out_sums.write_text("".join(lines), encoding="utf-8")
    return out_sums


# BEVEL: BV-B10-3 begin
# Stock GPU kernel modules and their Bevel kernel variant (loaded only while a Bevel kernel feature
# is active). A package missing a variant would fail renders with the feature enabled.
_BEVEL_VARIANT_OF = (
    (re.compile(r"^kernel_sm_(\d+)\.cubin\.zst$"), r"kernel_bevel_sm_\1.cubin.zst"),
    (re.compile(r"^kernel_compute_(\d+)\.ptx\.zst$"), r"kernel_bevel_compute_\1.ptx.zst"),
    (re.compile(r"^kernel_optix\.ptx\.zst$"), "kernel_optix_bevel.ptx.zst"),
    (re.compile(r"^kernel_optix_mnee\.ptx\.zst$"), "kernel_optix_mnee_bevel.ptx.zst"),
    (
        re.compile(r"^kernel_optix_shader_raytrace\.ptx\.zst$"),
        "kernel_optix_shader_raytrace_bevel.ptx.zst",
    ),
)


_CUDA_KERNEL_RE = re.compile(
    r"^kernel_(?:bevel_)?(?:sm|compute)_\d+\.(?:cubin|ptx)(?:\.zst)?$"
)
_BEVEL_SPECIALIZED_CU_REL = "source/kernel/device/cuda/bevel_shade_specialized.cu"


def missing_bevel_kernel_variants(manifest: list[Path]) -> list[str]:
    """Bevel variant kernel files missing next to their stock module in *manifest*."""
    present = {p.as_posix() for p in manifest}
    missing = []
    for rel in sorted(present):
        parent, _, name = rel.rpartition("/")
        for pattern, variant in _BEVEL_VARIANT_OF:
            if pattern.match(name):
                want = (parent + "/" if parent else "") + pattern.sub(variant, name)
                if want not in present:
                    missing.append(want)
    return missing


def missing_bevel_cuda_sources(manifest: list[Path]) -> list[str]:
    """Return required NVRTC specialization CUDA sources missing when CUDA kernels are present."""
    present = {p.as_posix() for p in manifest}
    cuda_roots: set[str] = set()
    has_unrooted_cuda = False
    for rel in present:
        parent, _, name = rel.rpartition("/")
        if not _CUDA_KERNEL_RE.match(name):
            continue
        if parent == "lib":
            cuda_roots.add("")
        elif parent.endswith("/lib"):
            cuda_roots.add(parent[:-4])
        else:
            has_unrooted_cuda = True

    missing: list[str] = []
    for root in sorted(cuda_roots):
        want = (root + "/" if root else "") + _BEVEL_SPECIALIZED_CU_REL
        if want not in present:
            missing.append(want)
    if has_unrooted_cuda and not any(p.endswith(_BEVEL_SPECIALIZED_CU_REL) for p in present):
        missing.append(_BEVEL_SPECIALIZED_CU_REL)
    return missing
# BEVEL: BV-B10-3 end


def build_package(
    install_dir: Path,
    repo_root: Path,
    out_dir: Path,
    *,
    name: str = "bevel",
    bevel_version: str | None = None,
    cmake_cache: Path | None = None,
    include_tools: bool = False,
    include_identity_scenes: bool = False,
    platform_tag: str | None = None,
    version_text: str | None = None,
    allow_dirty: bool = False,
) -> Path:
    """Create, verify, and checksum a portable Bevel zip package.

    Refuses to write inside *repo_root*. Runs ``verify_release_manifest`` as a
    mandatory final gate; if verification fails, deletes the archive before
    raising ``ReleaseAuditError``.
    """
    install_path = Path(install_dir)
    repo_path = Path(repo_root)
    out_path = Path(out_dir)

    bevel_data.check_out_dir_outside_repo(out_path, repo_path)
    if cmake_cache is not None and Path(cmake_cache).is_file():
        check_cuda_build_serial(Path(cmake_cache))

    dirty = git_is_dirty(repo_path)
    if dirty:
        if not allow_dirty:
            raise RuntimeError(
                f"Refusing to package dirty git tree at {repo_path}; "
                "commit/stash changes or pass --allow-dirty"
            )
        print(f"WARNING: packaging dirty git tree at {repo_path}", file=sys.stderr, flush=True)

    manifest = package_manifest(install_path)
    # BEVEL: BV-B10-3 begin
    missing_variants = missing_bevel_kernel_variants(manifest)
    if missing_variants:
        raise RuntimeError(
            "Bevel kernel variant files missing from the install: " + ", ".join(missing_variants)
        )
    missing_cuda_sources = missing_bevel_cuda_sources(manifest)
    if missing_cuda_sources:
        raise RuntimeError(
            "Required Bevel NVRTC specialization source missing from the install: "
            + ", ".join(missing_cuda_sources)
        )
    # BEVEL: BV-B10-3 end

    exe_path: Path | None = None
    try:
        exe_path = find_executable(install_path)
    except FileNotFoundError:
        if version_text is None:
            raise

    if version_text is None:
        assert exe_path is not None
        proc = subprocess.run(
            [str(exe_path), "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        version_text = proc.stdout

    version = bevel_data.parse_blender_version(version_text)
    base_ver = version["version"].split()[0]
    detected_bevel_ver = read_bevel_version(repo_path)
    resolved_bevel_ver = bevel_version or detected_bevel_ver
    if bevel_version is not None:
        pkg_ver = bevel_version
    elif name == "bevel" and detected_bevel_ver is not None:
        pkg_ver = detected_bevel_ver
    else:
        pkg_ver = base_ver

    raw_hash = version["build_hash"].strip()
    if not raw_hash or raw_hash.lower() == "unknown":
        raw_hash = git_short_sha(repo_path) or "unknown"
    short_sha = raw_hash[:12]

    plat = platform_tag or detect_platform()
    root_name = f"{name}-{pkg_ver}-{short_sha}"
    exe_rel = exe_path.relative_to(install_path).as_posix() if exe_path is not None else None

    lib_rev = detect_lib_revision(repo_path, platform_tag=plat)
    info = build_info(
        version,
        cmake_cache,
        name=name,
        bevel_version=resolved_bevel_ver,
        platform_tag=plat,
        executable=exe_rel,
        dirty=dirty,
        lib_revision=lib_rev,
        include_tools=include_tools,
        nvrtc_bundled=False,
    )

    existing_rel_posix = {rel.as_posix() for rel in manifest}
    extra_licenses = license_entries(repo_path, existing_rel_posix)
    tools = (
        tools_manifest(repo_path, include_identity_scenes=include_identity_scenes)
        if include_tools
        else []
    )

    # Enforce strict V1.0 GPL-3.0-or-later + NOTICE verification whenever
    # packaging from a full Bevel repo, an install with SPDX licenses/NOTICE,
    # or an explicit --bevel-version release invocation.
    lower_existing = {p.lower() for p in existing_rel_posix}
    strict_v1_licenses = (
        bevel_version is not None
        or (repo_path / "NOTICE").is_file()
        or (repo_path / "release" / "license" / "spdx" / "GPL-3.0-or-later.txt").is_file()
        or "notice" in lower_existing
        or "license/spdx/gpl-3.0-or-later.txt" in lower_existing
    )

    out_path.mkdir(parents=True, exist_ok=True)
    zip_path = out_path / f"{root_name}-{plat}.zip"

    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            written_arcnames: set[str] = set()
            for rel in manifest:
                arc = f"{root_name}/{rel.as_posix()}"
                _write_path_to_zip(zf, install_path / rel, arcname=arc)
                written_arcnames.add(arc.lower())
            for src, dest_rel in extra_licenses:
                arc = f"{root_name}/{dest_rel.as_posix()}"
                if arc.lower() not in written_arcnames:
                    _write_path_to_zip(zf, src, arcname=arc)
                    written_arcnames.add(arc.lower())
            zf.writestr(
                f"{root_name}/bevel_build_info.json",
                json.dumps(info, indent=2, sort_keys=True) + "\n",
            )
            for src, dest_rel in tools:
                _write_path_to_zip(zf, src, arcname=f"{root_name}/bevel_tools/{dest_rel.as_posix()}")

        audit_errors = verify_archive(
            zip_path,
            require_gpl3_and_notice=strict_v1_licenses,
        )
        if audit_errors:
            raise ReleaseAuditError(audit_errors)
    except BaseException:
        if zip_path.exists():
            zip_path.unlink()
        raise

    write_sha256sums(zip_path)
    return zip_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and audit a portable Bevel zip package"
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--install-dir",
        type=Path,
        help="Path to installed binary directory (e.g. <build_dir>/bin)",
    )
    src_group.add_argument(
        "--build-dir",
        type=Path,
        help="Path to CMake build directory (uses <build_dir>/bin and optional CMakeCache.txt)",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory outside the git repository for the zip and SHA256SUMS.txt",
    )
    parser.add_argument(
        "--name",
        default="bevel",
        help="Package prefix name (default: bevel)",
    )
    parser.add_argument(
        "--bevel-version",
        default=None,
        help="Bevel release version string (default: read BEVEL_VERSION_STRING from bevel_engine.py)",
    )
    parser.add_argument(
        "--platform",
        default=None,
        help="Override platform tag (default: auto-detected, e.g. windows-x64)",
    )
    parser.add_argument(
        "--cmake-cache",
        type=Path,
        default=None,
        help="Optional CMakeCache.txt path for build metadata",
    )
    parser.add_argument(
        "--include-tools",
        action="store_true",
        default=False,
        help="Bundle tests/python/bevel/ and verify_release_manifest.py under bevel_tools/",
    )
    parser.add_argument(
        "--include-identity-scenes",
        action="store_true",
        default=False,
        help="When --include-tools is set, also bundle IDENTITY_SET render scenes",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        default=False,
        help="Allow packaging when the git working tree has uncommitted changes",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root path (default: auto-detected)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.build_dir is not None:
        install_dir = resolve_build_install_dir(args.build_dir)
        cmake_cache = args.cmake_cache
        if cmake_cache is None:
            candidate = args.build_dir / "CMakeCache.txt"
            if candidate.is_file():
                cmake_cache = candidate
    else:
        install_dir = args.install_dir
        cmake_cache = args.cmake_cache

    try:
        zip_path = build_package(
            install_dir=install_dir,
            repo_root=args.repo_root,
            out_dir=args.out,
            name=args.name,
            bevel_version=args.bevel_version,
            cmake_cache=cmake_cache,
            include_tools=args.include_tools,
            include_identity_scenes=args.include_identity_scenes,
            platform_tag=args.platform,
            allow_dirty=args.allow_dirty,
        )
    except (ReleaseAuditError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(zip_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
