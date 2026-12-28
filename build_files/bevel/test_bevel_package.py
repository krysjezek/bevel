#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for build_files/bevel/bevel_package.py."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "tests" / "python" / "bevel"))
sys.path.insert(0, str(REPO / "tools" / "bevel"))

import bevel_data as D  # noqa: E402
import bevel_package as P  # noqa: E402

SAMPLE_VERSION_TEXT = (
    "Bevel 5.3.0\n"
    "\tbuild date: 2026-12-01\n"
    "\tbuild time: 12:00:00\n"
    "\tbuild commit date: 2026-12-01\n"
    "\tbuild commit time: 11:30\n"
    "\tbuild hash: 924ce5de8198abcd\n"
    "\tbuild branch: bevel/p0-foundation\n"
    "\tbuild platform: Windows\n"
    "\tbuild type: Release\n"
    "\tbuild c flags: /W3 /O2\n"
    "\tbuild c++ flags: /W3 /O2\n"
    "\tbuild system: CMake\n"
)


def _make_fake_install(
    root: Path,
    *,
    exe_name: str = "bevel.exe",
    include_license: bool = True,
    extra_files: list[str] | None = None,
) -> Path:
    files = [
        exe_name,
        "bevel.pdb",
        "5.3/scripts/addons_core/cycles/bevel_ui.py",
        "5.3/scripts/addons_core/cycles/lib/kernel_sm_86.cubin.zst",
        "5.3/scripts/addons_core/cycles/lib/kernel_sm_89.cubin.zst",
        "5.3/scripts/addons_core/cycles/lib/kernel_optix.ptx.zst",
        # BEVEL: BV-B10-3 begin
        "5.3/scripts/addons_core/cycles/lib/kernel_bevel_sm_86.cubin.zst",
        "5.3/scripts/addons_core/cycles/lib/kernel_bevel_sm_89.cubin.zst",
        "5.3/scripts/addons_core/cycles/lib/kernel_optix_bevel.ptx.zst",
        "5.3/scripts/addons_core/cycles/source/kernel/device/cuda/bevel_shade_specialized.cu",
        # BEVEL: BV-B10-3 end
        "5.3/scripts/x/__pycache__/a.cpython-313.pyc",
        "5.3/scripts/x/loose.pyc",
        "5.3/portable/local_state.txt",
        "tests/cycles_bevel_test.exe",
        "portable/config/userpref.blend",
    ]
    if include_license:
        files.append("license/GPL-license.txt")
    if extra_files:
        files.extend(extra_files)
    for rel in files:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub-content")
    return root


def _make_fake_repo(root: Path, *, include_licenses: bool = True) -> Path:
    files = [
        "tests/python/bevel/bevel_data.py",
        "tests/python/bevel/bevel_measure.py",
        "tests/python/bevel/test_bevel_data.py",
        "tests/python/bevel/__pycache__/bevel_data.cpython-313.pyc",
        "tests/python/bevel/repeat_floor.json",
        "tests/python/bevel/golden_paths.example.json",
        "tests/python/bevel/golden_paths.local.json",
        "tools/bevel/verify_release_manifest.py",
        "tests/files/render/principled_bsdf/principled_bsdf_coat.blend",
        "tests/files/render/principled_bsdf/cycles_renders/principled_bsdf_coat.png",
        "tests/files/render/unrelated_category/extra.blend",
    ]
    if include_licenses:
        files.extend(["COPYING", "doc/license/GPL-license.txt"])
    for rel in files:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"repo-data")
    return root


class TestPackageManifest(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_excludes_dev_artifacts_and_keeps_kernels(self) -> None:
        inst = _make_fake_install(self.tmp / "install")
        got = [p.as_posix() for p in P.package_manifest(inst)]
        self.assertEqual(
            got,
            [
                "5.3/scripts/addons_core/cycles/bevel_ui.py",
                "5.3/scripts/addons_core/cycles/lib/kernel_bevel_sm_86.cubin.zst",
                "5.3/scripts/addons_core/cycles/lib/kernel_bevel_sm_89.cubin.zst",
                "5.3/scripts/addons_core/cycles/lib/kernel_optix.ptx.zst",
                "5.3/scripts/addons_core/cycles/lib/kernel_optix_bevel.ptx.zst",
                "5.3/scripts/addons_core/cycles/lib/kernel_sm_86.cubin.zst",
                "5.3/scripts/addons_core/cycles/lib/kernel_sm_89.cubin.zst",
                "5.3/scripts/addons_core/cycles/source/kernel/device/cuda/bevel_shade_specialized.cu",
                "bevel.exe",
                "license/GPL-license.txt",
            ],
        )
        self.assertFalse(
            any(
                "portable/" in p
                or p.endswith(".pdb")
                or "__pycache__/" in p
                or p.endswith(".pyc")
                or p.startswith("tests/")
                for p in got
            )
        )

    # BEVEL: BV-B10-3 begin
    def test_bevel_kernel_variants_required(self) -> None:
        # Every stock GPU module ships with its Bevel kernel variant.
        lib = "5.3/scripts/addons_core/cycles/lib/"
        inst = _make_fake_install(
            self.tmp / "install",
            extra_files=[
                lib + "kernel_compute_75.ptx.zst",
                lib + "kernel_optix_mnee.ptx.zst",
                lib + "kernel_optix_shader_raytrace.ptx.zst",
            ],
        )
        manifest = P.package_manifest(inst)
        self.assertEqual(
            P.missing_bevel_kernel_variants(manifest),
            [
                lib + "kernel_bevel_compute_75.ptx.zst",
                lib + "kernel_optix_mnee_bevel.ptx.zst",
                lib + "kernel_optix_shader_raytrace_bevel.ptx.zst",
            ],
        )
        (inst / lib / "kernel_bevel_sm_89.cubin.zst").unlink()
        self.assertIn(
            lib + "kernel_bevel_sm_89.cubin.zst",
            P.missing_bevel_kernel_variants(P.package_manifest(inst)),
        )
        for name in (
            "kernel_bevel_compute_75.ptx.zst",
            "kernel_bevel_sm_89.cubin.zst",
            "kernel_optix_mnee_bevel.ptx.zst",
            "kernel_optix_shader_raytrace_bevel.ptx.zst",
        ):
            (inst / lib / name).write_bytes(b"stub-content")
        self.assertEqual(P.missing_bevel_kernel_variants(P.package_manifest(inst)), [])
    # BEVEL: BV-B10-3 end

    def test_cuda_specialization_source_required_when_cuda_present(self) -> None:
        cu_rel = "5.3/scripts/addons_core/cycles/source/kernel/device/cuda/bevel_shade_specialized.cu"
        inst = _make_fake_install(self.tmp / "install_cuda_cu")
        self.assertEqual(P.missing_bevel_cuda_sources(P.package_manifest(inst)), [])

        (inst / cu_rel).unlink()
        self.assertEqual(P.missing_bevel_cuda_sources(P.package_manifest(inst)), [cu_rel])

        # CPU/Metal-only install without CUDA kernels does not require bevel_shade_specialized.cu.
        non_cuda = self.tmp / "install_non_cuda"
        for rel in ("bevel", "license/GPL-license.txt", "5.3/scripts/addons_core/cycles/bevel_ui.py"):
            p = non_cuda / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"stub")
        self.assertEqual(P.missing_bevel_cuda_sources(P.package_manifest(non_cuda)), [])

    def test_find_executable_branded_and_unbranded(self) -> None:
        for exe_name in ("bevel.exe", "blender.exe", "bevel", "blender"):
            sub = self.tmp / f"inst_{exe_name.replace('.', '_')}"
            sub.mkdir()
            (sub / exe_name).write_bytes(b"bin")
            self.assertEqual(P.find_executable(sub).name, exe_name)

        empty = self.tmp / "empty_inst"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            P.find_executable(empty)

    def test_excludes_blender_build_tools(self) -> None:
        inst = _make_fake_install(
            self.tmp / "install_build_tools",
            extra_files=[
                "makesdna.exe",
                "makesrna.exe",
                "datatoc.exe",
                "msgfmt.exe",
                "MAKESDNA.EXE",
                "bin/makesdna",
                "bin/makesrna",
                "bin/datatoc",
                "bin/msgfmt",
                "5.3/python/lib/site-packages/mesonbuild/scripts/msgfmthelper.py",
            ],
        )
        got = [p.as_posix() for p in P.package_manifest(inst)]
        for forbidden in (
            "makesdna.exe",
            "makesrna.exe",
            "datatoc.exe",
            "msgfmt.exe",
            "MAKESDNA.EXE",
            "bin/makesdna",
            "bin/makesrna",
            "bin/datatoc",
            "bin/msgfmt",
        ):
            self.assertNotIn(forbidden, got)
        self.assertIn("5.3/python/lib/site-packages/mesonbuild/scripts/msgfmthelper.py", got)

    def test_missing_install_dir_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            P.package_manifest(self.tmp / "does_not_exist")


class TestToolsManifest(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_synthetic_tools_manifest(self) -> None:
        repo = _make_fake_repo(self.tmp / "repo")
        dests = {d.as_posix() for _, d in P.tools_manifest(repo)}
        self.assertEqual(
            dests,
            {
                "tests/python/bevel/bevel_data.py",
                "tests/python/bevel/bevel_measure.py",
                "tests/python/bevel/golden_paths.example.json",
                "tests/python/bevel/repeat_floor.json",
                "tests/python/bevel/test_bevel_data.py",
                "tools/bevel/verify_release_manifest.py",
            },
        )
        self.assertFalse(
            any("golden_paths.local.json" in d or "__pycache__" in d for d in dests)
        )

    def test_synthetic_tools_manifest_with_identity_scenes(self) -> None:
        repo = _make_fake_repo(self.tmp / "repo_scenes")
        dests = {
            d.as_posix()
            for _, d in P.tools_manifest(repo, include_identity_scenes=True)
        }
        self.assertIn(
            "tests/files/render/principled_bsdf/principled_bsdf_coat.blend", dests
        )
        self.assertFalse(any("_renders/" in d for d in dests))
        self.assertFalse(any("unrelated_category/" in d for d in dests))

    def test_real_repo_tools_manifest(self) -> None:
        dests = {d.as_posix() for _, d in P.tools_manifest(REPO)}
        self.assertIn("tests/python/bevel/bevel_data.py", dests)
        self.assertIn("tests/python/bevel/bevel_measure.py", dests)
        self.assertIn("tools/bevel/verify_release_manifest.py", dests)
        self.assertFalse(
            any("golden_paths.local.json" in d or "__pycache__" in d for d in dests)
        )

    def test_missing_repo_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            P.tools_manifest(self.tmp / "nonexistent")
        empty = self.tmp / "empty_repo"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            P.tools_manifest(empty)


class TestBuildPackage(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.repo = _make_fake_repo(self.tmp / "repo")
        self.inst = _make_fake_install(self.tmp / "install")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_default_release_zip_and_sha256sums(self) -> None:
        out_dir = self.tmp / "out"
        zip_path = P.build_package(
            self.inst,
            self.repo,
            out_dir,
            platform_tag="windows-x64",
            version_text=SAMPLE_VERSION_TEXT,
        )
        self.assertEqual(zip_path.name, "bevel-5.3.0-924ce5de8198-windows-x64.zip")
        self.assertTrue(zip_path.is_file())

        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            prefix = "bevel-5.3.0-924ce5de8198/"
            self.assertTrue(all(n.startswith(prefix) for n in names))
            self.assertIn(prefix + "bevel.exe", names)
            self.assertIn(prefix + "COPYING", names)
            self.assertIn(prefix + "license/GPL-license.txt", names)
            self.assertIn(
                prefix + "5.3/scripts/addons_core/cycles/lib/kernel_sm_86.cubin.zst",
                names,
            )
            self.assertIn(
                prefix + "5.3/scripts/addons_core/cycles/lib/kernel_optix.ptx.zst",
                names,
            )
            # Clean default build excludes dev files and optional bevel_tools/.
            self.assertFalse(
                any(
                    "portable/" in n
                    or n.endswith(".pdb")
                    or "__pycache__/" in n
                    or n.endswith(".pyc")
                    or "/tests/" in n
                    or "/bevel_tools/" in n
                    for n in names
                )
            )
            info = json.loads(zf.read(prefix + "bevel_build_info.json"))

        self.assertEqual(info["name"], "bevel")
        self.assertEqual(info["executable"], "bevel.exe")
        self.assertEqual(info["platform"], "windows-x64")
        self.assertFalse(info["include_tools"])
        self.assertFalse(info["dirty"])
        created = datetime.fromisoformat(info["created"])
        self.assertEqual(created.tzinfo, timezone.utc)

        # Verify SHA256SUMS.txt matches zip bytes exactly.
        sums_path = out_dir / "SHA256SUMS.txt"
        self.assertTrue(sums_path.is_file())
        expected_hash = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        self.assertEqual(
            sums_path.read_text(encoding="utf-8"),
            f"{expected_hash}  {zip_path.name}\n",
        )

    def test_include_tools_bundles_bevel_tools(self) -> None:
        out_dir = self.tmp / "out_tools"
        cache = self.tmp / "CMakeCache.txt"
        cache.write_text(
            "CYCLES_CUDA_BINARIES_ARCH:STRING=sm_86;sm_89\n"
            "CUDA_NVCC_EXECUTABLE:FILEPATH=/opt/cuda/bin/nvcc\n"
            "OPTIX_INCLUDE_DIR:PATH=/opt/optix/include\n"
            "CMAKE_CXX_COMPILER:FILEPATH=/opt/msvc/cl.exe\n"
            "WITH_DLSS:BOOL=OFF\n",
            encoding="utf-8",
        )
        zip_path = P.build_package(
            self.inst,
            self.repo,
            out_dir,
            cmake_cache=cache,
            include_tools=True,
            platform_tag="windows-x64",
            version_text=SAMPLE_VERSION_TEXT,
        )
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            tools_prefix = "bevel-5.3.0-924ce5de8198/bevel_tools/"
            self.assertIn(tools_prefix + "tests/python/bevel/bevel_data.py", names)
            self.assertIn(tools_prefix + "tests/python/bevel/bevel_measure.py", names)
            self.assertIn(
                tools_prefix + "tools/bevel/verify_release_manifest.py", names
            )
            self.assertFalse(any("golden_paths.local.json" in n for n in names))
            self.assertFalse(any("__pycache__/" in n for n in names))
            info = json.loads(
                zf.read("bevel-5.3.0-924ce5de8198/bevel_build_info.json")
            )

        self.assertTrue(info["include_tools"])
        self.assertEqual(info["cuda_archs"], "sm_86;sm_89")
        self.assertEqual(info["cuda_nvcc"], "nvcc")
        self.assertEqual(info["optix_include"], "configured")
        self.assertEqual(info["cxx_compiler"], "cl.exe")
        self.assertEqual(info["with_dlss"], "OFF")

    def test_refuses_cuda_build_serial_off(self) -> None:
        # BEVEL: BUILD-SERIAL -- a cached OFF means split-compile kernels: refuse to package.
        cache = self.tmp / "CMakeCache_serial.txt"
        for value, refused in (("OFF", True), ("0", True), ("FALSE", True), ("ON", False)):
            with self.subTest(value=value):
                cache.write_text(
                    "CYCLES_CUDA_BINARIES_ARCH:STRING=sm_86;sm_89\n"
                    f"WITH_CYCLES_CUDA_BUILD_SERIAL:BOOL={value}\n",
                    encoding="utf-8",
                )
                out_dir = self.tmp / f"out_serial_{value}"
                if refused:
                    with self.assertRaisesRegex(RuntimeError, "WITH_CYCLES_CUDA_BUILD_SERIAL"):
                        P.build_package(self.inst, self.repo, out_dir, cmake_cache=cache,
                                        platform_tag="windows-x64", version_text=SAMPLE_VERSION_TEXT)
                    self.assertFalse(out_dir.exists() and any(out_dir.glob("*.zip")))
                else:
                    zip_path = P.build_package(self.inst, self.repo, out_dir, cmake_cache=cache,
                                               platform_tag="windows-x64",
                                               version_text=SAMPLE_VERSION_TEXT)
                    self.assertTrue(zip_path.is_file())

    def test_unbranded_blender_exe_and_repo_copying_fallback(self) -> None:
        unbranded_inst = _make_fake_install(
            self.tmp / "inst_unbranded",
            exe_name="blender.exe",
            include_license=False,
        )
        out_dir = self.tmp / "out_unbranded"
        zip_path = P.build_package(
            unbranded_inst,
            self.repo,
            out_dir,
            name="stock",
            platform_tag="windows-x64",
            version_text=SAMPLE_VERSION_TEXT.replace("Bevel ", "Blender "),
        )
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            prefix = "stock-5.3.0-924ce5de8198/"
            self.assertIn(prefix + "blender.exe", names)
            self.assertIn(prefix + "COPYING", names)
            self.assertIn(prefix + "license/GPL-license.txt", names)
            info = json.loads(zf.read(prefix + "bevel_build_info.json"))
        self.assertEqual(info["executable"], "blender.exe")

    def test_refuses_out_dir_inside_repo(self) -> None:
        with self.assertRaises(ValueError):
            P.build_package(
                self.inst,
                self.repo,
                self.repo / "pkg_out",
                version_text=SAMPLE_VERSION_TEXT,
            )
        with self.assertRaises(ValueError):
            P.build_package(
                self.inst,
                self.repo,
                self.repo,
                version_text=SAMPLE_VERSION_TEXT,
            )

    def test_fails_loudly_when_cuda_specialization_source_missing(self) -> None:
        cu_rel = "5.3/scripts/addons_core/cycles/source/kernel/device/cuda/bevel_shade_specialized.cu"
        broken_inst = _make_fake_install(self.tmp / "inst_missing_cu")
        (broken_inst / cu_rel).unlink()
        out_dir = self.tmp / "out_missing_cu"
        with self.assertRaisesRegex(RuntimeError, "bevel_shade_specialized.cu"):
            P.build_package(
                broken_inst,
                self.repo,
                out_dir,
                platform_tag="windows-x64",
                version_text=SAMPLE_VERSION_TEXT,
            )
        self.assertFalse(out_dir.exists() and any(out_dir.glob("*.zip")))

    def test_fails_loudly_and_deletes_zip_on_forbidden_dlss(self) -> None:
        tainted_inst = _make_fake_install(
            self.tmp / "inst_dlss",
            extra_files=["nvngx_dlss.dll"],
        )
        out_dir = self.tmp / "out_dlss"
        with self.assertRaises(P.ReleaseAuditError) as ctx:
            P.build_package(
                tainted_inst,
                self.repo,
                out_dir,
                platform_tag="windows-x64",
                version_text=SAMPLE_VERSION_TEXT,
            )
        self.assertIn("NVIDIA DLSS", str(ctx.exception))
        # Zip MUST be deleted and no SHA256SUMS.txt written.
        self.assertEqual(list(out_dir.glob("*.zip")), [])
        self.assertFalse((out_dir / "SHA256SUMS.txt").exists())

    def test_fails_loudly_and_deletes_zip_on_missing_license(self) -> None:
        no_license_repo = _make_fake_repo(
            self.tmp / "repo_no_license", include_licenses=False
        )
        no_license_inst = _make_fake_install(
            self.tmp / "inst_no_license", include_license=False
        )
        out_dir = self.tmp / "out_no_license"
        with self.assertRaises(P.ReleaseAuditError) as ctx:
            P.build_package(
                no_license_inst,
                no_license_repo,
                out_dir,
                platform_tag="windows-x64",
                version_text=SAMPLE_VERSION_TEXT,
            )
        self.assertIn("Missing GPL license", str(ctx.exception))
        self.assertEqual(list(out_dir.glob("*.zip")), [])
        self.assertFalse((out_dir / "SHA256SUMS.txt").exists())

    def test_refuses_dirty_tree_unless_allowed(self) -> None:
        with mock.patch("bevel_package.git_is_dirty", return_value=True):
            with self.assertRaises(RuntimeError):
                P.build_package(
                    self.inst,
                    self.repo,
                    self.tmp / "out_dirty_fail",
                    version_text=SAMPLE_VERSION_TEXT,
                )
            zip_path = P.build_package(
                self.inst,
                self.repo,
                self.tmp / "out_dirty_ok",
                platform_tag="windows-x64",
                version_text=SAMPLE_VERSION_TEXT,
                allow_dirty=True,
            )
        with zipfile.ZipFile(zip_path) as zf:
            info = json.loads(
                zf.read("bevel-5.3.0-924ce5de8198/bevel_build_info.json")
            )
        self.assertTrue(info["dirty"])

    def test_cli_build_dir_and_audit_failure_exit_code(self) -> None:
        build_dir = self.tmp / "build_bevel"
        _make_fake_install(build_dir / "bin")
        (build_dir / "CMakeCache.txt").write_text(
            "CYCLES_CUDA_BINARIES_ARCH:STRING=sm_86;sm_89\nWITH_DLSS:BOOL=OFF\n",
            encoding="utf-8",
        )
        out_dir = self.tmp / "cli_out"
        completed = mock.Mock(stdout=SAMPLE_VERSION_TEXT)
        with mock.patch(
            "bevel_package.subprocess.run", return_value=completed
        ) as run_mock:
            stdout_buf = io.StringIO()
            with mock.patch("sys.stdout", stdout_buf):
                rc = P.main(
                    [
                        "--build-dir",
                        str(build_dir),
                        "--out",
                        str(out_dir),
                        "--platform",
                        "windows-x64",
                        "--repo-root",
                        str(self.repo),
                    ]
                )
        self.assertEqual(rc, 0)
        run_mock.assert_called_once()
        expected_zip = out_dir / "bevel-5.3.0-924ce5de8198-windows-x64.zip"
        self.assertTrue(expected_zip.is_file())
        self.assertTrue((out_dir / "SHA256SUMS.txt").is_file())
        self.assertEqual(stdout_buf.getvalue().strip(), str(expected_zip))

        # CLI returns non-zero and deletes zip when forbidden file is present.
        bad_build = self.tmp / "build_bad"
        _make_fake_install(bad_build / "bin", extra_files=["nvngx_dlss.dll"])
        bad_out = self.tmp / "cli_bad_out"
        stderr_buf = io.StringIO()
        with mock.patch(
            "bevel_package.subprocess.run", return_value=completed
        ), mock.patch("sys.stderr", stderr_buf):
            rc_bad = P.main(
                [
                    "--build-dir",
                    str(bad_build),
                    "--out",
                    str(bad_out),
                    "--platform",
                    "windows-x64",
                    "--repo-root",
                    str(self.repo),
                ]
            )
        self.assertEqual(rc_bad, 1)
        self.assertIn("NVIDIA DLSS", stderr_buf.getvalue())
        self.assertEqual(list(bad_out.glob("*.zip")), [])
        self.assertFalse((bad_out / "SHA256SUMS.txt").exists())

    def test_build_info_missing_cmake_cache_raises(self) -> None:
        ver = D.parse_blender_version(SAMPLE_VERSION_TEXT)
        with self.assertRaises(FileNotFoundError):
            P.build_info(ver, self.tmp / "missing_CMakeCache.txt")

    def test_build_info_sanitizes_host_paths(self) -> None:
        ver = D.parse_blender_version(SAMPLE_VERSION_TEXT)
        cache = self.tmp / "CMakeCache_paths.txt"
        # Construct synthetic host paths dynamically to test sanitization cleanly.
        win_user_home = "C:/" + "Us" + "ers/alice"
        cache.write_text(
            "CYCLES_CUDA_BINARIES_ARCH:STRING=sm_86;sm_89\n"
            f"CUDA_NVCC_EXECUTABLE:FILEPATH={win_user_home}/CUDA/v13.4/bin/nvcc.exe\n"
            f"OPTIX_INCLUDE_DIR:PATH={win_user_home}/optix/include\n"
            f"CMAKE_CXX_COMPILER:FILEPATH={win_user_home}/msvc/bin/cl.exe\n"
            "CMAKE_CXX_COMPILER_ID:STRING=MSVC\n"
            "CMAKE_CXX_COMPILER_VERSION:STRING=19.44.35207\n"
            "WITH_DLSS:BOOL=OFF\n",
            encoding="utf-8",
        )
        info = P.build_info(ver, cache, platform_tag="windows-x64")
        serialized = json.dumps(info)
        self.assertNotIn("alice", serialized)
        self.assertNotIn("C:/", serialized)
        self.assertNotIn("C:\\", serialized)
        self.assertEqual(info["cuda_nvcc"], "nvcc.exe (13.4)")
        self.assertEqual(info["optix_include"], "configured")
        self.assertEqual(info["cxx_compiler"], "MSVC 19.44.35207")

    def test_preserves_posix_file_and_dir_symlinks_in_zip(self) -> None:
        inst = _make_fake_install(self.tmp / "inst_sym")
        real_dir = inst / "Frameworks" / "A"
        real_dir.mkdir(parents=True, exist_ok=True)
        (real_dir / "libfoo.1.dylib").write_bytes(b"dylib-data")

        file_link = real_dir / "libfoo.dylib"
        dir_link = inst / "Frameworks" / "Current"
        created_real_symlinks = False
        try:
            os.symlink("libfoo.1.dylib", file_link)
            os.symlink("A", dir_link, target_is_directory=True)
            created_real_symlinks = True
        except OSError:
            # Windows without Developer Mode / symlink privilege: test _write_path_to_zip directly.
            pass

        if created_real_symlinks:
            out_dir = self.tmp / "out_sym"
            zip_path = P.build_package(
                inst,
                self.repo,
                out_dir,
                platform_tag="macos-arm64",
                version_text=SAMPLE_VERSION_TEXT,
            )
            prefix = "bevel-5.3.0-924ce5de8198/"
            with zipfile.ZipFile(zip_path) as zf:
                fi = zf.getinfo(prefix + "Frameworks/A/libfoo.dylib")
                di = zf.getinfo(prefix + "Frameworks/Current")
                self.assertEqual(fi.create_system, 3)
                self.assertEqual(fi.external_attr, (stat.S_IFLNK | 0o777) << 16)
                self.assertEqual(zf.read(fi), b"libfoo.1.dylib")
                self.assertEqual(di.create_system, 3)
                self.assertEqual(di.external_attr, (stat.S_IFLNK | 0o777) << 16)
                self.assertEqual(zf.read(di), b"A")
        else:
            zip_path = self.tmp / "mock_sym.zip"
            fake_link = inst / "libfoo.dylib"
            with zipfile.ZipFile(zip_path, "w") as zf:
                with mock.patch.object(Path, "is_symlink", return_value=True), mock.patch(
                    "bevel_package.os.readlink", return_value="libfoo.1.dylib"
                ):
                    P._write_path_to_zip(zf, fake_link, "root/libfoo.dylib")
            with zipfile.ZipFile(zip_path) as zf:
                zi = zf.getinfo("root/libfoo.dylib")
                self.assertEqual(zi.create_system, 3)
                self.assertEqual(zi.external_attr, (stat.S_IFLNK | 0o777) << 16)
                self.assertEqual(zf.read(zi), b"libfoo.1.dylib")

    def test_multi_config_bin_release_fallback(self) -> None:
        build_dir = self.tmp / "build_vs"
        (build_dir / "bin").mkdir(parents=True)
        _make_fake_install(build_dir / "bin" / "Release")
        self.assertEqual(
            P.resolve_build_install_dir(build_dir),
            build_dir / "bin" / "Release",
        )

    def test_detect_lib_revision_matches_target_platform(self) -> None:
        repo = self.tmp / "repo_libs"
        for plat_dir, rev in (("windows_x64", "win-rev-111"), ("macos_arm64", "mac-rev-222")):
            d = repo / "lib" / plat_dir
            d.mkdir(parents=True)
            (d / "deps.md").write_text(f"{rev}\n", encoding="utf-8")

        self.assertEqual(P.detect_lib_revision(repo, platform_tag="windows-x64"), "win-rev-111")
        self.assertEqual(P.detect_lib_revision(repo, platform_tag="macos-arm64"), "mac-rev-222")
        self.assertIsNone(P.detect_lib_revision(repo, platform_tag="linux-x64"))


if __name__ == "__main__":
    unittest.main()
