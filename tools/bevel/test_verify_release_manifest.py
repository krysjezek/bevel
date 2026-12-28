#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for tools/bevel/verify_release_manifest.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_release_manifest as audit


class TestVerifyReleaseManifest(unittest.TestCase):
    def test_clean_manifest_passes(self) -> None:
        entries = [
            "bevel.exe",
            "license/GPL-license.txt",
            "5.3/scripts/addons_core/cycles/bevel_ui.py",
        ]
        self.assertEqual(audit.audit_entries(entries), [])

    def test_blocks_dlss_pdb_portable_and_missing_license(self) -> None:
        entries = [
            "bevel.exe",
            "nvngx_dlssd.dll",
            "bevel.pdb",
            "portable/config/userpref.blend",
            "5.3/scripts/addons_core/cycles/rb_ui.py",
        ]
        errors = audit.audit_entries(entries)
        joined = "\n".join(errors)
        self.assertIn("NVIDIA DLSS", joined)
        self.assertIn("Debug symbol", joined)
        self.assertIn("portable config", joined)
        self.assertIn("Legacy rb_", joined)
        self.assertIn("Missing GPL license", joined)

    def test_nested_python_stdlib_license_alone_fails(self) -> None:
        # Nested Python stdlib LICENSE.txt must NOT satisfy the root GPL license requirement.
        flat_entries = [
            "bevel.exe",
            "5.3/python/lib/LICENSE.txt",
            "5.3/scripts/addons_core/cycles/bevel_ui.py",
        ]
        errors = audit.audit_entries(flat_entries)
        self.assertTrue(any("GPL license" in e for e in errors), errors)

        # Same check with a single archive root wrapper directory.
        wrapped_entries = [f"bevel-1.0.0-abc123/{e}" for e in flat_entries]
        wrapped_errors = audit.audit_entries(wrapped_entries)
        self.assertTrue(any("GPL license" in e for e in wrapped_errors), wrapped_errors)

    def test_accepts_top_level_copying_and_spdx_gpl_under_archive_root(self) -> None:
        for lic in (
            "COPYING",
            "license/GPL-license.txt",
            "license/spdx/GPL-3.0-or-later.txt",
            "Bevel.app/Contents/Resources/text/license/spdx/GPL-2.0-or-later.txt",
        ):
            entries = [
                "bevel-1.0.0-abc123/bevel.exe",
                f"bevel-1.0.0-abc123/{lic}",
            ]
            self.assertEqual(audit.audit_entries(entries), [], f"Should accept {lic}")

    def test_blocks_optix_sdk_headers_and_allows_stock_cycles_optix_files(self) -> None:
        # Flat (unwrapped) archive root header.
        flat_errors = audit.audit_entries(["bevel.exe", "COPYING", "optix_stubs.h"])
        self.assertEqual(len(flat_errors), 1, flat_errors)
        self.assertIn("OptiX SDK header", flat_errors[0])

        # Nested headers under a wrapped release archive root.
        forbidden_headers = [
            "bevel-1.0.0/optix_stubs.h",
            "bevel-1.0.0/include/optix_function_table_definition.h",
            "bevel-1.0.0/include/optix_function_table.h",
            "bevel-1.0.0/include/optix_types.h",
            "bevel-1.0.0/include/optix_host.h",
            "bevel-1.0.0/include/optix_device.h",
            "bevel-1.0.0/include/optix_micromap.h",
            "bevel-1.0.0/include/optix_micromap_impl.h",
            "bevel-1.0.0/include/optix_stack_size.h",
            "bevel-1.0.0/include/optix_denoiser_tiling.h",
        ]
        for header in forbidden_headers:
            entries = [
                "bevel-1.0.0/bevel.exe",
                "bevel-1.0.0/COPYING",
                header,
            ]
            errors = audit.audit_entries(entries)
            self.assertEqual(len(errors), 1, f"Expected 1 error for {header}, got {errors}")
            self.assertIn("OptiX SDK header", errors[0])

        clean_entries = [
            "bevel-1.0.0/bevel.exe",
            "bevel-1.0.0/COPYING",
            "bevel-1.0.0/5.3/scripts/addons_core/cycles/lib/kernel_optix.ptx",
            "bevel-1.0.0/intern/cycles/bvh/optix.h",
            "bevel-1.0.0/intern/cycles/device/optix/device_impl.h",
            "bevel-1.0.0/intern/cycles/integrator/denoiser_optix.h",
        ]
        self.assertEqual(audit.audit_entries(clean_entries), [])

    def test_blocks_runtime_cache_artifacts(self) -> None:
        entries = [
            "bevel-1.0.0/bevel.exe",
            "bevel-1.0.0/COPYING",
            "bevel-1.0.0/cache/a1b2c3d4e5f6.bvcs",
            "bevel-1.0.0/renders/.bevel_temporal/frame_0001.exr",
        ]
        errors = audit.audit_entries(entries)
        joined = "\n".join(errors)
        self.assertEqual(len(errors), 2, errors)
        self.assertIn("NVRTC kernel cache", joined)
        self.assertIn("temporal render cache", joined)

    def test_blocks_blender_build_tools_and_allows_unrelated_scripts(self) -> None:
        flat_tools = [
            "makesdna",
            "makesdna.exe",
            "makesrna",
            "makesrna.exe",
            "datatoc",
            "datatoc.exe",
            "shader_tool",
            "shader_tool.exe",
            "zstd_compress",
            "zstd_compress.exe",
            "msgfmt",
            "msgfmt.exe",
        ]
        for tool in flat_tools:
            entries = ["bevel.exe", "COPYING", tool]
            errors = audit.audit_entries(entries)
            self.assertEqual(len(errors), 1, f"Expected 1 error for {tool}, got {errors}")
            self.assertIn("Blender build tool binary", errors[0])

        wrapped_tools = [
            "bevel-1.0.0/MAKESDNA.EXE",
            "bevel-1.0.0/bin/makesrna",
            "bevel-1.0.0/bin/datatoc.exe",
            "bevel-1.0.0/bin/msgfmt",
        ]
        for tool in wrapped_tools:
            entries = ["bevel-1.0.0/bevel.exe", "bevel-1.0.0/COPYING", tool]
            errors = audit.audit_entries(entries)
            self.assertEqual(len(errors), 1, f"Expected 1 error for {tool}, got {errors}")
            self.assertIn("Blender build tool binary", errors[0])

        clean_entries = [
            "bevel-1.0.0/bevel.exe",
            "bevel-1.0.0/COPYING",
            "bevel-1.0.0/5.3/python/lib/site-packages/mesonbuild/scripts/msgfmthelper.py",
            "bevel-1.0.0/5.3/python/lib/Tools/i18n/msgfmt.py",
        ]
        self.assertEqual(audit.audit_entries(clean_entries), [])

    def test_blocks_gate_scenes(self) -> None:
        entries = [
            "bevel-1.0.0/bevel.exe",
            "bevel-1.0.0/COPYING",
            "bevel-1.0.0/bevel_tools/tests/python/bevel/gate_scenes.local.json",
        ]
        errors = audit.audit_entries(entries)
        joined = "\n".join(errors)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("Local gate scene map", joined)

    def test_nvrtc_windows_and_linux_libraries_blocked_unless_allowed(self) -> None:
        nvrtc_entries = [
            "bevel-1.0.0/bevel",
            "bevel-1.0.0/COPYING",
            "bevel-1.0.0/blender.shared/nvrtc64_130_0.dll",
            "bevel-1.0.0/blender.shared/nvrtc-builtins64_134.dll",
            "bevel-1.0.0/lib/libnvrtc.so",
            "bevel-1.0.0/lib/libnvrtc.so.13",
            "bevel-1.0.0/lib/libnvrtc-builtins.so.13.4",
        ]
        blocked = audit.audit_entries(nvrtc_entries, allow_nvrtc=False)
        self.assertEqual(len(blocked), 5, blocked)
        joined = "\n".join(blocked)
        self.assertIn("NVIDIA NVRTC runtime DLL", joined)
        self.assertIn("NVIDIA NVRTC builtins DLL", joined)
        self.assertIn("NVIDIA NVRTC runtime shared library", joined)
        self.assertIn("NVIDIA NVRTC builtins shared library", joined)

        self.assertEqual(audit.audit_entries(nvrtc_entries, allow_nvrtc=True), [])

    def test_ptx_version_inspection_and_strict_compat_gate(self) -> None:
        self.assertEqual(audit.parse_ptx_version("// header\n.version 8.8\n.target sm_75\n"), (8, 8))
        self.assertEqual(audit.parse_ptx_version("\n.version 9.4\n.target sm_75\n"), (9, 4))
        self.assertIsNone(audit.parse_ptx_version("// no version directive"))

        try:
            import zstandard
        except ImportError:
            zstandard = None

        def _compress_or_plain(text: str) -> tuple[str, bytes]:
            raw = text.encode("utf-8")
            if zstandard is not None:
                return ".ptx.zst", zstandard.ZstdCompressor().compress(raw)
            return ".ptx", raw

        ext, ptx_88 = _compress_or_plain("// CUDA 12.9\n.version 8.8\n.target sm_50\n")
        _, ptx_94 = _compress_or_plain("// CUDA 13.4\n.version 9.4\n.target sm_75\n")

        with tempfile.TemporaryDirectory(prefix="bevel_ptx_audit_") as tmp:
            root = Path(tmp)

            # 1. Directory with PTX 8.8 passes cleanly (both default and --strict-ptx-compat).
            good_dir = root / "good_release"
            (good_dir / "license" / "spdx").mkdir(parents=True)
            (good_dir / "lib").mkdir(parents=True)
            (good_dir / "bevel.exe").write_bytes(b"MZ")
            (good_dir / "COPYING").write_text("GPL", encoding="utf-8")
            (good_dir / "NOTICE").write_text("NOTICE", encoding="utf-8")
            (good_dir / "license" / "spdx" / "GPL-3.0-or-later.txt").write_text("GPL3", encoding="utf-8")
            (good_dir / "lib" / f"kernel_optix{ext}").write_bytes(ptx_88)

            info = audit.inspect_ptx_versions(good_dir)
            self.assertEqual(info["ptx_count"], 1)
            self.assertEqual(info["max_version"], (8, 8))
            self.assertEqual(info["incompatible"], [])

            out_buf, err_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = audit.main([str(good_dir), "--strict-ptx-compat"])
            self.assertEqual(rc, 0, err_buf.getvalue())
            self.assertIn("max .version 8.8", out_buf.getvalue())
            self.assertEqual(err_buf.getvalue(), "")

            # 2. Zip archive with PTX 9.4 warns & passes by default, fails under --strict-ptx-compat.
            bad_zip = root / "cuda134_release.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("bevel-1.0.0/bevel.exe", b"MZ")
                zf.writestr("bevel-1.0.0/COPYING", "GPL")
                zf.writestr("bevel-1.0.0/NOTICE", "NOTICE")
                zf.writestr("bevel-1.0.0/license/spdx/GPL-3.0-or-later.txt", "GPL3")
                zf.writestr(f"bevel-1.0.0/lib/kernel_optix{ext}", ptx_88)
                zf.writestr(f"bevel-1.0.0/lib/kernel_optix_osl{ext}", ptx_94)

            zip_info = audit.inspect_ptx_versions(bad_zip)
            self.assertEqual(zip_info["ptx_count"], 2)
            self.assertEqual(zip_info["max_version"], (9, 4))
            self.assertEqual(zip_info["incompatible"], [f"bevel-1.0.0/lib/kernel_optix_osl{ext}"])

            out_warn, err_warn = io.StringIO(), io.StringIO()
            with redirect_stdout(out_warn), redirect_stderr(err_warn):
                rc_warn = audit.main([str(bad_zip)])
            self.assertEqual(rc_warn, 0)
            self.assertIn("WARNING:", err_warn.getvalue())
            self.assertIn("9.4", err_warn.getvalue())
            self.assertIn("12.9", err_warn.getvalue())
            self.assertIn("max .version 9.4", out_warn.getvalue())

            out_strict, err_strict = io.StringIO(), io.StringIO()
            with redirect_stdout(out_strict), redirect_stderr(err_strict):
                rc_strict = audit.main([str(bad_zip), "--strict-ptx-compat"])
            self.assertEqual(rc_strict, 1)
            self.assertIn("FAILED", err_strict.getvalue())
            self.assertIn("9.4", err_strict.getvalue())

    def test_detects_embedded_user_paths_in_exe_and_oso(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bevel_path_leak_") as tmp:
            root = Path(tmp)
            bad_zip = root / "leaked_release.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr(
                    "bevel-1.0.0/bevel.exe",
                    b"MZ\x00C:\\Us" + b"ers\\alice\\bevel\\main.cc\x00",
                )
                zf.writestr(
                    "bevel-1.0.0/5.3/scripts/addons_core/cycles/shader/node.oso",
                    b"# /Us" + b"ers/alice/src/node.osl\n",
                )
                zf.writestr("bevel-1.0.0/COPYING", "GPL")
                zf.writestr("bevel-1.0.0/NOTICE", "NOTICE")
                zf.writestr("bevel-1.0.0/license/spdx/GPL-3.0-or-later.txt", "GPL3")

            leaks = audit.inspect_user_path_leaks(bad_zip)
            self.assertEqual(len(leaks), 2, leaks)
            self.assertTrue(any("bevel.exe" in l for l in leaks))
            self.assertTrue(any("node.oso" in l for l in leaks))

            out_buf, err_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = audit.main([str(bad_zip)])
            self.assertEqual(rc, 1)
            self.assertIn("Embedded local user path", err_buf.getvalue())

            # Upstream Blender startup.blend strings should be ignored without masking real leaks.
            clean_zip = root / "upstream_only_release.zip"
            with zipfile.ZipFile(clean_zip, "w") as zf:
                zf.writestr(
                    "bevel-1.0.0/bevel.exe",
                    b"MZ\x00C:\\Us"
                    + b"ers\\Usuario\\Documents\\Cuentas\\Blender Institute\\GPencil 2.8\\Proposals\\preview_grease_pencil\x00"
                    + b"C:\\Us"
                    + b"ers\\admin\\AppData\\Local\\Temp\\copybuffer.blend\x00",
                )
            self.assertEqual(audit.inspect_user_path_leaks(clean_zip), [])


if __name__ == "__main__":
    unittest.main()
