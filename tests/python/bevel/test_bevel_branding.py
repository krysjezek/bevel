# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Verify Bevel isolated branding, user config directory, version, and support URLs.

Run inside Bevel:
    bevel --background --factory-startup --python-exit-code 1 \
          --python tests/python/bevel/test_bevel_branding.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

import bpy


class TestBevelBranding(unittest.TestCase):
    def test_blender_version_preserved_for_addon_compat(self) -> None:
        self.assertEqual(
            bpy.app.version[:2],
            (5, 3),
            f"Expected bpy.app.version[:2] == (5, 3) for add-on compatibility, got {bpy.app.version!r}",
        )

    def test_executable_name_is_bevel(self) -> None:
        binary_path = bpy.app.binary_path
        self.assertTrue(binary_path, "bpy.app.binary_path must be non-empty")
        exe_name = Path(binary_path).name.lower()
        self.assertTrue(
            exe_name.startswith("bevel"),
            f"Expected executable name to start with 'bevel', got {exe_name!r} ({binary_path!r})",
        )

    def test_user_config_dir_isolated_from_stock_blender(self) -> None:
        # Skip strict path assertion only if caller explicitly overrode user dirs via env.
        if os.environ.get("BLENDER_USER_CONFIG") or os.environ.get("BLENDER_USER_RESOURCES"):
            self.skipTest("User resource path overridden via BLENDER_USER_* environment variable")

        config_dir = bpy.utils.user_resource("CONFIG")
        self.assertTrue(config_dir, "bpy.utils.user_resource('CONFIG') returned empty path")
        norm = config_dir.replace("\\", "/")
        lower = norm.lower()

        self.assertIn(
            "bevel",
            lower,
            f"Expected isolated Bevel user config path containing 'bevel', got {config_dir!r}",
        )
        self.assertNotIn(
            "blender foundation",
            lower,
            f"Bevel user config path must not touch stock 'Blender Foundation' dir: {config_dir!r}",
        )

    def test_bug_report_and_support_urls_point_to_bevel(self) -> None:
        preset_cls = bpy.types.WM_OT_url_open_preset
        bug_url = preset_cls.lookup_url_from_type("BUG")
        self.assertIsNotNone(bug_url)
        self.assertTrue(
            bug_url.startswith("https://github.com/krysjezek/bevel/issues"),
            f"Help -> Report a Bug must target Bevel GitHub Issues, got {bug_url!r}",
        )

        for preset_id in ("RELEASE_NOTES", "MANUAL", "BLENDER"):
            url = preset_cls.lookup_url_from_type(preset_id)
            self.assertIsNotNone(url, f"Preset {preset_id!r} resolved to None")
            self.assertTrue(
                url.startswith("https://github.com/krysjezek/bevel"),
                f"Preset {preset_id!r} must target Bevel repository, got {url!r}",
            )
            self.assertNotIn("projects.blender.org", url)

    def test_topbar_menu_label_is_bevel(self) -> None:
        self.assertEqual(bpy.types.TOPBAR_MT_blender.bl_label, "Bevel")

    def test_bug_report_prefill_includes_bevel_version(self) -> None:
        from _bpy_internal.system_info import url_prefill_startup

        url = url_prefill_startup.url_from_blender()
        self.assertTrue(url.startswith("https://github.com/krysjezek/bevel/issues/new?"))
        self.assertIn("0.1.0", url)


def main() -> None:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1 :])
    unittest.main(argv=argv)


if __name__ == "__main__":
    main()
