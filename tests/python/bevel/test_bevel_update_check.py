# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Offline unit tests for Bevel's zero-telemetry GitHub Releases update checker."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import bpy
import bevel_update_check


class BevelUpdateCheckTest(unittest.TestCase):
    def setUp(self):
        bevel_update_check._reset_state_for_tests()

    def tearDown(self):
        bevel_update_check._reset_state_for_tests()

    def test_parse_and_compare_versions(self):
        self.assertEqual(bevel_update_check.parse_version("v1.1"), (1, 1, 0))
        self.assertEqual(bevel_update_check.parse_version("V1.2.3"), (1, 2, 3))
        self.assertEqual(bevel_update_check.parse_version(" 2.0 "), (2, 0, 0))
        self.assertIsNone(bevel_update_check.parse_version("v1.1.0-rc1"))
        self.assertIsNone(bevel_update_check.parse_version("v1.1-beta"))
        self.assertIsNone(bevel_update_check.parse_version(""))
        self.assertIsNone(bevel_update_check.parse_version(None))

        self.assertEqual(bevel_update_check.format_version((1, 1, 0)), "1.1")
        self.assertEqual(bevel_update_check.format_version((1, 1, 2)), "1.1.2")

        self.assertTrue(bevel_update_check.is_newer_version((1, 1, 0), (1, 0, 0)))
        self.assertTrue(bevel_update_check.is_newer_version((1, 0, 1), (1, 0, 0)))
        self.assertFalse(bevel_update_check.is_newer_version((1, 0, 0), (1, 0, 0)))
        self.assertFalse(bevel_update_check.is_newer_version((0, 9, 9), (1, 0, 0)))

    def test_release_payload_validation(self):
        valid = {
            "tag_name": "v1.1.0",
            "html_url": "https://github.com/krysjezek/bevel/releases/tag/v1.1.0",
            "draft": False,
            "prerelease": False,
        }
        parsed = bevel_update_check.parse_release_payload(valid)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["version"], "1.1")
        self.assertEqual(parsed["version_full"], "1.1.0")
        self.assertEqual(parsed["url"], valid["html_url"])

        # Reject drafts and prereleases.
        self.assertIsNone(bevel_update_check.parse_release_payload({**valid, "draft": True}))
        self.assertIsNone(bevel_update_check.parse_release_payload({**valid, "prerelease": True}))
        self.assertIsNone(bevel_update_check.parse_release_payload({**valid, "tag_name": "v1.1.0-rc1"}))

        # Reject untrusted or non-HTTPS download URLs.
        self.assertIsNone(
            bevel_update_check.parse_release_payload(
                {**valid, "html_url": "https://evil.example.com/bevel"}
            )
        )
        self.assertIsNone(
            bevel_update_check.parse_release_payload(
                {**valid, "html_url": "http://github.com/krysjezek/bevel/releases/tag/v1.1.0"}
            )
        )
        # Reject lookalike hosts that only share a prefix.
        self.assertIsNone(
            bevel_update_check.parse_release_payload(
                {**valid, "html_url": "https://usebevel.evil.example/download"}
            )
        )
        # Accept official bevel3d.dev and usebevel.com HTTPS URLs.
        bevel3d_parsed = bevel_update_check.parse_release_payload(
            {**valid, "html_url": "https://bevel3d.dev/download"}
        )
        self.assertIsNotNone(bevel3d_parsed)
        usebevel_parsed = bevel_update_check.parse_release_payload(
            {**valid, "html_url": "https://usebevel.com/download"}
        )
        self.assertIsNotNone(usebevel_parsed)

    def test_cache_roundtrip_expiry_and_tamper_resistance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "bevel_update_cache.json"
            release = {
                "tag": "v1.1.0",
                "version": "1.1",
                "version_full": "1.1.0",
                "url": "https://github.com/krysjezek/bevel/releases/tag/v1.1.0",
            }
            now = 1_800_000_000.0
            bevel_update_check._write_cache(release, cache_path=cache_file, now=now)

            # Fresh cache hit (< 24h).
            fresh, loaded = bevel_update_check._read_cache(cache_path=cache_file, now=now + 3600.0)
            self.assertTrue(fresh)
            self.assertEqual(loaded, release)

            # Expired cache (> 24h).
            fresh, loaded = bevel_update_check._read_cache(
                cache_path=cache_file,
                now=now + bevel_update_check.CACHE_TTL_SECONDS + 1.0,
            )
            self.assertFalse(fresh)
            self.assertIsNone(loaded)

            # Tampered cache with untrusted URL must be rejected.
            cache_file.write_text(
                '{"checked_at": 1800000000.0, "release": {"tag": "v9.9.9", "url": "https://bad.example/x"}}',
                encoding="utf-8",
            )
            fresh, loaded = bevel_update_check._read_cache(cache_path=cache_file, now=now + 60.0)
            self.assertFalse(fresh)
            self.assertIsNone(loaded)

    def test_online_access_and_background_guards(self):
        with mock.patch.object(
            bevel_update_check, "_fetch_latest_release_json"
        ) as mock_fetch:
            # In background mode (like this test), start_background_check must NOT spawn a fetch.
            self.assertFalse(bevel_update_check.start_background_check())
            mock_fetch.assert_not_called()

            # With online_access disabled, manual check_now_sync must return "offline" with 0 network calls.
            fake_app = SimpleNamespace(
                online_access=False,
                background=False,
                bevel_version=(0, 1, 0),
                bevel_version_string="0.1.0",
            )
            with mock.patch.object(bevel_update_check, "bpy", SimpleNamespace(app=fake_app)):
                self.assertFalse(bevel_update_check.is_update_check_allowed(manual=False))
                self.assertFalse(bevel_update_check.is_update_check_allowed(manual=True))
                status, release = bevel_update_check.check_now_sync()
                self.assertEqual(status, "offline")
                self.assertIsNone(release)
            mock_fetch.assert_not_called()

            # Environment disable flag must also block checks.
            with mock.patch.dict(os.environ, {"BEVEL_DISABLE_UPDATE_CHECK": "1"}):
                status, release = bevel_update_check.check_now_sync()
                self.assertEqual(status, "disabled")
                self.assertIsNone(release)
                self.assertIsNone(bevel_update_check.get_available_update())
            mock_fetch.assert_not_called()

    def test_check_now_sync_update_and_up_to_date(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "bevel_update_cache.json"
            fake_app = SimpleNamespace(
                online_access=True,
                background=True,
                bevel_version=(0, 1, 0),
                bevel_version_string="0.1.0",
            )
            fake_bpy = SimpleNamespace(app=fake_app)

            newer_payload = {
                "tag_name": "v1.1.0",
                "html_url": "https://github.com/krysjezek/bevel/releases/tag/v1.1.0",
                "draft": False,
                "prerelease": False,
            }
            with (
                mock.patch.object(bevel_update_check, "bpy", fake_bpy),
                mock.patch.object(bevel_update_check, "get_cache_path", return_value=cache_file),
                mock.patch.object(
                    bevel_update_check,
                    "_fetch_latest_release_json",
                    return_value=("ok", newer_payload),
                ),
            ):
                status, release = bevel_update_check.check_now_sync()
                self.assertEqual(status, "update_available")
                self.assertIsNotNone(release)
                self.assertEqual(release["version"], "1.1")
                self.assertEqual(bevel_update_check.get_available_update(), release)
                self.assertTrue(cache_file.is_file())

            # Same version should report up_to_date and clear available update.
            same_payload = {
                "tag_name": "v0.1.0",
                "html_url": "https://github.com/krysjezek/bevel/releases/tag/v0.1.0",
                "draft": False,
                "prerelease": False,
            }
            with (
                mock.patch.object(bevel_update_check, "bpy", fake_bpy),
                mock.patch.object(bevel_update_check, "get_cache_path", return_value=cache_file),
                mock.patch.object(
                    bevel_update_check,
                    "_fetch_latest_release_json",
                    return_value=("ok", same_payload),
                ),
            ):
                status, release = bevel_update_check.check_now_sync()
                self.assertEqual(status, "up_to_date")
                self.assertIsNone(bevel_update_check.get_available_update())

            # 404 should report an error rather than claiming up_to_date.
            with (
                mock.patch.object(bevel_update_check, "bpy", fake_bpy),
                mock.patch.object(bevel_update_check, "get_cache_path", return_value=cache_file),
                mock.patch.object(
                    bevel_update_check,
                    "_fetch_latest_release_json",
                    return_value=("not_found", None),
                ),
            ):
                status, release = bevel_update_check.check_now_sync()
                self.assertEqual(status, "error")
                self.assertIsNone(release)

            # Unusable/malformed API payload should report an error rather than up_to_date.
            for bad_payload in ({"tag_name": "not-a-version"}, {"tag_name": "v1.2.0", "html_url": "https://evil.example/x"}, []):
                with (
                    mock.patch.object(bevel_update_check, "bpy", fake_bpy),
                    mock.patch.object(bevel_update_check, "get_cache_path", return_value=cache_file),
                    mock.patch.object(
                        bevel_update_check,
                        "_fetch_latest_release_json",
                        return_value=("ok", bad_payload),
                    ),
                ):
                    status, release = bevel_update_check.check_now_sync()
                    self.assertEqual(status, "error")
                    self.assertIsNone(release)

    def test_preferences_auto_update_off_switch(self):
        cycles_addon = bpy.context.preferences.addons.get("cycles")
        self.assertIsNotNone(cycles_addon)
        cycles_prefs = cycles_addon.preferences
        self.assertTrue(hasattr(cycles_prefs, "bevel_auto_update_check"))

        fake_app = SimpleNamespace(
            online_access=True,
            background=False,
            bevel_version=(0, 1, 0),
            bevel_version_string="0.1.0",
        )
        fake_ctx = SimpleNamespace(
            preferences=SimpleNamespace(
                addons={"cycles": SimpleNamespace(preferences=SimpleNamespace(bevel_auto_update_check=False))}
            )
        )
        with mock.patch.object(bevel_update_check, "bpy", SimpleNamespace(app=fake_app, context=fake_ctx)):
            self.assertFalse(bevel_update_check.is_auto_update_preference_enabled())
            self.assertFalse(bevel_update_check.is_update_check_allowed(manual=False))
            self.assertTrue(bevel_update_check.is_update_check_allowed(manual=True))
            self.assertIsNone(bevel_update_check.get_available_update())

    def test_wm_operator_and_splash_registered(self):
        self.assertTrue(hasattr(bpy.types, "WM_OT_bevel_check_updates"))
        self.assertTrue(hasattr(bpy.types, "WM_MT_splash"))
        self.assertTrue(hasattr(bpy.types, "WM_MT_splash_about"))

        # Running the operator with update checks disabled must succeed cleanly with zero network I/O.
        with mock.patch.dict(os.environ, {"BEVEL_DISABLE_UPDATE_CHECK": "1"}):
            result = bpy.ops.wm.bevel_check_updates()
            self.assertEqual(result, {'FINISHED'})


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BevelUpdateCheckTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
