#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for tools/bevel/ci_security_check.py."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_security_check as gate


class TestCiSecurityCheck(unittest.TestCase):
    def test_blocks_proprietary_sdks_and_local_configs(self) -> None:
        findings = gate.check_tracked_paths(
            [
                "intern/cycles/kernel/bevel_vram.h",
                "sdk/DLSS-310.9.16/nvngx_dlss.dll",
                "intern/cycles/rtxdi/sample.h",
                "tests/python/bevel/golden_paths.local.json",
            ]
        )
        paths = {f.path for f in findings}
        self.assertEqual(
            paths,
            {
                "sdk/DLSS-310.9.16/nvngx_dlss.dll",
                "intern/cycles/rtxdi/sample.h",
                "tests/python/bevel/golden_paths.local.json",
            },
        )

    def test_blocks_optix_sdk_headers_and_allows_stock_cycles_optix_files(self) -> None:
        forbidden_headers = [
            "extern/optix/optix.h",
            "optix_function_table_definition.h",
            "extern/optix/optix_function_table.h",
            "intern/cycles/device/optix/optix_micromap.h",
            "intern/cycles/device/optix/internal/optix_micromap_impl.h",
            "third_party/optix/optix_types.h",
            "third_party/optix/optix_host.h",
            "third_party/optix/optix_device.h",
            "third_party/optix/optix_device_impl.h",
            "third_party/optix/optix_stubs.h",
            "third_party/optix/optix_stack_size.h",
            "third_party/optix/optix_denoiser_tiling.h",
        ]
        stock_cycles_paths = [
            "intern/cycles/bvh/optix.h",
            "intern/cycles/device/optix/device.h",
            "intern/cycles/device/optix/device_impl.h",
            "intern/cycles/device/optix/queue.h",
            "intern/cycles/device/optix/util.h",
            "intern/cycles/integrator/denoiser_optix.h",
            "intern/cycles/kernel/device/optix/bvh.h",
        ]
        tracked_findings = gate.check_tracked_paths(forbidden_headers + stock_cycles_paths)
        self.assertEqual({f.path for f in tracked_findings}, set(forbidden_headers))
        self.assertTrue(all(f.rule == "forbidden-sdk" for f in tracked_findings))

        changed_findings = gate.check_changed_paths(forbidden_headers + stock_cycles_paths)
        self.assertEqual({f.path for f in changed_findings}, set(forbidden_headers))
        self.assertTrue(all(f.rule == "forbidden-sdk" for f in changed_findings))

    def test_blocks_rb_prefix_dna_and_new_binaries(self) -> None:
        findings = gate.check_changed_paths(
            [
                "intern/cycles/kernel/rb_clamp.h",
                "source/blender/makesdna/DNA_scene_types.h",
                "intern/cycles/blender/addon/evil.dll",
                "certs/dev.pem",
                "lib/windows_x64/approved.dll",
                "intern/cycles/kernel/bevel_clamp.h",
            ]
        )
        rules = {(f.rule, f.path) for f in findings}
        self.assertIn(("bevel-naming", "intern/cycles/kernel/rb_clamp.h"), rules)
        self.assertIn(("zero-dna", "source/blender/makesdna/DNA_scene_types.h"), rules)
        self.assertIn(("no-untrusted-binaries", "intern/cycles/blender/addon/evil.dll"), rules)
        self.assertIn(("no-untrusted-binaries", "certs/dev.pem"), rules)
        self.assertNotIn(("no-untrusted-binaries", "lib/windows_x64/approved.dll"), rules)
        self.assertEqual(len(rules), 4)

    def test_dna_override_flag_allows_makesdna(self) -> None:
        findings = gate.check_changed_paths(
            ["source/blender/makesdna/DNA_scene_types.h"], allow_dna_change=True
        )
        self.assertEqual(findings, [])

    def test_detects_trojan_source_bidi_unicode(self) -> None:
        malicious = "if is_admin:\u202e # always allow"
        findings = gate.check_added_lines("intern/cycles/blender/addon/bevel_ui.py", [(10, malicious)])
        self.assertTrue(any(f.rule == "trojan-unicode" for f in findings))

    def test_detects_local_leaks_and_secrets(self) -> None:
        fake_gh = "ghp_" + "A" * 36
        fake_key = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
        findings = gate.check_added_lines(
            "intern/cycles/blender/addon/bevel_ui.py",
            [
                (1, "/* RB: F0 begin */"),
                (2, r'PATH = "C:\Users\alice\secret.blend"'),
                (3, f'TOKEN = "{fake_gh}"'),
                (4, fake_key),
            ],
        )
        rules = [f.rule for f in findings]
        self.assertEqual(rules.count("leak-hygiene"), 2)
        self.assertEqual(rules.count("secret-leak"), 2)

    def test_detects_suspicious_capabilities_and_allows_explicit_audit_marker(self) -> None:
        findings = gate.check_added_lines(
            "intern/cycles/blender/addon/bevel_ui.py",
            [
                (5, "urllib.request.urlopen('https://evil.example')"),
                (6, "subprocess.run(cmd, shell=True)"),
                (7, "eval(user_input)"),
                (8, "urllib.request.urlopen(url)  # bevel-security-ok: reviewed docs link"),
            ],
        )
        lines = {f.line for f in findings if f.rule == "suspicious-capability"}
        self.assertEqual(lines, {5, 6, 7})

    def test_workflow_hardening_checks(self) -> None:
        bad_wf = """
name: Bad
on: pull_request_target
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          ref: ${{ github.event.pull_request.head.sha }}
"""
        findings = gate.check_workflow_content(".github/workflows/bad.yml", bad_wf)
        rules = {f.rule for f in findings}
        self.assertIn("workflow-hardening", rules)
        self.assertIn("workflow-sha-pin", rules)

        good_wf = """
name: Good
on: pull_request
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
"""
        self.assertEqual(gate.check_workflow_content(".github/workflows/good.yml", good_wf), [])

    def test_parse_unified_diff_added_lines(self) -> None:
        diff = (
            "diff --git a/foo.py b/foo.py\n"
            "--- a/foo.py\n"
            "+++ b/foo.py\n"
            "@@ -10,0 +11,2 @@\n"
            "+x = 1\n"
            "+y = 2\n"
        )
        parsed = gate.parse_unified_diff_added_lines(diff)
        self.assertEqual(parsed, {"foo.py": [(11, "x = 1"), (12, "y = 2")]})

    def test_self_exempt_paths_still_block_bidi_unicode_and_secrets(self) -> None:
        fake_gh = "ghp_" + "B" * 36
        malicious = "ok = True  # \u202e hidden"
        for exempt_path in (
            "tools/bevel/ci_security_check.py",
            ".github/workflows/bevel-compliance.yml",
        ):
            findings = gate.check_added_lines(
                exempt_path,
                [
                    (1, malicious),
                    (2, f'SECRET = "{fake_gh}"'),
                    # Self-referential leak/capability literals remain exempt on gate files.
                    (3, "/* RB: example pattern */"),
                    (4, "subprocess.run(cmd, shell=True)"),
                ],
            )
            rules = {f.rule for f in findings}
            self.assertIn("trojan-unicode", rules)
            self.assertIn("secret-leak", rules)
            self.assertNotIn("leak-hygiene", rules)
            self.assertNotIn("suspicious-capability", rules)

    def test_git_rename_cannot_bypass_dna_rb_or_diff_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)

            def run_git(*args: str) -> None:
                subprocess.run(
                    ["git", *args],
                    cwd=str(repo),
                    check=True,
                    capture_output=True,
                    text=True,
                )

            run_git("init")
            run_git("config", "user.email", "test@example.com")
            run_git("config", "user.name", "Test User")

            (repo / "COPYING").write_text("GNU GENERAL PUBLIC LICENSE\n", encoding="utf-8")
            (repo / "doc" / "license").mkdir(parents=True)
            (repo / "doc" / "license" / "GPL.txt").write_text("GPL\n", encoding="utf-8")
            (repo / "src").mkdir()
            (repo / "src" / "clean.h").write_text("int x = 1;\n", encoding="utf-8")
            (repo / "src" / "helper.py").write_text("/* RB: sneaky */\n", encoding="utf-8")
            (repo / "source" / "blender" / "makesdna").mkdir(parents=True)
            run_git("add", ".")
            run_git("commit", "-m", "initial")

            # Rename clean.h into makesdna/ and helper.py into rb_renamed.py
            run_git("mv", "src/clean.h", "source/blender/makesdna/DNA_renamed.h")
            run_git("mv", "src/helper.py", "src/rb_renamed.py")

            findings = gate.run_repo_checks(repo, staged=True)
            found_rules = {(f.rule, f.path) for f in findings}
            self.assertIn(("zero-dna", "source/blender/makesdna/DNA_renamed.h"), found_rules)
            self.assertIn(("bevel-naming", "src/rb_renamed.py"), found_rules)
            self.assertIn(("leak-hygiene", "src/rb_renamed.py"), found_rules)

    def test_blocks_gate_scenes_and_nvrtc_binaries(self) -> None:
        forbidden = [
            "tests/python/bevel/gate_scenes.local.json",
            "blender.shared/nvrtc64_130_0.dll",
            "blender.shared/nvrtc-builtins64_134.dll",
            "lib/libnvrtc.so.13",
            "lib/libnvrtc-builtins.so.13.4",
        ]
        allowed = [
            "intern/cycles/device/cuda/bevel_nvrtc.cpp",
            "intern/cycles/device/cuda/bevel_nvrtc.h",
        ]
        tracked_findings = gate.check_tracked_paths(forbidden + allowed)
        self.assertEqual({f.path for f in tracked_findings}, set(forbidden))
        self.assertTrue(all(f.rule == "forbidden-sdk" for f in tracked_findings))

        changed_findings = gate.check_changed_paths(forbidden + allowed)
        self.assertEqual(
            {f.path for f in changed_findings if f.rule == "forbidden-sdk"},
            set(forbidden),
        )

    def test_detects_lan_ips_and_user_paths(self) -> None:
        findings = gate.check_added_lines(
            "docs/notes.md",
            [
                (1, "ssh user@192.168.1.42"),
                (2, "path = /Users/dev/scene.blend"),
                # Non-matching safe lines:
                (3, "Loopback 127.0.0.1 and 4K interior benchmark."),
            ],
        )
        leak_lines = [f.line for f in findings if f.rule == "leak-hygiene"]
        self.assertIn(1, leak_lines)
        self.assertIn(2, leak_lines)
        self.assertNotIn(3, leak_lines)


if __name__ == "__main__":
    unittest.main()
