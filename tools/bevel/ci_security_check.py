#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Bevel security, compliance, and supply-chain gate.

Runs both locally (via `.git/hooks/pre-commit` with `--staged`) and in GitHub
Actions CI (`--base <sha> --head <sha>`). Uses only the Python standard library
so the gate itself introduces zero third-party supply-chain risk.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys

# Files whose own source legitimately contains pattern literals for these checks.
SELF_EXEMPT_DIFF_PATHS = {
    "tools/bevel/ci_security_check.py",
    "tools/bevel/test_ci_security_check.py",
    "tools/bevel/verify_release_manifest.py",
    ".github/workflows/bevel-compliance.yml",
}

FORBIDDEN_TRACKED_FILE_RE = re.compile(
    r"(^|/)("
    r"nvngx_dlss[^/]*|"
    r"dlss[-_]?sdk|"
    r"rtxdi|"
    r"(?:extern|third_party|sdk)/[^/]*optix[^/]*/optix\.h$|"
    r"optix_(?:function_table(?:_definition)?|micromap(?:_impl)?|types|host|device|device_impl(?:_transformations)?|stubs|stack_size|denoiser_tiling|[789]_(?:device|host|types))\.h$|"
    r"sdk/DLSS|"
    r"golden_paths\.local\.json|"
    r"gate_scenes\.local\.json|"
    r"credentials\.json|"
    r"nvrtc64_[^/]*\.dll|"
    r"nvrtc-builtins64_[^/]*\.dll|"
    r"libnvrtc[^/]*\.so[^/]*"
    r")",
    re.IGNORECASE,
)

FORBIDDEN_NEW_BINARY_EXTS = {
    ".dll",
    ".exe",
    ".so",
    ".dylib",
    ".pyd",
    ".whl",
    ".zip",
    ".7z",
    ".tar",
    ".tgz",
    ".jar",
    ".msi",
    ".dmg",
    ".pkg",
    ".appimage",
    ".pem",
    ".p12",
    ".pfx",
    ".key",
}

BAD_FILENAME_RE = re.compile(r"(^|/)rb_", re.IGNORECASE)

LEAK_LINE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("non-standard RB hook marker", re.compile(r"(/\*|#)\s*RB:")),
    ("Windows local user path", re.compile(r"[A-Za-z]:[/\\]Users[/\\]", re.IGNORECASE)),
    ("macOS local user path", re.compile(r"(?<![A-Za-z0-9_])/Users/[A-Za-z0-9._-]+/")),
    ("private LAN IP address", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
]

# Trojan Source (CVE-2021-42574) bidirectional & invisible control characters.
TROJAN_CODEPOINTS: dict[int, str] = {
    0x061C: "ARABIC LETTER MARK",
    0x200B: "ZERO WIDTH SPACE",
    0x200C: "ZERO WIDTH NON-JOINER",
    0x200D: "ZERO WIDTH JOINER",
    0x200E: "LEFT-TO-RIGHT MARK",
    0x200F: "RIGHT-TO-LEFT MARK",
    0x202A: "LEFT-TO-RIGHT EMBEDDING",
    0x202B: "RIGHT-TO-LEFT EMBEDDING",
    0x202C: "POP DIRECTIONAL FORMATTING",
    0x202D: "LEFT-TO-RIGHT OVERRIDE",
    0x202E: "RIGHT-TO-LEFT OVERRIDE",
    0x2066: "LEFT-TO-RIGHT ISOLATE",
    0x2067: "RIGHT-TO-LEFT ISOLATE",
    0x2068: "FIRST STRONG ISOLATE",
    0x2069: "POP DIRECTIONAL ISOLATE",
}

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub Classic Token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("GitHub Fine-Grained Token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    (
        "Private Key Material",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Stripe API Key", re.compile(r"\b[sr]k_live_[0-9A-Za-z]{24,}\b")),
    ("HuggingFace Token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("NVIDIA NGC API Key", re.compile(r"\bnvapi-[A-Za-z0-9_-]{32,}\b")),
    ("npm Access Token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("PyPI API Token", re.compile(r"\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{30,}\b")),
    ("Chat Webhook/Bot Token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Provider API Key (sk-ant)", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("Provider API Key (sk)", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
]

# Suspicious runtime/build capabilities that a Cycles fork should not add
# silently. Annotate legitimate reviewed exceptions inline with
# `bevel-security-ok: <reason>`.
SUSPICIOUS_CAPABILITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("outbound HTTP/URL fetch", re.compile(r"\b(urllib\.request|http\.client|requests\.(get|post|put|request))\b")),
    ("raw socket connection", re.compile(r"\bsocket\.create_connection\b|\.\s*connect\s*\(")),
    ("shell download utility", re.compile(r"\b(curl|wget|Invoke-WebRequest|Invoke-RestMethod)\b")),
    ("dynamic code execution", re.compile(r"(?<![A-Za-z0-9_.])(eval|exec|__import__)\s*\(")),
    ("shell command execution", re.compile(r"\bos\.system\s*\(|\bshell\s*=\s*True\b")),
    ("dynamic native library loader", re.compile(r"\b(ctypes\.(CDLL|WinDLL|OleDLL)|LoadLibrary[AW]?|dlopen)\s*\(")),
    ("base64 decode call", re.compile(r"\bbase64\.b64decode\s*\(")),
]

CAPABILITY_SCAN_EXTS = {
    ".py",
    ".sh",
    ".bash",
    ".cmd",
    ".bat",
    ".ps1",
    ".cmake",
    ".yml",
    ".yaml",
}

SECURITY_OVERRIDE_MARKER = "bevel-security-ok:"
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
WORKFLOW_USES_RE = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")


@dataclass(frozen=True)
class Finding:
    rule: str
    path: str
    message: str
    line: int | None = None

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"[{self.rule}] {loc}: {self.message}"


def _run_git(repo_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def check_gpl_integrity(repo_root: Path) -> list[Finding]:
    findings: list[Finding] = []
    copying = repo_root / "COPYING"
    license_dir = repo_root / "doc" / "license"
    if not copying.is_file():
        findings.append(Finding("gpl-license", "COPYING", "Required GPL COPYING file is missing."))
    else:
        text = copying.read_text(encoding="utf-8", errors="replace")
        if "GNU GENERAL PUBLIC LICENSE" not in text.upper():
            findings.append(
                Finding("gpl-license", "COPYING", "COPYING does not contain GNU GENERAL PUBLIC LICENSE notice.")
            )
    if not license_dir.is_dir():
        findings.append(Finding("gpl-license", "doc/license", "Required doc/license directory is missing."))
    return findings


def check_tracked_paths(tracked_files: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for rel in tracked_files:
        norm = rel.replace("\\", "/")
        if FORBIDDEN_TRACKED_FILE_RE.search(norm):
            findings.append(
                Finding(
                    "forbidden-sdk",
                    norm,
                    "Forbidden proprietary SDK, binary, or local-only file is tracked in git.",
                )
            )
    return findings


def check_changed_paths(changed_files: list[str], allow_dna_change: bool = False) -> list[Finding]:
    findings: list[Finding] = []
    for rel in changed_files:
        norm = rel.replace("\\", "/")
        if FORBIDDEN_TRACKED_FILE_RE.search(norm):
            findings.append(
                Finding("forbidden-sdk", norm, "Forbidden proprietary SDK or local-only file.")
            )
        if BAD_FILENAME_RE.search(norm):
            findings.append(
                Finding("bevel-naming", norm, "Non-standard `rb_` filename prefix detected; use `bevel_` instead.")
            )
        if norm.startswith("source/blender/makesdna/") and not allow_dna_change:
            findings.append(
                Finding(
                    "zero-dna",
                    norm,
                    "Bevel forbids new .blend DNA (source/blender/makesdna/) to preserve Stock 5.3 round-trip compatibility.",
                )
            )
        suffix = Path(norm).suffix.lower()
        if suffix in FORBIDDEN_NEW_BINARY_EXTS and not norm.startswith("lib/"):
            findings.append(
                Finding(
                    "no-untrusted-binaries",
                    norm,
                    f"Compiled binary/archive ({suffix}) must not be committed directly to the source tree.",
                )
            )
    return findings


def check_added_lines(path: str, added_lines: list[tuple[int, str]]) -> list[Finding]:
    norm = path.replace("\\", "/")
    # Self-exempt files legitimately contain pattern literals for leak/capability rules,
    # but Trojan Source bidi Unicode and secret scanning ALWAYS run on every file.
    is_self_exempt = norm in SELF_EXEMPT_DIFF_PATHS

    findings: list[Finding] = []
    lower_name = Path(norm).name.lower()
    suffix = Path(norm).suffix.lower()
    scan_capabilities = (
        not is_self_exempt
        and (
            suffix in CAPABILITY_SCAN_EXTS
            or lower_name == "cmakelists.txt"
            or "bevel_" in lower_name
            or norm.startswith("tools/bevel/")
            or norm.startswith(".github/")
        )
    )

    for lineno, text in added_lines:
        # 1. Trojan Source / invisible bidi control characters (never allowed).
        for ch in text:
            cp = ord(ch)
            if cp in TROJAN_CODEPOINTS:
                findings.append(
                    Finding(
                        "trojan-unicode",
                        norm,
                        f"Forbidden invisible/bidirectional Unicode U+{cp:04X} ({TROJAN_CODEPOINTS[cp]}).",
                        lineno,
                    )
                )
                break
        if "\ufeff" in text[1:]:
            findings.append(
                Finding("trojan-unicode", norm, "Unexpected mid-line BOM (U+FEFF) detected.", lineno)
            )

        # 2. Local path / legacy RB leaks (exempt only for self-referential gate/test files).
        if not is_self_exempt:
            for label, pat in LEAK_LINE_PATTERNS:
                if pat.search(text):
                    findings.append(
                        Finding("leak-hygiene", norm, f"Forbidden {label} detected in added line.", lineno)
                    )

        # 3. Hardcoded secrets / private keys (never allowed, even on self-exempt paths).
        for label, pat in SECRET_PATTERNS:
            if pat.search(text):
                findings.append(
                    Finding("secret-leak", norm, f"Potential {label} detected in added line.", lineno)
                )

        # 4. Suspicious runtime/build capabilities (unless explicitly audited or self-exempt).
        if scan_capabilities and SECURITY_OVERRIDE_MARKER not in text:
            for label, pat in SUSPICIOUS_CAPABILITY_PATTERNS:
                if pat.search(text):
                    findings.append(
                        Finding(
                            "suspicious-capability",
                            norm,
                            (
                                f"Suspicious {label} detected. If genuinely required, document and "
                                f"annotate inline with `{SECURITY_OVERRIDE_MARKER} <reason>` for CODEOWNERS review."
                            ),
                            lineno,
                        )
                    )

    return findings


def check_workflow_content(path: str, content: str) -> list[Finding]:
    norm = path.replace("\\", "/")
    findings: list[Finding] = []
    lines = content.splitlines()

    has_permissions = any(re.match(r"^permissions\s*:", line) for line in lines)
    if not has_permissions:
        findings.append(
            Finding(
                "workflow-hardening",
                norm,
                "GitHub workflow must declare explicit top-level `permissions:` (least privilege).",
            )
        )

    uses_pr_target = any(re.search(r"\bpull_request_target\b", line) for line in lines)
    checks_out_pr_head = any("github.event.pull_request.head" in line for line in lines)
    if uses_pr_target and checks_out_pr_head:
        findings.append(
            Finding(
                "workflow-hardening",
                norm,
                "Dangerous `pull_request_target` combined with untrusted PR head checkout is forbidden.",
            )
        )

    for idx, line in enumerate(lines, start=1):
        m = WORKFLOW_USES_RE.match(line)
        if not m:
            continue
        ref_spec = m.group(1).strip("\"'")
        if ref_spec.startswith("./") or ref_spec.startswith("docker://"):
            continue
        if "@" not in ref_spec:
            findings.append(
                Finding(
                    "workflow-sha-pin",
                    norm,
                    f"Action `{ref_spec}` must be pinned to a full 40-char commit SHA.",
                    idx,
                )
            )
            continue
        _, ref = ref_spec.rsplit("@", 1)
        if not SHA40_RE.match(ref):
            findings.append(
                Finding(
                    "workflow-sha-pin",
                    norm,
                    f"Action `{ref_spec}` uses mutable ref `{ref}`; pin to a full 40-char commit SHA.",
                    idx,
                )
            )

    return findings


def parse_unified_diff_added_lines(diff_text: str) -> dict[str, list[tuple[int, str]]]:
    """Parse `git diff -U0` output into {path: [(new_lineno, line_text), ...]}."""
    result: dict[str, list[tuple[int, str]]] = {}
    current_path: str | None = None
    current_line = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            current_path = raw[6:]
            result.setdefault(current_path, [])
        elif raw.startswith("+++ /dev/null"):
            current_path = None
        elif raw.startswith("@@ "):
            m = hunk_re.match(raw)
            if m:
                current_line = int(m.group(1))
        elif current_path is not None:
            if raw.startswith("+") and not raw.startswith("+++"):
                result[current_path].append((current_line, raw[1:]))
                current_line += 1
            elif not raw.startswith("-") and not raw.startswith("\\"):
                current_line += 1
    return result


def run_repo_checks(
    repo_root: Path,
    staged: bool = False,
    base: str | None = None,
    head: str | None = None,
    allow_dna_change: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    findings.extend(check_gpl_integrity(repo_root))

    tracked = [p for p in _run_git(repo_root, ["ls-files"]).splitlines() if p]
    findings.extend(check_tracked_paths(tracked))

    diff_cmd: list[str]
    name_cmd: list[str]
    if staged:
        name_cmd = ["diff", "--cached", "--no-renames", "--name-only", "--diff-filter=ACMR"]
        diff_cmd = ["diff", "--cached", "--no-renames", "-U0", "--diff-filter=ACMR"]
    elif base and head:
        name_cmd = ["diff", "--no-renames", "--name-only", "--diff-filter=ACMR", base, head]
        diff_cmd = ["diff", "--no-renames", "-U0", "--diff-filter=ACMR", base, head]
    else:
        # Fallback: inspect all workflow files in repo even when no diff range given.
        workflows_dir = repo_root / ".github" / "workflows"
        if workflows_dir.is_dir():
            for wf in sorted(workflows_dir.glob("*.y*ml")):
                rel = wf.relative_to(repo_root).as_posix()
                findings.extend(check_workflow_content(rel, wf.read_text(encoding="utf-8", errors="replace")))
        return findings

    changed_files = [p for p in _run_git(repo_root, name_cmd).splitlines() if p]
    findings.extend(check_changed_paths(changed_files, allow_dna_change=allow_dna_change))

    diff_text = _run_git(repo_root, diff_cmd)
    added_by_file = parse_unified_diff_added_lines(diff_text)
    for rel, lines in added_by_file.items():
        findings.extend(check_added_lines(rel, lines))

    # Always audit all workflow files currently on disk (small set, high impact).
    workflows_dir = repo_root / ".github" / "workflows"
    if workflows_dir.is_dir():
        for wf in sorted(workflows_dir.glob("*.y*ml")):
            rel = wf.relative_to(repo_root).as_posix()
            findings.extend(check_workflow_content(rel, wf.read_text(encoding="utf-8", errors="replace")))

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bevel compliance and security gate")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--staged", action="store_true", help="Check staged git changes (pre-commit mode)")
    parser.add_argument("--base", help="Base git commit SHA for diff check")
    parser.add_argument("--head", help="Head git commit SHA for diff check")
    parser.add_argument(
        "--allow-dna-change",
        action="store_true",
        help="Allow source/blender/makesdna/ edits (only set by labeled PRs)",
    )
    args = parser.parse_args(argv)

    findings = run_repo_checks(
        repo_root=args.repo_root,
        staged=args.staged,
        base=args.base,
        head=args.head,
        allow_dna_change=args.allow_dna_change,
    )
    if findings:
        print(f"Bevel security & compliance check FAILED ({len(findings)} finding(s)):", file=sys.stderr)
        for f in findings:
            print(f"  - {f.format()}", file=sys.stderr)
        return 1

    print("Bevel security & compliance check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
