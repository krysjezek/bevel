# Security Policy

## Reporting a Vulnerability

If you find a security issue in Bevel, please report it privately rather than opening a public GitHub Issue:

- **Channel:** [GitHub Security Advisories](https://github.com/krysjezek/bevel/security/advisories/new)
- **Helpful details:**
  - Bevel version or commit SHA and platform (Windows / Linux / macOS, CPU / CUDA / OptiX / Metal).
  - Minimal reproduction steps or a small synthetic `.blend` / Python script.
  - Expected vs. actual behavior and impact.

## Scope

In scope:
- Issues introduced by Bevel's `bevel_*` C++, CUDA, OptiX, Metal, or Python code.
- Build scripts, CI workflows, or release packaging issues.
- Unexpected network access or code execution introduced by Bevel scripts.

For vulnerabilities in unmodified upstream Blender 5.3.1 code, please also report upstream to the [Blender Foundation Security Team](https://www.blender.org/security/).

## Network Behavior

Bevel includes zero telemetry. The only network call Bevel adds is an optional, read-only update check against `https://api.github.com/repos/krysjezek/bevel/releases/latest` (cached locally for 24 hours, sending only `User-Agent: Bevel/<version>`). It strictly respects **Allow Online Access**, can be turned off independently under **Preferences → System → Network → Check for Bevel Updates**, and can be disabled via `BEVEL_DISABLE_UPDATE_CHECK=1`.

## Verifying Releases

Official Bevel releases are:
1. Built from public Git tags (`vX.Y.Z`) with the upstream Blender base commit and cherry-picked fixes listed in the release notes.
2. Checked by `tools/bevel/verify_release_manifest.py` to prevent proprietary SDK DLLs, debug symbols, or local configs from shipping.
3. Published with `SHA256SUMS.txt` checksums for local verification.
