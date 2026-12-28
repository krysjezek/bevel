#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Install Bevel's local git pre-commit security & compliance hook.

Leaves Blender's existing Git LFS hooks (`pre-push`, `post-checkout`,
`post-commit`, `post-merge`) completely untouched.
"""

from __future__ import annotations

from pathlib import Path
import stat
import sys

HOOK_BODY = """#!/bin/sh
# Bevel local pre-commit compliance & security gate
set -e
REPO_ROOT="$(git rev-parse --show-toplevel)"

find_python() {
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sys; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
      echo "$cand"
      return 0
    fi
  done
  if command -v py >/dev/null 2>&1 && py -3 -c "import sys; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
    echo "py -3"
    return 0
  fi
  # Windows fallback when Microsoft Store WindowsApps stub precedes real Python on PATH.
  for win_cand in "$LOCALAPPDATA/Python/bin/python.exe" "$USERPROFILE/AppData/Local/Python/bin/python.exe"; do
    if [ -x "$win_cand" ] && "$win_cand" -c "import sys; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
      echo "$win_cand"
      return 0
    fi
  done
  return 1
}

PY_CMD="$(find_python)" || {
  echo "ERROR: Python 3.10+ not found; cannot run Bevel pre-commit security check." >&2
  exit 1
}

# shellcheck disable=SC2086
exec $PY_CMD "$REPO_ROOT/tools/bevel/ci_security_check.py" --repo-root "$REPO_ROOT" --staged
"""


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    hooks_dir = repo_root / ".git" / "hooks"
    if not hooks_dir.is_dir():
        print(f"ERROR: git hooks directory not found at {hooks_dir}", file=sys.stderr)
        return 1

    hook_path = hooks_dir / "pre-commit"
    hook_path.write_text(HOOK_BODY, encoding="utf-8", newline="\n")
    try:
        mode = hook_path.stat().st_mode
        hook_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass

    print(f"Installed Bevel pre-commit hook at {hook_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
