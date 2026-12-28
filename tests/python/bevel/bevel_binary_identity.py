# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-B10-3
"""Stock GPU kernel binaries: byte identity against a base build.

Every stock module (`kernel_sm_XX.cubin`, `kernel_optix*.ptx` without `_bevel`, HIP fatbins if
any) found in `--new` must be SHA-256-identical to the same file in `--base`. When a file differs,
the tool falls back to the code itself: per-function `cuobjdump -sass` text for cubins (needs the
CUDA toolkit on PATH or `--cuobjdump`), and the PTX text with nvcc's per-path hash prefixes of
internal symbols normalised (`_INTERNAL_<8hex>_`, `__nv_static_NN__<8hex>_`), so two builds of the
same source from different directories compare equal. Any remaining difference is a FAIL.

    python bevel_binary_identity.py --base <dir> --new <build>/intern/cycles/kernel/device \\
        [--out tax.json]

Directories are searched recursively for `.cubin`, `.ptx` and `.fatbin` files, also zstd-compressed
(`.zst`, as a package ships them in `lib/`; compared decompressed, needs `zstandard`). Two files with
one name under one root are an error (`DuplicateModule`); a `.zst` module without a same-named base
file is compared with the uncompressed base file. Exit code 0 when every stock module is identical,
1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

STOCK_PATTERNS = ("kernel_sm_*.cubin", "kernel_optix*.ptx", "kernel_gfx*.fatbin", "kernel_compute_*.ptx")
STOCK_PATTERNS = STOCK_PATTERNS + tuple(p + ".zst" for p in STOCK_PATTERNS)
RE_PTX_HASH = re.compile(r"(_INTERNAL_[0-9a-f]{8}_|__nv_static_\d+__[0-9a-f]{8}_)")


def is_stock(name: str) -> bool:
    """Stock modules: every kernel module except the Bevel variants."""
    return "_bevel" not in name


class DuplicateModule(RuntimeError):
    """Two module files with one name under one root (ambiguous comparison)."""


def find_modules(root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for pat in STOCK_PATTERNS:
        for p in root.rglob(pat):
            if not is_stock(p.name):
                continue
            if p.name in out and out[p.name] != p:
                raise DuplicateModule(f"{p.name}: {out[p.name]} and {p}")
            out[p.name] = p
    return out


def read_module(path: Path) -> bytes:
    data = path.read_bytes()
    if path.suffix == ".zst":
        import zstandard
        data = zstandard.ZstdDecompressor().decompressobj().decompress(data)
    return data


def sha256(path: Path) -> str:
    return hashlib.sha256(read_module(path)).hexdigest()


def normalise_ptx(text: str) -> str:
    return RE_PTX_HASH.sub("_HASH_", text)


def sass(path: Path, cuobjdump: str) -> str | None:
    try:
        proc = subprocess.run([cuobjdump, "-sass", str(path)], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def compare(base: Path, new: Path, cuobjdump: str | None) -> dict:
    row = {"file": new.name, "base_sha256": sha256(base), "new_sha256": sha256(new)}
    if row["base_sha256"] == row["new_sha256"]:
        row.update(identical=True, method="sha256")
        return row
    kind = new.name.removesuffix(".zst").rsplit(".", 1)[-1]
    if kind == "ptx":
        a = normalise_ptx(read_module(base).decode("utf-8", errors="replace"))
        b = normalise_ptx(read_module(new).decode("utf-8", errors="replace"))
        row.update(identical=(a == b), method="ptx-normalised")
        if a != b:
            al, bl = a.splitlines(), b.splitlines()
            first = next((i for i, (x, y) in enumerate(zip(al, bl)) if x != y), min(len(al), len(bl)))
            row["first_diff_line"] = first + 1
            row["lines"] = [len(al), len(bl)]
        return row
    if new.suffix == ".cubin" and cuobjdump:  # uncompressed cubins only (cuobjdump reads files)
        a, b = sass(base, cuobjdump), sass(new, cuobjdump)
        if a is not None and b is not None:
            row.update(identical=(a == b), method="sass")
            return row
    row.update(identical=False, method="sha256")
    return row


def run(base_dir: Path, new_dir: Path, cuobjdump: str | None) -> dict:
    base = find_modules(base_dir)
    new = find_modules(new_dir)
    rows = []
    for name in sorted(new):
        base_name = name if name in base else name.removesuffix(".zst")
        if base_name not in base:
            rows.append({"file": name, "identical": False, "method": "missing-in-base"})
            continue
        rows.append(compare(base[base_name], new[name], cuobjdump))
    compared = {n.removesuffix(".zst") for n in new} | set(new)
    missing = sorted(set(base) - compared)
    ok = bool(rows) and all(r["identical"] for r in rows) and not missing
    return {"verdict": "PASS" if ok else "FAIL", "modules": rows, "missing_in_new": missing,
            "base": str(base_dir), "new": str(new_dir)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cuobjdump", default=shutil.which("cuobjdump"))
    args = ap.parse_args(argv)
    res = run(Path(args.base), Path(args.new), args.cuobjdump)
    text = json.dumps(res, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    for r in res["modules"]:
        print(f"{'OK  ' if r['identical'] else 'DIFF'} {r['file']} ({r['method']})")
    if res["missing_in_new"]:
        print("missing in new:", ", ".join(res["missing_in_new"]))
    print(res["verdict"])
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
