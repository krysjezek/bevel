# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-B10-3
"""Stock CPU kernel code: per-function disassembly identity against main.

Compares two compiled CPU kernel objects (MSVC COFF, e.g. `kernel_avx2.cpp.obj` of a main build and of
a branch build, compiled with the same flags) function by function:
- function names come from the COMDAT symbol of each code section (`dumpbin /headers`), the code from
  `dumpbin /disasm:nobytes`, in section order (a count mismatch is an error, never a PASS);
- addresses are dropped and anonymous-namespace hashes (`?A0x<8 hex>`, which depend on the source
  path) normalised;
- Bevel code is recognised by the identifier, not by a substring: the function's own name or its
  enclosing class / namespace in the mangled name starts with `bevel_` or `Bevel`. Stock Cycles'
  `svm_bevel*` (the Bevel shader node) is stock code;
- PASS when every function of the base exists in the new object with identical code, except
  Bevel functions and the expected hooks: functions listed in `--expect-hooks` (one mangled name per
  line, `#` comments) that now call Bevel code they did not call in the base, and the unwind funclets
  (`?dtor$N@?0?<hook>@4HA`) of such a changed hook, and hooks listed `inline <name>` (a few Bevel
  instructions inlined behind the feature check, reviewed by hand). Any other changed function fails,
  whatever it calls. New functions must be Bevel code. A moved struct member shows as a changed
  displacement in otherwise identical functions.

    python bevel_cpu_kernel_identity.py --base main_kernel_avx2.obj --new kernel_avx2.cpp.obj \\
        --expect-hooks bevel_cpu_kernel_hooks.txt [--dumpbin dumpbin.exe] [--out cpu_identity.json]

Run it on every CPU kernel object (`kernel.cpp.obj`, the SSE4.2 baseline, and
`kernel_avx2.cpp.obj`): code generation differs per ISA.

Exit code 0 on PASS, 1 otherwise. Windows / MSVC objects only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

_ANON = re.compile(r"\?A0x[0-9a-f]{8}")
_ADDR = re.compile(r"^\s*[0-9A-F]{8,16}:\s*")


def _code_sections(headers: str) -> list[str]:
    """Names of the code sections in section order: the COMDAT symbol (anonymous-namespace hash
    normalised), else `<name k>` for the k-th such section without one."""
    out = []
    plain: dict[str, int] = {}
    for chunk in re.split(r"^SECTION HEADER #", headers, flags=re.M)[1:]:
        lines = chunk.splitlines()
        name = lines[1].split()[0] if len(lines) > 1 and lines[1].strip() else ""
        if not name.startswith(".text") or not re.search(r"^\s+Code\s*$", chunk, flags=re.M):
            continue
        sym = re.search(r"COMDAT; sym=.*\((\S+)\)\s*$", chunk, flags=re.M)
        if sym:
            out.append(_ANON.sub("?A0xANON", sym.group(1)))
        else:
            plain[name] = plain.get(name, 0) + 1
            out.append(f"<{name} {plain[name]}>")
    return out


def _blocks(disasm: str) -> list[str]:
    """The disassembly of each code section, addresses dropped, anonymous namespaces normalised."""
    body = disasm.split("File Type: EXTENDED COFF OBJECT", 1)[-1]
    body = body.split("\n  Summary", 1)[0]
    out = []
    for block in re.split(r"\n\s*\n", body):
        lines = [_ADDR.sub("", line).rstrip() for line in block.strip().splitlines() if line.strip()]
        if lines:
            out.append(_ANON.sub("?A0xANON", "\n".join(lines)))
    return out


def parse(headers: str, disasm: str) -> dict[str, str]:
    names, blocks = _code_sections(headers), _blocks(disasm)
    if len(names) != len(blocks):
        raise ValueError(f"{len(names)} code sections but {len(blocks)} disassembly blocks")
    out: dict[str, str] = {}
    for name, code in zip(names, blocks):
        if name in out:
            raise ValueError(f"function {name} twice")
        out[name] = code
    return out


# MSVC mangled name: an optional operator / template prefix (`??0`, `??_G`, `??$`), the function's
# identifier, then its enclosing class or namespace (if any).
_MANGLED = re.compile(r"^(?:\?\?(?:\$|_?[0-9A-Z]))?\??([A-Za-z_]\w*)@(?:([A-Za-z_]\w*)@)?")


def _is_bevel_symbol(sym: str) -> bool:
    """Bevel code by identifier: the function or its enclosing scope is named `bevel_*` / `Bevel*`.
    `svm_bevel`, `svm_node_bevel`, `svm_bevel_cubic_eval` are stock. An MSVC unwind funclet of a
    Bevel function belongs to that Bevel function."""
    parent = funclet_parent(sym)
    if parent is not None:
        sym = parent
    m = _MANGLED.match(sym)
    parts = m.groups() if m else (sym,)
    return any(p is not None and (p.startswith("bevel_") or p.startswith("Bevel")) for p in parts)


def _bevel_calls(code: str) -> set[str]:
    return {t for t in re.findall(r"call\s+(?:qword ptr \[)?(\?[^\s\]]+)", code) if _is_bevel_symbol(t)}


# An MSVC unwind funclet (`?dtor$N@?0?<parent>@4HA`, also catch / fin / filt) belongs to its parent
# function; its frame offsets move with the parent's frame.
_FUNCLET = re.compile(r"^\?(?:dtor|catch|fin|filt)\$\d+@\?\d+\?(.+)@4HA$")


def funclet_parent(sym: str) -> str | None:
    """The mangled name of the function an unwind funclet belongs to, else None."""
    m = _FUNCLET.match(sym)
    return m.group(1) if m else None


def _hook_lines(path: str | None) -> list[tuple[bool, str]]:
    """(inline?, mangled name) per hook line; `inline <name>` marks an inline hook."""
    if not path:
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        inline = line.startswith("inline ")
        name = line[len("inline "):].strip() if inline else line
        out.append((inline, _ANON.sub("?A0xANON", name)))
    return out


def load_hooks(path: str | None) -> frozenset[str]:
    """Expected hook functions (mangled names, anonymous namespaces normalised), one per line."""
    return frozenset(name for _, name in _hook_lines(path))


def load_inline_hooks(path: str | None) -> frozenset[str]:
    """Hooks listed `inline <name>`: stock functions with a few Bevel instructions inlined behind
    the feature check."""
    return frozenset(name for inline, name in _hook_lines(path) if inline)


def compare(base: dict[str, str], new: dict[str, str], hooks: frozenset[str] = frozenset(),
            inline_hooks: frozenset[str] = frozenset()) -> dict:
    changed = sorted(n for n in base if n in new and base[n] != new[n])
    changed_bevel = [n for n in changed if _is_bevel_symbol(n)]
    # An expected hook may differ only by calling Bevel code it did not call in the base.
    changed_hook = [n for n in changed if n not in changed_bevel and n in hooks and
                    bool(_bevel_calls(new[n]) - _bevel_calls(base[n]))]
    changed_hook_inline = [n for n in changed if n not in changed_bevel and n not in changed_hook and
                           n in inline_hooks]
    hooked = set(changed_hook) | set(changed_hook_inline)
    changed_hook_funclet = [n for n in changed if n not in changed_bevel and n not in hooked and
                            funclet_parent(n) in hooked]
    changed_stock = [n for n in changed if n not in changed_bevel and n not in hooked and
                     n not in changed_hook_funclet]
    removed_all = sorted(n for n in base if n not in new)
    # A static helper whose EVERY caller in `base` is a hooked function may be inlined by MSVC
    # into those hooked callers when they recompile; any unhooked caller would have differed above.
    removed_inlined_into_hook = []
    removed = []
    for n in removed_all:
        base_callers = [caller for caller, code in base.items() if caller != n and n in code]
        if base_callers and all(c in hooked for c in base_callers):
            removed_inlined_into_hook.append(n)
        else:
            removed.append(n)
    added = sorted(n for n in new if n not in base)
    added_stock = [n for n in added if not _is_bevel_symbol(n)]
    ok = not changed_stock and not removed and not added_stock
    return {"verdict": "PASS" if ok else "FAIL", "functions_base": len(base), "functions_new": len(new),
            "identical": len(base) - len(changed) - len(removed_all), "changed_stock": changed_stock,
            "changed_bevel": changed_bevel, "changed_hook": changed_hook,
            "changed_hook_inline": changed_hook_inline,
            "changed_hook_funclet": changed_hook_funclet,
            "removed_inlined_into_hook": removed_inlined_into_hook,
            "hooks_unchanged": sorted(h for h in hooks if h in base and h not in changed),
            "removed": removed, "added_stock": added_stock,
            "added_bevel": [n for n in added if n not in added_stock]}


def dump(obj: Path, dumpbin: str) -> dict[str, str]:
    def run(flag: str) -> str:
        return subprocess.run([dumpbin, "/nologo", flag, str(obj)], capture_output=True, text=True,
                              errors="replace", check=True).stdout
    return parse(run("/headers"), run("/disasm:nobytes"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--dumpbin", default=shutil.which("dumpbin") or "dumpbin")
    ap.add_argument("--expect-hooks", default=None,
                    help="file of expected hook functions (mangled names); no other stock function may differ")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    hooks = load_hooks(a.expect_hooks)
    res = compare(dump(Path(a.base), a.dumpbin), dump(Path(a.new), a.dumpbin), hooks,
                  load_inline_hooks(a.expect_hooks))
    res.update({"base": a.base, "new": a.new, "expect_hooks": a.expect_hooks})
    print(f"{res['verdict']}: {res['identical']} of {res['functions_base']} base functions identical; "
          f"hooks changed {len(res['changed_hook'])} + {len(res['changed_hook_inline'])} inline of "
          f"{len(hooks)} expected, "
          f"Bevel-changed {len(res['changed_bevel'])}, Bevel-added {len(res['added_bevel'])}")
    for key in ("changed_stock", "removed", "added_stock", "changed_hook", "changed_hook_inline",
                "changed_hook_funclet", "removed_inlined_into_hook",
                "hooks_unchanged",
                "changed_bevel", "added_bevel"):
        for n in res[key]:
            print(f"  {key}: {n}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
