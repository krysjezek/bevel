#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2024 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Keep the information collected in this script synchronized with `runtime.py`.

# NOTE: this can run as a standalone script, called directly from Python
# (even though it's located inside a package).

__all__ = (
    "url_from_blender",
)


def url_from_blender() -> str:
    import re
    import struct
    import platform
    import subprocess
    import sys
    import urllib.parse
    from pathlib import Path

    print("Collecting system information...")

    query_params = {"type": "bug_report", "project": "blender"}

    query_params["os"] = "{:s} {:d} Bits".format(
        platform.platform(),
        struct.calcsize("P") * 8,
    )

    # There doesn't appear to be a easy way to collect GPU information in Python
    # if Blender isn't opening and we can't import the GPU module.
    # So just tell users to follow a written guide.
    query_params["gpu"] = (
        "Follow our guide to collect this information:\n"
        "https://developer.blender.org/docs/handbook/bug_reports/making_good_bug_reports/collect_system_information/"
    )

    # BEVEL: F0 begin
    os_type = platform.system()
    script_directory = Path(__file__).parent.resolve()
    if os_type == "Darwin":  # macOS appears as Darwin.
        candidates = (
            script_directory.joinpath("../../../../../../MacOS/Bevel"),
            script_directory.joinpath("../../../../../../MacOS/Blender"),
        )
    elif os_type == "Windows":
        candidates = (
            script_directory.joinpath("../../../../../bevel.exe"),
            script_directory.joinpath("../../../../../Blender.exe"),
        )
    else:  # Linux and other Unix systems.
        candidates = (
            script_directory.joinpath("../../../../../bevel"),
            script_directory.joinpath("../../../../../blender"),
        )
    blender_bin = next((p for p in candidates if p.is_file()), candidates[-1])
    # BEVEL: F0 end

    try:
        blender_output = subprocess.run(
            (blender_bin, "--version"),
            stdout=subprocess.PIPE,
            encoding="utf-8",
            errors="surrogateescape",
        )
    except Exception as ex:
        sys.stderr.write("{:s}\n".format(str(ex)))
        return ""

    text = blender_output.stdout

    unknown_string = "<unknown>"

    def re_group_or_unknown(m: re.Match[str] | None) -> str:
        if m is None:
            return unknown_string
        return m.group(1)

    # BEVEL: F0 begin
    is_bevel = bool(re.search(r"^Bevel\b", text, flags=re.MULTILINE)) or blender_bin.stem.lower() == "bevel"

    # Gather Bevel / Blender version information.
    values: dict[str, str] = {
        "version": re_group_or_unknown(re.search(r"^(?:Bevel|Blender) (.*)", text, flags=re.MULTILINE)),
        "branch": re_group_or_unknown(re.search(r"^\s+build branch: (.*)", text, flags=re.MULTILINE)),
        "commit_date": re_group_or_unknown(re.search(r"^\s+build commit date: (.*)", text, flags=re.MULTILINE)),
        "commit_time": re_group_or_unknown(re.search(r"^\s+build commit time: (.*)", text, flags=re.MULTILINE)),
        "build_hash": re_group_or_unknown(re.search(r"^\s+build hash: (.*)", text, flags=re.MULTILINE)),
    }

    if not (set(values.values()) - {unknown_string}):
        # No valid build info could be found.
        app_name = "Bevel" if is_bevel else "Blender"
        print(f"{app_name} did not provide any build information. {app_name} may be corrupt or blocked from running.")
        print(f"Please try reinstalling {app_name} and double check your anti-virus isn't blocking it from running.")
        return ""

    query_params["broken_version"] = (
        "{version:s}, branch: {branch:s}, commit date: {commit_date:s} {commit_time:s}, hash `{build_hash:s}`".format(
            **values,
        )
    )

    if is_bevel:
        try:
            import bpy as _bpy
            bevel_ver = getattr(_bpy.app, "bevel_version_string", "0.1.0")
        except Exception:
            bevel_ver = "0.1.0"
        body = (
            "## System Information\n"
            f"- **Bevel Version:** {bevel_ver} (Blender {query_params['broken_version']})\n"
            f"- **OS:** {query_params['os']}\n"
            "- **GPU:** (Use Render Properties -> Bevel -> Copy System Info)\n\n"
            "## Description\n"
        )
        return "https://github.com/krysjezek/bevel/issues/new?{:s}".format(
            urllib.parse.urlencode({"body": body}),
        )
    # BEVEL: F0 end

    return "https://redirect.blender.org/?{:s}".format(urllib.parse.urlencode(query_params))


def main() -> int:
    import webbrowser

    if not (url := url_from_blender()):
        return 1

    webbrowser.open(url)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
