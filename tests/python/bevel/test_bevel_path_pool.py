# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""BV-B1-4: the enlarged GPU path-state pool is released before every full-frame denoise.

A full-frame denoise (tiled render, Block 3 temporal replay) allocates a full-frame render-buffer
copy on the GPU next to the denoiser. The pool sizing does not reserve that memory, so every
`PathTrace` function that hands a full-frame buffer to `denoiser_->denoise_buffer` must call
`bevel_release_path_pool()` before it. A GPU is needed to observe this at runtime, so this test
pins it in the source.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest

SOURCE = (Path(__file__).resolve().parents[3] / "intern" / "cycles" / "integrator" /
          "path_trace.cpp")


def function_body(text: str, name: str) -> str:
    """Body of `PathTrace::<name>(...)` in `text` (brace matched)."""
    m = re.search(r"\n\w[\w:<> ]*\bPathTrace::" + re.escape(name) + r"\s*\(", text)
    if not m:
        raise AssertionError(f"PathTrace::{name} not found")
    start = text.index("{", m.end())
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise AssertionError(f"unbalanced braces in PathTrace::{name}")


class PathPoolReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SOURCE.read_text(encoding="utf-8")

    def assert_release_before_denoise(self, name: str):
        body = function_body(self.text, name)
        denoise = body.find("denoiser_->denoise_buffer(")
        self.assertGreaterEqual(denoise, 0, f"{name} no longer denoises: update this test")
        release = body.find("bevel_release_path_pool();")
        self.assertGreaterEqual(release, 0, f"{name} does not release the path pool")
        self.assertLess(release, denoise, f"{name} releases the path pool after the denoise")

    def test_stock_full_buffer_from_disk_releases_first(self):
        self.assert_release_before_denoise("process_full_buffer_from_disk")

    def test_bevel_full_buffer_denoise_releases_first(self):
        # Shared by the replayed-frame path (`bevel_process_full_buffer`) and Block 3's BOTH
        # replay (`blender/bevel_temporal_replay.cpp`), which can follow an untiled render.
        self.assert_release_before_denoise("bevel_denoise_full_buffer")

    def test_every_full_frame_denoise_is_covered(self):
        # Every function denoising `full_frame_buffers` is one of the two above.
        names = set()
        for m in re.finditer(r"\n\w[\w:<> ]*\bPathTrace::(\w+)\s*\(", self.text):
            body = function_body(self.text, m.group(1))
            if re.search(r"denoiser_->denoise_buffer\(\s*full_frame_buffers", body):
                names.add(m.group(1))
        self.assertEqual(names, {"process_full_buffer_from_disk", "bevel_denoise_full_buffer"})

    def test_wddm_display_safeguard_wired(self):
        # Modern WDDM display GPUs must be detected via active display outputs and passed into
        # `bevel_path_pool_effective_factor` without mutating Stock `display_device`.
        root = Path(__file__).resolve().parents[3] / "intern" / "cycles"
        cuda_dev = (root / "device" / "cuda" / "device.cpp").read_text(encoding="utf-8")
        work_gpu = (root / "integrator" / "path_trace_work_gpu.cpp").read_text(encoding="utf-8")
        pool_h = (root / "integrator" / "bevel_path_pool.h").read_text(encoding="utf-8")
        self.assertIn("bevel_wddm_display_device", cuda_dev)
        self.assertIn("EnumOutputs", cuda_dev)
        self.assertIn("BEVEL_PATH_POOL_DISPLAY_CAP", pool_h)
        self.assertGreaterEqual(
            work_gpu.count("device_->info.bevel_wddm_display_device"),
            2,
            "Both path-pool sizing sites must pass bevel_wddm_display_device",
        )


def main():
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1:])
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
