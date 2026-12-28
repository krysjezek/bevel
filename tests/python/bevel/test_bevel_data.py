# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for bevel_data registry, golden loader, build comparison, and repeat floor."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

_BEVEL_DIR = Path(__file__).resolve().parent
if str(_BEVEL_DIR) not in sys.path:
    sys.path.insert(0, str(_BEVEL_DIR))

import bevel_data as D  # noqa: E402

REPO = Path(__file__).resolve().parents[3]

_SAMPLE_VERSION = """\
Blender 5.3.0
\tbuild date: 2026-11-30
\tbuild time: 12:00:00
\tbuild commit date: 2026-11-30
\tbuild commit time: 11:00
\tbuild hash: f4a75a82c910
\tbuild branch: main
\tbuild platform: Windows
\tbuild type: Release
\tbuild c flags: /W3 /O2 /DNDEBUG
\tbuild c++ flags: /W3 /O2 /DNDEBUG /fp:fast
\tbuild link flags: /MACHINE:X64
\tbuild system: CMake
"""


class IdentitySetTests(unittest.TestCase):
    def test_all_identity_scenes_exist(self):
        render_dir = REPO / "tests" / "files" / "render"
        if not render_dir.is_dir():
            self.skipTest(f"Lean checkout: {render_dir} not present")
        missing = [
            s for s in D.IDENTITY_SET
            if not (render_dir / (s + ".blend")).exists()
        ]
        self.assertEqual(missing, [], f"Missing IDENTITY_SET .blend files: {missing}")

    def test_identity_set_covers_required_categories(self):
        prefixes = {s.split("/", 1)[0] for s in D.IDENTITY_SET}
        for required in ("principled_bsdf", "bsdf", "shader", "osl", "volume", "bake", "light_linking", "motion_blur"):
            self.assertIn(required, prefixes, f"IDENTITY_SET missing category: {required}")
        self.assertTrue(any(len(frames) >= 3 for frames in D.IDENTITY_ANIM_FRAMES.values()))
        for anim_stem in D.IDENTITY_ANIM_FRAMES:
            self.assertIn(anim_stem, D.IDENTITY_SET)


class GoldenLoaderTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.blend = self.tmp / "scene.blend"
        self.blend.write_bytes(b"BLENDER")
        self.path = self.tmp / "golden_paths.local.json"
        self._write({
            "schema_version": 1,
            "scenes": {
                "interior_daylight": {
                    "blend": str(self.blend),
                    "frame": 12,
                    "scene": None,
                    "camera": None,
                },
            },
        })

    def tearDown(self):
        self._td.cleanup()

    def _write(self, obj: dict, path: Path | None = None) -> Path:
        p = path or self.path
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    def test_missing_file_returns_empty(self):
        self.assertEqual(D.load_golden(self.tmp / "nonexistent.json"), {})

    def test_valid_golden_manifest(self):
        g = D.load_golden(self.path)
        self.assertIn("interior_daylight", g)
        self.assertEqual(g["interior_daylight"].frame, 12)
        self.assertEqual(g["interior_daylight"].blend, self.blend)
        self.assertIsNone(g["interior_daylight"].scene)
        self.assertIsNone(g["interior_daylight"].camera)

    def test_invalid_key_with_path_rejected(self):
        for bad_key in ("../escape", "dir/scene", "bad:key", ""):
            p = self._write({
                "schema_version": 1,
                "scenes": {
                    bad_key: {"blend": str(self.blend), "frame": 1, "scene": None, "camera": None},
                },
            }, self.tmp / "bad_key.json")
            with self.assertRaises(ValueError):
                D.load_golden(p)

    def test_missing_or_non_int_frame_rejected(self):
        for spec in (
            {"blend": str(self.blend), "scene": None, "camera": None},
            {"blend": str(self.blend), "frame": "12", "scene": None, "camera": None},
            {"blend": str(self.blend), "frame": True, "scene": None, "camera": None},
        ):
            p = self._write({"schema_version": 1, "scenes": {"ok_key": spec}}, self.tmp / "bad_frame.json")
            with self.assertRaises(ValueError):
                D.load_golden(p)

    def test_bad_schema_rejected(self):
        for bad in (2, True, "1", None):
            p = self._write({"schema_version": bad, "scenes": {}}, self.tmp / "bad_schema.json")
            with self.assertRaises(ValueError):
                D.load_golden(p)

    def test_missing_blend_raises_file_not_found(self):
        p = self._write({
            "schema_version": 1,
            "scenes": {
                "missing_scene": {
                    "blend": str(self.tmp / "does_not_exist.blend"),
                    "frame": 1,
                    "scene": None,
                    "camera": None,
                },
            },
        }, self.tmp / "missing_blend.json")
        with self.assertRaisesRegex(FileNotFoundError, "missing_scene"):
            D.load_golden(p)

    def test_example_json_schema_is_valid(self):
        example_path = _BEVEL_DIR / "golden_paths.example.json"
        self.assertTrue(example_path.is_file())
        data = json.loads(example_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], 1)
        self.assertIsInstance(data["scenes"], dict)
        self.assertGreater(len(data["scenes"]), 0)
        for key, spec in data["scenes"].items():
            self.assertTrue(D.is_valid_golden_key(key))
            self.assertIsInstance(spec["frame"], int)
            self.assertTrue(spec["blend"].startswith("/path/to/"))


class ComparableBuildsTests(unittest.TestCase):
    def test_parse_blender_and_bevel_headers(self):
        v = D.parse_blender_version(_SAMPLE_VERSION)
        self.assertEqual(v["version"], "5.3.0")
        self.assertEqual(v["build_hash"], "f4a75a82c910")
        self.assertEqual(v["build_type"], "Release")
        self.assertEqual(v["build_platform"], "Windows")

        bevel_ver = D.parse_blender_version(_SAMPLE_VERSION.replace("Blender 5.3.0", "Bevel 1.0.0", 1))
        self.assertEqual(bevel_ver["version"], "1.0.0")
        D.check_comparable_builds(v, bevel_ver)

    def test_comparable_builds_accepts_different_hash_and_branch(self):
        v = D.parse_blender_version(_SAMPLE_VERSION)
        D.check_comparable_builds(v, dict(v, build_hash="deadbeef1234", build_branch="bevel/p0-foundation"))

    def test_comparable_builds_rejects_flag_or_platform_mismatch(self):
        v = D.parse_blender_version(_SAMPLE_VERSION)
        for field, bad_val in (
            ("c_flags", "/W3 /O1"),
            ("cxx_flags", "/W3 /O2"),
            ("build_type", "Debug"),
            ("build_platform", "Linux"),
        ):
            with self.assertRaisesRegex(ValueError, field):
                D.check_comparable_builds(v, dict(v, **{field: bad_val}))

    def test_comparable_builds_rejects_compiler_mismatch_or_missing_field(self):
        v = D.parse_blender_version(_SAMPLE_VERSION)
        with self.assertRaisesRegex(ValueError, "compiler"):
            D.check_comparable_builds(dict(v, compiler="MSVC 19.44"), dict(v, compiler="Clang 19"))
        v_no_cxx = {k: val for k, val in v.items() if k != "cxx_flags"}
        with self.assertRaisesRegex(ValueError, "cxx_flags"):
            D.check_comparable_builds(v_no_cxx, v)


class OutDirTests(unittest.TestCase):
    def test_inside_repo_raises(self):
        with self.assertRaises(ValueError):
            D.check_out_dir_outside_repo(REPO / "tests" / "bevel_tmp", REPO)

    def test_repo_root_raises(self):
        with self.assertRaises(ValueError):
            D.check_out_dir_outside_repo(REPO, REPO)

    def test_outside_repo_passes(self):
        D.check_out_dir_outside_repo(REPO.parent / "bevel_out", REPO)


class RepeatFloorTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_constants(self):
        self.assertEqual(D.OWNER_FLOOR_DB, 74.0)
        self.assertEqual(D.DEFAULT_FLOOR_MARGIN_DB, 10.0)

    def test_scene_threshold_formula(self):
        # min(scene_min_psnr - floor_margin, OWNER_FLOOR_DB)
        self.assertEqual(D.scene_threshold_db(None), 74.0)
        self.assertEqual(D.scene_threshold_db(132.5, 10.0), 74.0)
        self.assertEqual(D.scene_threshold_db(84.0, 10.0), 74.0)
        self.assertEqual(D.scene_threshold_db(80.0, 10.0), 70.0)
        self.assertEqual(D.scene_threshold_db(48.0, 10.0), 38.0)
        self.assertEqual(D.scene_threshold_db(5.0, 10.0), 0.0)

    def test_repeat_floor_entry_and_per_scene_threshold_for(self):
        entry = D.repeat_floor_entry(
            {
                "bsdf/glossy_furnace": [None, None],
                "light/light_spread": [132.5, 134.0],
                "golden:interior_daylight": [52.0, 48.0],
            },
            build_hash="abc123",
            repeats=3,
        )
        self.assertEqual(entry["floor_db"], 48.0)
        self.assertEqual(entry["threshold_db"], 38.0)
        self.assertEqual(entry["scenes"]["bsdf/glossy_furnace"]["min_psnr_db"], None)
        self.assertEqual(entry["scenes"]["bsdf/glossy_furnace"]["threshold_db"], 74.0)
        self.assertEqual(entry["scenes"]["light/light_spread"]["threshold_db"], 74.0)
        self.assertEqual(entry["scenes"]["golden:interior_daylight"]["threshold_db"], 38.0)

        floor = D.merge_floor(D.load_floor(self.tmp / "none.json"), "OPTIX@GPU", entry)
        self.assertEqual(D.threshold_for(floor, "OPTIX@GPU", "bsdf/glossy_furnace"), 74.0)
        self.assertEqual(D.threshold_for(floor, "OPTIX@GPU", "light/light_spread"), 74.0)
        self.assertEqual(D.threshold_for(floor, "OPTIX@GPU", "golden:interior_daylight"), 38.0)
        self.assertEqual(D.threshold_for(floor, "OPTIX@GPU", "golden:interior_daylight", floor_margin=6.0), 42.0)
        self.assertEqual(D.threshold_for(floor, "OPTIX@GPU"), 38.0)

    def test_merge_floor_rejects_paths_and_allows_anim_frames(self):
        f = D.load_floor(self.tmp / "none.json")
        for bad in ("/abs/path/scene.blend", "../relative", "golden:dir/name", "motion_blur/shutter_moving_object_center#f99"):
            with self.assertRaises(ValueError):
                D.merge_floor(f, "CUDA@X", D.repeat_floor_entry({bad: [80.0]}, "a", 2))
        merged = D.merge_floor(
            f,
            "CUDA@X",
            D.repeat_floor_entry(
                {
                    "motion_blur/shutter_moving_object_center#f1": [140.0],
                    "motion_blur/shutter_moving_object_center#f2": [140.0],
                    "motion_blur/shutter_moving_object_center#f3": [140.0],
                    "golden:studio_metal": [90.0],
                },
                "a",
                2,
            ),
        )
        self.assertEqual(D.threshold_for(merged, "CUDA@X", "golden:studio_metal"), 74.0)

    def test_threshold_for_missing_device_raises(self):
        f = D.merge_floor(
            D.load_floor(self.tmp / "n.json"),
            "METAL@M4",
            D.repeat_floor_entry({"bsdf/glossy_furnace": [120.0]}, "a", 2),
        )
        with self.assertRaisesRegex(KeyError, "OPTIX@B.*METAL@M4"):
            D.threshold_for(f, "OPTIX@B")

    def test_tracked_repeat_floor_json_loads_cleanly(self):
        tracked = _BEVEL_DIR / "repeat_floor.json"
        self.assertTrue(tracked.is_file())
        data = D.load_floor(tracked)
        self.assertEqual(data["schema_version"], 1)
        self.assertIsInstance(data["devices"], dict)

    def test_save_and_load_roundtrip(self):
        p = self.tmp / "repeat_floor.json"
        f = D.merge_floor(
            D.load_floor(p),
            "OPTIX@A",
            D.repeat_floor_entry({"bsdf/glossy_furnace": [135.0]}, "abc", 3),
        )
        D.save_floor(p, f)
        self.assertEqual(D.load_floor(p), f)


def main():
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()


if __name__ == "__main__":
    main()
