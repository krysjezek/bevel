# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for Bevel Import Blender Preferences operator and splash menu wiring.

Run inside Bevel:
    bevel --background --factory-startup --python-exit-code 1 \
          --python tests/python/bevel/test_bevel_import_prefs.py
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import bpy
from bl_operators import userpref as bl_userpref
from bl_operators import wm as bl_wm


def _tree_snapshot(root: Path) -> dict[str, str]:
    """Return relative-path -> SHA-256 map for every file under root."""
    snap: dict[str, str] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            full = Path(dirpath) / fname
            rel = full.relative_to(root).as_posix()
            snap[rel] = hashlib.sha256(full.read_bytes()).hexdigest()
    return snap


class _DummyOpProps:
    """Records property assignments made on layout.operator(...) return values."""

    def __init__(self, op_id: str, text: str, icon: str, op_ctx: str) -> None:
        self.op_id = op_id
        self.text = text
        self.icon = icon
        self.operator_context = op_ctx
        self.assigned: dict[str, object] = {}

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"op_id", "text", "icon", "operator_context", "assigned"}:
            super().__setattr__(name, value)
        else:
            self.assigned[name] = value


class _DummyLayout:
    """Minimal UILayout stub to exercise Menu.draw() without a GUI window."""

    def __init__(self, ops_log: list[_DummyOpProps], labels_log: list[str], op_ctx: str = "EXEC_DEFAULT") -> None:
        self.ops_log = ops_log
        self.labels_log = labels_log
        self.operator_context = op_ctx
        self.emboss = "NORMAL"
        self.use_property_split = False
        self.use_property_decorate = False
        self.scale_y = 1.0

    def _child(self) -> _DummyLayout:
        return _DummyLayout(self.ops_log, self.labels_log, op_ctx=self.operator_context)

    def split(self, **_kwargs) -> _DummyLayout:
        return self._child()

    def column(self, **_kwargs) -> _DummyLayout:
        return self._child()

    def row(self, **_kwargs) -> _DummyLayout:
        return self._child()

    def box(self, **_kwargs) -> _DummyLayout:
        return self._child()

    def label(self, text: str = "", **_kwargs) -> None:
        self.labels_log.append(text)

    def separator(self, **_kwargs) -> None:
        pass

    def menu(self, *_args, **_kwargs) -> None:
        pass

    def prop(self, *_args, **_kwargs) -> None:
        pass

    def template_recent_files(self, **_kwargs) -> int:
        return 0

    def operator(self, op_id: str, text: str = "", icon: str = "NONE", **_kwargs) -> _DummyOpProps:
        props = _DummyOpProps(op_id, text, icon, self.operator_context)
        self.ops_log.append(props)
        return props


class TestBevelImportPrefs(unittest.TestCase):
    def test_find_blender_versions_ordering_and_filtering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bevel_test_find_") as tmp:
            root = Path(tmp)

            # 4.5: has config/userpref.blend -> valid.
            (root / "4.5" / "config").mkdir(parents=True)
            (root / "4.5" / "config" / "userpref.blend").write_bytes(b"USERPREF45")

            # 5.1: has non-empty scripts/ -> valid.
            (root / "5.1" / "scripts" / "addons").mkdir(parents=True)
            (root / "5.1" / "scripts" / "addons" / "demo.py").write_text("# demo\n", encoding="utf-8")

            # 5.2: has non-empty extensions/ -> valid.
            (root / "5.2" / "extensions" / "user_default").mkdir(parents=True)
            (root / "5.2" / "extensions" / "user_default" / "ext.txt").write_text("ext\n", encoding="utf-8")

            # 5.3: has config/startup.blend -> valid (current max version).
            (root / "5.3" / "config").mkdir(parents=True)
            (root / "5.3" / "config" / "startup.blend").write_bytes(b"STARTUP53")

            # 5.9: future major/minor > bpy.app.version[:2] -> must be ignored.
            (root / "5.9" / "config").mkdir(parents=True)
            (root / "5.9" / "config" / "userpref.blend").write_bytes(b"FUTURE59")

            # 4.4: empty config/scripts/extensions dirs -> must be ignored.
            (root / "4.4" / "config").mkdir(parents=True)
            (root / "4.4" / "scripts").mkdir(parents=True)
            (root / "4.4" / "extensions").mkdir(parents=True)

            # Non-version directory name -> must be ignored.
            (root / "backup_5.3" / "config").mkdir(parents=True)
            (root / "backup_5.3" / "config" / "userpref.blend").write_bytes(b"NOPE")

            found = bl_userpref.find_blender_versions(base_dir=str(root), max_version=(5, 3))
            versions = [ver for ver, _path in found]
            self.assertEqual(
                versions,
                [(5, 3), (5, 2), (5, 1), (4, 5)],
                f"Expected newest-first filtered versions, got {found!r}",
            )

            # Non-existent base directory must return [] cleanly.
            missing = bl_userpref.find_blender_versions(base_dir=str(root / "does_not_exist"))
            self.assertEqual(missing, [])

    def test_copy_blender_user_config_selective_readonly_and_same_path_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bevel_test_copy_") as tmp:
            root = Path(tmp)
            src = root / "stock_blender_5.3"
            dst_partial = root / "bevel_partial"
            dst_full = root / "bevel_full"

            (src / "config").mkdir(parents=True)
            (src / "config" / "userpref.blend").write_bytes(b"FAKE_USERPREF_DATA")
            (src / "config" / "startup.blend").write_bytes(b"FAKE_STARTUP_DATA")
            (src / "scripts" / "addons").mkdir(parents=True)
            (src / "scripts" / "addons" / "my_addon.py").write_text("bl_info = {}\n", encoding="utf-8")
            (src / "extensions" / "blender_org").mkdir(parents=True)
            (src / "extensions" / "blender_org" / "manifest.toml").write_text("id = 'x'\n", encoding="utf-8")
            (src / "datafiles" / "studiolights").mkdir(parents=True)
            (src / "datafiles" / "studiolights" / "light.exr").write_bytes(b"EXR")

            src_before = _tree_snapshot(src)

            # Selective copy: config + extensions only.
            res_partial = bl_userpref.copy_blender_user_config(
                str(src),
                str(dst_partial),
                import_config=True,
                import_scripts=False,
                import_extensions=True,
                import_datafiles=False,
            )
            self.assertEqual(res_partial["copied"], ["config", "extensions"])
            self.assertEqual(res_partial["errors"], [])
            self.assertTrue((dst_partial / "config" / "userpref.blend").is_file())
            self.assertTrue((dst_partial / "extensions" / "blender_org" / "manifest.toml").is_file())
            self.assertFalse((dst_partial / "scripts").exists())
            self.assertFalse((dst_partial / "datafiles").exists())

            # Full copy: all 4 categories.
            res_full = bl_userpref.copy_blender_user_config(
                str(src),
                str(dst_full),
                import_config=True,
                import_scripts=True,
                import_extensions=True,
                import_datafiles=True,
            )
            self.assertEqual(res_full["copied"], ["config", "scripts", "extensions", "datafiles"])
            self.assertEqual(res_full["errors"], [])
            self.assertEqual(_tree_snapshot(dst_full), src_before)

            # Source directory must remain 100% unmodified.
            self.assertEqual(_tree_snapshot(src), src_before)

            # Same-path guard must reject copying a directory onto itself.
            with self.assertRaises(ValueError):
                bl_userpref.copy_blender_user_config(str(src), str(src))

    def test_operator_registration_properties_and_icon(self) -> None:
        self.assertTrue(hasattr(bpy.types, "PREFERENCES_OT_bevel_import_blender"))
        self.assertTrue(hasattr(bpy.ops.preferences, "bevel_import_blender"))

        op_rna = bpy.ops.preferences.bevel_import_blender.get_rna_type()
        for prop_name in (
            "version",
            "import_config",
            "import_scripts",
            "import_extensions",
            "import_datafiles",
            "show_dialog",
        ):
            self.assertIn(prop_name, op_rna.properties, f"Missing property {prop_name!r}")

        valid_icons = {
            item.identifier
            for item in bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items
        }
        self.assertIn("IMPORT", valid_icons, "'IMPORT' icon must exist in Blender 5.3")

    def test_poll_guards(self) -> None:
        op_cls = bpy.types.PREFERENCES_OT_bevel_import_blender

        # Empty version list -> poll() must return False.
        with mock.patch.object(
            op_cls,
            "find_blender_versions",
            staticmethod(lambda base_dir=None, max_version=None: []),
        ):
            self.assertFalse(op_cls.poll(bpy.context))

        # Overridden CONFIG outside USER resource path -> poll() must return False.
        with tempfile.TemporaryDirectory(prefix="bevel_test_poll_") as tmp:
            fake_src = str(Path(tmp) / "blender_5.3")
            fake_user = str(Path(tmp) / "bevel_user")
            fake_override = str(Path(tmp) / "override_config")
            with (
                mock.patch.object(
                    op_cls,
                    "find_blender_versions",
                    staticmethod(lambda base_dir=None, max_version=None: [((5, 3), fake_src)]),
                ),
                mock.patch.object(bpy.utils, "resource_path", return_value=fake_user),
                mock.patch.object(bpy.utils, "user_resource", return_value=fake_override),
            ):
                self.assertFalse(op_cls.poll(bpy.context))

            # Matching USER/config path with distinct source -> poll() must return True.
            with (
                mock.patch.object(
                    op_cls,
                    "find_blender_versions",
                    staticmethod(lambda base_dir=None, max_version=None: [((5, 3), fake_src)]),
                ),
                mock.patch.object(bpy.utils, "resource_path", return_value=fake_user),
                mock.patch.object(
                    bpy.utils,
                    "user_resource",
                    return_value=os.path.join(fake_user, "config"),
                ),
            ):
                self.assertTrue(op_cls.poll(bpy.context))

            # Same resolved source & destination -> poll() must return False.
            with (
                mock.patch.object(
                    op_cls,
                    "find_blender_versions",
                    staticmethod(lambda base_dir=None, max_version=None: [((5, 3), fake_user)]),
                ),
                mock.patch.object(bpy.utils, "resource_path", return_value=fake_user),
                mock.patch.object(
                    bpy.utils,
                    "user_resource",
                    return_value=os.path.join(fake_user, "config"),
                ),
            ):
                self.assertFalse(op_cls.poll(bpy.context))

    def test_splash_and_quick_setup_menus_draw_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bevel_test_splash_") as tmp:
            fake_versions = [
                ((5, 3), str(Path(tmp) / "5.3")),
                ((4, 5), str(Path(tmp) / "4.5")),
            ]

            with (
                mock.patch.object(
                    bpy.types.PREFERENCES_OT_bevel_import_blender,
                    "find_blender_versions",
                    staticmethod(lambda base_dir=None, max_version=None: fake_versions),
                ),
                mock.patch.object(
                    bpy.types.PREFERENCES_OT_bevel_import_blender,
                    "poll",
                    classmethod(lambda cls, _ctx: True),
                ),
                mock.patch.object(
                    bpy.types.PREFERENCES_OT_copy_prev,
                    "poll",
                    classmethod(lambda cls, _ctx: False),
                ),
                mock.patch.object(
                    bpy.types.TOPBAR_MT_file_new,
                    "draw_ex",
                    classmethod(lambda cls, _layout, _ctx, use_splash=False: None),
                ),
            ):
                # 1. Quick Setup splash menu: 1-click latest + Choose Blender Version...
                qs_ops: list[_DummyOpProps] = []
                qs_labels: list[str] = []
                qs_menu = mock.Mock()
                qs_menu.layout = _DummyLayout(qs_ops, qs_labels)
                bl_wm.WM_MT_splash_quick_setup.draw(qs_menu, bpy.context)

                import_ops = [op for op in qs_ops if op.op_id == "preferences.bevel_import_blender"]
                self.assertEqual(len(import_ops), 2, f"Expected 1-click + chooser ops, got {import_ops!r}")
                self.assertIn("Blender 5.3", import_ops[0].text)
                self.assertEqual(import_ops[0].operator_context, "EXEC_DEFAULT")
                self.assertEqual(import_ops[0].assigned.get("version"), "5.3")
                self.assertIs(import_ops[0].assigned.get("show_dialog"), False)

                self.assertEqual(import_ops[1].operator_context, "INVOKE_DEFAULT")
                self.assertIs(import_ops[1].assigned.get("show_dialog"), True)

                # 2. Regular Splash menu: dialog-guarded Import Blender Preferences...
                sp_ops: list[_DummyOpProps] = []
                sp_labels: list[str] = []
                sp_menu = mock.Mock()
                sp_menu.layout = _DummyLayout(sp_ops, sp_labels)
                bl_wm.WM_MT_splash.draw(sp_menu, bpy.context)

                sp_import_ops = [op for op in sp_ops if op.op_id == "preferences.bevel_import_blender"]
                self.assertEqual(len(sp_import_ops), 1, f"Expected 1 splash import op, got {sp_import_ops!r}")
                self.assertEqual(sp_import_ops[0].operator_context, "INVOKE_DEFAULT")
                self.assertEqual(sp_import_ops[0].icon, "IMPORT")
                self.assertIs(sp_import_ops[0].assigned.get("show_dialog"), True)


def main() -> None:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1 :])
    unittest.main(argv=argv)


if __name__ == "__main__":
    main()
