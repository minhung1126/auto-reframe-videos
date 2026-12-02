# -*- coding: utf-8 -*-
"""Unit and integration tests for per-mode watermark settings in GUI and config."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from auto_reframe_core.config_store import ConfigStoreError, load_config
from auto_reframe_core.gui import AutoReframeGUI, MODE_LABELS
from auto_reframe_core.gui_settings import (
    DEFAULT_WATERMARK_WIDTH_RATIOS,
    normalize_target_sets,
    normalize_watermark_settings,
)
from auto_reframe_core.gui_options import WATERMARK_POSITION_LABELS


class WatermarkSettingsNormalizationTests(unittest.TestCase):
    def test_default_empty_settings_yields_per_mode_defaults(self):
        settings = {}
        normalized = normalize_watermark_settings(settings)

        self.assertIn("reframe", normalized)
        self.assertIn("compress", normalized)

        self.assertFalse(normalized["reframe"]["enabled"])
        self.assertEqual(normalized["reframe"]["file"], "")
        self.assertEqual(normalized["reframe"]["position"], "bottom-center")
        self.assertEqual(normalized["reframe"]["width_ratio"], 0.15)
        self.assertEqual(normalized["reframe"]["opacity"], 0.8)
        self.assertEqual(normalized["reframe"]["margin"], 3)

        self.assertFalse(normalized["compress"]["enabled"])
        self.assertEqual(normalized["compress"]["file"], "")
        self.assertEqual(normalized["compress"]["position"], "bottom-center")
        self.assertEqual(normalized["compress"]["width_ratio"], 0.10)
        self.assertEqual(normalized["compress"]["opacity"], 0.8)
        self.assertEqual(normalized["compress"]["margin"], 3)


    def test_valid_per_mode_structure_is_preserved(self):
        settings = {
            "watermarks": {
                "reframe": {
                    "enabled": True,
                    "file": "reframe.png",
                    "position": "bottom-left",
                    "width_ratio": 0.18,
                    "margin": 6,
                },
                "compress": {
                    "enabled": False,
                    "file": "compress.png",
                    "position": "bottom-right",
                    "width_ratio": 0.12,
                    "margin": 2,
                },
            }
        }
        normalized = normalize_watermark_settings(settings)
        self.assertEqual(normalized["reframe"]["file"], "reframe.png")
        self.assertEqual(normalized["reframe"]["position"], "bottom-left")
        self.assertEqual(normalized["reframe"]["width_ratio"], 0.18)
        self.assertEqual(normalized["reframe"]["margin"], 6)

        self.assertEqual(normalized["compress"]["file"], "compress.png")
        self.assertEqual(normalized["compress"]["position"], "bottom-right")
        self.assertEqual(normalized["compress"]["width_ratio"], 0.12)
        self.assertEqual(normalized["compress"]["margin"], 2)

    def test_invalid_position_raises_config_store_error(self):
        settings = {
            "watermarks": {
                "reframe": {"position": "floating-nowhere"},
            }
        }
        with self.assertRaises(ConfigStoreError) as ctx:
            normalize_watermark_settings(settings)
        self.assertIn("position 無效", str(ctx.exception))

    def test_invalid_width_ratio_raises_config_store_error(self):
        with self.subTest(case="negative"):
            with self.assertRaises(ConfigStoreError):
                normalize_watermark_settings({"watermarks": {"reframe": {"width_ratio": -0.1}}})
        with self.subTest(case="too_large"):
            with self.assertRaises(ConfigStoreError):
                normalize_watermark_settings({"watermarks": {"reframe": {"width_ratio": 1.5}}})
        with self.subTest(case="string_not_number"):
            with self.assertRaises(ConfigStoreError):
                normalize_watermark_settings({"watermarks": {"reframe": {"width_ratio": "abc"}}})

    def test_invalid_margin_raises_config_store_error(self):
        with self.subTest(case="negative"):
            with self.assertRaises(ConfigStoreError):
                normalize_watermark_settings({"watermarks": {"compress": {"margin": -1}}})
        with self.subTest(case="too_large"):
            with self.assertRaises(ConfigStoreError):
                normalize_watermark_settings({"watermarks": {"compress": {"margin": 105}}})

    def test_invalid_opacity_raises_config_store_error(self):
        with self.subTest(case="negative"):
            with self.assertRaises(ConfigStoreError):
                normalize_watermark_settings({"watermarks": {"reframe": {"opacity": -0.1}}})
        with self.subTest(case="too_large"):
            with self.assertRaises(ConfigStoreError):
                normalize_watermark_settings({"watermarks": {"reframe": {"opacity": 1.5}}})
        with self.subTest(case="string_not_number"):
            with self.assertRaises(ConfigStoreError):
                normalize_watermark_settings({"watermarks": {"reframe": {"opacity": "abc"}}})

    def test_opacity_supports_floats_percentages_and_numbers(self):
        cases = [
            (0.8, 0.8),
            ("0.8", 0.8),
            ("80%", 0.8),
            (80, 0.8),
            ("100%", 1.0),
            (1.0, 1.0),
            ("0%", 0.0),
            (0, 0.0),
        ]
        for val, expected in cases:
            normalized = normalize_watermark_settings({"watermarks": {"reframe": {"opacity": val}}})
            self.assertEqual(normalized["reframe"]["opacity"], expected)

    def test_3x3_watermark_positions_supported(self):
        from auto_reframe_core.gui_options import POSITION_GRID_3X3
        self.assertEqual(len(POSITION_GRID_3X3), 3)
        self.assertEqual(len(POSITION_GRID_3X3[0]), 3)
        for row in POSITION_GRID_3X3:
            for pos in row:
                normalized = normalize_watermark_settings({"watermarks": {"reframe": {"position": pos}}})
                self.assertEqual(normalized["reframe"]["position"], pos)


def _can_create_tk_root() -> bool:
    try:
        import tkinterdnd2 as tk
        root = tk.TkinterDnD.Tk()
        root.destroy()
        return True
    except Exception:
        return False


HAS_DISPLAY = _can_create_tk_root()


@unittest.skipUnless(HAS_DISPLAY, "Tkinter GUI display environment is required")
class WatermarkGUISavingBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root_path = Path(self.tmp_dir.name).resolve()
        (self.root_path / "watermark").mkdir()
        (self.root_path / "watermark" / "logo1.png").write_bytes(b"png1")
        (self.root_path / "watermark" / "logo2.png").write_bytes(b"png2")
        self.patcher = patch(
            "auto_reframe_core.gui.WATERMARK_DIR", self.root_path / "watermark"
        )
        self.patcher.start()
        config_patcher = patch("auto_reframe_core.gui.CONFIG_PATH", self.root_path / "config.json")
        config_patcher.start()
        self.addCleanup(config_patcher.stop)
        legacy_patcher = patch("auto_reframe_core.gui.legacy_config_paths", return_value=())
        legacy_patcher.start()
        self.addCleanup(legacy_patcher.stop)
        update_error_path = self.root_path / "logs" / "update-error.log"
        for target in (
            "auto_reframe_core.gui.UPDATE_ERROR_PATH",
            "auto_reframe_core.gui_update_view.UPDATE_ERROR_PATH",
        ):
            err_patcher = patch(target, update_error_path)
            err_patcher.start()
            self.addCleanup(err_patcher.stop)

    def tearDown(self):
        self.patcher.stop()
        self.tmp_dir.cleanup()

    def test_shared_selection_drop_snapshot_and_removal(self):
        from types import SimpleNamespace
        from tkinterdnd2 import TkinterDnD
        sources = []
        for name in ("來源 A", "來源 B"):
            directory = self.root_path / name
            directory.mkdir()
            video = directory / "相同 名稱.mp4"
            video.write_bytes(b"video")
            sources.append(video)
        root = TkinterDnD.Tk()
        try:
            root.withdraw()
            app = AutoReframeGUI(root)
            # Native TkDND is loaded; exercise the Tcl-list payload used by Drop.
            self.assertTrue(root.tk.call("package", "require", "tkdnd"))
            payload = root.tk.call("list", *(str(path) for path in sources + [sources[0]]))
            app._drop_videos(SimpleNamespace(data=payload))
            self.assertEqual(app.video_files, ())
            app.scan_worker.join(5)
            self.assertFalse(app.scan_worker.is_alive())
            app._drain_events()
            self.assertEqual(app.video_files, tuple(sources))
            self.assertEqual(app.video_count_var.get(), "影片總數：2")
            mode, config = app._build_config()
            self.assertEqual(config.video_files, tuple(sources))
            self.assertEqual(config.output_mode, "source")
            app.running = True
            with patch("auto_reframe_core.gui.messagebox.showinfo"):
                app._clear_videos()
                app._add_items((sources[0],))
            self.assertEqual(app.video_files, tuple(sources))
            app.running = False
            app.files_tree.selection_set("0")
            app._remove_videos()
            self.assertEqual(app.video_files, (sources[1],))
            self.assertEqual(config.video_files, tuple(sources))
            app._clear_videos()
            self.assertEqual(app.video_count_var.get(), "影片總數：0")
        finally:
            root.destroy()

    @unittest.skipIf(__import__("os").name == "nt", "macOS bundle resource symlinks")
    def test_bundled_font_identity_survives_resource_symlinks_and_app_moves(self):
        resources = self.root_path / "Resources" / "fonts"
        resources.mkdir(parents=True)
        font = resources / "NotoSerifTC.ttf"
        font.write_bytes(b"font fixture")
        (self.root_path / "fonts").symlink_to(resources, target_is_directory=True)
        import tkinterdnd2 as tk
        with patch("auto_reframe_core.gui.SCRIPT_DIR", self.root_path):
            root = tk.TkinterDnD.Tk()
            try:
                root.withdraw()
                app = AutoReframeGUI(root)
                app.font_path_var.set(str(font.resolve()))
                settings = app._collect_settings()
                self.assertEqual(settings["font_path"], "fonts/NotoSerifTC.ttf")
            finally:
                root.destroy()

    def test_gui_initializes_separate_watermark_variables_with_mode_defaults(self):
        with patch("auto_reframe_core.gui.SCRIPT_DIR", self.root_path):
            import tkinterdnd2 as tk
            root = tk.TkinterDnD.Tk()
            try:
                root.withdraw()
                app = AutoReframeGUI(root)
                # Verify reframe default ratio is 0.15
                self.assertEqual(app.watermark_width_ratio_vars["reframe"].get(), "0.15")
                # Verify compress default ratio is 0.10
                self.assertEqual(app.watermark_width_ratio_vars["compress"].get(), "0.1")
                # Verify opacity default is 0.8
                self.assertEqual(app.watermark_opacity_vars["reframe"].get(), "0.8")
                self.assertEqual(app.watermark_opacity_vars["compress"].get(), "0.8")
                # Verify margins
                self.assertEqual(app.watermark_margin_vars["reframe"].get(), "3")
                self.assertEqual(app.watermark_margin_vars["compress"].get(), "3")
                # Verify positions default to bottom-center
                self.assertEqual(
                    app.watermark_position_vars["reframe"].get(),
                    WATERMARK_POSITION_LABELS["bottom-center"],
                )
                self.assertEqual(
                    app.watermark_position_vars["compress"].get(),
                    WATERMARK_POSITION_LABELS["bottom-center"],
                )
                # Verify 3x3 radio buttons exist and use Compact.TRadiobutton style
                for mode in ("reframe", "compress"):
                    self.assertEqual(len(app.watermark_position_radios[mode]), 9)
                    for rb in app.watermark_position_radios[mode].values():
                        self.assertEqual(rb.cget("style"), "Compact.TRadiobutton")
            finally:
                root.destroy()

    def test_collect_settings_validates_and_rejects_out_of_range_ratio(self):
        with patch("auto_reframe_core.gui.SCRIPT_DIR", self.root_path):
            import tkinterdnd2 as tk
            root = tk.TkinterDnD.Tk()
            try:
                root.withdraw()
                app = AutoReframeGUI(root)

                # Set invalid width ratio for reframe
                app.watermark_width_ratio_vars["reframe"].set("1.2")
                with self.assertRaises(ValueError) as ctx:
                    app._collect_settings()
                self.assertIn("裁切重製", str(ctx.exception))
                self.assertIn("0.01 與 1.0", str(ctx.exception))

                # Fix reframe, set invalid width ratio for compress
                app.watermark_width_ratio_vars["reframe"].set("0.15")
                app.watermark_width_ratio_vars["compress"].set("abc")
                with self.assertRaises(ValueError) as ctx:
                    app._collect_settings()
                self.assertIn("影片壓縮", str(ctx.exception))
                self.assertIn("必須是數字", str(ctx.exception))
            finally:
                root.destroy()

    def test_collect_settings_validates_and_rejects_out_of_range_margin(self):
        with patch("auto_reframe_core.gui.SCRIPT_DIR", self.root_path):
            import tkinterdnd2 as tk
            root = tk.TkinterDnD.Tk()
            try:
                root.withdraw()
                app = AutoReframeGUI(root)

                # Set invalid margin for compress
                app.watermark_margin_vars["compress"].set("-5")
                with self.assertRaises(ValueError) as ctx:
                    app._collect_settings()
                self.assertIn("影片壓縮", str(ctx.exception))
                self.assertIn("0 與 100", str(ctx.exception))
            finally:
                root.destroy()

    def test_saving_and_processing_use_the_same_field_validation(self):
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
        try:
            root.withdraw()
            app = AutoReframeGUI(root)
            app.video_files = (self.root_path / "selected.mp4",)
            for variable, bad_value, valid_value, field in (
                (app.workers_var, "-1", "0", "workers"),
                (app.top_spacing_var, "NaN", "1.08", "top_spacing"),
                (app.watermark_margin_vars["reframe"], "101", "3", "margin"),
            ):
                with self.subTest(field=field):
                    variable.set(bad_value)
                    with self.assertRaisesRegex(ValueError, field) as collected:
                        app._collect_settings()
                    with self.assertRaisesRegex(ValueError, field) as processing:
                        app._build_config()
                    self.assertEqual(str(collected.exception), str(processing.exception))
                    variable.set(valid_value)
            with (
                patch.object(Path, "resolve", side_effect=AssertionError("main-thread resolve")),
                patch.object(Path, "is_file", side_effect=AssertionError("main-thread is_file")),
            ):
                mode, config = app._build_config()
            self.assertEqual(mode, "reframe")
            self.assertEqual(config.video_files, app.video_files)
        finally:
            root.destroy()

    def test_processing_allows_incomplete_other_mode_but_saving_rejects(self):
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
        try:
            root.withdraw()
            app = AutoReframeGUI(root)
            app.video_files = (self.root_path / "selected.mp4",)
            app.mode_var.set(MODE_LABELS["compress"])
            app.targets["reframe"] = []
            app.top_font_size_var.set("editing")
            app.watermark_width_ratio_vars["reframe"].set("editing")
            self.assertEqual(app._build_config()[0], "compress")
            with patch("auto_reframe_core.gui.messagebox.showerror") as error:
                app.save_settings()
            error.assert_called_once()
            self.assertFalse((self.root_path / "config.json").exists())

            app.targets = normalize_target_sets(app.default_settings)
            app.top_font_size_var.set("48")
            app.watermark_width_ratio_vars["reframe"].set("0.15")
            app.mode_var.set(MODE_LABELS["reframe"])
            app.targets["compress"] = []
            app.watermark_margin_vars["compress"].set("editing")
            self.assertEqual(app._build_config()[0], "reframe")
            with self.assertRaisesRegex(ValueError, "targets.compress"):
                app._collect_settings()
        finally:
            root.destroy()

    def test_save_settings_aborts_and_does_not_corrupt_config_on_error(self):
        config_file = self.root_path / "config.json"
        with (
            patch("auto_reframe_core.gui.SCRIPT_DIR", self.root_path),
            patch("auto_reframe_core.gui.CONFIG_PATH", config_file),
            patch("auto_reframe_core.gui.messagebox.showerror") as mock_err,
        ):
            import tkinterdnd2 as tk
            root = tk.TkinterDnD.Tk()
            try:
                root.withdraw()
                app = AutoReframeGUI(root)
                app.watermark_width_ratio_vars["reframe"].set("999")

                app.save_settings()

                self.assertTrue(mock_err.called)
                self.assertFalse(config_file.exists())
            finally:
                root.destroy()

    def test_save_settings_writes_per_mode_watermarks_with_opacity(self):
        config_file = self.root_path / "config.json"
        with (
            patch("auto_reframe_core.gui.SCRIPT_DIR", self.root_path),
            patch("auto_reframe_core.gui.CONFIG_PATH", config_file),
            patch("auto_reframe_core.gui.messagebox.showinfo"),
        ):
            import tkinterdnd2 as tk
            root = tk.TkinterDnD.Tk()
            try:
                root.withdraw()
                app = AutoReframeGUI(root)
                app.watermark_enabled_vars["reframe"].set(True)
                app.watermark_file_vars["reframe"].set("logo1.png")
                app.watermark_width_ratio_vars["reframe"].set("0.18")
                app.watermark_opacity_vars["reframe"].set("0.85")
                app.watermark_margin_vars["reframe"].set("4")

                app.watermark_enabled_vars["compress"].set(False)
                app.watermark_file_vars["compress"].set("logo2.png")
                app.watermark_width_ratio_vars["compress"].set("0.09")
                app.watermark_opacity_vars["compress"].set("60%")
                app.watermark_margin_vars["compress"].set("2")

                app.save_settings()

                self.assertTrue(config_file.exists())
                data = json.loads(config_file.read_text(encoding="utf-8"))
                settings = data["settings"]
                self.assertIn("watermarks", settings)
                self.assertNotIn("watermark_opacity", settings)
                self.assertNotIn("watermark_enabled", settings)

                wm_rf = settings["watermarks"]["reframe"]
                self.assertTrue(wm_rf["enabled"])
                self.assertEqual(wm_rf["file"], "logo1.png")
                self.assertEqual(wm_rf["width_ratio"], 0.18)
                self.assertEqual(wm_rf["opacity"], 0.85)
                self.assertEqual(wm_rf["margin"], 4)

                wm_cp = settings["watermarks"]["compress"]
                self.assertFalse(wm_cp["enabled"])
                self.assertEqual(wm_cp["file"], "logo2.png")
                self.assertEqual(wm_cp["width_ratio"], 0.09)
                self.assertEqual(wm_cp["opacity"], 0.6)
                self.assertEqual(wm_cp["margin"], 2)
            finally:
                root.destroy()

    def test_restore_default_settings_resets_both_tabs(self):
        config_file = self.root_path / "config.json"
        with (
            patch("auto_reframe_core.gui.SCRIPT_DIR", self.root_path),
            patch("auto_reframe_core.gui.CONFIG_PATH", config_file),
            patch("auto_reframe_core.gui.messagebox.showinfo"),
        ):
            import tkinterdnd2 as tk
            root = tk.TkinterDnD.Tk()
            try:
                root.withdraw()
                app = AutoReframeGUI(root)

                # Mutate both tabs
                app.watermark_enabled_vars["reframe"].set(True)
                app.watermark_width_ratio_vars["reframe"].set("0.25")
                app.watermark_opacity_vars["reframe"].set("0.5")
                app.watermark_width_ratio_vars["compress"].set("0.05")
                app.watermark_opacity_vars["compress"].set("0.9")

                app.save_settings()
                self.assertTrue(config_file.exists())

                app.restore_default_settings()
                self.assertFalse(config_file.exists())

                # Verified restored
                self.assertFalse(app.watermark_enabled_vars["reframe"].get())
                self.assertEqual(app.watermark_width_ratio_vars["reframe"].get(), "0.15")
                self.assertEqual(app.watermark_opacity_vars["reframe"].get(), "0.8")
                self.assertEqual(app.watermark_width_ratio_vars["compress"].get(), "0.1")
                self.assertEqual(app.watermark_opacity_vars["compress"].get(), "0.8")
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
