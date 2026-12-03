from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from auto_reframe_core.config_store import ConfigStoreError
from auto_reframe_core.runtime_paths import (
    user_data_root, resource_root, tool_path, logs_root, watermark_root,
)
from auto_reframe_core.platform_profile import desktop_target, desktop_asset_name

class RuntimePathsTests(unittest.TestCase):
    def test_native_user_data_locations(self):
        home = Path('/users/test')
        self.assertEqual(user_data_root('darwin', home, {}), home / 'Library/Application Support/Auto Reframe Videos')
        self.assertEqual(user_data_root('win32', home, {'LOCALAPPDATA': '/local'}), Path('/local/Auto Reframe Videos'))

    def test_frozen_resources_and_tools_ignore_cwd_and_stale_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bin').mkdir()
            suffix = '.exe' if __import__('sys').platform == 'win32' else ''
            (root / 'bin' / ('ffmpeg' + suffix)).touch()
            with patch('sys.frozen', True, create=True), patch('sys._MEIPASS', str(root), create=True):
                self.assertEqual(resource_root(), root.resolve())
                self.assertEqual(tool_path('ffmpeg', '/old/ffmpeg'), str(root.resolve() / 'bin' / ('ffmpeg' + suffix)))
                with self.assertRaises(ConfigStoreError):
                    tool_path('ffprobe')




    def test_watermark_and_platform_logs_are_per_user(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            self.assertEqual(logs_root('darwin', home, {}, create=False), home / 'Library/Logs/Auto Reframe Videos')
            self.assertEqual(logs_root('win32', home, {'LOCALAPPDATA': str(home / 'local')}, create=False), home / 'local/Auto Reframe Videos/logs')
            with patch('auto_reframe_core.runtime_paths.user_data_root', return_value=home):
                self.assertEqual(watermark_root(), home / 'watermark')
            self.assertFalse((home / 'input').exists())
            self.assertFalse((home / 'output').exists())

    def test_target_cpu_mapping_and_rejection(self):
        self.assertEqual(desktop_target('darwin', 'arm64'), 'macos-arm64')
        self.assertEqual(desktop_target('darwin', 'x86_64'), 'macos-x64')
        self.assertEqual(desktop_target('win32', 'AMD64'), 'windows-x64')
        for system, machine in [('win32', 'ARM64'), ('linux', 'x86_64')]:
            with self.assertRaises(ValueError):
                desktop_target(system, machine)
        self.assertEqual(desktop_asset_name('3.0.10', 'windows-x64'), 'auto-reframe-videos-v3.0.10-windows-x64-Setup.exe')

    def test_runtime_report_reports_unavailable_dnd_and_enforces_require_ffmpeg(self):
        from auto_reframe_core.runtime_report import runtime_report
        from importlib.metadata import PackageNotFoundError
        import builtins

        real_import = builtins.__import__

        def block_tk(name, *args, **kwargs):
            if name in ("tkinter", "tkinterdnd2"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        with (
            patch("auto_reframe_core.runtime_report.is_frozen", return_value=False),
            patch("auto_reframe_core.runtime_report.version", side_effect=PackageNotFoundError("tkinterdnd2")),
            patch("auto_reframe_core.runtime_report.subprocess.run", side_effect=FileNotFoundError("missing")),
            patch("builtins.__import__", side_effect=block_tk),
        ):
            report = runtime_report(require_gui=False, require_ffmpeg=False)
            self.assertEqual(report["tkinterdnd2"], "unavailable")
            self.assertEqual(report["ffmpeg"], "unavailable")
            self.assertEqual(report["ffprobe"], "unavailable")
            with self.assertRaisesRegex(RuntimeError, "FFmpeg"):
                runtime_report(require_gui=False, require_ffmpeg=True)

    def test_missing_tkinter_cold_import_does_not_fail_until_gui_requested(self):
        import subprocess
        import sys

        script = (
            "import sys\n"
            "for name in ('tkinter', 'tkinter.ttk', 'tkinter.messagebox', 'tkinter.filedialog', 'tkinter.scrolledtext', 'tkinter.font'):\n"
            "    sys.modules[name] = None\n"
            "from auto_reframe_core import (\n"
            "    gui, gui_style, gui_dialogs, gui_files_view, gui_modes_view,\n"
            "    gui_settings_view, gui_activity_view, gui_job_view, gui_results_view,\n"
            "    gui_preview_view, gui_update_view,\n"
            ")\n"
            "try:\n"
            "    gui_style.require_tkinter()\n"
            "except SystemExit:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('expected SystemExit from require_tkinter')\n"
            "try:\n"
            "    gui_style.create_gui_root()\n"
            "except ImportError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('expected ImportError from create_gui_root')\n"
        )
        subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], check=True)

    def test_runtime_report_handles_corrupt_build_info_and_tool_path_error_and_empty_env(self):
        from auto_reframe_core.runtime_report import runtime_report
        from importlib.metadata import PackageNotFoundError

        home = Path('/users/test')
        self.assertEqual(
            user_data_root('win32', home, {'LOCALAPPDATA': ''}),
            home / 'AppData/Local/Auto Reframe Videos',
        )
        self.assertEqual(
            user_data_root('linux', home, {'XDG_CONFIG_HOME': ''}),
            home / '.config/Auto Reframe Videos',
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "build-info.json").write_text("{corrupt", encoding="utf-8")
            with (
                patch("auto_reframe_core.runtime_report.resource_root", return_value=root),
                patch("auto_reframe_core.runtime_report.is_frozen", return_value=False),
                patch("auto_reframe_core.runtime_report.version", side_effect=PackageNotFoundError("tkinterdnd2")),
                patch("auto_reframe_core.runtime_report.tool_path", side_effect=ConfigStoreError("missing")),
            ):
                report = runtime_report(require_gui=False, require_ffmpeg=False)
            self.assertEqual(report["ffmpeg"], "unavailable")
            self.assertEqual(report["ffprobe"], "unavailable")
            self.assertNotIn("commit", report)
