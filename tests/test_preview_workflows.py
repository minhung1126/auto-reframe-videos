"""Synthetic media verifies preview geometry, final results and GUI actions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import patch, Mock

from auto_reframe_core.compress import CompressConfig, VideoCompressor
from auto_reframe_core.reframe import ReframeConfig
from auto_reframe_core.preview import render_preview, PreviewService
from auto_reframe_core.process_runner import TaskCancelled
from auto_reframe_core.job_models import (
    TaskContext,
    ResultStatus,
    BatchResult,
    VideoResult,
    JobRequest,
)
from auto_reframe_core.gui_results_view import ResultsView
from auto_reframe_core.video_utils import get_video_info
from auto_reframe_core.output_plans import promote_temp_outputs

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg media integration"
)
class SyntheticMediaWorkflows(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="arv-test-中文 空白-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "來源 '中文.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x90:rate=10:duration=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(self.source),
            ],
            check=True,
            timeout=15,
        )

    def test_preview_uses_formal_dimensions_and_does_not_create_output_folders(self):
        watermark = self.root / "preview-watermark.png"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=red:size=16x8:duration=1,format=rgba",
                "-frames:v",
                "1",
                "-threads",
                "1",
                str(watermark),
            ],
            check=True,
            timeout=15,
        )
        for mode, cls in (("reframe", ReframeConfig), ("compress", CompressConfig)):
            kwargs = (
                {
                    "font_path": str(ROOT / "fonts/NotoSerifTC.ttf"),
                    "top_text_override": "繁體中文 100%\n上方",
                    "bottom_text_override": "下方",
                }
                if mode == "reframe"
                else {}
            )
            config = cls(
                video_files=(self.source,),
                output_dir=str(self.root / "never-created"),
                watermark_enabled=True,
                watermark_file=str(watermark),
                **kwargs,
            )
            data, size = render_preview(mode, config, self.source, 0.2)
            image = self.root / f"{mode}-preview.png"
            image.write_bytes(data)
            info = get_video_info("ffprobe", image)
            self.assertEqual((info["width"], info["height"]), size)
            self.assertFalse(Path(config.output_dir).exists())
            self.assertGreater(len(data), 100)

    def test_success_then_skip_and_required_player_container_flags(self):
        audio_source = self.root / "audio-source.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(self.source),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                str(audio_source),
            ],
            check=True,
            timeout=15,
        )
        config = CompressConfig(
            video_files=(audio_source,),
            output_dir=str(self.root / "output"),
            targets=[
                {"resolution": "source", "vcodec": "h264"},
                {"resolution": "source", "vcodec": "h265"},
            ],
            max_workers=1,
        )
        with patch(
            "auto_reframe_core.compress.detect_target_encoders",
            return_value={"h264": ("libx264", None), "h265": ("libx265", None)},
        ):
            processor = VideoCompressor(config)
        first = processor.run_result()
        second = processor.run_result()
        self.assertEqual(first.count(ResultStatus.SUCCESS), 1)
        self.assertEqual(second.count(ResultStatus.SKIPPED), 1)
        self.assertEqual(first.videos[0].targets[0].status, ResultStatus.SUCCESS)
        final = first.videos[0].targets[0].path
        media = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(final),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        info = json.loads(media.stdout)
        video = next(
            stream for stream in info["streams"] if stream["codec_type"] == "video"
        )
        self.assertEqual(video["codec_name"], "h264")
        self.assertEqual(video["pix_fmt"], "yuv420p")
        payload = final.read_bytes()
        self.assertLess(payload.index(b"moov"), payload.index(b"mdat"))
        self.assertFalse(list(final.parent.glob("*.tmp")))
        for target in first.videos[0].targets:
            container = json.loads(
                subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "quiet",
                        "-show_streams",
                        "-of",
                        "json",
                        str(target.path),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                ).stdout
            )
            audio = next(
                stream
                for stream in container["streams"]
                if stream["codec_type"] == "audio"
            )
            self.assertEqual(audio["codec_name"], "aac")
            video = next(
                stream
                for stream in container["streams"]
                if stream["codec_type"] == "video"
            )
            if video["codec_name"] == "hevc":
                self.assertEqual(video["codec_tag_string"], "hvc1")
            payload = target.path.read_bytes()
            self.assertLess(payload.index(b"moov"), payload.index(b"mdat"))

    def _run_isolated_gui_script(
        self, name: str, body: str, *args: str, timeout: int = 120
    ):
        result_file = self.root / f"{name}.json"
        wrapper = (
            "import faulthandler, json, pathlib, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "faulthandler.dump_traceback_later(max(5, int(sys.argv[3]) - 5), exit=False)\n"
            "def write_result(payload):\n"
            "    pathlib.Path(sys.argv[2]).write_text(json.dumps(payload), encoding='utf-8')\n"
            + textwrap.dedent(body)
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                wrapper,
                str(ROOT),
                str(result_file),
                str(timeout),
                *args,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        payload = (
            json.loads(result_file.read_text(encoding="utf-8"))
            if result_file.is_file()
            else None
        )
        if payload and payload.get("status") == "skipped":
            self.skipTest(payload["reason"])
        self.assertEqual(
            proc.returncode,
            0,
            f"{name} failed (code={proc.returncode})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIsNotNone(
            payload,
            f"{name} produced no result\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertEqual(payload.get("status"), "ok")
        return payload.get("data")

    def test_drag_drop_failure_keeps_one_usable_gui_interpreter(self):
        self._run_isolated_gui_script(
            "drag_drop_failure",
            """
            from pathlib import Path
            from unittest.mock import patch

            try:
                import tkinter
                import tkinterdnd2
            except ImportError:
                write_result({"status": "skipped", "reason": "Tk display is required"})
                raise SystemExit(0)
            from auto_reframe_core.gui_style import create_gui_root
            from auto_reframe_core.gui import AutoReframeGUI

            try:
                with patch(
                    "tkinterdnd2.TkinterDnD._require",
                    side_effect=RuntimeError("test load failure"),
                ):
                    root = create_gui_root()
            except tkinter.TclError:
                write_result({"status": "skipped", "reason": "Tk display is required"})
                raise SystemExit(0)
            try:
                root.withdraw()
                app = AutoReframeGUI(root, data_root=Path(sys.argv[4]))
                app.output_subfolder_var.set("manual input works")
                assert app.output_subfolder_var.get() == "manual input works"
                assert str(app.output_subfolder_var._tk) == str(root.tk)
                labels = []

                def collect(widget):
                    try:
                        labels.append(str(widget.cget("text")))
                    except tkinter.TclError:
                        pass
                    for child in widget.winfo_children():
                        collect(child)

                collect(app.files_tab)
                assert any("拖曳無法使用" in text for text in labels)
                write_result({"status": "ok"})
            finally:
                root.destroy()
            """,
            str(self.root / "fallback-data"),
            timeout=60,
        )

    def test_real_gui_stop_button_keeps_ui_responsive_during_preflight(self):
        self._run_isolated_gui_script(
            "real_gui_stop_button",
            """
            from pathlib import Path
            from threading import Event
            import time
            from unittest.mock import patch

            try:
                import tkinter
            except ImportError:
                write_result({"status": "skipped", "reason": "Qualified GUI runtime is required by the CI gate"})
                raise SystemExit(0)
            try:
                from tkinterdnd2 import TkinterDnD

                root = TkinterDnD.Tk()
            except (ImportError, RuntimeError, tkinter.TclError):
                write_result({"status": "skipped", "reason": "Qualified GUI runtime is required by the CI gate"})
                raise SystemExit(0)
            from auto_reframe_core.gui import AutoReframeGUI

            entered = Event()
            try:
                root.withdraw()
                app = AutoReframeGUI(root, data_root=Path(sys.argv[5]))
                app.video_files = (Path(sys.argv[4]),)

                def slow_probe(request, context):
                    entered.set()
                    context.cancellation.wait(5)
                    context.check()

                with patch.object(app.batch_service, "prepare", side_effect=slow_probe):
                    app.start_button.invoke()
                    assert entered.wait(2)
                    started = time.monotonic()
                    app.stop_button.invoke()
                    root.update()
                    assert time.monotonic() - started < 0.2
                    deadline = time.monotonic() + 3
                    while app.running and time.monotonic() < deadline:
                        root.update()
                        time.sleep(0.01)
                    assert not app.running
                    assert "已取消" in app.status_var.get()
                    assert app.job_controller.context.cancellation.active_process_count == 0
                write_result({"status": "ok"})
            finally:
                root.destroy()
            """,
            str(self.source),
            str(self.root / "gui-stop-data"),
            timeout=60,
        )

    def test_actual_complete_gui_under_tk_and_drag_drop(self):
        report = self._run_isolated_gui_script(
            "complete_gui",
            """
            from pathlib import Path

            try:
                import tkinter
            except ImportError:
                write_result({"status": "skipped", "reason": "Interactive GUI runtime qualification is a separate mandatory CI gate"})
                raise SystemExit(0)
            try:
                from tkinterdnd2 import TkinterDnD

                root = TkinterDnD.Tk()
            except (ImportError, RuntimeError, tkinter.TclError):
                write_result({"status": "skipped", "reason": "Interactive GUI runtime qualification is a separate mandatory CI gate"})
                raise SystemExit(0)
            from auto_reframe_core.gui_smoke import exercise_gui

            try:
                report = exercise_gui(Path(sys.argv[4]), Path(sys.argv[5]), root=root)
                write_result({"status": "ok", "data": report})
            finally:
                root.destroy()
            """,
            str(self.source),
            str(self.root),
            timeout=120,
        )
        self.assertIn("reframe", report["gui_operations"])
        self.assertIn("compress", report["gui_operations"])
        self.assertTrue(report["tk"].startswith("8."))


class LatestPreviewTests(unittest.TestCase):
    def test_continuous_changes_cancel_active_request_and_only_deliver_latest(self):
        from threading import Event

        entered = Event()
        messages = []

        def render(*args, task_context):
            if args[0] == "first":
                entered.set()
                self.assertTrue(task_context.cancellation.wait(2))
                raise TaskCancelled()
            return b"png", (10, 20)

        with patch("auto_reframe_core.preview.render_preview", side_effect=render):
            service = PreviewService(messages.append)
            try:
                service.request("first")
                self.assertTrue(entered.wait(2))
                for index in range(20):
                    last = service.request(f"change-{index}")
                deadline = time.monotonic() + 3
                while service.busy and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertFalse(service.busy)
                self.assertTrue(messages)
                self.assertEqual(messages[-1].job_id, last)
                self.assertTrue(
                    all(message.kind == "preview_done" for message in messages)
                )
            finally:
                service.cancel(close=True)
                service.worker.join(2)

    def test_retry_only_selected_failed_sources_and_never_cancelled_sources(self):
        view = ResultsView()
        view.running = view.scan_busy = view.update_busy = False
        sources = tuple(Path(f"{index}.mp4") for index in range(4))
        view.last_result = BatchResult(
            "old",
            tuple(
                VideoResult(source, status)
                for source, status in zip(
                    sources,
                    (
                        ResultStatus.SUCCESS,
                        ResultStatus.FAILED,
                        ResultStatus.FAILED,
                        ResultStatus.CANCELLED,
                    ),
                )
            ),
        )
        view.last_request = JobRequest(
            "compress", CompressConfig(video_files=sources, prepared_batch=object())
        )
        view.progress_tree = Mock()
        view.progress_tree.selection.return_value = ("video-3", "video-4")
        view.start_job = Mock()
        view.retry_failed()
        mode, config = view.start_job.call_args.kwargs["request_override"]
        self.assertEqual(mode, "compress")
        self.assertEqual(config.video_files, (sources[2],))
        self.assertIsNone(config.prepared_batch)
        self.assertEqual(view.last_request.config.video_files, sources)

    def test_render_preview_never_creates_missing_text_files_and_uses_v_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            in_dir = root / "media" / "sub"
            in_dir.mkdir(parents=True)
            source = in_dir / "clip.mp4"
            source.write_bytes(b"video")
            config = ReframeConfig(
                input_dir=str(in_dir),
                font_path=str(ROOT / "fonts" / "NotoSerifTC.ttf"),
            )
            captured = {}

            def fake_capture(self_runner, command, **_kwargs):
                captured["cmd"] = command
                out_file = Path(command[-1])
                out_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

            with (
                patch("auto_reframe_core.video_utils.get_video_info", return_value={"width": 320, "height": 180, "fps": 30, "duration": 2.0, "has_audio": False}),
                patch("auto_reframe_core.process_runner.ProcessRunner.capture", fake_capture),
            ):
                data, _size = render_preview("reframe", config, source, 0.5)
            self.assertTrue(data.startswith(b"\x89PNG"))
            self.assertFalse((in_dir.parent / "top_text.txt").exists())
            self.assertFalse((in_dir.parent / "bottom_text.txt").exists())
            self.assertEqual(captured["cmd"][1:3], ["-v", "error"])

    def test_scrollable_tab_wheel_handles_string_paths_short_canvas_and_destroy(self):
        from auto_reframe_core.gui_style import ScrollableTab
        from types import SimpleNamespace

        tab1 = ScrollableTab.__new__(ScrollableTab)
        tab2 = ScrollableTab.__new__(ScrollableTab)
        top = SimpleNamespace(_scrollable_tabs=[tab1, tab2], unbind=Mock())
        tab1._wheel_host = tab2._wheel_host = top
        tab1.canvas = Mock()
        tab1.canvas.yview.return_value = (0.0, 1.0)
        child = SimpleNamespace(master=tab1, winfo_class=lambda: "TLabel")
        tab1.nametowidget = Mock(return_value=child)

        # String path inside short canvas does not raise and does not scroll.
        result = tab1._wheel(SimpleNamespace(widget=".!tab1.!label", delta=-120, num=None))
        self.assertIsNone(result)
        tab1.canvas.yview_scroll.assert_not_called()

        # Scrollable content scrolls cleanly on string path.
        tab1.canvas.yview.return_value = (0.0, 0.5)
        result = tab1._wheel(SimpleNamespace(widget=".!tab1.!label", delta=-120, num=None))
        self.assertEqual(result, "break")
        tab1.canvas.yview_scroll.assert_called_once()

        # Destroying tab1 leaves tab2 registered and never calls top.unbind.
        tab1._remove_wheel_bindings(SimpleNamespace(widget=tab1))
        self.assertEqual(top._scrollable_tabs, [tab2])
        top.unbind.assert_not_called()

    def test_export_result_diagnostics_reports_os_error_and_open_directory_reaps(self):
        from auto_reframe_core.platform_profile import PlatformProfile, open_directory

        view = ResultsView()
        view.root = object()
        view.last_result = None
        view.status_var = Mock()
        fake_fd = Mock()
        fake_fd.asksaveasfilename.return_value = "/readonly/diag.json"
        fake_mb = Mock()
        with (
            patch("auto_reframe_core.gui_results_view.filedialog", fake_fd),
            patch("auto_reframe_core.gui_results_view.export_diagnostics", side_effect=PermissionError("denied")),
            patch("auto_reframe_core.gui_results_view.messagebox", fake_mb),
        ):
            view.export_result_diagnostics()
        fake_mb.showerror.assert_called_once()

        called = []

        def fake_wait():
            called.append(True)

        fake_proc = Mock()
        fake_proc.wait.side_effect = fake_wait
        with patch("auto_reframe_core.platform_profile.subprocess.Popen", return_value=fake_proc):
            open_directory(Path("output"), PlatformProfile("linux", "posix", 4))
            deadline = time.monotonic() + 2
            while not called and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertTrue(called)


if __name__ == "__main__":
    unittest.main()
