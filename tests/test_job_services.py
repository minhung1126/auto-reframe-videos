"""Real child processes and filesystem boundaries for the refactored services."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import errno
import json
import os
from pathlib import Path
from queue import Empty
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
import time
import unittest
from unittest.mock import patch

from auto_reframe_core.batch_runner import run_video_batch_result
from auto_reframe_core.compress import CompressConfig, VideoCompressor
from auto_reframe_core.config_migration import migrate_config, MIGRATION_RELEASES
from auto_reframe_core.config_store import (
    ConfigSession,
    ConfigConflictError,
    ConfigStoreError,
    load_config,
    save_config,
)
from auto_reframe_core.diagnostics import diagnostic_report
from auto_reframe_core.gui_settings import normalize_gui_settings
from auto_reframe_core.job_controller import EventBuffer, JobController, JobState
from auto_reframe_core.job_models import (
    JobEvent,
    TaskContext,
    ResultStatus,
    BatchResult,
    VideoResult,
)
from auto_reframe_core.output_locks import OutputLocks, OutputBusyError
from auto_reframe_core.output_plans import (
    normalize_output_subfolder,
    prepare_video_batch,
    validate_prepared_batch,
    check_batch_space,
    promote_temp_outputs,
)
from auto_reframe_core.process_runner import ProcessRunner, TaskCancelled
from auto_reframe_core.reframe import ReframeConfig
from auto_reframe_core.video_list import collect_videos
from auto_reframe_core.video_utils import (
    VideoProgressEvent,
    run_parallel,
    get_video_info,
)

ROOT = Path(__file__).resolve().parents[1]
INFO = {"width": 320, "height": 180, "fps": 30, "duration": 1, "has_audio": False}


class OwnedProcessesTests(unittest.TestCase):
    def test_probe_cancellation_reaps_process_within_five_seconds(self):
        context = TaskContext()
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(
                ProcessRunner(context).capture,
                [sys.executable, "-c", "import time; time.sleep(60)"],
            )
            deadline = time.monotonic() + 3
            while (
                not context.cancellation.active_process_count
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            self.assertEqual(context.cancellation.active_process_count, 1)
            started = time.monotonic()
            context.cancellation.cancel(timeout=0.5)
            with self.assertRaises(TaskCancelled):
                future.result(timeout=4)
            self.assertLess(time.monotonic() - started, 5)
            self.assertEqual(context.cancellation.active_process_count, 0)

    def test_probe_timeout_also_reaps_process(self):
        context = TaskContext()
        with self.assertRaises(subprocess.TimeoutExpired):
            ProcessRunner(context).capture(
                [sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.1
            )
        self.assertEqual(context.cancellation.active_process_count, 0)

    def test_stall_is_visible_and_is_not_a_hard_timeout(self):
        status, percentages = [], []
        command = [
            sys.executable,
            "-c",
            "import time; print('out_time_us=500000', flush=True); time.sleep(.25); print('progress=end', flush=True)",
        ]
        code, stderr = ProcessRunner(TaskContext()).ffmpeg(
            command,
            {"duration": 1},
            percentages.append,
            status=status.append,
            stall_after=0.05,
        )
        self.assertEqual(code, 0)
        self.assertIn(50, percentages)
        self.assertTrue(any("暫未收到進度" in item for item in status))
        self.assertIn("已恢復處理進度", status)

    def test_concurrent_progress_and_large_stderr_cannot_deadlock(self):
        command = [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('diagnostic\\n' * 20000); print('out_time_us=1000000', flush=True)",
        ]
        code, tail = ProcessRunner(TaskContext()).ffmpeg(command, {"duration": 1})
        self.assertEqual(code, 0)
        self.assertLessEqual(len(tail), 30)

    def test_cancelled_scan_and_preflight_do_not_probe(self):
        context = TaskContext()
        context.cancellation.request()
        with self.assertRaises(TaskCancelled):
            collect_videos([ROOT], recursive=True, task_context=context)
        with patch("auto_reframe_core.video_utils.get_video_info") as probe:
            config = CompressConfig(video_files=(Path("not-read.mp4"),))
            with self.assertRaises(TaskCancelled):
                prepare_video_batch(config, "compress", task_context=context)
            probe.assert_not_called()


class CrossProcessOwnershipTests(unittest.TestCase):
    def test_two_independent_processes_cannot_silently_overwrite_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            save_config(path, {"workers": 1})
            script = """from auto_reframe_core.config_store import ConfigSession, ConfigConflictError
import sys
session=ConfigSession(sys.argv[1]); session.load(); print('ready', flush=True); sys.stdin.readline()
try:
    session.save({'workers':int(sys.argv[2])}); print('saved', flush=True)
except ConfigConflictError:
    print('conflict', flush=True)
"""
            children = [
                subprocess.Popen(
                    [sys.executable, "-u", "-c", script, str(path), str(value)],
                    cwd=ROOT,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for value in (2, 3)
            ]
            try:
                for child in children:
                    self.assertEqual(child.stdout.readline().strip(), "ready")
                for child in children:
                    child.stdin.write("go\n")
                    child.stdin.flush()
                outcomes = [child.stdout.readline().strip() for child in children]
                self.assertCountEqual(outcomes, ["saved", "conflict"])
                self.assertIn(load_config(path)["workers"], (2, 3))
            finally:
                for child in children:
                    child.communicate(timeout=5)

    def test_second_process_cannot_acquire_and_crash_releases_ownership(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary) / "data"
            output = Path(temporary) / "輸出 空白.mp4"
            env = dict(
                os.environ,
                HOME=str(data_dir),
                USERPROFILE=str(data_dir),
                XDG_CONFIG_HOME=str(data_dir),
                LOCALAPPDATA=str(data_dir),
            )
            script = "from auto_reframe_core.output_locks import OutputLocks; import sys; lock=OutputLocks([sys.argv[1]]).acquire(); print('locked', flush=True); sys.stdin.readline()"
            process = subprocess.Popen(
                [sys.executable, "-u", "-c", script, str(output)],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertEqual(process.stdout.readline().strip(), "locked")
                with patch.dict(os.environ, env):
                    with self.assertRaisesRegex(OutputBusyError, "其他工作"):
                        OutputLocks([output]).acquire()
                    # Unrelated outputs are still independently usable.
                    with OutputLocks([output.with_name("other.mp4")]):
                        pass
                    process.kill()
                    process.wait(timeout=3)
                    with OutputLocks([output]):
                        pass
            finally:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=3)

    def test_conflicting_job_never_cleans_another_jobs_tmp(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary) / "data"
            source = Path(temporary) / "source.mp4"
            source.write_bytes(b"source")
            config = CompressConfig(
                video_files=(source,), output_dir=str(Path(temporary) / "output")
            )
            with patch(
                "auto_reframe_core.video_utils.get_video_info", return_value=INFO
            ):
                config.prepared_batch = prepare_video_batch(config, "compress")
            final = config.prepared_batch.finals[0]
            tmp = final.with_name(final.name + ".tmp")
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(b"other job owns this")
            with patch("auto_reframe_core.runtime_paths.user_data_root", return_value=data_dir):
                with OutputLocks(config.prepared_batch.finals):
                    with self.assertRaises(OutputBusyError):
                        run_video_batch_result(config, lambda *_: True, "test")
            self.assertEqual(tmp.read_bytes(), b"other job owns this")

    def test_config_sessions_and_independent_process_detect_stale_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            save_config(path, {"workers": 1})
            session = ConfigSession(path)
            session.load()
            script = "from auto_reframe_core.config_store import ConfigSession; import sys; s=ConfigSession(sys.argv[1]); s.load(); s.save({'workers':2})"
            subprocess.run(
                [sys.executable, "-c", script, str(path)],
                cwd=ROOT,
                check=True,
                timeout=5,
            )
            with self.assertRaises(ConfigConflictError):
                session.save({"workers": 3})
            with self.assertRaises(ConfigConflictError):
                session.clear()
            self.assertEqual(load_config(path)["workers"], 2)
            self.assertFalse(list(path.parent.glob(".config-*.tmp")))

    def test_disk_full_during_save_keeps_original_and_cleans_unique_temp(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            save_config(path, {"workers": 1})
            with patch(
                "auto_reframe_core.config_store.os.fsync",
                side_effect=OSError(errno.ENOSPC, "full"),
            ):
                with self.assertRaises(ConfigStoreError):
                    save_config(path, {"workers": 2})
            self.assertEqual(load_config(path), {"workers": 1})
            self.assertFalse(list(path.parent.glob(".config-*.tmp")))

    def test_recover_preserves_corrupt_bytes_and_unknown_version_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            original = b"broken utf8 \xff"
            path.write_bytes(original)
            session = ConfigSession(path)
            with self.assertRaises(ConfigStoreError):
                session.load()
            backup = session.recover()
            self.assertEqual(backup.read_bytes(), original)
            session.save({"workers": 0})
            path.write_text('{"version":99,"settings":{}}')
            with self.assertRaisesRegex(ConfigStoreError, "不支援的設定檔版本"):
                session.load()


class ConfigMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / "legacy/config.json"
        self.new = self.root / "Application Support/config.json"
        self.defaults = load_config(ROOT / "config.json.example")
        save_config(self.old, {"top_text": "繁體中文\n\n文字", "workers": 2})

    def migrate(self, **kwargs):
        return migrate_config(
            self.new, [self.old], self.defaults, normalize_gui_settings, **kwargs
        )

    def test_migration_is_a_verified_move_with_default_overlay(self):
        self.assertEqual(self.migrate(), self.old)
        self.assertFalse(self.old.exists())
        settings = load_config(self.new)
        self.assertEqual(settings["top_text"], "繁體中文\n\n文字")
        self.assertEqual(settings["workers"], 2)
        self.assertEqual(set(settings), set(self.defaults))
        self.assertIsNone(self.migrate())

    def test_exactly_five_versions_then_old_location_is_ignored(self):
        self.assertEqual(len(MIGRATION_RELEASES), 5)
        for version in [(3, 0, 13), (3, 0, 19), (3, 1, 0)]:
            self.assertIsNone(self.migrate(version=version))
            self.assertTrue(self.old.exists())
            self.assertFalse(self.new.exists())
        self.assertEqual(self.migrate(version=(3, 0, 18)), self.old)

    def test_existing_new_config_wins_and_both_originals_are_preserved(self):
        save_config(self.new, {"workers": 7})
        self.assertIsNone(self.migrate())
        self.assertEqual(load_config(self.new), {"workers": 7})
        self.assertTrue(self.old.exists())

    def test_invalid_old_document_never_moves_or_creates_new_file(self):
        save_config(self.old, {"workers": -1})
        with self.assertRaises(ConfigStoreError):
            self.migrate()
        self.assertTrue(self.old.exists())
        self.assertFalse(self.new.exists())

    def test_failed_deletion_rolls_back_new_copy_and_can_retry(self):
        original = Path.unlink

        def fail_source(path, *args, **kwargs):
            if path == self.old:
                raise PermissionError("read-only old directory")
            return original(path, *args, **kwargs)

        with patch.object(Path, "unlink", fail_source):
            with self.assertRaises(ConfigStoreError) as ctx:
                self.migrate()
        self.assertIsInstance(ctx.exception.__cause__, PermissionError)
        self.assertTrue(self.old.exists())
        self.assertFalse(self.new.exists())
        self.migrate()
        self.assertFalse(self.old.exists())

    def test_legacy_text_and_custom_font_paths_survive_move(self):
        save_config(self.old, {"font_path": "fonts/custom.ttf"})
        # Preserve exact CRLF bytes; write_text translates LF again on Windows.
        (self.old.parent / "top_text.txt").write_bytes(
            "\ufeff標題\r\n\r\n第二段\n".encode("utf-8")
        )
        self.migrate()
        settings = load_config(self.new)
        self.assertEqual(settings["top_text"], "標題\n\n第二段")
        self.assertEqual(
            settings["font_path"], str((self.old.parent / "fonts/custom.ttf").resolve())
        )
        self.assertTrue((self.old.parent / "top_text.txt").exists())

    def test_selected_legacy_watermark_is_copied_and_original_is_retained(self):
        artwork = self.old.parent / "watermark" / "test.png"
        artwork.parent.mkdir()
        artwork.write_bytes(b"local PNG fixture")
        save_config(
            self.old, {"watermarks": {"reframe": {"enabled": True, "file": "test.png"}}}
        )
        self.migrate()
        self.assertEqual(
            (self.new.parent / "watermark/test.png").read_bytes(), artwork.read_bytes()
        )
        self.assertTrue(artwork.exists())
        self.assertEqual(
            load_config(self.new)["watermarks"]["reframe"]["file"], "test.png"
        )


class ResultsAndControllerTests(unittest.TestCase):
    def test_cancel_before_encoder_initialization_releases_reserved_outputs(self):
        from auto_reframe_core.batch_runner import BatchService
        from auto_reframe_core.job_models import JobRequest
        from unittest.mock import Mock

        context = TaskContext()
        lease = context.output_lease = Mock()
        context.cancellation.request()
        with self.assertRaises(TaskCancelled):
            BatchService().execute(JobRequest("compress", CompressConfig()), context)
        lease.release.assert_called_once()

    def test_cancelled_queue_keeps_prior_success_and_does_not_start_later_tasks(self):
        context = TaskContext()
        calls = []

        def process(task, _positions):
            calls.append(task[2])
            if task[0] == 2:
                context.cancellation.request()
                return False
            return True

        tasks = [(index, 3, Path(f"{index}.mp4")) for index in (1, 2, 3)]
        result = run_parallel(tasks, process, 1, task_context=context, detailed=True)
        self.assertEqual(
            [video.status for video in result.videos],
            [ResultStatus.SUCCESS, ResultStatus.CANCELLED, ResultStatus.CANCELLED],
        )
        self.assertEqual(calls, [Path("1.mp4"), Path("2.mp4")])
        self.assertEqual(result.status, ResultStatus.CANCELLED)

    def test_controller_rejects_invalid_operations_and_stale_or_duplicate_completion(
        self,
    ):
        controller = JobController()
        context = controller.begin(JobState.PREPARING)
        with self.assertRaises(RuntimeError):
            controller.begin(JobState.SCANNING)
        controller.transition(JobState.CONFIRMING)
        controller.transition(JobState.VALIDATING)
        controller.transition(JobState.RUNNING)
        self.assertTrue(controller.accepts(JobEvent(context.job_id, "done")))
        self.assertTrue(controller.finish())
        self.assertFalse(controller.finish())
        self.assertFalse(controller.accepts(JobEvent(context.job_id, "done")))
        controller.begin(JobState.SCANNING)
        self.assertFalse(controller.accepts(JobEvent(context.job_id, "scan_done")))

    def test_cancel_button_state_is_immediate_and_never_waits_on_reaping(self):
        controller = JobController()
        controller.begin(JobState.PREPARING)
        with patch.object(
            controller.context.cancellation,
            "cancel",
            side_effect=lambda: time.sleep(0.3),
        ):
            started = time.monotonic()
            controller.cancel(close=True)
            self.assertLess(time.monotonic() - started, 0.2)
            self.assertEqual(controller.state, JobState.CANCELLING)
            self.assertTrue(controller.close_when_finished)

    def test_thousand_jobs_have_bounded_progress_and_lossless_terminal_delivery(self):
        buffer = EventBuffer(maxsize=128, progress_limit=32)
        completed = []

        def produce():
            for index in range(1000):
                for percent in range(20):
                    event = VideoProgressEvent(
                        "progress", index, 1000, "video.mp4", percent
                    )
                    buffer.put(JobEvent("job", "video_progress", event))
                buffer.put(JobEvent("job", "terminal", index))

        producer = Thread(target=produce)
        producer.start()
        deadline = time.monotonic() + 5
        while producer.is_alive() or buffer.qsize():
            self.assertLessEqual(buffer.qsize(), 160)
            self.assertLess(time.monotonic(), deadline)
            try:
                item = buffer.get_nowait()
                if item.kind == "terminal":
                    completed.append(item.payload)
            except Empty:
                time.sleep(0.001)
        producer.join()
        self.assertEqual(completed, list(range(1000)))

    def test_diagnostic_export_contains_no_personal_source_or_text(self):
        result = BatchResult(
            "job",
            (
                VideoResult(
                    Path("/private/person/secret-title.mp4"),
                    ResultStatus.FAILED,
                    error_kind="disk_full",
                    message="private overlay text",
                ),
            ),
        )
        payload = json.dumps(diagnostic_report(result))
        for value in ("/private", "secret-title", "private overlay"):
            self.assertNotIn(value, payload)
        self.assertIn("disk_full", payload)


class OutputSubfolderTests(unittest.TestCase):
    def test_rejects_paths_reserved_names_and_control_characters(self):
        for value in (
            "../escape",
            "/tmp/escape",
            "..",
            ".",
            "a/b",
            "a\\b",
            "C:\\out",
            "CON",
            "LPT1.txt",
            "nul.png",
            "bad\nname",
            "trailing.",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_output_subfolder(value)
        self.assertEqual(normalize_output_subfolder("  中文 活動's  "), "中文 活動's")
        self.assertEqual(normalize_output_subfolder(""), "")

    def test_both_modes_and_destinations_include_name_and_snapshot_rejects_edits(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.write_bytes(b"source")
            for cls, mode in ((CompressConfig, "compress"), (ReframeConfig, "reframe")):
                for output_mode in ("source", "specified"):
                    config = cls(
                        video_files=(source,),
                        output_dir=str(source.parent / "exports"),
                        output_mode=output_mode,
                        output_subfolder="中文 場次",
                    )
                    with patch(
                        "auto_reframe_core.video_utils.get_video_info",
                        return_value=INFO,
                    ):
                        config.prepared_batch = prepare_video_batch(config, mode)
                    self.assertTrue(
                        all(
                            "中文 場次" in path.parts
                            for path in config.prepared_batch.finals
                        )
                    )
                    config.output_subfolder = "other"
                    with self.assertRaisesRegex(ValueError, "設定.*變更"):
                        validate_prepared_batch(config, mode)


class TransactionRecoveryTests(unittest.TestCase):
    def test_disk_full_before_backup_copy_keeps_old_final(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temporary:
            final = Path(temporary) / "final.mp4"
            tmp = Path(temporary) / "final.mp4.tmp"
            final.write_bytes(b"original")
            tmp.write_bytes(b"new")
            with (
                patch(
                    "auto_reframe_core.output_plans.os.link",
                    side_effect=OSError("no links"),
                ),
                patch(
                    "auto_reframe_core.output_plans.shutil.disk_usage",
                    return_value=SimpleNamespace(free=0),
                ),
            ):
                with self.assertRaises(OSError) as error:
                    promote_temp_outputs([tmp], [final])
            self.assertEqual(error.exception.errno, errno.ENOSPC)
            self.assertEqual(final.read_bytes(), b"original")
            self.assertEqual(tmp.read_bytes(), b"new")
            self.assertFalse(list(final.parent.glob(".arv-promote-*")))

    def test_crash_journal_blocks_only_affected_outputs_and_is_not_deleted(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.write_bytes(b"source")
            config = CompressConfig(
                video_files=(source,), output_dir=str(source.parent / "out")
            )
            with patch(
                "auto_reframe_core.video_utils.get_video_info", return_value=INFO
            ):
                prepared = prepare_video_batch(config, "compress")
                final = prepared.finals[0]
                journal = final.parent / ".arv-transaction-crashed.json"
                journal.parent.mkdir(parents=True, exist_ok=True)
                journal.write_text(json.dumps({"outputs": [str(final)]}))
                with self.assertRaisesRegex(ValueError, "未完成的輸出交易"):
                    prepare_video_batch(config, "compress")
                self.assertTrue(journal.exists())
                journal.write_text(
                    json.dumps({"outputs": [str(final.with_name("unrelated.mp4"))]})
                )
                prepare_video_batch(config, "compress")
                self.assertTrue(journal.exists())

    def test_only_transient_windows_sharing_errors_receive_finite_retries(self):
        from unittest.mock import Mock
        from auto_reframe_core.job_errors import replace_with_retry

        sharing = PermissionError("temporarily busy")
        sharing.winerror = 32
        source = Mock()
        source.replace.side_effect = [sharing, None]
        with patch("auto_reframe_core.job_errors.time.sleep"):
            replace_with_retry(source, Path("final"))
        self.assertEqual(source.replace.call_count, 2)
        source.replace.reset_mock()
        source.replace.side_effect = OSError(errno.ENOSPC, "full")
        with self.assertRaises(OSError):
            replace_with_retry(source, Path("final"))
        self.assertEqual(source.replace.call_count, 1)


class Phase2ConvergenceTests(unittest.TestCase):
    def test_event_buffer_preserves_log_order_coalesces_update_and_never_blocks_cancel(self):
        buffer = EventBuffer(maxsize=8, progress_limit=8)
        buffer.put(JobEvent("job1", "log", "first log"))
        buffer.put(JobEvent("job1", "video_progress", VideoProgressEvent("progress", 1, 1, "a.mp4", 20)))
        buffer.put(JobEvent("job1", "update_progress", (10, 100)))
        buffer.put(JobEvent("job1", "update_progress", (50, 100)))
        buffer.put(JobEvent("job1", "log", "final log"))
        buffer.put(JobEvent("job1", "done", "ok"))

        drained = []
        while buffer.qsize():
            drained.append(buffer.get_nowait())
        kinds = [(event.kind, event.payload) for event in drained]
        self.assertIn(("log", "first log"), kinds)
        self.assertIn(("log", "final log"), kinds)
        self.assertLess(kinds.index(("log", "final log")), kinds.index(("done", "ok")))
        update_events = [item for item in drained if item.kind == "update_progress"]
        self.assertEqual([item.payload for item in update_events], [(50, 100)])

        controller = JobController(buffer.put)
        ctx = controller.begin(JobState.PREPARING)
        controller.transition(JobState.CONFIRMING)
        controller.transition(JobState.VALIDATING)
        controller.transition(JobState.RUNNING)
        blocked_done = Thread(
            target=lambda: [ctx.emit("log", f"line-{i}") for i in range(40)],
            daemon=True,
        )
        blocked_done.start()
        deadline = time.monotonic() + 2
        while buffer.qsize() < 8 and time.monotonic() < deadline:
            time.sleep(0.005)
        controller.cancel()
        blocked_done.join(2)
        self.assertFalse(blocked_done.is_alive())
        ctx.emit("cancelled")
        drained_after = []
        while buffer.qsize():
            drained_after.append(buffer.get_nowait())
        self.assertTrue(any(e.kind == "cancelled" for e in drained_after))

    def test_collect_videos_keeps_distinct_files_when_st_ino_is_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first.mp4"
            second = root / "second.mp4"
            first.write_bytes(b"video1")
            second.write_bytes(b"video2")
            from types import SimpleNamespace

            original_stat = Path.stat

            def zero_inode_stat(path_obj, *args, **kwargs):
                real = original_stat(path_obj, *args, **kwargs)
                if path_obj.suffix == ".mp4":
                    return SimpleNamespace(st_dev=0, st_ino=0, st_mode=real.st_mode)
                return real

            with patch.object(Path, "stat", zero_inode_stat):
                videos, errors = collect_videos((first, second, first))
            self.assertEqual(videos, (first.resolve(), second.resolve()))
            self.assertFalse(errors)

    def test_load_config_bom_and_recover_wraps_busy_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"version": 1, "settings": {"workers": 3}}).encode("utf-8"))
            self.assertEqual(load_config(path), {"workers": 3})

            session = ConfigSession(path)
            with patch("auto_reframe_core.config_store.FileLock.__enter__", side_effect=OutputBusyError("locked")):
                with self.assertRaises(ConfigStoreError):
                    session.recover()

    def test_migration_cp950_watermark_rollback_and_per_mode_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / "legacy" / "config.json"
            new = root / "data" / "config.json"
            defaults = load_config(ROOT / "config.json.example")
            artwork = old.parent / "watermark" / "logo.png"
            artwork.parent.mkdir(parents=True)
            artwork.write_bytes(b"png-bytes")
            save_config(
                old,
                {
                    "targets": {"compress": [{"resolution": "720p", "vcodec": "h264"}]},
                    "watermarks": {"reframe": {"enabled": True, "file": "logo.png"}},
                },
            )
            (old.parent / "top_text.txt").write_bytes("中文測試".encode("cp950"))

            original_unlink = Path.unlink

            def fail_old_unlink(path_obj, *args, **kwargs):
                if path_obj == old:
                    raise PermissionError("read-only")
                return original_unlink(path_obj, *args, **kwargs)

            with (
                patch("auto_reframe_core.config_migration.locale.getpreferredencoding", return_value="cp950"),
                patch.object(Path, "unlink", fail_old_unlink),
            ):
                from auto_reframe_core.config_store import ConfigMigrationError

                with self.assertRaises(ConfigMigrationError):
                    migrate_config(new, [old], defaults, normalize_gui_settings)

            self.assertTrue(old.exists())
            self.assertFalse(new.exists())
            self.assertFalse((new.parent / "watermark" / "logo.png").exists())

            with patch("auto_reframe_core.config_migration.locale.getpreferredencoding", return_value="cp950"):
                migrated = migrate_config(new, [old], defaults, normalize_gui_settings)
            self.assertEqual(migrated, old)
            loaded = load_config(new)
            self.assertEqual(loaded["top_text"], "中文測試")
            self.assertEqual(loaded["targets"]["reframe"], defaults["targets"]["reframe"])
            self.assertEqual(loaded["targets"]["compress"], [{"resolution": "720p", "vcodec": "h264"}])

    def test_output_locks_and_deferred_dirs_and_cross_subfolder_journal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            data_dir = root / "user-data"
            out_dir = root / "exports"
            source = root / "source.mp4"
            source.write_bytes(b"video")
            config = CompressConfig(
                video_files=(source,),
                output_dir=str(out_dir),
                output_subfolder="場次",
                targets=[
                    {"resolution": "source", "vcodec": "h264"},
                    {"resolution": "source", "vcodec": "h265"},
                ],
            )
            with patch("auto_reframe_core.video_utils.get_video_info", return_value=INFO):
                prepared = prepare_video_batch(config, "compress")
            self.assertFalse(out_dir.exists())

            with patch("auto_reframe_core.runtime_paths.user_data_root", return_value=data_dir):
                with OutputLocks(prepared.finals):
                    self.assertTrue(list((data_dir / "locks").glob(".arv-output-*.lock")))
                    self.assertFalse(out_dir.exists())

            for final in prepared.finals:
                final.parent.mkdir(parents=True, exist_ok=True)
                final.with_name(final.name + ".tmp").write_bytes(b"data")
            tmps = [f.with_name(f.name + ".tmp") for f in prepared.finals]

            original_replace = Path.replace
            original_unlink = Path.unlink

            def fail_second(path_obj, dst):
                if path_obj == tmps[1]:
                    raise OSError("boom")
                return original_replace(path_obj, dst)

            def fail_first_rollback(path_obj, *args, **kwargs):
                if path_obj == prepared.finals[0]:
                    raise PermissionError("locked during rollback")
                return original_unlink(path_obj, *args, **kwargs)

            with (
                patch.object(Path, "replace", fail_second),
                patch.object(Path, "unlink", fail_first_rollback),
            ):
                with self.assertRaisesRegex(RuntimeError, "輸出替換失敗"):
                    promote_temp_outputs(tmps, list(prepared.finals))
            shared_root = prepared.finals[0].parent.parent
            self.assertTrue(list(shared_root.glob(".arv-transaction-*.json")))
            self.assertFalse(list(prepared.finals[0].parent.glob(".arv-transaction-*.json")))
            single_target = CompressConfig(
                video_files=(source,),
                output_dir=str(out_dir),
                output_subfolder="場次",
                targets=[{"resolution": "source", "vcodec": "h264"}],
            )
            with patch("auto_reframe_core.video_utils.get_video_info", return_value=INFO):
                with self.assertRaisesRegex(ValueError, "未完成的輸出交易"):
                    prepare_video_batch(single_target, "compress")

    def test_process_runner_resume_and_append_debug_and_sanitized_logs(self):
        from auto_reframe_core.diagnostics import RotatingLogStream, local_logger, sanitize_log_text
        from auto_reframe_core import cli

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            debug_path = root / "nested" / "ffmpeg_debug.log"
            stalled, resumed = [], []
            command = [
                sys.executable,
                "-c",
                "import time; print('out_time_us=100000', flush=True); time.sleep(.15); print('out_time_us=1000000', flush=True)",
            ]
            for _ in range(2):
                code, _ = ProcessRunner(TaskContext()).ffmpeg(
                    command,
                    {"duration": 1},
                    status=stalled.append,
                    on_resume=resumed.append,
                    debug_path=debug_path,
                    stall_after=0.04,
                )
                self.assertEqual(code, 0)
            self.assertTrue(any("暫未收到進度" in item for item in stalled))
            self.assertFalse(any("已恢復處理進度" in item for item in stalled))
            self.assertIn("已恢復處理進度", resumed)
            self.assertEqual(debug_path.read_text(encoding="utf-8").count("--- FFmpeg run"), 2)

            masked = sanitize_log_text(
                r"err '/Users/alice/Movies/secret clip.mp4' and C:\Users\Alice\out.mp4 and \\srv\share\x.mp4 9:16 https://github.com/a/b"
            )
            self.assertNotIn("alice", masked.lower())
            self.assertNotIn("secret", masked.lower())
            self.assertIn("9:16", masked)
            self.assertIn("https://github.com/a/b", masked)

            log_dir = root / "isolated-logs"
            ctx = TaskContext(log_dir=log_dir)
            ctx.emit("log", "/private/secret/video.mp4 failed")
            for handler in local_logger(log_dir=log_dir).handlers:
                handler.flush()
            jobs_log = (log_dir / "jobs.log").read_text(encoding="utf-8")
            self.assertNotIn("/private/secret", jobs_log)
            self.assertIn("<path>", jobs_log)

            app_log = root / "app.log"
            stream = RotatingLogStream(app_log, max_bytes=40, backup_count=2)
            stream.write("A" * 30 + "\n")
            stream.write("B" * 30 + "\n")
            self.assertTrue(app_log.with_name("app.log.1").exists())

            report_path = root / "smoke-report.json"
            with (
                patch("auto_reframe_core.runtime_paths.is_frozen", return_value=True),
                patch("auto_reframe_core.runtime_paths.logs_root", return_value=log_dir),
                patch("auto_reframe_core.desktop_smoke.run_desktop_smoke", return_value=0),
            ):
                self.assertEqual(cli.main(["--desktop-smoke", str(report_path)]), 0)
            self.assertFalse(report_path.with_suffix(".threads.log").exists())
            self.assertFalse((log_dir / "application.log").exists())

    def test_event_buffer_preserves_chronological_order_across_interleaved_states(self):
        cases = [
            ("queued-started-progress", [("queued", 0), ("started", 0), ("progress", 45)]),
            ("progress-retry-progress", [("progress", 50), ("retry", 0), ("progress", 15)]),
            ("progress-stalled-resumed-progress", [("progress", 30), ("stalled", 30), ("resumed", 30), ("progress", 60)]),
            ("progress-committing-progress", [("progress", 95), ("committing", 100), ("progress", 10)]),
        ]
        for label, sequence in cases:
            with self.subTest(label=label):
                buffer = EventBuffer(maxsize=32, progress_limit=32)
                for kind, pct in sequence:
                    buffer.put(
                        JobEvent(
                            "job1",
                            "video_progress",
                            VideoProgressEvent(kind, 1, 1, "a.mp4", pct),
                        )
                    )
                drained = []
                while buffer.qsize():
                    item = buffer.get_nowait().payload
                    drained.append((item.kind, item.progress))
                if label == "queued-started-progress":
                    self.assertEqual(drained, [("started", 0), ("progress", 45)])
                elif label == "progress-retry-progress":
                    self.assertEqual(drained, [("retry", 0), ("progress", 15)])
                elif label == "progress-stalled-resumed-progress":
                    self.assertEqual(drained, [("stalled", 30), ("resumed", 30), ("progress", 60)])
                else:
                    self.assertEqual(drained, [("committing", 100), ("progress", 10)])

    def test_migration_wraps_lock_permission_and_stat_errors_and_nearest_dir_rejects_broken_symlink(self):
        from auto_reframe_core.config_store import ConfigMigrationError
        from auto_reframe_core.output_plans import _nearest_existing_dir

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / "legacy" / "config.json"
            new = root / "data" / "config.json"
            defaults = load_config(ROOT / "config.json.example")
            save_config(old, {"workers": 2})

            with patch("auto_reframe_core.config_migration.FileLock.__enter__", side_effect=PermissionError("read-only dir")):
                with self.assertRaises(ConfigMigrationError) as ctx:
                    migrate_config(new, [old], defaults, normalize_gui_settings)
                self.assertEqual(ctx.exception.source_path, old)

            original_exists = Path.exists

            def fail_old_exists(path_obj):
                if path_obj == old:
                    raise PermissionError("unreadable")
                return original_exists(path_obj)

            with patch.object(Path, "exists", fail_old_exists):
                with self.assertRaises(ConfigMigrationError) as ctx:
                    migrate_config(new, [old], defaults, normalize_gui_settings)
                self.assertEqual(ctx.exception.source_path, old)

            broken = root / "broken-link"
            try:
                broken.symlink_to(root / "does-not-exist")
            except OSError:
                self.skipTest("Symlinks unavailable")
            with self.assertRaisesRegex(ValueError, "不是資料夾"):
                _nearest_existing_dir(broken / "sub")

    def test_diagnostics_data_root_fullwidth_sanitization_writelines_and_zero_backup_rotation(self):
        from auto_reframe_core.diagnostics import (
            RotatingLogStream,
            _rotate_log_files,
            local_logger,
            sanitize_log_text,
        )

        sanitized = sanitize_log_text("輸出（/Users/alice/Movies/out.mp4）完成")
        self.assertEqual(sanitized, "輸出（<path>）完成")

        with tempfile.TemporaryDirectory() as temporary:
            data_root = Path(temporary) / "data"
            logger = local_logger(data_root=data_root)
            logger.info("isolated test")
            for handler in logger.handlers:
                handler.flush()
            self.assertTrue((data_root / "logs" / "jobs.log").is_file())

            app_log = Path(temporary) / "app.log"
            stream = RotatingLogStream(app_log, max_bytes=1024, backup_count=1)
            stream.writelines(["line1\n", "line2\n"])
            self.assertEqual(app_log.read_text(encoding="utf-8"), "line1\nline2\n")
            _rotate_log_files(app_log, 0)
            self.assertFalse(app_log.exists())


if __name__ == "__main__":
    unittest.main()
