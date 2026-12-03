"""Background preparation must keep Tk calls and user decisions on the UI thread."""

from pathlib import Path
import queue
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from auto_reframe_core.gui import AutoReframeGUI, OUTPUT_CONFLICT_CANCEL, OUTPUT_CONFLICT_DELETE


class MainThreadVariable:
    def __init__(self, value):
        self.value = value
        self.thread = threading.get_ident()

    def get(self):
        if threading.get_ident() != self.thread:
            raise AssertionError('Tk variable read from background thread')
        return self.value

    def set(self, value):
        if threading.get_ident() != self.thread:
            raise AssertionError('Tk variable written from background thread')
        self.value = value


class GUIBackgroundTests(unittest.TestCase):
    def setUp(self):
        self.app = AutoReframeGUI.__new__(AutoReframeGUI)
        self.app.root = SimpleNamespace(after=Mock(), after_cancel=Mock())
        self.app.event_queue = queue.Queue()
        self.app.running = self.app.scan_busy = self.app.preflight_busy = False
        self.app.update_busy = False
        self.app.installing_update = False
        self.app.video_files = (Path('existing.mp4'),)
        self.app.recursive_var = MainThreadVariable(True)
        self.app.status_var = MainThreadVariable('ready')
        self.app.skip_existing_var = MainThreadVariable(True)
        self.app.start_button = Mock()
        self.app.save_button = Mock()
        self.app.restore_button = Mock()
        self.app._refresh_files = Mock()
        self.app._append_log = Mock()
        self.app._reset_video_progress = Mock()
        self.app.notebook = Mock()
        self.app.activity_tab = object()
        self.app._run_worker = Mock()
        self.app.last_request = None
        self.app._ensure_controller()
        self.app.check_update_button = Mock()
        self.app.install_update_button = Mock()
        self.app.update_status_var = MainThreadVariable('ready')
        self.app._set_release_notes = Mock()
        self.dialogs = patch('auto_reframe_core.gui_job_view.messagebox').start()
        patch('auto_reframe_core.gui_update_view.messagebox', self.dialogs).start()
        self.addCleanup(patch.stopall)

    def join_worker(self, worker):
        worker.join(5)
        self.assertFalse(worker.is_alive(), 'background worker did not finish')

    def test_scan_returns_before_io_and_only_applies_result_on_main_thread(self):
        entered, release = threading.Event(), threading.Event()
        thread_ids = []

        def scan(items, existing, recursive, *, task_context=None):
            thread_ids.append(threading.get_ident())
            self.assertEqual(items, ('new.mp4',))
            self.assertEqual(existing, (Path('existing.mp4'),))
            self.assertTrue(recursive)
            entered.set()
            if not release.wait(5):
                raise AssertionError('scan was never released')
            return existing + (Path('new.mp4'),), []

        with patch('auto_reframe_core.video_list.collect_videos', side_effect=scan):
            try:
                self.app._add_items(('new.mp4',))
                self.assertTrue(entered.wait(2))
                self.assertTrue(self.app.scan_busy)
                self.assertEqual(self.app.video_files, (Path('existing.mp4'),))
                self.app._clear_videos()
                self.assertEqual(self.app.video_files, (Path('existing.mp4'),))
                self.app._refresh_files.assert_not_called()
            finally:
                release.set()
                self.join_worker(self.app.scan_worker)
            self.app._drain_events()
        self.assertFalse(self.app.scan_busy)
        self.assertEqual(self.app.video_files, (Path('existing.mp4'), Path('new.mp4')))
        self.assertNotEqual(thread_ids, [threading.get_ident()])
        self.app._refresh_files.assert_called_once()
        self.app.start_button.configure.assert_called_with(state='normal')

    def test_scan_failure_retains_selection_and_restores_controls(self):
        with patch('auto_reframe_core.video_list.collect_videos', side_effect=OSError('unreadable')):
            self.app._add_items(('new.mp4',))
            self.join_worker(self.app.scan_worker)
        self.dialogs.showerror.assert_not_called()
        self.app._drain_events()
        self.assertFalse(self.app.scan_busy)
        self.assertEqual(self.app.video_files, (Path('existing.mp4'),))
        self.dialogs.showerror.assert_called_once()
        self.app.start_button.configure.assert_called_with(state='normal')

    def test_preflight_returns_before_probe_and_confirmation_can_cancel(self):
        entered, release = threading.Event(), threading.Event()
        config = SimpleNamespace(skip_existing=True, prepared_batch=None)
        self.app._build_config = Mock(return_value=('compress', config))
        final = Mock()
        final.exists.return_value = True
        prepared = SimpleNamespace(finals=(final,))
        thread_ids = []

        def prepare(*_args, **_kwargs):
            thread_ids.append(threading.get_ident())
            entered.set()
            if not release.wait(5):
                raise AssertionError('preflight was never released')
            return prepared

        with patch('auto_reframe_core.output_plans.prepare_video_batch', side_effect=prepare), patch(
            'auto_reframe_core.gui.OutputConflictDialog.ask', return_value=OUTPUT_CONFLICT_CANCEL
        ) as ask:
            try:
                self.app.start_job()
                self.assertTrue(entered.wait(2))
                self.assertTrue(self.app.running)
                self.assertTrue(self.app.preflight_busy)
                ask.assert_not_called()
                self.app.start_job()
                self.app._build_config.assert_called_once()
            finally:
                release.set()
                self.join_worker(self.app.worker)
            ask.assert_not_called()
            self.app._drain_events()
            ask.assert_called_once()
        self.assertIs(config.prepared_batch, prepared)
        self.assertFalse(self.app.running)
        self.assertFalse(self.app.preflight_busy)
        self.app._run_worker.assert_not_called()
        self.assertNotEqual(thread_ids, [threading.get_ident()])

    def test_changed_source_after_confirmation_never_deletes_or_starts_encoding(self):
        self.app.running = self.app.preflight_busy = True
        from auto_reframe_core.job_controller import JobState
        self.app.job_controller.begin(JobState.PREPARING)
        final = Path('existing-output.mp4')
        config = SimpleNamespace(skip_existing=True, prepared_batch=SimpleNamespace(finals=(final,)))
        from auto_reframe_core.job_models import JobRequest
        self.app.last_request = JobRequest('compress', config)
        with patch('auto_reframe_core.batch_runner.OutputLocks'), patch('auto_reframe_core.gui.OutputConflictDialog.ask', return_value=OUTPUT_CONFLICT_DELETE), patch(
            'auto_reframe_core.gui_job_view.build_job_confirmation_message', return_value='confirm'
        ), patch('auto_reframe_core.gui_job_view.JobConfirmationDialog.ask', return_value=True), patch(
            'auto_reframe_core.output_plans.validate_prepared_batch', side_effect=ValueError('source changed')
        ), patch(
            'auto_reframe_core.output_plans.delete_planned_conflicts'
        ) as delete:
            self.app._finish_preflight(('compress', config, (final,)))
            self.join_worker(self.app.worker)
            delete.assert_not_called()
            self.app._run_worker.assert_not_called()
            self.app._drain_events()
        self.assertFalse(self.app.running)
        self.assertFalse(self.app.preflight_busy)
        self.dialogs.showerror.assert_called_once()
        self.app._run_worker.assert_not_called()

    def test_confirmation_failure_restores_controls_and_keeps_queue_dispatch_alive(self):
        self.app.running = self.app.preflight_busy = True
        config = SimpleNamespace(skip_existing=True)
        self.app.event_queue.put(('preflight_done', ('compress', config, ())))
        with patch('auto_reframe_core.gui_job_view.build_job_confirmation_message', side_effect=OSError('unavailable')):
            self.app._drain_events()
        self.assertFalse(self.app.running)
        self.assertFalse(self.app.preflight_busy)
        self.app.start_button.configure.assert_called_with(state='normal')
        self.app.root.after.assert_called_once()
        self.dialogs.showerror.assert_called_once()

    def test_prepared_confirmation_uses_cached_destinations_without_filesystem_io(self):
        from auto_reframe_core.compress import CompressConfig
        from auto_reframe_core.gui import build_job_confirmation_message
        config = CompressConfig(video_files=(Path('source.mp4'),))
        config.prepared_batch = SimpleNamespace(destinations=(Path('cached-output'),))
        with patch('auto_reframe_core.gui_dialogs.output_root_for', side_effect=AssertionError('UI filesystem access')):
            message = build_job_confirmation_message('compress', config)
        self.assertIn('cached-output', message)

    def test_validated_delete_runs_off_main_thread_and_encoding_waits_for_dispatch(self):
        self.app.running = self.app.preflight_busy = True
        from auto_reframe_core.job_controller import JobState
        self.app.job_controller.begin(JobState.PREPARING)
        final = Path('existing-output.mp4')
        config = SimpleNamespace(skip_existing=False, prepared_batch=SimpleNamespace(finals=(final,)))
        from auto_reframe_core.job_models import JobRequest
        self.app.last_request = JobRequest('compress', config)
        actions = []
        self.app.job_controller.transition(JobState.CONFIRMING)
        self.app.job_controller.transition(JobState.VALIDATING)
        with patch('auto_reframe_core.batch_runner.OutputLocks'), patch('auto_reframe_core.output_plans.check_batch_space'), patch('auto_reframe_core.output_plans.validate_prepared_batch', side_effect=lambda *_, **__: actions.append(
            ('validate', threading.get_ident())
        )), patch('auto_reframe_core.output_plans.delete_planned_conflicts', side_effect=lambda *_: actions.append(
            ('delete', threading.get_ident())
        )):
            worker = threading.Thread(target=self.app._validate_job,
                                      args=('compress', config, OUTPUT_CONFLICT_DELETE, (final,)))
            worker.start()
            self.join_worker(worker)
        self.assertEqual([action[0] for action in actions], ['validate', 'delete'])
        self.assertTrue(all(action[1] != threading.get_ident() for action in actions))
        self.app._run_worker.assert_not_called()
        self.app._drain_events()
        self.join_worker(self.app.worker)
        self.app._run_worker.assert_called_once_with('compress', config)
        self.assertTrue(self.app.running)
        self.assertFalse(self.app.preflight_busy)

    def test_update_check_and_install_wait_for_scan_and_preflight(self):
        for phase in ('scan_busy', 'running'):
            with self.subTest(phase=phase):
                setattr(self.app, phase, True)
                with patch('auto_reframe_core.gui.threading.Thread') as thread:
                    self.app.check_for_updates()
                    thread.assert_not_called()
                setattr(self.app, phase, False)
        self.app.scan_busy = True
        with patch('auto_reframe_core.gui_update_view.is_frozen') as frozen:
            self.app.install_update()
            frozen.assert_not_called()

    def test_update_check_completion_and_error_restore_idle_controls(self):
        info = SimpleNamespace(available=False, immutable=True, current_version='1.0.0',
                               latest_version='1.0.0', notes='')
        self.app.update_busy = True
        self.app._finish_update_check(info)
        self.assertFalse(self.app.update_busy)
        self.app.start_button.configure.assert_called_with(state='normal')
        self.app.update_busy = True
        self.app.scan_busy = True
        self.app._finish_update_check_error('offline')
        self.assertFalse(self.app.update_busy)
        self.app.start_button.configure.assert_called_with(state='disabled')
        self.app.check_update_button.configure.assert_called_with(state='disabled')
        self.app.scan_busy = False
        self.app._finish_update_check_error('offline')
        self.app.start_button.configure.assert_called_with(state='normal')
        self.app.check_update_button.configure.assert_called_with(state='normal')

    def test_finish_update_check_keeps_update_buttons_disabled_when_busy(self):
        available_info = SimpleNamespace(
            available=True, immutable=True, current_version='1.0.0',
            latest_version='2.0.0', notes='release'
        )
        for busy_attr in ('scan_busy', 'running'):
            with self.subTest(busy_attr=busy_attr):
                setattr(self.app, busy_attr, True)
                self.app.update_busy = True
                with (
                    patch('auto_reframe_core.gui_job_view.can_self_update', return_value=(True, '')),
                    patch('auto_reframe_core.gui_job_view.is_frozen', return_value=False),
                ):
                    self.app._finish_update_check(available_info)
                self.app.check_update_button.configure.assert_called_with(state='disabled')
                self.app.install_update_button.configure.assert_called_with(state='disabled')
                self.app.update_busy = True
                self.app._finish_update_check_error('offline')
                self.app.check_update_button.configure.assert_called_with(state='disabled')
                self.app.install_update_button.configure.assert_called_with(state='disabled')
                setattr(self.app, busy_attr, False)

    def test_installing_update_blocks_actions_and_staged_error_cleans_work_dir(self):
        import tempfile

        self.app.installing_update = True
        self.assertTrue(self.app._busy_for_file_selection())
        with (
            patch('auto_reframe_core.gui_job_view.threading.Thread') as thread_cls,
            patch('auto_reframe_core.gui_settings_view.deepcopy') as deep_copy,
            patch('auto_reframe_core.gui_update_view.is_frozen') as frozen_fn,
            patch('auto_reframe_core.gui_preview_view.tk') as preview_tk,
        ):
            self.app.start_job()
            self.app.save_settings()
            self.app.restore_default_settings()
            self.app.open_preview()
            self.app.check_for_updates()
            self.app.install_update()
            thread_cls.assert_not_called()
            deep_copy.assert_not_called()
            frozen_fn.assert_not_called()
            preview_tk.Toplevel.assert_not_called()
        self.app.installing_update = False

        from auto_reframe_core.updater import UpdateError

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary) / 'staged-work'
            work_dir.mkdir()
            staged = SimpleNamespace(work_dir=work_dir)
            self.app.update_busy = True
            with patch('auto_reframe_core.gui_update_view.launch_installer', side_effect=UpdateError('cannot launch')):
                self.app._finish_update_staged(staged)
            self.assertFalse(work_dir.exists())
            self.assertFalse(self.app.update_busy)
            self.assertFalse(self.app.installing_update)

    def test_drain_events_reschedules_after_handler_exception(self):
        self.app.event_queue.put(('log', 'line'))
        self.app._append_log.side_effect = RuntimeError('ui boom')
        with self.assertRaises(RuntimeError):
            self.app._drain_events()
        self.app.root.after.assert_called_once()

    def test_file_selection_blocked_when_busy_and_cancelling_after_dialog_stops(self):
        self.app.running = True
        with patch('auto_reframe_core.gui_files_view.filedialog') as fd:
            self.app._add_videos()
            self.app._add_folder()
            fd.askopenfilenames.assert_not_called()
            fd.askdirectory.assert_not_called()

        self.app.running = True
        self.app.preflight_busy = True
        from auto_reframe_core.job_controller import JobState

        self.app.job_controller.begin(JobState.PREPARING)
        config = SimpleNamespace(skip_existing=True)

        def cancel_during_dialog(*_args, **_kwargs):
            self.app.job_controller.cancel()
            return OUTPUT_CONFLICT_DELETE

        with (
            patch('auto_reframe_core.gui_job_view.OutputConflictDialog.ask', side_effect=cancel_during_dialog),
            patch('auto_reframe_core.gui_job_view.JobConfirmationDialog.ask') as confirm_ask,
            patch('auto_reframe_core.gui_job_view.threading.Thread') as thread_cls,
        ):
            self.app._confirm_prepared_job(('compress', config, (Path('a.mp4'),)))
        confirm_ask.assert_not_called()
        thread_cls.assert_not_called()
        self.assertFalse(self.app.running)
        self.assertIn('已取消', self.app.status_var.get())

    def test_cancelled_retry_preserves_last_result_and_restores_update_buttons(self):
        from auto_reframe_core.job_models import BatchResult, JobRequest, ResultStatus, VideoResult

        prev_request = JobRequest('compress', SimpleNamespace(skip_existing=True), job_id='prev')
        self.app.last_result = BatchResult('prev', (VideoResult(Path('a.mp4'), ResultStatus.FAILED),))
        self.app.last_request = prev_request
        self.app.result_actions = Mock()
        self.app.update_info = SimpleNamespace(available=True)
        self.app._build_config = Mock(return_value=('compress', SimpleNamespace(skip_existing=True)))

        with (
            patch('auto_reframe_core.gui_job_view.threading.Thread'),
            patch('auto_reframe_core.gui_job_view.can_self_update', return_value=(True, '')),
            patch('auto_reframe_core.gui_job_view.is_frozen', return_value=False),
        ):
            self.app.start_job()
            self.app.check_update_button.configure.assert_called_with(state='disabled')
            self.app.install_update_button.configure.assert_called_with(state='disabled')
            self.app._cancel_preflight()
            self.assertIsNotNone(self.app.last_result)
            self.assertIs(self.app.last_request, prev_request)
            self.assertEqual(self.app.last_request.job_id, 'prev')
            self.app.result_actions.grid_remove.assert_not_called()
            self.app.check_update_button.configure.assert_called_with(state='normal')
            self.app.install_update_button.configure.assert_called_with(state='normal')

    def test_failed_status_distinguished_from_partial_and_update_staged_completes_controller(self):
        from auto_reframe_core.job_models import BatchResult, ResultStatus, VideoResult

        self.app._show_result_actions = Mock()
        failed_result = BatchResult('job1', (VideoResult(Path('a.mp4'), ResultStatus.FAILED),))
        self.app._finish_success(failed_result)
        self.assertTrue(self.app.status_var.get().startswith('失敗：'))

        partial_result = BatchResult(
            'job2',
            (
                VideoResult(Path('a.mp4'), ResultStatus.SUCCESS),
                VideoResult(Path('b.mp4'), ResultStatus.FAILED),
            ),
        )
        self.app._finish_success(partial_result)
        self.assertTrue(self.app.status_var.get().startswith('部分失敗：'))

        from auto_reframe_core.job_controller import JobState

        self.app.job_controller.begin(JobState.UPDATING)
        self.app.update_busy = True
        self.app.update_error_path = Path('custom-error.log')
        self.app.root = SimpleNamespace(after=Mock(), destroy=Mock())
        with (
            patch('auto_reframe_core.gui_update_view.launch_installer') as launch,
        ):
            self.app._finish_update_staged(SimpleNamespace())
        self.assertFalse(self.app.job_controller.busy)
        self.assertFalse(self.app.update_busy)
        self.assertEqual(launch.call_args.kwargs['error_log_path'], Path('custom-error.log'))

    def test_install_shortcuts_does_not_bind_bare_escape_on_root(self):
        from auto_reframe_core.gui_style import install_shortcuts

        app = SimpleNamespace(
            root=Mock(),
            files_tree=Mock(),
            _add_videos=Mock(),
            save_settings=Mock(),
            start_job=Mock(),
            open_preview=Mock(),
            _remove_videos=Mock(),
            stop_job=Mock(),
        )
        install_shortcuts(app)
        bound_sequences = [call.args[0] for call in app.root.bind.call_args_list]
        self.assertNotIn('<Escape>', bound_sequences)

    def test_preview_sync_validation_cancellation_and_close_cleanup(self):
        from auto_reframe_core.job_models import JobEvent

        self.app.preview_window = SimpleNamespace(winfo_exists=lambda: True, destroy=Mock())
        self.app.preview_target_combo = Mock()
        self.app.preview_target = MainThreadVariable('2')
        self.app.preview_seconds = MainThreadVariable('0')
        self.app.preview_status = MainThreadVariable('')
        self.app.preview_label = Mock()
        self.app.preview_image = object()
        self.app.preview_after = 'after-id'
        self.app.preview_service = Mock()
        self.app.preview_service.request.return_value = 'req-1'
        self.app.files_tree = SimpleNamespace(selection=lambda: ())
        self.app.targets = {
            'reframe': [
                {'ratio': (4, 5), 'resolution': 'source', 'vcodec': 'h264'},
                {'ratio': (1, 1), 'resolution': '720p', 'vcodec': 'h265'},
            ],
            'compress': [{'resolution': '1080p', 'vcodec': 'h264'}],
        }
        current_mode = ['compress']
        self.app._mode_key = lambda: current_mode[0]
        self.app._sync_preview_targets(schedule=False)
        self.assertEqual(self.app.preview_target.get(), '1')
        self.app.preview_target_combo.configure.assert_called_with(values=['1'], state='readonly')

        self.app.targets['compress'] = []
        self.app._sync_preview_targets(schedule=False)
        self.assertEqual(self.app.preview_target.get(), '')
        self.app.preview_target_combo.configure.assert_called_with(values=[], state='disabled')

        self.app._build_config = Mock(side_effect=ValueError('請至少加入一個輸出目標'))
        self.app.preview_id = 'stale-req'
        self.app._request_preview()
        self.app.preview_service.cancel.assert_called_once()
        self.assertIsNone(self.app.preview_id)
        self.assertEqual(self.app.preview_status.get(), '請至少加入一個輸出目標')

        self.app._receive_preview(JobEvent('stale-req', 'preview_ready', (b'', (100, 100))))
        self.assertEqual(self.app.preview_status.get(), '請至少加入一個輸出目標')

        self.app.root.after_cancel = Mock(side_effect=RuntimeError('already cancelled'))
        self.app._close_preview()
        self.app.preview_service.cancel.assert_called_with(close=True)
        self.assertIsNone(self.app.preview_image)
        self.assertIsNone(self.app.preview_window)

    def test_scrollable_tab_wheel_ignores_unmapped_and_unknown_widgets(self):
        from auto_reframe_core.gui_style import ScrollableTab

        tab = ScrollableTab.__new__(ScrollableTab)
        tab.winfo_ismapped = lambda: False
        self.assertIsNone(tab._wheel(SimpleNamespace(widget='.unknown')))
        tab.winfo_ismapped = lambda: True
        tab.nametowidget = Mock(side_effect=KeyError('bad'))
        self.assertIsNone(tab._wheel(SimpleNamespace(widget='.unknown')))

    def test_gui_startup_config_migration_recovery_and_startup_aborted(self):
        import tempfile
        from auto_reframe_core import gui
        from auto_reframe_core.config_store import ConfigMigrationError

        with tempfile.TemporaryDirectory() as temporary:
            data_root = Path(temporary) / 'data'
            legacy_cfg = Path(temporary) / 'legacy.json'
            legacy_cfg.write_text('{}', encoding='utf-8')
            fake_root = SimpleNamespace(
                title=Mock(),
                winfo_screenwidth=lambda: 1280,
                winfo_screenheight=lambda: 800,
                geometry=Mock(),
                minsize=Mock(),
                protocol=Mock(),
                destroy=Mock(),
            )
            fake_tk = SimpleNamespace(StringVar=lambda value='': MainThreadVariable(value))
            migration_box = SimpleNamespace(askyesnocancel=Mock(return_value=False), showerror=Mock())
            with (
                patch.object(gui, 'tk', fake_tk),
                patch.object(gui, 'messagebox', migration_box),
                patch.object(gui, 'require_tkinter'),
                patch.object(gui, 'build_cjk_editor_font', return_value=None),
                patch.object(gui, 'open_directory', side_effect=OSError('no opener')) as opener,
                patch.object(
                    gui,
                    'load_effective_settings',
                    side_effect=ConfigMigrationError('migration failed', source_path=legacy_cfg),
                ),
            ):
                with self.assertRaises(gui.StartupAborted):
                    gui.AutoReframeGUI(fake_root, data_root=data_root)
                opener.assert_called_once_with(legacy_cfg)

            main_box = SimpleNamespace(showerror=Mock())
            with (
                patch.object(gui, 'require_tkinter'),
                patch.object(gui, 'messagebox', main_box),
                patch('auto_reframe_core.gui_style.create_gui_root', return_value=fake_root),
                patch.object(gui, 'AutoReframeGUI', side_effect=gui.StartupAborted('aborted')),
            ):
                gui.main()
                main_box.showerror.assert_not_called()
                fake_root.destroy.assert_called_once()


if __name__ == '__main__':
    unittest.main()
