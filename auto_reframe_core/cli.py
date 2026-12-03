# -*- coding: utf-8 -*-
"""Unified command-line entry for GUI, Reframe, and Compress modes."""

import argparse
import sys
from collections.abc import Sequence

from auto_reframe_core.version import __version__


MODES = ("gui", "reframe", "compress")


def configure_utf8_stdio() -> None:
    """Keep localized CLI output writable on Windows and redirected streams."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m auto_reframe_core",
        description="Auto Reframe Videos 統一入口",
    )
    parser.add_argument(
        "mode",
        choices=MODES,
        default="gui",
        nargs="?",
        help="執行模式；省略時啟動 GUI（預設：gui）",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument("--desktop-smoke", metavar="REPORT", help=argparse.SUPPRESS)
    parser.add_argument("--input-dir", default="input")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--output-subfolder", default="", help="輸出位置下的單一子資料夾名稱（選填）")
    return parser


def _attach_frozen_log_streams(logs_root) -> None:
    # Windowed PyInstaller builds have no standard streams.
    if sys.stdout is None or sys.stderr is None:
        from auto_reframe_core.diagnostics import RotatingLogStream

        log_stream = RotatingLogStream(logs_root() / "application.log")
        if sys.stdout is None:
            sys.stdout = log_stream
        if sys.stderr is None:
            sys.stderr = log_stream


def main(argv: Sequence[str] | None = None) -> int:
    from auto_reframe_core.runtime_paths import is_frozen, logs_root
    if is_frozen() and sys.platform == "win32":
        import ctypes
        # Child FFmpeg processes inherit this mode; loader failures must
        # return errors instead of blocking unattended jobs in OS dialogs.
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if is_frozen() and not any(
        arg == "--desktop-smoke" or arg.startswith("--desktop-smoke=")
        for arg in raw_argv
    ):
        _attach_frozen_log_streams(logs_root)
    configure_utf8_stdio()
    args = build_parser().parse_args(argv)

    if args.desktop_smoke:
        from auto_reframe_core.desktop_smoke import run_desktop_smoke
        import io
        import faulthandler
        from contextlib import redirect_stdout, redirect_stderr
        transcript = io.StringIO()
        from pathlib import Path
        thread_report = Path(args.desktop_smoke).with_suffix(".threads.log")
        thread_log = thread_report.open("w", encoding="utf-8")
        faulthandler.dump_traceback_later(45, repeat=True, file=thread_log)
        smoke_status = 1
        try:
            with redirect_stdout(transcript), redirect_stderr(transcript):
                smoke_status = run_desktop_smoke(args.desktop_smoke)
                return smoke_status
        except Exception:
            import json
            import traceback
            Path(args.desktop_smoke).write_text(json.dumps(
                {"status": "failed", "error": traceback.format_exc(), "transcript": transcript.getvalue()[-40000:]},
                ensure_ascii=False, indent=2), encoding="utf-8")
            return 1
        finally:
            faulthandler.cancel_dump_traceback_later()
            thread_log.close()
            if smoke_status == 0:
                try:
                    thread_report.unlink(missing_ok=True)
                except OSError:
                    pass

    if is_frozen():
        _attach_frozen_log_streams(logs_root)
        from auto_reframe_core.platform_profile import register_installer_mutex
        register_installer_mutex()
    if args.mode == "gui":
        from auto_reframe_core.gui import main as run
    elif args.mode == "reframe":
        from auto_reframe_core.reframe import main as run
    else:
        from auto_reframe_core.compress import main as run

    if args.mode == "gui":
        result = run()
    elif args.output_subfolder:
        result = run(args.input_dir, args.output_dir, output_subfolder=args.output_subfolder)
    else:
        result = run(args.input_dir, args.output_dir)
    return result if isinstance(result, int) else 0
