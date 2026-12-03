"""Rotating local diagnostics and deliberately data-minimal export reports."""

import hashlib
import json
import logging
from pathlib import Path
import platform
import re
import sys
import threading

from auto_reframe_core.job_errors import replace_with_retry
from auto_reframe_core.version import __version__


_LOGGER_LOCK = threading.Lock()
_SANITIZE_RE = re.compile(
    r"(https?://\S+)"
    r"|'(?:\\\\[^\r\n'<>|*?]+|[A-Za-z]:[\\/][^\r\n'<>|*?]*|(?:/[^/\r\n'<>|*?]+){2,}/?)'"
    r'|"(?:\\\\[^\r\n"<>|*?]+|[A-Za-z]:[\\/][^\r\n"<>|*?]*|(?:/[^/\r\n"<>|*?]+){2,}/?)"'
    r"|(\\\\[^\s\"'<>|*?（）「」『』【】、，。；：]+)"
    r"|((?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'<>|*?（）「」『』【】、，。；：]*)"
    r"|((?<![A-Za-z0-9_.:/])(?:/[^/\s\"'<>|*?,;\]\)\r\n（）「」『』【】、，。；：]+){2,}/?)"
)


def sanitize_log_text(text: str) -> str:
    """Mask local POSIX/Windows filesystem paths while keeping URLs and ratios intact."""

    def replace(match):
        if match.group(1) is not None:
            return match.group(1)
        token = match.group(0)
        if token.startswith("'") and token.endswith("'"):
            return "'<path>'"
        if token.startswith('"') and token.endswith('"'):
            return '"<path>"'
        return "<path>"

    return _SANITIZE_RE.sub(replace, str(text))


def _rotate_log_files(path: Path, backup_count: int) -> None:
    if backup_count <= 0:
        path.unlink(missing_ok=True)
        return
    for index in range(backup_count, 0, -1):
        source = path if index == 1 else path.with_name(f"{path.name}.{index - 1}")
        destination = path.with_name(f"{path.name}.{index}")
        if source.exists():
            if destination.exists():
                destination.unlink(missing_ok=True)
            replace_with_retry(source, destination)


def _append_rotating_log(
    path: Path,
    text: str,
    *,
    max_bytes: int = 1024 * 1024,
    backup_count: int = 3,
) -> None:
    from auto_reframe_core.output_locks import FileLock, OutputBusyError

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = text.encode("utf-8", errors="replace")
    lock_path = path.with_name(path.name + ".lock")
    try:
        with FileLock(lock_path, timeout=2):
            if path.exists() and path.stat().st_size + len(payload) > max_bytes:
                _rotate_log_files(path, backup_count)
            with path.open("ab") as stream:
                stream.write(payload)
    except OutputBusyError:
        with path.open("ab") as stream:
            stream.write(payload)


class SafeRotatingFileHandler(logging.Handler):
    """Multi-instance safe rotating log handler that releases file handles after each write."""

    def __init__(self, filename, *, maxBytes=1024 * 1024, backupCount=3):
        super().__init__()
        self.baseFilename = str(Path(filename).resolve())
        self.maxBytes = maxBytes
        self.backupCount = backupCount

    def emit(self, record):
        try:
            message = self.format(record) + "\n"
            _append_rotating_log(
                Path(self.baseFilename),
                message,
                max_bytes=self.maxBytes,
                backup_count=self.backupCount,
            )
        except Exception:
            self.handleError(record)


class RotatingLogStream:
    """Bounded rotating text stream for windowed frozen stdout/stderr."""

    encoding = "utf-8"
    errors = "replace"

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = 1024 * 1024,
        backup_count: int = 3,
    ):
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self._lock = threading.Lock()
        self._closed = False

    def write(self, data: str) -> int:
        if self._closed or not data:
            return 0
        text = str(data)
        with self._lock:
            try:
                _append_rotating_log(
                    self.path,
                    text,
                    max_bytes=self.max_bytes,
                    backup_count=self.backup_count,
                )
            except OSError:
                pass
        return len(text)

    def flush(self) -> None:
        pass

    def writelines(self, lines) -> None:
        self.write("".join(str(line) for line in lines))

    def isatty(self) -> bool:
        return False

    def close(self) -> None:
        self._closed = True

    def reconfigure(self, **_kwargs) -> None:
        pass


def local_logger(*, data_root=None, log_dir=None):
    from auto_reframe_core.runtime_paths import logs_root

    if data_root is not None:
        target_dir = Path(data_root) / "logs"
    elif log_dir is not None:
        target_dir = Path(log_dir)
    else:
        target_dir = logs_root(create=False)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = (target_dir / "jobs.log").resolve()
    if data_root is None and log_dir is None:
        logger_name = "auto_reframe.jobs"
    else:
        digest = hashlib.sha256(str(log_file).encode("utf-8")).hexdigest()[:12]
        logger_name = f"auto_reframe.jobs.{digest}"

    with _LOGGER_LOCK:
        logger = logging.getLogger(logger_name)
        existing_file = (
            getattr(logger.handlers[0], "baseFilename", None)
            if logger.handlers
            else None
        )
        if existing_file != str(log_file):
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()
            handler = SafeRotatingFileHandler(
                log_file,
                maxBytes=1024 * 1024,
                backupCount=3,
            )
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            )
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False
        return logger


def diagnostic_report(result=None):
    # Never export source paths, filenames, overlays, raw stderr or config contents.
    report = {
        "version": __version__,
        "python": platform.python_version(),
        "os": platform.system(),
        "os_release": platform.release(),
        "cpu": platform.machine(),
        "frozen": bool(getattr(sys, "frozen", False)),
    }
    if result is not None:
        report["result"] = {
            "status": result.status.value,
            "videos": len(result.videos),
            "counts": {
                status: result.count(status)
                for status in ("success", "skipped", "failed", "partial", "cancelled")
            },
            "error_kinds": sorted(
                {video.error_kind for video in result.videos if video.error_kind}
            ),
        }
    return report


def export_diagnostics(path, result=None):
    Path(path).write_text(
        json.dumps(diagnostic_report(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
