# -*- coding: utf-8 -*-
"""Standalone transactional installer copied to a temporary directory."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from typing import Optional
import unicodedata
import time


MANIFEST_NAME = ".release-manifest.json"
PROTECTED_TOP_LEVEL = frozenset(
    {
        ".git",
        ".update-backups",
        "config.json",
        "input",
        "output",
        "top_text.txt",
        "bottom_text.txt",
        "watermark",
    }
)


class InstallError(RuntimeError):
    pass


def _safe_relative_path(value: str) -> PurePosixPath:
    if (
        not value
        or len(value) > 1024
        or "\\" in value
        or "//" in value
        or value.startswith("/")
        or value.endswith("/")
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or any(char in '<>:"|?*' for char in value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise InstallError(f"Unsafe update path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise InstallError(f"Unsafe update path: {value!r}")
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"COM{number}" for number in range(1, 10))
    reserved.update(f"LPT{number}" for number in range(1, 10))
    for part in path.parts:
        if (
            len(part) > 255
            or part.endswith((" ", "."))
            or part.split(".", 1)[0].upper() in reserved
        ):
            raise InstallError(f"Unsafe update path: {value!r}")
    if path.parts[0].casefold() in {item.casefold() for item in PROTECTED_TOP_LEVEL}:
        raise InstallError(f"Protected update path: {value}")
    return path


def _path_key(path: PurePosixPath) -> str:
    return unicodedata.normalize("NFC", path.as_posix()).casefold()


def _load_manifest(path: Path, expected_version: Optional[str] = None) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InstallError(f"Cannot read release manifest: {exc}") from exc
    if not isinstance(document, dict) or document.get("format_version") != 1:
        raise InstallError("Unsupported release manifest.")
    if expected_version is not None and document.get("version") != expected_version:
        raise InstallError("Release manifest version mismatch.")
    files = document.get("files")
    if not isinstance(files, list) or not files:
        raise InstallError("Release manifest has no files.")
    seen = set()
    for item in files:
        if not isinstance(item, dict):
            raise InstallError("Invalid release manifest entry.")
        relative = _safe_relative_path(str(item.get("path", "")))
        key = _path_key(relative)
        if key in seen:
            raise InstallError("Duplicate release manifest path.")
        seen.add(key)
        digest = str(item.get("sha256", "")).lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise InstallError(f"Invalid release manifest digest: {relative}")
        try:
            size = int(item.get("size", -1))
            mode = int(item.get("mode", 0))
        except (TypeError, ValueError) as exc:
            raise InstallError(f"Invalid release manifest data: {relative}") from exc
        if size < 0 or mode & ~0o777:
            raise InstallError(f"Invalid release manifest data: {relative}")
    return document


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            block = source.read(1024 * 1024)
            if not block:
                return hasher.hexdigest()
            hasher.update(block)


def _confined_path(root: Path, relative: PurePosixPath) -> Path:
    """Resolve a child path without following any install-tree symlink."""
    base = Path(root).resolve()
    candidate = base.joinpath(*relative.parts)
    current = base
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise InstallError(f"Symlink in managed update path: {relative}")
    try:
        candidate.parent.resolve().relative_to(base)
    except ValueError as exc:
        raise InstallError(f"Managed update path escapes install root: {relative}") from exc
    return candidate


def verify_staged_files(staged_root: Path, manifest: dict) -> None:
    for item in manifest["files"]:
        relative = _safe_relative_path(item["path"])
        source = _confined_path(staged_root, relative)
        if not source.is_file():
            raise InstallError(f"Staged update file is missing: {relative}")
        if source.stat().st_size != item["size"] or _hash_file(source) != item["sha256"]:
            raise InstallError(f"Staged update file verification failed: {relative}")


def find_local_modifications(install_root: Path, old_manifest: Optional[dict]) -> list:
    """Return managed files changed since the currently installed release."""
    if old_manifest is None:
        raise InstallError("Installed release manifest is missing; refusing an untracked update.")
    changed = []
    for item in old_manifest["files"]:
        relative = _safe_relative_path(item["path"])
        target = _confined_path(install_root, relative)
        if not target.is_file():
            changed.append(relative.as_posix())
            continue
        if target.stat().st_size != item["size"] or _hash_file(target) != item["sha256"]:
            changed.append(relative.as_posix())
    return changed


def _default_error_log_path() -> Path:
    app_name = "Auto Reframe Videos"
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Logs" / app_name / "update-error.log"
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        return local / app_name / "logs" / "update-error.log"
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (home / ".config"))
    return xdg / app_name / "logs" / "update-error.log"


def _error_log_from_plan(plan: Optional[dict]) -> Path:
    if isinstance(plan, dict):
        value = plan.get("error_log_path")
        if isinstance(value, str) and value.strip() and "\x00" not in value:
            return Path(value).expanduser().resolve()
    return _default_error_log_path()


def _replace_with_retry(source: Path, target: Path) -> None:
    for attempt in range(3):
        try:
            os.replace(str(source), str(target))
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in {32, 33} or attempt == 2:
                raise
            time.sleep(0.05 * (attempt + 1))


def _unlink_with_retry(path: Path) -> None:
    for attempt in range(3):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in {32, 33} or attempt == 2:
                raise
            time.sleep(0.05 * (attempt + 1))


def _copy_into_place(source: Path, target: Path, mode: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".update-tmp")
    try:
        if temporary.is_symlink():
            temporary.unlink()
        elif temporary.exists():
            if temporary.is_dir():
                raise InstallError(f"Temporary update path is a directory: {temporary}")
            _unlink_with_retry(temporary)
        with source.open("rb") as src, temporary.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        try:
            temporary.chmod(mode & 0o777)
        except OSError:
            pass
        _replace_with_retry(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def apply_update(
    install_root: Path,
    staged_root: Path,
    manifest_path: Path,
    version: str,
) -> None:
    """Apply one manifest transaction without leaving install-tree artifacts."""
    root = Path(install_root).resolve()
    staged = Path(staged_root).resolve()
    if (root / ".git").exists():
        raise InstallError("Refusing to update a Git working tree.")
    entrypoints = (
        PurePosixPath("auto_reframe_core/__main__.py"),
    )
    if not any(_confined_path(root, path).is_file() for path in entrypoints):
        raise InstallError("Install root does not contain an application entry point.")
    new_manifest = _load_manifest(Path(manifest_path), version)
    verify_staged_files(staged, new_manifest)

    current_manifest_path = _confined_path(root, PurePosixPath(MANIFEST_NAME))
    if not current_manifest_path.is_file():
        raise InstallError("Installed release manifest is missing; refusing an untracked update.")
    old_manifest = _load_manifest(current_manifest_path)
    local_changes = find_local_modifications(root, old_manifest)
    if local_changes:
        preview = ", ".join(local_changes[:8])
        if len(local_changes) > 8:
            preview += ", ..."
        raise InstallError(f"Locally modified managed files: {preview}")

    new_by_key = {
        _path_key(_safe_relative_path(item["path"])): item
        for item in new_manifest["files"]
    }
    old_by_key = {
        _path_key(_safe_relative_path(item["path"])): item
        for item in old_manifest["files"]
    }
    for key in sorted(set(new_by_key) - set(old_by_key)):
        name = new_by_key[key]["path"]
        if _confined_path(root, _safe_relative_path(name)).exists():
            raise InstallError(f"Unmanaged update path already exists: {name}")

    rollback_root = Path(tempfile.mkdtemp(prefix=".update-rollback-", dir=root))
    backed_up_keys = {}
    applied_keys = []
    manifest_replaced = False
    try:
        try:
            backup_index = 0
            for key in sorted(old_by_key):
                old_rel = _safe_relative_path(old_by_key[key]["path"])
                target = _confined_path(root, old_rel)
                if target.is_file():
                    backup = rollback_root / f"{backup_index}.bak"
                    backup_index += 1
                    shutil.copy2(target, backup)
                    mode = target.stat().st_mode & 0o777
                    backed_up_keys[key] = (old_rel, backup, mode)
            manifest_backup = rollback_root / "manifest.bak"
            shutil.copy2(current_manifest_path, manifest_backup)
            manifest_mode = current_manifest_path.stat().st_mode & 0o777

            for key in sorted(new_by_key):
                new_item = new_by_key[key]
                new_rel = _safe_relative_path(new_item["path"])
                old_item = old_by_key.get(key)
                applied_keys.append(key)
                if old_item is not None and old_item["path"] != new_item["path"]:
                    old_rel = _safe_relative_path(old_item["path"])
                    _unlink_with_retry(_confined_path(root, old_rel))
                _copy_into_place(
                    _confined_path(staged, new_rel),
                    _confined_path(root, new_rel),
                    new_item["mode"],
                )
            for key in sorted(set(old_by_key) - set(new_by_key)):
                old_rel = _safe_relative_path(old_by_key[key]["path"])
                _unlink_with_retry(_confined_path(root, old_rel))
            manifest_replaced = True
            _copy_into_place(Path(manifest_path), current_manifest_path, 0o644)
        except BaseException:
            for key in reversed(applied_keys):
                new_item = new_by_key[key]
                new_rel = _safe_relative_path(new_item["path"])
                old_item = old_by_key.get(key)
                try:
                    if old_item is None or old_item["path"] != new_item["path"]:
                        _confined_path(root, new_rel).unlink(missing_ok=True)
                    if key in backed_up_keys:
                        old_rel, backup, mode = backed_up_keys[key]
                        _copy_into_place(backup, _confined_path(root, old_rel), mode)
                except (OSError, InstallError):
                    pass
            for key in sorted(set(old_by_key) - set(new_by_key), reverse=True):
                if key in backed_up_keys:
                    old_rel, backup, mode = backed_up_keys[key]
                    try:
                        _copy_into_place(backup, _confined_path(root, old_rel), mode)
                    except (OSError, InstallError):
                        pass
            if manifest_replaced:
                try:
                    _copy_into_place(manifest_backup, current_manifest_path, manifest_mode)
                except (OSError, InstallError):
                    pass
            raise
    finally:
        shutil.rmtree(rollback_root, ignore_errors=True)


def _process_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        synchronize = 0x00100000
        wait_timeout = 0x00000102
        error_access_denied = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        open_process.restype = ctypes.c_void_p
        wait_for_single_object = kernel32.WaitForSingleObject
        wait_for_single_object.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        wait_for_single_object.restype = ctypes.c_uint32
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [ctypes.c_void_p]
        close_handle.restype = ctypes.c_int
        ctypes.set_last_error(0)
        handle = open_process(synchronize, 0, pid)
        if not handle:
            return ctypes.get_last_error() == error_access_denied
        try:
            return wait_for_single_object(handle, 0) == wait_timeout
        finally:
            close_handle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for_exit(pid: int, timeout: int = 300) -> None:
    deadline = time.monotonic() + timeout
    while _process_running(pid):
        if time.monotonic() >= deadline:
            raise InstallError("Timed out waiting for the application to exit.")
        time.sleep(0.25)


def _restart(command: list, cwd: Path) -> None:
    kwargs = {
        "cwd": str(cwd),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(command, **kwargs)


def _cleanup_work_dir(plan_path: Path) -> None:
    """Remove only updater-owned temporary work directories."""
    work_dir = Path(plan_path).resolve().parent
    temp_root = Path(tempfile.gettempdir()).resolve()
    try:
        work_dir.relative_to(temp_root)
    except ValueError:
        return
    if not work_dir.name.startswith("auto-reframe-update-"):
        return
    # Windows holds the process's current directory open until it is changed.
    try:
        Path.cwd().resolve().relative_to(work_dir)
    except (OSError, ValueError):
        pass
    else:
        try:
            os.chdir(temp_root)
        except OSError:
            return
    shutil.rmtree(work_dir, ignore_errors=True)


def _valid_restart_command(candidate: object) -> bool:
    return (
        isinstance(candidate, list)
        and bool(candidate)
        and all(isinstance(part, str) and part and "\x00" not in part for part in candidate)
    )


def run_plan(plan_path: Path) -> None:
    try:
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InstallError(f"Cannot read install plan: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("format_version") != 1:
        raise InstallError("Unsupported install plan.")
    root = Path(str(plan.get("install_root", ""))).resolve()
    staged = Path(str(plan.get("staged_root", ""))).resolve()
    manifest = Path(str(plan.get("manifest_path", ""))).resolve()
    version = str(plan.get("version", ""))
    command = plan.get("restart_command")
    if not _valid_restart_command(command):
        raise InstallError("Invalid restart command.")
    parent_pid = int(plan.get("parent_pid", 0))
    error_log = _error_log_from_plan(plan)
    _wait_for_exit(parent_pid)
    apply_update(root, staged, manifest, version)
    try:
        if error_log.is_symlink() or error_log.is_file():
            error_log.unlink()
    except OSError:
        pass
    _restart(command, root)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    restart_command = None
    restart_root = None
    error_path = _default_error_log_path()
    exit_code = 1
    try:
        raw_plan = json.loads(args.plan.read_text(encoding="utf-8"))
        error_path = _error_log_from_plan(raw_plan)
        if isinstance(raw_plan, dict):
            candidate = raw_plan.get("restart_command")
            if _valid_restart_command(candidate):
                restart_command = candidate
            root_value = raw_plan.get("install_root")
            if root_value:
                restart_root = Path(str(root_value)).resolve()
        run_plan(args.plan)
        exit_code = 0
    except BaseException as exc:
        try:
            error_path.parent.mkdir(parents=True, exist_ok=True)
            if error_path.is_symlink():
                error_path.unlink()
            error_path.write_text(
                f"{type(exc).__name__}: {exc}\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        if restart_command and restart_root:
            try:
                _restart(restart_command, restart_root)
            except OSError:
                pass
    finally:
        _cleanup_work_dir(args.plan)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
