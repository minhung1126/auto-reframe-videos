# -*- coding: utf-8 -*-
"""Platform-specific runtime decisions for the video tools."""

from dataclasses import dataclass
import os
import platform
import subprocess
import sys
import threading
from typing import Dict, Optional


@dataclass(frozen=True)
class PlatformProfile:
    system: str
    os_name: str
    cpu_count: int

    @property
    def is_macos(self) -> bool:
        return self.system == "darwin"

    @property
    def is_windows(self) -> bool:
        return self.os_name == "nt"

    @property
    def worker_limit(self) -> int:
        if self.is_macos:
            return 4
        return min(8, self.cpu_count)

    @property
    def shortcut_modifier(self):
        return "Command" if self.is_macos else "Control"

    @property
    def case_fold_output_paths(self):
        return self.system in {"win32", "darwin"}

    def wheel_units(self, delta=0, button=None):
        if button in (4, 5):
            return -1 if button == 4 else 1
        if self.is_macos:
            return -int(delta) if abs(delta) >= 1 else (-1 if delta > 0 else 1 if delta < 0 else 0)
        return -int(delta / 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1 if delta < 0 else 0)


def current_platform() -> PlatformProfile:
    return PlatformProfile(
        system=sys.platform,
        os_name=os.name,
        cpu_count=os.cpu_count() or 2,
    )


def initialize_gui_platform(profile=None):
    """Request per-monitor Windows DPI before Tk creates any native windows."""
    if not (profile or current_platform()).is_windows:
        return
    import ctypes
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass


def resolve_workers(max_workers: int, profile: Optional[PlatformProfile] = None) -> int:
    """Resolve configured worker count with platform-specific safety caps."""
    p = profile or current_platform()
    workers = max_workers
    if workers <= 0:
        workers = p.cpu_count // 2
    return max(1, min(workers, p.worker_limit))


def should_pause_with_windows_prompt(profile: Optional[PlatformProfile] = None) -> bool:
    return (profile or current_platform()).is_windows


def pause_for_windows_shell(profile: Optional[PlatformProfile] = None) -> None:
    if should_pause_with_windows_prompt(profile):
        os.system("pause")


def open_directory(path, profile: Optional[PlatformProfile] = None) -> None:
    """Open a directory in the platform's native file manager."""

    directory = os.fspath(path)
    p = profile or current_platform()
    if p.is_windows:
        # ``startfile`` delegates to Explorer without creating a console window.
        os.startfile(directory)  # type: ignore[attr-defined]
        return

    command = ["open", directory] if p.is_macos else ["xdg-open", directory]
    process = subprocess.Popen(command, **hidden_subprocess_kwargs(p))

    def reap():
        try:
            process.wait()
        except Exception:
            pass

    threading.Thread(target=reap, name="open-directory-reap", daemon=True).start()


def hidden_subprocess_kwargs(
    profile: Optional[PlatformProfile] = None,
) -> Dict[str, int]:
    """Prevent Windows console windows from being created for helper processes."""
    if not (profile or current_platform()).is_windows:
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


def desktop_target(system=None, machine=None):
    """Select by running process architecture, including an Intel app under Rosetta."""
    system = system or sys.platform
    machine = (machine or platform.machine()).lower()
    cpu = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine)
    if system == "darwin" and cpu in ("arm64", "x64"):
        return f"macos-{cpu}"
    if system == "win32" and cpu == "x64":
        return "windows-x64"
    raise ValueError(f"不支援的桌面平台／架構：{system}/{machine}")


def desktop_asset_name(version, target=None):
    target = target or desktop_target()
    if target not in ("macos-arm64", "macos-x64", "windows-x64"):
        raise ValueError(f"不支援的桌面成品：{target}")
    extension = "-Setup.exe" if target == "windows-x64" else ".dmg"
    return f"auto-reframe-videos-v{version}-{target}{extension}"


_installer_mutex = None
_installer_mutexes = []


def register_installer_mutex():
    """Expose process-lifetime mutexes so Inno Setup refuses a live application across sessions."""
    global _installer_mutex
    if current_platform().is_windows:
        import ctypes
        from ctypes import wintypes

        error_access_denied = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel32.CreateMutexW
        create.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        create.restype = wintypes.HANDLE
        _installer_mutexes.clear()
        for name, allow_access_denied in (
            ("AutoReframeVideosDesktop", False),
            (r"Global\AutoReframeVideosDesktop", True),
        ):
            ctypes.set_last_error(0)
            handle = create(None, False, name)
            if not handle:
                if allow_access_denied and ctypes.get_last_error() == error_access_denied:
                    continue
                raise OSError(f"Unable to create installer mutex: {name}")
            _installer_mutexes.append(handle)
        _installer_mutex = _installer_mutexes[0] if _installer_mutexes else None
