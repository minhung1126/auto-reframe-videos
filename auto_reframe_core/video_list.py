"""Shared original-file selection, independent of any workspace."""
import os
from pathlib import Path
from auto_reframe_core.process_runner import TaskCancelled

VIDEO_EXTENSIONS = frozenset({'.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm', '.ts', '.m4v'})


def _file_identity(stat_result):
    if stat_result.st_dev != 0 and stat_result.st_ino != 0:
        return (stat_result.st_dev, stat_result.st_ino)
    return None


def collect_videos(items, existing=(), recursive=False, *, task_context=None):
    videos = list(existing)
    seen = {os.path.normcase(str(Path(path).resolve())) for path in videos}
    identities = set()
    for path in videos:
        try:
            identity = _file_identity(Path(path).stat())
            if identity is not None:
                identities.add(identity)
        except OSError:
            pass
    errors = []
    for item in items:
        if task_context is not None:
            task_context.check()
        path = Path(item).expanduser()
        try:
            if path.is_dir():
                candidates = []
                for candidate in (path.rglob('*') if recursive else path.iterdir()):
                    if task_context is not None:
                        task_context.check()
                    candidates.append(candidate)
                candidates.sort()
                candidates = [p for p in candidates if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
                if not candidates:
                    errors.append(f'{path}：沒有支援的影片')
            else:
                candidates = [path]
            for candidate in candidates:
                if task_context is not None:
                    task_context.check()
                if candidate.suffix.lower() not in VIDEO_EXTENSIONS:
                    errors.append(f'{candidate}：不支援的格式')
                    continue
                try:
                    with candidate.open('rb') as stream:
                        if not stream.read(1):
                            raise ValueError('檔案是空的')
                    resolved = candidate.resolve(strict=True)
                    key = os.path.normcase(str(resolved))
                    identity = _file_identity(resolved.stat())
                    if key not in seen and (identity is None or identity not in identities):
                        videos.append(resolved)
                        seen.add(key)
                        if identity is not None:
                            identities.add(identity)
                except TaskCancelled:
                    raise
                except (OSError, ValueError) as exc:
                    errors.append(f'{candidate}：無法讀取（{exc}）')
        except TaskCancelled:
            raise
        except OSError as exc:
            errors.append(f'{path}：無法讀取（{exc}）')
    return tuple(videos), errors
