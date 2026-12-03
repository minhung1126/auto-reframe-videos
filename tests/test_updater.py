# -*- coding: utf-8 -*-

from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

from auto_reframe_core import update_installer
from auto_reframe_core.updater import (
    LATEST_RELEASE_API,
    MANIFEST_NAME,
    UpdateError,
    UpdateInfo,
    can_self_update,
    check_for_update,
    download_update,
    parse_version,
    stage_update,
)


class FakeResponse(BytesIO):
    def __init__(self, payload, url, headers=None):
        super().__init__(payload)
        self._url = url
        self.headers = headers or {}

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def make_info(payload=b"zip", current="2.3.0", latest="2.4.0"):
    name = f"auto-reframe-videos-v{latest}.zip"
    return UpdateInfo(
        current_version=current,
        latest_version=latest,
        tag_name=f"v{latest}",
        asset_name=name,
        download_url=(
            "https://github.com/minhung1126/auto-reframe-videos/releases/download/"
            f"v{latest}/{name}"
        ),
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        release_url=(
            "https://github.com/minhung1126/auto-reframe-videos/releases/tag/"
            f"v{latest}"
        ),
        notes="notes",
        published_at="2026-07-27T00:00:00Z",
        immutable=True,
    )


def write_update_archive(path, version, files, extra_entries=()):
    manifest_files = []
    for name, payload, mode in files:
        manifest_files.append(
            {
                "path": name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
                "mode": mode,
            }
        )
    manifest = {
        "format_version": 1,
        "version": version,
        "files": manifest_files,
    }
    prefix = f"auto-reframe-videos-v{version}/"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, payload, mode in files:
            entry = zipfile.ZipInfo(prefix + name)
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | mode) << 16
            bundle.writestr(entry, payload)
        bundle.writestr(
            prefix + MANIFEST_NAME,
            json.dumps(manifest).encode("utf-8"),
        )
        for entry, payload in extra_entries:
            bundle.writestr(entry, payload)
    return manifest


def write_installed_manifest(root, version, files):
    manifest_files = []
    for name, payload, mode in files:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        manifest_files.append(
            {
                "path": name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
                "mode": mode,
            }
        )
    manifest = {
        "format_version": 1,
        "version": version,
        "files": manifest_files,
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class VersionAndDiscoveryTests(unittest.TestCase):
    def test_stable_version_comparison(self):
        self.assertEqual(parse_version("v2.4.0"), (2, 4, 0))
        self.assertGreater(parse_version("2.10.0"), parse_version("2.9.9"))
        with self.assertRaises(UpdateError):
            parse_version("2.4")
        with self.assertRaises(UpdateError):
            parse_version("2.4.0-beta")

    def test_check_for_update_requires_canonical_asset_and_digest(self):
        asset_payload = b"archive"
        info = make_info(asset_payload)
        release = {
            "tag_name": info.tag_name,
            "html_url": info.release_url,
            "draft": False,
            "prerelease": False,
            "immutable": True,
            "body": "release notes",
            "published_at": info.published_at,
            "assets": [
                {
                    "name": info.asset_name,
                    "browser_download_url": info.download_url,
                    "digest": f"sha256:{info.sha256}",
                    "size": info.size,
                }
            ],
        }

        def opener(request, timeout):
            self.assertEqual(request.full_url, LATEST_RELEASE_API)
            self.assertEqual(timeout, 15)
            return FakeResponse(
                json.dumps(release).encode("utf-8"),
                LATEST_RELEASE_API,
            )

        result = check_for_update(current_version="2.3.0", opener=opener)
        self.assertTrue(result.available)
        self.assertEqual(result.latest_version, "2.4.0")
        self.assertEqual(result.sha256, info.sha256)
        self.assertTrue(result.immutable)

        release["assets"][0]["browser_download_url"] = "https://example.com/update.zip"
        with self.assertRaisesRegex(UpdateError, "官方下載網址"):
            check_for_update(current_version="2.3.0", opener=opener)

    def test_download_rejects_digest_mismatch_and_cleans_partial_file(self):
        payload = b"downloaded archive"
        info = make_info(payload)

        def opener(_request, timeout):
            self.assertEqual(timeout, 30)
            return FakeResponse(
                payload,
                "https://release-assets.githubusercontent.com/example",
                {"Content-Length": str(len(payload))},
            )

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            result = download_update(info, destination, opener=opener)
            self.assertEqual(result.read_bytes(), payload)

            bad = UpdateInfo(
                **{**info.__dict__, "sha256": "0" * 64}
            )
            with self.assertRaisesRegex(UpdateError, "SHA-256"):
                download_update(bad, destination, opener=opener)
            self.assertFalse((destination / (info.asset_name + ".part")).exists())


class ArchiveStagingTests(unittest.TestCase):
    def test_stage_valid_archive_and_reject_user_data_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "update.zip"
            files = [
                ("auto_reframe_core/__main__.py", b"print('new')\n", 0o644),
                ("auto_reframe_core/version.py", b"__version__='2.4.0'\n", 0o644),
            ]
            write_update_archive(archive, "2.4.0", files)
            payload = archive.read_bytes()
            info = make_info(payload)
            work = root / "work"
            work.mkdir()
            staged = stage_update(archive, info, work)
            self.assertEqual(
                (staged.staged_root / "auto_reframe_core" / "__main__.py").read_bytes(),
                files[0][1],
            )
            self.assertTrue(staged.manifest_path.is_file())

            bad_archive = root / "bad.zip"
            write_update_archive(
                bad_archive,
                "2.4.0",
                [("config.json", b"{}", 0o644)],
            )
            bad_payload = bad_archive.read_bytes()
            bad_info = make_info(bad_payload)
            bad_work = root / "bad-work"
            bad_work.mkdir()
            with self.assertRaisesRegex(UpdateError, "使用者資料"):
                stage_update(bad_archive, bad_info, bad_work)

    def test_stage_rejects_zip_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "traversal.zip"
            write_update_archive(
                archive,
                "2.4.0",
                [("auto_reframe_core/__main__.py", b"safe", 0o644)],
                [
                    (
                        "auto-reframe-videos-v2.4.0/../outside.py",
                        b"unsafe",
                    )
                ],
            )
            payload = archive.read_bytes()
            info = make_info(payload)
            work = root / "work"
            work.mkdir()
            with self.assertRaisesRegex(UpdateError, "不安全路徑"):
                stage_update(archive, info, work)
            self.assertFalse((root / "outside.py").exists())

    def test_stage_rejects_reserved_windows_name_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reserved_archive = root / "reserved.zip"
            write_update_archive(
                reserved_archive,
                "2.4.0",
                [("CON.txt", b"unsafe", 0o644)],
            )
            payload = reserved_archive.read_bytes()
            work = root / "reserved-work"
            work.mkdir()
            with self.assertRaisesRegex(UpdateError, "不安全路徑"):
                stage_update(reserved_archive, make_info(payload), work)

            symlink_archive = root / "symlink.zip"
            write_update_archive(
                symlink_archive,
                "2.4.0",
                [("auto_reframe_core/__main__.py", b"safe", 0o644)],
            )
            with zipfile.ZipFile(symlink_archive, "a") as bundle:
                entry = zipfile.ZipInfo(
                    "auto-reframe-videos-v2.4.0/link-to-outside"
                )
                entry.create_system = 3
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                bundle.writestr(entry, "../outside")
            payload = symlink_archive.read_bytes()
            symlink_work = root / "symlink-work"
            symlink_work.mkdir()
            with self.assertRaisesRegex(UpdateError, "符號連結"):
                stage_update(symlink_archive, make_info(payload), symlink_work)

    def test_stage_rejects_malformed_zip_paths_unsupported_compression_and_size_spoof(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def make_bad_zip(filename, *, compress_type=zipfile.ZIP_DEFLATED):
                archive = root / f"{len(list(root.glob('*.zip')))}.zip"
                write_update_archive(
                    archive,
                    "2.4.0",
                    [("auto_reframe_core/__main__.py", b"safe", 0o644)],
                )
                with zipfile.ZipFile(archive, "a") as bundle:
                    entry = zipfile.ZipInfo("auto-reframe-videos-v2.4.0/" + filename)
                    entry.compress_type = compress_type
                    bundle.writestr(entry, b"bad")
                return archive

            for filename in (
                "auto_reframe_core//bad.py",
                "auto_reframe_core/dir_as_file/",
                "auto_reframe_core\\bad.py",
            ):
                archive = make_bad_zip(filename)
                work = root / f"work-{archive.stem}"
                work.mkdir()
                with self.subTest(filename=filename), self.assertRaises(UpdateError):
                    stage_update(archive, make_info(archive.read_bytes()), work)

            # Simulate Windows ZipInfo normalizing '\\' in filename while keeping orig_filename.
            orig_archive = make_bad_zip("auto_reframe_core/ok.py")
            orig_work = root / "work-orig-mismatch"
            orig_work.mkdir()
            real_infolist = zipfile.ZipFile.infolist

            def simulated_windows_infolist(self_zip):
                items = real_infolist(self_zip)
                items[-1].orig_filename = "auto-reframe-videos-v2.4.0/auto_reframe_core\\ok.py"
                return items

            with patch.object(zipfile.ZipFile, "infolist", simulated_windows_infolist):
                with self.assertRaisesRegex(UpdateError, "不安全路徑"):
                    stage_update(orig_archive, make_info(orig_archive.read_bytes()), orig_work)

            bzip_archive = make_bad_zip("auto_reframe_core/bzip.py", compress_type=zipfile.ZIP_BZIP2)
            work_bzip = root / "work-bzip"
            work_bzip.mkdir()
            with self.assertRaisesRegex(UpdateError, "壓縮格式"):
                stage_update(bzip_archive, make_info(bzip_archive.read_bytes()), work_bzip)

            spoof_archive = root / "spoof.zip"
            write_update_archive(
                spoof_archive,
                "2.4.0",
                [("auto_reframe_core/__main__.py", b"actual-bytes", 0o644)],
            )
            work_spoof = root / "work-spoof"
            work_spoof.mkdir()
            original_open = zipfile.ZipFile.open

            class SpoofedStream(BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    self.close()

            def open_spoof(self_zip, name, *args, **kwargs):
                if getattr(name, "filename", name) == "auto-reframe-videos-v2.4.0/auto_reframe_core/__main__.py":
                    return SpoofedStream(b"actual-bytes-too-long")
                return original_open(self_zip, name, *args, **kwargs)

            with patch.object(zipfile.ZipFile, "open", open_spoof):
                with self.assertRaisesRegex(UpdateError, "大小不符"):
                    stage_update(spoof_archive, make_info(spoof_archive.read_bytes()), work_spoof)


class InstallerTests(unittest.TestCase):
    def test_self_update_requires_unified_entry_and_installed_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unified = root / "auto_reframe_core" / "__main__.py"
            write_installed_manifest(
                root, "2.3.0", [("auto_reframe_core/__main__.py", b"entry", 0o644)]
            )
            self.assertEqual(can_self_update(root), (True, ""))

            (root / MANIFEST_NAME).unlink()
            allowed, reason = can_self_update(root)
            self.assertFalse(allowed)
            self.assertIn("manifest", reason)

            unified.unlink()
            allowed, reason = can_self_update(root)
            self.assertFalse(allowed)
            self.assertIn("統一入口", reason)

    def test_transaction_updates_managed_files_and_preserves_user_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "app"
            staged = Path(directory) / "staged"
            root.mkdir()
            staged.mkdir()
            old_files = [
                ("auto_reframe_core/__main__.py", b"old gui", 0o644),
                ("obsolete.py", b"old obsolete", 0o644),
            ]
            write_installed_manifest(root, "2.3.0", old_files)
            (root / "config.json").write_text('{"personal": true}', encoding="utf-8")
            (root / "input").mkdir()
            (root / "input" / "video.mp4").write_bytes(b"personal video")
            (root / "watermark").mkdir()
            (root / "watermark" / "mine.png").write_bytes(b"personal watermark")

            new_files = [
                ("auto_reframe_core/__main__.py", b"new entry", 0o644),
                ("new_module.py", b"new module", 0o644),
            ]
            new_manifest = write_installed_manifest(staged, "2.4.0", new_files)
            manifest_path = staged / MANIFEST_NAME

            update_installer.apply_update(
                root,
                staged,
                manifest_path,
                "2.4.0",
            )
            self.assertEqual(
                (root / "auto_reframe_core" / "__main__.py").read_bytes(),
                b"new entry",
            )
            self.assertEqual((root / "new_module.py").read_bytes(), b"new module")
            self.assertFalse((root / "obsolete.py").exists())
            self.assertEqual(
                (root / "config.json").read_text(encoding="utf-8"),
                '{"personal": true}',
            )
            self.assertEqual((root / "input" / "video.mp4").read_bytes(), b"personal video")
            self.assertEqual(
                (root / "watermark" / "mine.png").read_bytes(),
                b"personal watermark",
            )
            self.assertEqual(
                json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8")),
                new_manifest,
            )
            self.assertFalse((root / ".update-backups").exists())
            self.assertEqual(list(root.glob(".update-rollback-*")), [])
            self.assertEqual(list(root.rglob("*.update-tmp")), [])

    def test_second_update_refuses_changes_since_first_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "app"
            stage_b = Path(directory) / "stage-b"
            stage_c = Path(directory) / "stage-c"
            for path in (root, stage_b, stage_c):
                path.mkdir()
            for path, version, payload in (
                (root, "1.0.0", b"release-A"),
                (stage_b, "1.0.1", b"release-B"),
                (stage_c, "1.0.2", b"release-C"),
            ):
                write_installed_manifest(
                    path, version, [("auto_reframe_core/__main__.py", payload, 0o644)]
                )
            update_installer.apply_update(root, stage_b, stage_b / MANIFEST_NAME, "1.0.1")
            manifest_b = (root / MANIFEST_NAME).read_bytes()
            entry = root / "auto_reframe_core/__main__.py"
            entry.write_bytes(b"USER EDIT AFTER B")

            with self.assertRaisesRegex(update_installer.InstallError, "Locally modified"):
                update_installer.apply_update(root, stage_c, stage_c / MANIFEST_NAME, "1.0.2")

            self.assertEqual(entry.read_bytes(), b"USER EDIT AFTER B")
            self.assertEqual((root / MANIFEST_NAME).read_bytes(), manifest_b)
            self.assertEqual(list(root.glob(".update-rollback-*")), [])

    def test_second_update_removes_files_retired_after_first_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "app"
            stage_b = Path(directory) / "stage-b"
            stage_c = Path(directory) / "stage-c"
            for path in (root, stage_b, stage_c):
                path.mkdir()
            write_installed_manifest(
                root, "1.0.0", [("auto_reframe_core/__main__.py", b"release-A", 0o644)]
            )
            write_installed_manifest(stage_b, "1.0.1", [
                ("auto_reframe_core/__main__.py", b"release-B", 0o644),
                ("auto_reframe_core/obsolete.py", b"only-in-B", 0o644),
            ])
            manifest_c = write_installed_manifest(
                stage_c, "1.0.2", [("auto_reframe_core/__main__.py", b"release-C", 0o644)]
            )
            update_installer.apply_update(root, stage_b, stage_b / MANIFEST_NAME, "1.0.1")
            self.assertTrue((root / "auto_reframe_core/obsolete.py").is_file())
            update_installer.apply_update(root, stage_c, stage_c / MANIFEST_NAME, "1.0.2")

            self.assertFalse((root / "auto_reframe_core/obsolete.py").exists())
            self.assertEqual(
                json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8")), manifest_c
            )
            self.assertEqual(list(root.glob(".update-rollback-*")), [])
            self.assertEqual(list(root.rglob("*.update-tmp")), [])

    def test_transaction_requires_installed_manifest_without_touching_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "app"
            staged = Path(directory) / "staged"
            root.mkdir()
            staged.mkdir()
            entry = root / "auto_reframe_core/__main__.py"
            entry.parent.mkdir()
            entry.write_bytes(b"untracked user content")
            write_installed_manifest(
                staged, "2.4.0", [("auto_reframe_core/__main__.py", b"new entry", 0o644)]
            )
            with self.assertRaisesRegex(update_installer.InstallError, "manifest is missing"):
                update_installer.apply_update(root, staged, staged / MANIFEST_NAME, "2.4.0")
            with self.assertRaisesRegex(update_installer.InstallError, "manifest is missing"):
                update_installer.find_local_modifications(root, None)
            self.assertEqual(entry.read_bytes(), b"untracked user content")
            self.assertFalse((root / MANIFEST_NAME).exists())
            self.assertEqual(list(root.glob(".update-rollback-*")), [])

    def test_transaction_refuses_overwrite_of_newly_managed_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "app"
            staged = Path(directory) / "staged"
            root.mkdir()
            staged.mkdir()
            write_installed_manifest(
                root, "2.3.0", [("auto_reframe_core/__main__.py", b"old entry", 0o644)]
            )
            personal = root / "new_module.py"
            personal.write_bytes(b"personal file")
            write_installed_manifest(staged, "2.4.0", [
                ("auto_reframe_core/__main__.py", b"new entry", 0o644),
                ("new_module.py", b"release module", 0o644),
            ])
            with self.assertRaisesRegex(update_installer.InstallError, "Unmanaged update path"):
                update_installer.apply_update(root, staged, staged / MANIFEST_NAME, "2.4.0")
            self.assertEqual(personal.read_bytes(), b"personal file")
            self.assertEqual((root / "auto_reframe_core/__main__.py").read_bytes(), b"old entry")

    def test_transaction_refuses_local_managed_changes_and_git_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "app"
            staged = Path(directory) / "staged"
            root.mkdir()
            staged.mkdir()
            write_installed_manifest(
                root,
                "2.3.0",
                [("auto_reframe_core/__main__.py", b"old gui", 0o644)],
            )
            (root / "auto_reframe_core/__main__.py").write_bytes(b"locally edited")
            write_installed_manifest(
                staged,
                "2.4.0",
                [("auto_reframe_core/__main__.py", b"new entry", 0o644)],
            )
            with self.assertRaisesRegex(
                update_installer.InstallError,
                "Locally modified",
            ):
                update_installer.apply_update(
                    root,
                    staged,
                    staged / MANIFEST_NAME,
                    "2.4.0",
                )

            (root / ".git").mkdir()
            allowed, reason = can_self_update(root)
            self.assertFalse(allowed)
            self.assertIn("Git", reason)

    def test_transaction_rolls_back_if_replacement_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "app"
            staged = Path(directory) / "staged"
            root.mkdir()
            staged.mkdir()
            write_installed_manifest(
                root,
                "2.3.0",
                [
                    ("auto_reframe_core/__main__.py", b"old gui", 0o644),
                    ("module.py", b"old module", 0o644),
                ],
            )
            write_installed_manifest(
                staged,
                "2.4.0",
                [
                    ("auto_reframe_core/__main__.py", b"new entry", 0o644),
                    ("module.py", b"new module", 0o644),
                ],
            )
            original_copy = update_installer._copy_into_place
            calls = {"count": 0}

            def fail_once(source, target, mode):
                calls["count"] += 1
                if calls["count"] == 2:
                    raise OSError("simulated replacement failure")
                return original_copy(source, target, mode)

            with patch(
                "auto_reframe_core.update_installer._copy_into_place",
                side_effect=fail_once,
            ):
                with self.assertRaisesRegex(OSError, "simulated"):
                    update_installer.apply_update(
                        root,
                        staged,
                        staged / MANIFEST_NAME,
                        "2.4.0",
                    )

            self.assertEqual((root / "auto_reframe_core" / "__main__.py").read_bytes(), b"old gui")
            self.assertEqual((root / "module.py").read_bytes(), b"old module")
            self.assertEqual(
                json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))["version"],
                "2.3.0",
            )

    def test_manifest_commit_failure_restores_previous_transaction(self):
        for fail_after_replace in (False, True):
            with self.subTest(fail_after_replace=fail_after_replace):
                with tempfile.TemporaryDirectory() as directory:
                    # The helper resolves native temporary-directory aliases.
                    parent = Path(directory).resolve()
                    root = parent / "app"
                    staged = parent / "staged"
                    root.mkdir()
                    staged.mkdir()
                    write_installed_manifest(root, "2.3.0", [
                        ("auto_reframe_core/__main__.py", b"old entry", 0o644),
                        ("obsolete.py", b"old obsolete", 0o644),
                    ])
                    old_manifest = (root / MANIFEST_NAME).read_bytes()
                    write_installed_manifest(staged, "2.4.0", [
                        ("auto_reframe_core/__main__.py", b"new entry", 0o644),
                        ("new_module.py", b"new module", 0o644),
                    ])
                    original_replace = update_installer.os.replace
                    failed = {"once": False}

                    def fail_manifest_once(source, target):
                        if Path(target) == root / MANIFEST_NAME and not failed["once"]:
                            failed["once"] = True
                            if fail_after_replace:
                                original_replace(source, target)
                            raise OSError("simulated manifest commit failure")
                        return original_replace(source, target)

                    with patch("auto_reframe_core.update_installer.os.replace", side_effect=fail_manifest_once):
                        with self.assertRaisesRegex(OSError, "manifest commit failure"):
                            update_installer.apply_update(root, staged, staged / MANIFEST_NAME, "2.4.0")

                    self.assertTrue(failed["once"])
                    self.assertEqual((root / "auto_reframe_core/__main__.py").read_bytes(), b"old entry")
                    self.assertEqual((root / "obsolete.py").read_bytes(), b"old obsolete")
                    self.assertFalse((root / "new_module.py").exists())
                    self.assertEqual((root / MANIFEST_NAME).read_bytes(), old_manifest)
                    self.assertEqual(list(root.glob(".update-rollback-*")), [])
                    self.assertEqual(list(root.rglob("*.update-tmp")), [])

    def test_installer_cleanup_can_remove_its_current_owned_directory(self):
        original_directory = Path.cwd()
        owned = Path(tempfile.mkdtemp(prefix="auto-reframe-update-")).resolve()
        plan = owned / "install-plan.json"
        plan.write_text("{}", encoding="utf-8")
        try:
            os.chdir(owned)
            update_installer._cleanup_work_dir(plan)
            self.assertFalse(owned.exists())
            self.assertTrue(Path.cwd().is_dir())
        finally:
            os.chdir(original_directory)
            if owned.exists():
                shutil.rmtree(owned)

    def test_installer_cleanup_only_removes_owned_temp_directory(self):
        owned = Path(tempfile.mkdtemp(prefix="auto-reframe-update-"))
        plan = owned / "install-plan.json"
        plan.write_text("{}", encoding="utf-8")
        update_installer._cleanup_work_dir(plan)
        self.assertFalse(owned.exists())

        unrelated = Path(tempfile.mkdtemp(prefix="unrelated-update-"))
        try:
            plan = unrelated / "install-plan.json"
            plan.write_text("{}", encoding="utf-8")
            update_installer._cleanup_work_dir(plan)
            self.assertTrue(unrelated.exists())
        finally:
            shutil.rmtree(unrelated, ignore_errors=True)

    def test_launch_installer_and_run_plan_error_log_isolation_and_cleanup(self):
        import subprocess
        import sys
        from auto_reframe_core.updater import StagedUpdate, launch_installer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "install"
            root.mkdir()
            write_installed_manifest(
                root, "2.3.0", [("auto_reframe_core/__main__.py", b"old", 0o644)]
            )
            error_log = Path(directory).resolve() / "user-logs" / "nested" / "update-error.log"
            run_index = [0]
            restart_script = (
                "import os, pathlib, sys, tempfile; "
                "os.chdir(tempfile.gettempdir()); "
                "p = pathlib.Path(sys.argv[1]); "
                "tmp = p.with_suffix('.tmp'); "
                "tmp.write_text(str(os.getpid()), encoding='utf-8'); "
                "os.replace(tmp, p)"
            )

            def run_e2e(staged_files, modify_installed=False):
                run_index[0] += 1
                marker = Path(directory).resolve() / f"restarted-{run_index[0]}.pid"
                work_dir = Path(tempfile.mkdtemp(prefix="auto-reframe-update-")).resolve()
                staged_root = work_dir / "staged"
                staged_root.mkdir()
                write_installed_manifest(staged_root, "2.4.0", staged_files)
                if modify_installed:
                    (root / "auto_reframe_core/__main__.py").write_bytes(b"user-edited")
                staged = StagedUpdate(
                    info=make_info(b"x", current="2.3.0", latest="2.4.0"),
                    work_dir=work_dir,
                    staged_root=staged_root,
                    manifest_path=staged_root / MANIFEST_NAME,
                )
                with patch("auto_reframe_core.updater.subprocess.Popen") as popen:
                    launch_installer(
                        staged,
                        root,
                        [sys.executable, "-c", restart_script, str(marker)],
                        parent_pid=99999999,
                        error_log_path=error_log,
                    )
                    cmd = popen.call_args.args[0]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                deadline = time.monotonic() + 10.0
                while not marker.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(
                    marker.is_file(),
                    f"Restarted child did not create marker {marker}: stdout={result.stdout!r} stderr={result.stderr!r}",
                )
                restarted_pid = int(marker.read_text(encoding="utf-8").strip())
                while update_installer._process_running(restarted_pid) and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertFalse(
                    update_installer._process_running(restarted_pid),
                    f"Restarted child pid {restarted_pid} did not exit within timeout",
                )
                return result.returncode, work_dir

            code, fail_work = run_e2e(
                [("auto_reframe_core/__main__.py", b"new", 0o644)],
                modify_installed=True,
            )
            self.assertNotEqual(code, 0)
            self.assertFalse(fail_work.exists())
            self.assertFalse((root / "update-error.log").exists())
            self.assertTrue(error_log.is_file())
            self.assertIn("Locally modified", error_log.read_text(encoding="utf-8"))

            write_installed_manifest(
                root, "2.3.0", [("auto_reframe_core/__main__.py", b"old", 0o644)]
            )
            code, ok_work = run_e2e([("auto_reframe_core/__main__.py", b"new", 0o644)])
            self.assertEqual(code, 0)
            self.assertFalse(ok_work.exists())
            self.assertFalse(error_log.exists())
            self.assertEqual((root / "auto_reframe_core/__main__.py").read_bytes(), b"new")

    def test_windows_process_running_declares_argtypes_and_handles_access_denied(self):
        import ctypes
        from unittest.mock import MagicMock

        fake_kernel32 = MagicMock()
        last_error = {"value": 0}
        fake_kernel32.OpenProcess.side_effect = [0, 0, 0x1_0000_0004]
        fake_kernel32.WaitForSingleObject.return_value = 0x00000102
        errors = iter([5, 87, 0])

        with (
            patch.object(update_installer.os, "name", "nt"),
            patch.object(ctypes, "WinDLL", return_value=fake_kernel32, create=True),
            patch.object(ctypes, "set_last_error", side_effect=lambda val: last_error.update(value=val), create=True),
            patch.object(ctypes, "get_last_error", side_effect=lambda: next(errors), create=True),
        ):
            self.assertTrue(update_installer._process_running(1234))
            self.assertFalse(update_installer._process_running(1234))
            self.assertTrue(update_installer._process_running(1234))

        self.assertEqual(
            fake_kernel32.OpenProcess.argtypes,
            [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32],
        )
        self.assertIs(fake_kernel32.OpenProcess.restype, ctypes.c_void_p)
        self.assertEqual(
            fake_kernel32.WaitForSingleObject.argtypes,
            [ctypes.c_void_p, ctypes.c_uint32],
        )
        self.assertIs(fake_kernel32.WaitForSingleObject.restype, ctypes.c_uint32)
        self.assertEqual(fake_kernel32.CloseHandle.argtypes, [ctypes.c_void_p])
        self.assertIs(fake_kernel32.CloseHandle.restype, ctypes.c_int)
        fake_kernel32.CloseHandle.assert_called_once_with(0x1_0000_0004)

    def test_apply_update_pairs_case_and_unicode_renames_and_rolls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            probe_lower = Path(directory) / "case_probe"
            probe_lower.write_bytes(b"1")
            case_sensitive = not (Path(directory) / "CASE_PROBE").exists()
            root = Path(directory).resolve() / "app"
            staged = Path(directory).resolve() / "staged"
            root.mkdir()
            staged.mkdir()
            old_files = [
                ("auto_reframe_core/__main__.py", b"old entry", 0o644),
                ("Module_A.py", b"old a", 0o644),
                ("Cafe\u0301.py", b"old cafe", 0o644),
            ]
            write_installed_manifest(root, "2.3.0", old_files)
            new_files = [
                ("auto_reframe_core/__main__.py", b"new entry", 0o644),
                ("module_a.py", b"new a", 0o644),
                ("Caf\u00e9.py", b"new cafe", 0o644),
            ]
            write_installed_manifest(staged, "2.4.0", new_files)
            update_installer.apply_update(root, staged, staged / MANIFEST_NAME, "2.4.0")
            self.assertEqual((root / "module_a.py").read_bytes(), b"new a")
            self.assertEqual((root / "Caf\u00e9.py").read_bytes(), b"new cafe")
            self.assertEqual((root / "auto_reframe_core/__main__.py").read_bytes(), b"new entry")
            if case_sensitive:
                self.assertFalse((root / "Module_A.py").exists())

            # Now test rollback when manifest commit fails after a case rename.
            staged2 = Path(directory).resolve() / "staged2"
            staged2.mkdir()
            write_installed_manifest(
                staged2,
                "2.5.0",
                [
                    ("auto_reframe_core/__main__.py", b"v5 entry", 0o644),
                    ("MODULE_A.py", b"v5 a", 0o644),
                    ("Caf\u00e9.py", b"v5 cafe", 0o644),
                ],
            )
            original_replace = update_installer.os.replace

            def fail_manifest(src, dst):
                if Path(dst) == root / MANIFEST_NAME:
                    raise OSError("manifest failure")
                return original_replace(src, dst)

            with patch("auto_reframe_core.update_installer.os.replace", side_effect=fail_manifest):
                with self.assertRaisesRegex(OSError, "manifest failure"):
                    update_installer.apply_update(root, staged2, staged2 / MANIFEST_NAME, "2.5.0")
            self.assertEqual((root / "module_a.py").read_bytes(), b"new a")
            self.assertEqual((root / "auto_reframe_core/__main__.py").read_bytes(), b"new entry")
            if case_sensitive:
                self.assertFalse((root / "MODULE_A.py").exists())

    def test_copy_into_place_unlinks_symlink_tmp_and_retries_sharing_violation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.py"
            target = root / "target.py"
            outside = root / "outside.txt"
            source.write_bytes(b"new-content")
            outside.write_bytes(b"untouched")
            tmp_symlink = target.with_name(target.name + ".update-tmp")
            tmp_symlink.symlink_to(outside)

            original_replace = update_installer.os.replace
            calls = {"count": 0}

            def sharing_once(src, dst):
                calls["count"] += 1
                if calls["count"] == 1:
                    err = PermissionError("sharing violation")
                    err.winerror = 32
                    raise err
                return original_replace(src, dst)

            with (
                patch("auto_reframe_core.update_installer.os.replace", side_effect=sharing_once),
                patch("auto_reframe_core.update_installer.time.sleep"),
            ):
                update_installer._copy_into_place(source, target, 0o644)

            self.assertEqual(calls["count"], 2)
            self.assertEqual(target.read_bytes(), b"new-content")
            self.assertEqual(outside.read_bytes(), b"untouched")

    def test_prepare_update_refuses_locally_modified_files_before_downloading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_installed_manifest(
                root, "2.3.0", [("auto_reframe_core/__main__.py", b"original", 0o644)]
            )
            (root / "auto_reframe_core/__main__.py").write_bytes(b"modified locally")
            info = make_info(b"archive", current="2.3.0", latest="2.4.0")
            from auto_reframe_core.updater import prepare_update

            with patch("auto_reframe_core.updater.download_update") as download:
                with self.assertRaisesRegex(UpdateError, "本機修改"):
                    prepare_update(info, root)
                download.assert_not_called()

    def test_update_installer_main_handles_malformed_restart_command(self):
        import sys

        for bad_command in ([123], [""]):
            with self.subTest(bad_command=bad_command):
                work_dir = Path(tempfile.mkdtemp(prefix="auto-reframe-update-"))
                try:
                    err_log = work_dir.parent / f"err-{os.getpid()}-{id(bad_command)}.log"
                    plan_path = work_dir / "install-plan.json"
                    plan_path.write_text(
                        json.dumps(
                            {
                                "format_version": 1,
                                "install_root": str(work_dir),
                                "staged_root": str(work_dir / "staged"),
                                "manifest_path": str(work_dir / MANIFEST_NAME),
                                "version": "2.4.0",
                                "restart_command": bad_command,
                                "error_log_path": str(err_log),
                            }
                        ),
                        encoding="utf-8",
                    )
                    with (
                        patch.object(sys, "argv", ["update_installer.py", "--plan", str(plan_path)]),
                        patch("auto_reframe_core.update_installer._restart") as restart,
                    ):
                        exit_code = update_installer.main()
                    self.assertEqual(exit_code, 1)
                    restart.assert_not_called()
                    self.assertTrue(err_log.is_file())
                    self.assertIn("Invalid restart command", err_log.read_text(encoding="utf-8"))
                    self.assertFalse(work_dir.exists())
                finally:
                    shutil.rmtree(work_dir, ignore_errors=True)
                    err_log.unlink(missing_ok=True)

    def test_apply_update_rollback_continues_after_install_error_and_launch_wraps_oserror(self):
        from auto_reframe_core.updater import StagedUpdate, launch_installer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "app"
            staged = Path(directory).resolve() / "staged"
            root.mkdir()
            staged.mkdir()
            write_installed_manifest(
                root,
                "2.3.0",
                [
                    ("auto_reframe_core/__main__.py", b"old-entry", 0o644),
                    ("b.py", b"old-b", 0o644),
                    ("c.py", b"old-c", 0o644),
                ],
            )
            write_installed_manifest(
                staged,
                "2.4.0",
                [
                    ("auto_reframe_core/__main__.py", b"new-entry", 0o644),
                    ("b.py", b"new-b", 0o644),
                    ("c.py", b"new-c", 0o644),
                ],
            )

            real_copy = update_installer._copy_into_place

            def fail_manifest_and_one_rollback(source, target, mode):
                if target == root / MANIFEST_NAME:
                    raise OSError("manifest write failed")
                if source.suffix == ".bak" and target == root / "c.py":
                    raise update_installer.InstallError("single file rollback blocked")
                return real_copy(source, target, mode)

            with patch(
                "auto_reframe_core.update_installer._copy_into_place",
                side_effect=fail_manifest_and_one_rollback,
            ):
                with self.assertRaisesRegex(OSError, "manifest write failed"):
                    update_installer.apply_update(root, staged, staged / MANIFEST_NAME, "2.4.0")

            self.assertEqual((root / "auto_reframe_core/__main__.py").read_bytes(), b"old-entry")
            self.assertEqual((root / "b.py").read_bytes(), b"old-b")
            self.assertEqual((root / "c.py").read_bytes(), b"new-c")

            staged_obj = StagedUpdate(
                info=make_info(b"zip"),
                work_dir=Path(directory) / "work",
                staged_root=staged,
                manifest_path=staged / MANIFEST_NAME,
            )
            staged_obj.work_dir.mkdir()
            with patch("auto_reframe_core.updater.shutil.copy2", side_effect=PermissionError("denied")):
                with self.assertRaisesRegex(UpdateError, "無法準備更新安裝程式"):
                    launch_installer(staged_obj, root, ["python", "-m", "auto_reframe_core"])


if __name__ == "__main__":
    unittest.main()
