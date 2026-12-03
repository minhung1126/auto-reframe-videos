# -*- coding: utf-8 -*-

from pathlib import Path
import hashlib
import json
import tempfile
import unittest
import zipfile

from auto_reframe_core.updater import MANIFEST_NAME, can_self_update
from scripts.build_release import application_files, build_release, manifest_for, project_version


class ReleaseBuilderTests(unittest.TestCase):
    def test_release_allowlist_contains_runtime_and_excludes_personal_data(self):
        paths = application_files()
        relative = {
            path.relative_to(Path(__file__).resolve().parents[1]).as_posix()
            for path in paths
        }
        self.assertIn("auto_reframe_core/__main__.py", relative)
        self.assertIn("auto_reframe_core/cli.py", relative)
        self.assertIn("auto_reframe_core/gui.py", relative)
        self.assertIn("auto_reframe_core/updater.py", relative)
        self.assertIn("run.bat", relative)
        self.assertIn("run.command", relative)
        self.assertIn("fonts/NotoSerifTC.ttf", relative)
        self.assertIn("fonts/LICENSE", relative)
        self.assertIn("SECURITY.md", relative)
        self.assertFalse(any(name.startswith("watermark/") for name in relative))
        self.assertFalse(any(name.startswith("tests/") for name in relative))
        self.assertFalse(any(name.startswith(".github/") for name in relative))
        self.assertNotIn("AGENTS.md", relative)
        self.assertNotIn("config.json", relative)
        self.assertNotIn("auto_reframe.py", relative)
        self.assertNotIn("auto_compress.py", relative)
        self.assertNotIn("auto_reframe_gui.py", relative)
        self.assertNotIn("video_utils.py", relative)

    def test_manifest_matches_project_version_and_has_unique_paths(self):
        version = project_version()
        manifest, payloads = manifest_for(version, application_files())
        paths = [item["path"] for item in manifest["files"]]
        modes = {item["path"]: item["mode"] for item in manifest["files"]}
        self.assertEqual(manifest["version"], version)
        self.assertEqual(len(paths), len(set(path.casefold() for path in paths)))
        self.assertEqual(set(paths), set(payloads))
        self.assertEqual(modes["run.command"], 0o755)
        self.assertEqual(modes["run.bat"], 0o644)

    def test_built_source_archive_contains_first_update_tracking(self):
        version = project_version()
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            archive, _ = build_release(version, temporary / "dist")
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(temporary / "install")
            installed = temporary / "install" / f"auto-reframe-videos-v{version}"
            manifest = json.loads((installed / MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], version)
            self.assertEqual(can_self_update(installed), (True, ""))
            for item in manifest["files"]:
                payload = (installed / item["path"]).read_bytes()
                self.assertEqual(len(payload), item["size"])
                self.assertEqual(hashlib.sha256(payload).hexdigest(), item["sha256"])

    def test_bundled_font_hash_and_license_notice_are_pinned(self):
        root = Path(__file__).resolve().parents[1]
        font = root / "fonts" / "NotoSerifTC.ttf"
        digest = hashlib.sha256(font.read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            "0077e18f57c6908f4a000969880940bdb0dad057c0e8d98b49dc364c3d1b09c6",
        )
        notices = (root / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn(digest, notices)
        self.assertIn("2017-2024 Adobe", notices)
        self.assertIn("SIL Open Font License 1.1", notices)

    def test_release_workflow_uses_matching_tag_and_core_version(self):
        root = Path(__file__).resolve().parents[1]
        workflow = (root / ".github" / "workflows" / "release.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn('      - "v*.*.*"', workflow)
        self.assertNotIn("workflow_dispatch", workflow)
        self.assertNotIn("inputs.version", workflow)
        self.assertIn(
            "from auto_reframe_core.version import __version__",
            workflow,
        )
        self.assertIn('refs/tags/$expected_tag', workflow)
        self.assertIn("python scripts/build_release.py", workflow)
        self.assertIn("python -m scripts.verify_release", workflow)
        self.assertNotIn('--version "$RELEASE_VERSION"', workflow)

    def test_release_allowlist_excludes_stray_font_files_and_requires_root_license(self):
        import shutil

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            copy_root = Path(directory)
            for item in (
                "LICENSE", "README.md", "requirements.txt", "SECURITY.md",
                "THIRD_PARTY_NOTICES.md", "config.json.example", "run.bat", "run.command",
            ):
                shutil.copy2(root / item, copy_root / item)
            (copy_root / "fonts").mkdir()
            shutil.copy2(root / "fonts" / "NotoSerifTC.ttf", copy_root / "fonts" / "NotoSerifTC.ttf")
            shutil.copy2(root / "fonts" / "LICENSE", copy_root / "fonts" / "LICENSE")
            (copy_root / "fonts" / "stray.txt").write_text("stray", encoding="utf-8")
            (copy_root / "auto_reframe_core").mkdir()
            (copy_root / "auto_reframe_core" / "__init__.py").write_text("", encoding="utf-8")

            files = {p.relative_to(copy_root.resolve()).as_posix() for p in application_files(copy_root)}
            self.assertNotIn("fonts/stray.txt", files)
            self.assertIn("LICENSE", files)
            (copy_root / "LICENSE").unlink()
            with self.assertRaisesRegex(RuntimeError, "Release input is missing"):
                application_files(copy_root)

    def test_verify_release_rejects_archive_missing_license_or_notices(self):
        from scripts.verify_release import verify_release

        version = project_version()
        for omitted in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            with self.subTest(omitted=omitted), tempfile.TemporaryDirectory() as directory:
                dist = Path(directory)
                archive, checksums = build_release(version, dist)
                prefix = f"auto-reframe-videos-v{version}/"
                filtered = dist / "filtered.zip"
                with zipfile.ZipFile(archive, "r") as src, zipfile.ZipFile(filtered, "w") as dst:
                    for info in src.infolist():
                        if info.filename == prefix + omitted:
                            continue
                        payload = src.read(info.filename)
                        if info.filename == prefix + MANIFEST_NAME:
                            manifest = json.loads(payload.decode("utf-8"))
                            manifest["files"] = [
                                item for item in manifest["files"] if item["path"] != omitted
                            ]
                            payload = (
                                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
                            ).encode("utf-8")
                        dst.writestr(info, payload)
                filtered.replace(archive)
                digest = hashlib.sha256(archive.read_bytes()).hexdigest()
                checksums.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
                with self.assertRaisesRegex(RuntimeError, omitted):
                    verify_release(version, dist)


if __name__ == "__main__":
    unittest.main()
