import hashlib
import io
import json
from pathlib import Path
import tempfile
import subprocess
import tarfile
import unittest
from unittest.mock import patch
import zipfile

from auto_reframe_core.platform_profile import desktop_asset_name
from auto_reframe_core.version import __version__
from scripts.prepare_desktop_vendor import unpack_vendor
from scripts.build_ffmpeg_vendor import prepare_source
from scripts.verify_desktop_set import verify_set, TARGETS
from scripts.verify_desktop import macho_minimum_versions
from scripts.build_desktop import bundle_windows_runtime, create_dmg


class DesktopBuildTests(unittest.TestCase):
    def test_dmg_creation_retries_only_transient_contention_with_a_limit(self):
        busy = subprocess.CompletedProcess([], 1, stdout='', stderr='hdiutil: Resource busy')
        invalid = subprocess.CompletedProcess([], 1, stdout='', stderr='invalid source')
        success = subprocess.CompletedProcess([], 0, stdout='', stderr='')
        cases = (([busy, success], 2, False), ([invalid], 1, True), ([busy] * 4, 4, True))
        with tempfile.TemporaryDirectory() as directory:
            for outcomes, calls, failure in cases:
                with self.subTest(calls=calls, failure=failure), \
                     patch('scripts.build_desktop.subprocess.run', side_effect=outcomes) as runner, \
                     patch('scripts.build_desktop.time.sleep'):
                    if failure:
                        with self.assertRaises(subprocess.CalledProcessError):
                            create_dmg(Path(directory), Path(directory) / 'test.dmg')
                    else:
                        create_dmg(Path(directory), Path(directory) / 'test.dmg')
                    self.assertEqual(runner.call_count, calls)

    def test_windows_runtime_is_bundled_transitively_and_rejects_foreign_or_altered_dll(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vendor, toolchain = root / 'vendor', root / 'toolchain'
            (vendor / 'bin').mkdir(parents=True)
            (toolchain / 'mingw64/bin').mkdir(parents=True)
            hashes = {}
            for name in ('ffmpeg.exe', 'ffprobe.exe'):
                (vendor / 'bin' / name).write_bytes(name.encode())
                hashes[name] = hashlib.sha256(name.encode()).hexdigest()
            (vendor / 'provenance.json').write_text(json.dumps({'binaries': hashes}))
            for name in ('libgcc_s_seh-1.dll', 'libwinpthread-1.dll'):
                (toolchain / 'mingw64/bin' / name).write_bytes(name.encode())
            imports = {'ffmpeg.exe': ['libgcc_s_seh-1.dll'], 'ffprobe.exe': ['avicap32.dll', 'avifil32.dll'],
                       'libgcc_s_seh-1.dll': ['libwinpthread-1.dll'],
                       'libwinpthread-1.dll': ['kernel32.dll']}
            with patch('scripts.build_desktop.windows_imports', side_effect=lambda p: imports[p.name]), \
                 patch('scripts.build_desktop.run') as run:
                run.return_value.stdout = '15.2.0\n'
                bundle_windows_runtime(vendor, toolchain)
                provenance = json.loads((vendor / 'provenance.json').read_text())
                self.assertEqual(set(provenance['binaries']), set(hashes) | {'libgcc_s_seh-1.dll', 'libwinpthread-1.dll'})
                for name, digest in provenance['binaries'].items():
                    self.assertEqual(hashlib.sha256((vendor / 'bin' / name).read_bytes()).hexdigest(), digest)
                (vendor / 'bin/libgcc_s_seh-1.dll').write_bytes(b'altered')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    bundle_windows_runtime(vendor, toolchain)
            with patch('scripts.build_desktop.windows_imports', return_value=['private.dll']):
                with self.assertRaisesRegex(ValueError, 'Unapproved'):
                    bundle_windows_runtime(vendor, toolchain)

    def test_macos_floor_uses_minos_and_excludes_linker_tool_version(self):
        modern = 'cmd LC_BUILD_VERSION\ncmdsize 32\nplatform 1\nminos 11.0\nsdk 15.5\nntools 1\ntool LD\nversion 1167.5\n'
        legacy = 'cmd LC_VERSION_MIN_MACOSX\nversion 10.13\nsdk 12.1\n'
        self.assertEqual(macho_minimum_versions(modern + legacy), ['11.0', '10.13'])

    def test_source_download_checksum_and_archive_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            destination = cache / 'extracted'
            with patch('scripts.build_ffmpeg_vendor.urlopen', return_value=io.BytesIO(b'wrong content')):
                with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                    prepare_source('fixture', {'url': 'https://example.com/source', 'sha256': '0' * 64}, cache, destination)
            self.assertFalse(destination.exists())
            archive = cache / 'fixture.tar.gz'
            with tarfile.open(archive, 'w:gz') as bundle:
                member = tarfile.TarInfo('../escape')
                member.size = 4
                bundle.addfile(member, io.BytesIO(b'data'))
            with self.assertRaises(tarfile.FilterError):
                prepare_source('fixture', {'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}, cache, destination)
            self.assertFalse((cache / 'escape').exists())

    def test_vendor_rejects_traversal_collisions_and_unexpected_data(self):
        for names in [('bin/../../secret',), ('bin/FFmpeg', 'bin/ffmpeg'), ('config.json',), ('bin/evil\\file',), ('/bin/ffmpeg',), ('licenses/CON.txt',), ('bin/./ffmpeg',)]:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as directory:
                archive, destination = Path(directory) / 'vendor.zip', Path(directory) / 'vendor'
                with zipfile.ZipFile(archive, 'w') as bundle:
                    for name in names:
                        # ZipInfo otherwise rewrites backslashes on Windows before
                        # the malicious path ever reaches our validation code.
                        entry = zipfile.ZipInfo()
                        entry.filename = name
                        bundle.writestr(entry, b'data')
                with self.assertRaises(ValueError):
                    unpack_vendor(archive, destination)
                self.assertFalse(destination.exists())

    def test_three_installer_gate_accepts_unsigned_and_rejects_mixed_or_corrupt_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write(target, signed=False, commit='a' * 40):
                name = desktop_asset_name(__version__, target)
                artifact = root / name
                artifact.write_bytes(b'fixture-installer')
                digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
                (root / (name + '.sha256')).write_text(f'{digest}  {name}\n', encoding='ascii')
                (root / (name + '.build.json')).write_text(json.dumps({
                    'version': __version__, 'target': target, 'artifact': name,
                    'signed': signed, 'dirty': False, 'sha256': digest, 'commit': commit,
                    'smoke': {'status': 'passed'}, 'bundle_files': [{'path': 'main'}],
                }), encoding='utf-8')
            for target in TARGETS:
                write(target)
            verify_set(root, 'a' * 40)
            write(TARGETS[-1], signed=True)
            with self.assertRaises(ValueError):
                verify_set(root)
            write(TARGETS[-1], commit='b' * 40)
            with self.assertRaises(ValueError):
                verify_set(root)
            write(TARGETS[-1])
            (root / desktop_asset_name(__version__, TARGETS[-1])).write_bytes(b'corrupted')
            with self.assertRaises(ValueError):
                verify_set(root)

    def test_vendor_unpack_rejects_empty_encrypted_and_unsupported_compression(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty_zip = root / 'empty.zip'
            with zipfile.ZipFile(empty_zip, 'w'):
                pass
            with self.assertRaises(ValueError):
                unpack_vendor(empty_zip, root / 'out-empty')

            encrypted_zip = root / 'enc.zip'
            with zipfile.ZipFile(encrypted_zip, 'w') as bundle:
                bundle.writestr('provenance.json', b'{}')
            real_infolist = zipfile.ZipFile.infolist

            def encrypted_infolist(self_zip):
                items = real_infolist(self_zip)
                items[0].flag_bits |= 0x1
                return items

            with patch.object(zipfile.ZipFile, 'infolist', encrypted_infolist):
                with self.assertRaisesRegex(ValueError, 'Encrypted'):
                    unpack_vendor(encrypted_zip, root / 'out-enc')

            bzip_zip = root / 'bzip.zip'
            with zipfile.ZipFile(bzip_zip, 'w') as bundle:
                entry = zipfile.ZipInfo('provenance.json')
                entry.compress_type = zipfile.ZIP_BZIP2
                bundle.writestr(entry, b'{}')
            with self.assertRaisesRegex(ValueError, 'Unsupported compression'):
                unpack_vendor(bzip_zip, root / 'out-bzip')

    def test_windows_installer_mutex_and_ci_media_contracts(self):
        import ctypes
        from unittest.mock import MagicMock
        from auto_reframe_core.platform_profile import PlatformProfile, register_installer_mutex

        repo = Path(__file__).resolve().parents[1]
        iss_bytes = (repo / 'packaging' / 'windows.iss').read_bytes()
        self.assertTrue(iss_bytes.startswith(b'\xef\xbb\xbf'))
        iss_text = iss_bytes.decode('utf-8-sig')
        self.assertIn(r'AppMutex=AutoReframeVideosDesktop,Global\AutoReframeVideosDesktop', iss_text)
        self.assertIn('ChineseTraditional.isl', iss_text)

        fake_kernel32 = MagicMock()
        last_err = {'val': 5}
        fake_kernel32.CreateMutexW.side_effect = [101, 0]
        with (
            patch('auto_reframe_core.platform_profile.current_platform', return_value=PlatformProfile('win32', 'nt', 4)),
            patch.object(ctypes, 'WinDLL', return_value=fake_kernel32, create=True),
            patch.object(ctypes, 'set_last_error', create=True),
            patch.object(ctypes, 'get_last_error', side_effect=lambda: last_err['val'], create=True),
        ):
            register_installer_mutex()
        names = [call.args[2] for call in fake_kernel32.CreateMutexW.call_args_list]
        self.assertEqual(names, ['AutoReframeVideosDesktop', r'Global\AutoReframeVideosDesktop'])

        for workflow_name in ('ci.yml', 'release.yml'):
            workflow = (repo / '.github' / 'workflows' / workflow_name).read_text(encoding='utf-8')
            self.assertIn('--require-gui --require-ffmpeg', workflow)
            self.assertIn('brew install ffmpeg-full', workflow)
            self.assertIn('choco install ffmpeg', workflow)

    def test_build_requirements_do_not_pin_conflicting_pefile_version(self):
        repo = Path(__file__).resolve().parents[1]
        requirements = (repo / 'packaging' / 'requirements-build.txt').read_text(encoding='utf-8')
        self.assertIn('pefile==', requirements)
        self.assertNotIn('pefile==2024.8.26', requirements)

    def test_validate_vendor_and_smoke_bundle_enforce_licenses_metadata_and_clean_logs(self):
        import stat
        from scripts.build_desktop import validate_vendor
        from scripts.verify_desktop import smoke_bundle

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vendor = root / 'vendor'
            (vendor / 'bin').mkdir(parents=True)
            (vendor / 'licenses').mkdir(parents=True)
            for tool in ('ffmpeg', 'ffprobe'):
                (vendor / 'bin' / tool).write_bytes(tool.encode())
            required_licenses = [
                'FFmpeg.txt', 'x264.txt', 'x265.txt', 'freetype.txt', 'harfbuzz.txt',
                'zlib.txt', 'Python.txt', 'Tcl.txt', 'Tk.txt',
            ]
            for name in required_licenses:
                (vendor / 'licenses' / name).write_text('L' * 120, encoding='utf-8')
            binaries = {
                tool: hashlib.sha256((vendor / 'bin' / tool).read_bytes()).hexdigest()
                for tool in ('ffmpeg', 'ffprobe')
            }
            provenance = {
                'target': 'macos-arm64',
                'version': '8.0.1',
                'source_url': 'https://example.com/ffmpeg.tar.gz',
                'build_recipe_url': 'https://example.com/recipe',
                'corresponding_sources': {
                    'ffmpeg': 'https://example.com/ffmpeg.tar.gz',
                    'x264': 'https://example.com/x264.tar.gz',
                    'x265': 'https://example.com/x265.tar.gz',
                },
                'binaries': binaries,
            }
            (vendor / 'provenance.json').write_text(json.dumps(provenance), encoding='utf-8')

            def fake_run(*cmd, **_kwargs):
                arg = cmd[1] if len(cmd) > 1 else ''
                if cmd[0] == 'otool':
                    return subprocess.CompletedProcess(cmd, 0, stdout='tool:\n\t/usr/lib/libSystem.B.dylib\n', stderr='')
                if cmd[0] == 'lipo':
                    return subprocess.CompletedProcess(cmd, 0, stdout='arm64\n', stderr='')
                if arg == '-buildconf':
                    return subprocess.CompletedProcess(cmd, 0, stdout='--enable-gpl\n', stderr='')
                if arg == '-encoders':
                    return subprocess.CompletedProcess(cmd, 0, stdout='libx264 libx265 aac h264_videotoolbox hevc_videotoolbox\n', stderr='')
                if arg == '-decoders':
                    return subprocess.CompletedProcess(cmd, 0, stdout='png\n', stderr='')
                if arg == '-filters':
                    return subprocess.CompletedProcess(cmd, 0, stdout='drawtext scale crop pad overlay split colorchannelmixer\n', stderr='')
                return subprocess.CompletedProcess(cmd, 0, stdout='ok\n', stderr='')

            with patch('scripts.build_desktop.run', side_effect=fake_run):
                validate_vendor(vendor, 'macos-arm64')
                (vendor / 'licenses' / 'freetype.txt').unlink()
                with self.assertRaisesRegex(ValueError, 'Missing license: freetype.txt'):
                    validate_vendor(vendor, 'macos-arm64')

            report = root / 'smoke.json'

            def leave_threads_log(*_args, **_kwargs):
                report.write_text(json.dumps({'status': 'passed'}), encoding='utf-8')
                report.with_suffix('.threads.log').write_text('leftover', encoding='utf-8')
                return subprocess.CompletedProcess([], 0)

            with patch('scripts.verify_desktop.subprocess.run', side_effect=leave_threads_log):
                with self.assertRaisesRegex(RuntimeError, 'threads diagnostic log'):
                    smoke_bundle(root / 'app', 'local-linux', report)

            special_zip = root / 'fifo.zip'
            with zipfile.ZipFile(special_zip, 'w') as bundle:
                entry = zipfile.ZipInfo('bin/pipe')
                entry.external_attr = (stat.S_IFIFO | 0o644) << 16
                bundle.writestr(entry, b'')
            with self.assertRaisesRegex(ValueError, 'Special file'):
                unpack_vendor(special_zip, root / 'out-fifo')

            bomb_zip = root / 'bomb.zip'
            with zipfile.ZipFile(bomb_zip, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr('licenses/big.txt', b'A' * 200000)
            with self.assertRaisesRegex(ValueError, 'compression ratio'):
                unpack_vendor(bomb_zip, root / 'out-bomb')
