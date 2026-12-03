"""Native desktop build orchestration with explicit resources and provenance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from auto_reframe_core.platform_profile import desktop_target, desktop_asset_name
from auto_reframe_core.version import __version__
from scripts.desktop_icons import write_icons


def run(*command, **kwargs):
    return subprocess.run(command, check=True, cwd=ROOT, **kwargs)


def create_dmg(source, artifact):
    """Retry only transient DiskImages contention, with a bounded backoff."""
    command = ['hdiutil', 'create', '-volname', 'Auto Reframe Videos',
               '-srcfolder', str(source), '-format', 'UDZO', str(artifact)]
    artifact = Path(artifact)
    for attempt in range(4):
        artifact.unlink(missing_ok=True)
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=120)
        if result.returncode == 0:
            return
        diagnostic = (result.stderr or '') + (result.stdout or '')
        if 'resource busy' not in diagnostic.casefold() or attempt == 3:
            print(diagnostic, file=sys.stderr, flush=True)
            raise subprocess.CalledProcessError(result.returncode, command,
                                                output=result.stdout, stderr=result.stderr)
        print(f'DiskImages is busy; retry {attempt + 1}/3', flush=True)
        time.sleep(2 ** attempt)


WINDOWS_RUNTIME_DLLS = {'libgcc_s_seh-1.dll', 'libstdc++-6.dll', 'libwinpthread-1.dll'}
WINDOWS_SYSTEM_DLLS = {'kernel32.dll', 'msvcrt.dll', 'ucrtbase.dll', 'user32.dll', 'gdi32.dll',
    'advapi32.dll', 'shell32.dll', 'ole32.dll', 'oleaut32.dll', 'ws2_32.dll', 'bcrypt.dll',
    'secur32.dll', 'crypt32.dll', 'winmm.dll', 'version.dll', 'psapi.dll', 'shlwapi.dll',
    'imm32.dll', 'setupapi.dll', 'd3d11.dll', 'dxgi.dll', 'dxva2.dll', 'dwmapi.dll',
    'mf.dll', 'mfplat.dll', 'mfuuid.dll', 'strmiids.dll', 'cfgmgr32.dll', 'avrt.dll', 'ntdll.dll',
    'normaliz.dll', 'comdlg32.dll', 'comctl32.dll', 'avicap32.dll', 'avifil32.dll'}


def windows_imports(path):
    import pefile
    pe = pefile.PE(str(path))
    try:
        return [entry.dll.decode('ascii').lower() for entry in
                getattr(pe, 'DIRECTORY_ENTRY_IMPORT', []) + getattr(pe, 'DIRECTORY_ENTRY_DELAY_IMPORT', [])]
    finally:
        pe.close()


def system_dll(name):
    return name in WINDOWS_SYSTEM_DLLS or name.startswith(('api-ms-win-', 'ext-ms-win-'))


def bundle_windows_runtime(vendor, toolchain):
    """Copy only approved, actually imported MinGW runtimes beside the tools."""
    vendor, toolchain = Path(vendor), Path(toolchain)
    provenance_path = vendor / 'provenance.json'
    provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    pending, visited = ['ffmpeg.exe', 'ffprobe.exe'], set()
    runtime = {}
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        dependencies = windows_imports(vendor / 'bin' / name)
        unapproved = sorted({dll for dll in dependencies
                             if not system_dll(dll) and dll not in WINDOWS_RUNTIME_DLLS})
        if unapproved:
            raise ValueError('Unapproved FFmpeg runtime dependencies: ' + ', '.join(unapproved))
        for dependency in dependencies:
            if system_dll(dependency):
                continue
            if dependency not in WINDOWS_RUNTIME_DLLS:
                raise ValueError('Unapproved FFmpeg runtime dependency: ' + dependency)
            path = vendor / 'bin' / dependency
            if not path.exists():
                shutil.copy2(toolchain / 'mingw64' / 'bin' / dependency, path)
            elif dependency not in provenance['binaries']:
                raise ValueError('Existing runtime DLL has no provenance hash')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            previous = provenance['binaries'].get(dependency)
            if previous and previous != digest:
                raise ValueError('Runtime DLL checksum mismatch')
            provenance['binaries'][dependency] = digest
            runtime[dependency] = digest
            pending.append(dependency)
    if runtime:
        compiler = run(str(toolchain / 'mingw64/bin/gcc.exe'), '-dumpfullversion', capture_output=True, text=True).stdout.strip()
        provenance['windows_runtime'] = {'gcc_version': compiler, 'binaries': runtime,
                                        'origin': 'Native MSYS2 MinGW64 toolchain; licenses/ contains its notices'}
        provenance_path.write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')


def validate_vendor(vendor, target):
    """Require audited static FFmpeg tools, codecs, filters and redistribution records."""
    vendor = Path(vendor).resolve()
    provenance = json.loads((vendor / 'provenance.json').read_text(encoding='utf-8'))
    if provenance.get('target') != target or not provenance.get('version'):
        raise ValueError('Vendor provenance target/version mismatch')
    def public_url(value):
        parsed = urlparse(str(value))
        return parsed.scheme == 'https' and bool(parsed.hostname) and not any((parsed.username, parsed.password, parsed.query, parsed.fragment))
    for field in ('source_url', 'build_recipe_url'):
        if not public_url(provenance.get(field, '')):
            raise ValueError(f'Missing vendor {field}')
    # x264/x265 turn FFmpeg into a GPL distribution. A corresponding source offer
    # must cover every component, not merely point at an upstream homepage.
    sources = provenance.get('corresponding_sources', {})
    if not isinstance(sources, dict) or any(not public_url(sources.get(name, '')) for name in ('ffmpeg', 'x264', 'x265')):
        raise ValueError('Missing exact corresponding source downloads')
    required_licenses = [
        'FFmpeg.txt', 'x264.txt', 'x265.txt', 'freetype.txt', 'harfbuzz.txt',
        'zlib.txt', 'Python.txt', 'Tcl.txt', 'Tk.txt',
    ]
    if target == 'windows-x64':
        required_licenses.extend(('nvcodec.txt', 'amf.txt', 'vpl.txt'))
    for name in required_licenses:
        if not (vendor / 'licenses' / name).is_file() or (vendor / 'licenses' / name).stat().st_size < 100:
            raise ValueError(f'Missing license: {name}')
    if target == 'windows-x64':
        mingw_licenses = sorted((vendor / 'licenses').glob('mingw-runtime-*.txt'))
        if not mingw_licenses or any(path.stat().st_size == 0 for path in mingw_licenses):
            raise ValueError('Missing license: mingw-runtime-*.txt')
    hashes = provenance.get('binaries', {})
    actual = {p.name for p in (vendor / 'bin').iterdir()}
    suffix = '.exe' if target == 'windows-x64' else ''
    tools = {'ffmpeg' + suffix, 'ffprobe' + suffix}
    allowed = tools | (WINDOWS_RUNTIME_DLLS if target == 'windows-x64' else set())
    if not tools <= actual or not actual <= allowed or set(hashes) != actual:
        raise ValueError('Vendor bin/ must contain the tools and only approved runtime DLLs')
    if target == 'windows-x64' and (actual & WINDOWS_RUNTIME_DLLS):
        if not provenance.get('windows_runtime', {}).get('gcc_version'):
            raise ValueError('Vendor windows_runtime metadata is missing gcc_version')
    for name in sorted(actual):
        path = vendor / 'bin' / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError('Vendor binary checksum mismatch')
        if target.startswith('macos'):
            deps = run('otool', '-L', str(path), capture_output=True, text=True).stdout.splitlines()[1:]
            if any(not line.strip().split(' ')[0].startswith(('/usr/lib/', '/System/Library/')) for line in deps):
                raise ValueError('FFmpeg links to an external non-system library')
            arch = run('lipo', '-archs', str(path), capture_output=True, text=True).stdout.strip()
            if arch != ('arm64' if target.endswith('arm64') else 'x86_64'):
                raise ValueError('FFmpeg CPU architecture mismatch')
        else:
            import pefile
            pe = pefile.PE(str(path))
            try:
                if pe.FILE_HEADER.Machine != 0x8664:
                    raise ValueError('FFmpeg must be Windows x64')
                for entry in getattr(pe, 'DIRECTORY_ENTRY_IMPORT', []) + getattr(pe, 'DIRECTORY_ENTRY_DELAY_IMPORT', []):
                    dll = entry.dll.decode('ascii').lower()
                    if not system_dll(dll) and dll not in actual & WINDOWS_RUNTIME_DLLS:
                        raise ValueError(f'Non-system FFmpeg dependency: {dll}')
            finally:
                pe.close()
    ffmpeg = str(vendor / 'bin' / ('ffmpeg' + suffix))
    configuration = run(ffmpeg, '-buildconf', capture_output=True, text=True)
    conf = configuration.stdout + configuration.stderr
    if '--enable-nonfree' in conf or '--enable-gpl' not in conf:
        raise ValueError('FFmpeg must be redistributable GPL without nonfree components')
    encoders = run(ffmpeg, '-encoders', capture_output=True, text=True).stdout
    required = ['libx264', 'libx265', 'aac'] + (['h264_videotoolbox', 'hevc_videotoolbox'] if target.startswith('macos') else ['h264_nvenc', 'hevc_nvenc', 'h264_amf', 'hevc_amf', 'h264_qsv', 'hevc_qsv'])
    if any(not re.search(r'\b' + name + r'\b', encoders) for name in required):
        raise ValueError('FFmpeg lacks a required encoder')
    decoders = run(ffmpeg, '-decoders', capture_output=True, text=True).stdout
    if not re.search(r'\bpng\b', decoders):
        raise ValueError('FFmpeg lacks the PNG watermark decoder')
    filters = run(ffmpeg, '-filters', capture_output=True, text=True).stdout
    if any(not re.search(r'\b' + name + r'\b', filters) for name in ('drawtext', 'scale', 'crop', 'pad', 'overlay', 'split', 'colorchannelmixer')):
        raise ValueError('FFmpeg lacks a required filter')
    for name in tools:
        run(str(vendor / 'bin' / name), '-version', capture_output=True)
    return provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vendor-dir', type=Path, required=True)
    parser.add_argument('--target', choices=('macos-arm64', 'macos-x64', 'windows-x64'), required=True)
    parser.add_argument('--iscc', default='iscc')
    parser.add_argument('--unsigned', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if desktop_target() != args.target:
        parser.error('Build on the native target OS and CPU')
    import tkinter
    from importlib.metadata import version
    if tkinter.TkVersion != 8.6 or version('tkinterdnd2') != '0.4.3':
        parser.error('Desktop drag/drop requires Tcl/Tk 8.6 and tkinterdnd2 0.4.3')
    vendor = args.vendor_dir.resolve()
    provenance = validate_vendor(vendor, args.target)
    staging = ROOT / 'build' / 'desktop'
    write_icons(staging)
    from importlib.metadata import distribution
    runtime_licenses = staging / 'runtime-licenses'
    if runtime_licenses.exists():
        shutil.rmtree(runtime_licenses)
    runtime_licenses.mkdir(parents=True)
    for package in ('certifi', 'pyinstaller', 'tkinterdnd2'):
        dist = distribution(package)
        licenses = [file for file in (dist.files or []) if file.name.upper().startswith(('LICENSE', 'COPYING'))]
        if not licenses:
            raise RuntimeError('Missing build-runtime license: ' + package)
        for index, file in enumerate(licenses):
            shutil.copyfile(dist.locate_file(file), runtime_licenses / f'{package}-{index}.txt')
    shutil.copyfile(ROOT / "packaging/licenses/tkdnd.txt", runtime_licenses / "tkdnd.txt")
    revision = run('git', 'rev-parse', 'HEAD', capture_output=True, text=True).stdout.strip()
    info = {'version': __version__, 'target': args.target, 'commit': revision,
            'python': sys.version, 'vendor': provenance,
            'dirty': bool(run('git', 'status', '--porcelain', capture_output=True, text=True).stdout.strip()),
            'minimum_os': 'macOS 13.0 (candidate; hardware qualification required)' if args.target.startswith('macos') else 'Windows 10 22H2; Windows 11 preferred'}
    (staging / 'build-info.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    env = dict(os.environ, ARV_VENDOR_DIR=str(vendor), ARV_TARGET=args.target, ARV_METADATA_DIR=str(staging))
    env.pop('APPLE_SIGN_IDENTITY', None)
    run(sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean',
        '--workpath', str(ROOT / 'build' / 'pyinstaller-work'),
        '--distpath', str(ROOT / 'build' / 'frozen'), str(ROOT / 'packaging' / 'desktop.spec'), env=env)
    app = ROOT / 'build' / 'frozen' / 'Auto Reframe Videos'
    if args.target.startswith('macos'):
        app = app.with_suffix('.app')
    from scripts.verify_desktop import verify_bundle, smoke_bundle
    verify_bundle(app, args.target)
    smoke_bundle(app, args.target, staging / 'smoke.json')
    output = ROOT / 'dist' / 'desktop'
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / desktop_asset_name(__version__, args.target)
    if args.target.startswith('macos'):
        dmg_source = staging / 'dmg'
        if dmg_source.exists():
            shutil.rmtree(dmg_source)
        dmg_source.mkdir()
        try:
            shutil.copytree(app, dmg_source / app.name, symlinks=True)
            (dmg_source / 'Applications').symlink_to('/Applications')
            create_dmg(dmg_source, artifact)
        finally:
            shutil.rmtree(dmg_source, ignore_errors=True)
    else:
        run(args.iscc, f'/DAppVersion={__version__}', f'/DBuildRoot={app.parent}', f'/DOutputRoot={output}', str(ROOT / 'packaging' / 'windows.iss'))
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (output / (artifact.name + '.sha256')).write_text(f'{digest}  {artifact.name}\n', encoding='ascii')
    info['bundle_files'] = [
        {'path': str(path.relative_to(app)), 'size': path.stat().st_size,
         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(app.rglob('*')) if path.is_file() and not path.is_symlink()
    ]
    info['artifact'] = artifact.name
    info['sha256'] = digest
    info['signed'] = False
    info['smoke'] = json.loads((staging / 'smoke.json').read_text(encoding='utf-8'))
    (output / (artifact.name + '.build.json')).write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    print(artifact)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
