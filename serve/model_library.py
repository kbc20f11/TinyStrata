"""Bounded deletion of fixed managed model files; never recursively delete a directory.

Configuration, credentials, history, native executables and arbitrary local
models are outside this manifest. Catalog reads only metadata, never GGUF data.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat
import uuid

from serve.model_download import (FIXED_GEMMA4_ASSISTANT, FIXED_QWEN4_ENGRAM, FIXED_QWEN4_PROJECTOR,
                                 manifest_for_arch, projector_for_arch)
from serve.intel_gemma_mtp import assistant_path, wants_assistant
from serve.model_setup import (QWEN4_PACK_MANIFEST, TOKENIZER_FILES, qwen4_pack_files,
                               qwen4_artifacts_ready, qwen4_pack_path, qwen4_projector_asset_ready, qwen4_projector_ready)
from serve.tinyconfig import wants_vision_assets


class UnsafeModelPath(ValueError):
    pass


def _absolute(path):
    return Path(os.path.abspath(Path(path).expanduser()))


def _key(path):
    return os.path.normcase(str(_absolute(path)))


def _configured(cfg, value):
    if not value or not isinstance(value, str):
        return None
    path = Path(value).expanduser()
    return _absolute(path if path.is_absolute() else Path(cfg.get('cwd') or '.') / path)


def _argument(cfg, flag):
    args = cfg.get('args') or []
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def artifacts(profile):
    result = [manifest_for_arch(profile.arch, profile.id)]
    if profile.arch == 'qwen4exp':
        if wants_vision_assets(profile.config):
            return (*result, FIXED_QWEN4_ENGRAM, FIXED_QWEN4_PROJECTOR)
        return (*result, FIXED_QWEN4_ENGRAM)
    projector = projector_for_arch(profile.arch, profile.id)
    if profile.config.get('backend') == 'sycl':
        include_projector = wants_vision_assets(profile.config)
    else:
        include_projector = (profile.arch not in ('clover_moe', 'inkling2_loop') or
                             wants_vision_assets(profile.config))
    if projector is not None and include_projector:
        result.append(projector)
    if profile.arch == 'gemma4' and (profile.config.get('backend') != 'sycl' or wants_assistant(profile.config)):
        result.append(FIXED_GEMMA4_ASSISTANT)
    return tuple(result)


def _artifact_path(profile, directory, artifact):
    cfg = profile.config
    if artifact in (FIXED_QWEN4_ENGRAM, FIXED_QWEN4_PROJECTOR):
        return directory / artifact.filename
    if artifact == FIXED_GEMMA4_ASSISTANT:
        if cfg.get('backend') == 'sycl':
            return assistant_path({**cfg, 'download_dir': str(directory)})
        configured = _argument(cfg, '--draft-model') or cfg.get('draft_model')
    else:
        vision = cfg.get('vision') if isinstance(cfg.get('vision'), dict) else {}
        configured = cfg.get('vision_mmproj') or vision.get('mmproj')
    return _configured(cfg, configured) or directory / artifact.filename


def _references(profile):
    cfg = profile.config
    vision = cfg.get('vision') if isinstance(cfg.get('vision'), dict) else {}
    values = [_argument(cfg, '--model'), cfg.get('tokenizer')]
    if cfg.get('backend') == 'sycl':
        directory = _absolute(profile.path.parent / 'model-files')
        manifests = artifacts(profile)
        primary = directory / manifests[0].filename
        selected = _configured(cfg, values[0])
        managed = cfg.get('model_source') != 'local' and (selected is None or _key(selected) == _key(primary))
        # A deleted managed profile still keeps its settings. Reserve shared
        # assets only while its model or resumable transfer is on disk.
        paths = set()
        if not managed or primary.is_file() or primary.with_name(primary.name + '.part').is_file():
            paths = {_key(_artifact_path(profile, directory, artifact)) for artifact in manifests[1:]}
            if cfg.get('vision_mode', 'no') != 'no':
                values.extend((vision.get('mmproj'), vision.get('model')))
    else:
        paths = set()
        values.extend((_argument(cfg, '--draft-model'), cfg.get('draft_model'), cfg.get('vision_mmproj'),
                       cfg.get('inkling_vision'), cfg.get('qwen4_engram'), cfg.get('qwen4_pack'), cfg.get('qwen4_mtp_pack'),
                       vision.get('mmproj'), vision.get('model')))
    return paths | {_key(path) for value in values if (path := _configured(cfg, value)) is not None}


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode, info.st_nlink)


def _no_link(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise UnsafeModelPath('A managed model path is a symbolic link or junction; it was left unchanged')
    return info


def _checked(path, root):
    path, root = _absolute(path), _absolute(root)
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise UnsafeModelPath('A model file is outside its managed directory') from None
    if not relative.parts:
        raise UnsafeModelPath('A model file must not name its managed directory')
    current = root
    for part in (None, *relative.parts):
        if part is not None:
            current = current / part
        try:
            info = _no_link(current)
        except FileNotFoundError:
            return None
        if current != path and not stat.S_ISDIR(info.st_mode):
            raise UnsafeModelPath('A managed model parent is not a directory')
    if not stat.S_ISREG(info.st_mode) or info.st_nlink < 1:
        raise UnsafeModelPath('A managed model entry is not a regular file')
    return info


@dataclass(frozen=True)
class ManagedFile:
    path: Path
    root: Path
    signature: tuple
    size: int
    shared: bool = False
    links: int = 1


@dataclass
class Inventory:
    management: dict
    files: tuple[ManagedFile, ...]


def inventory(profile, peers):
    directory = _absolute(profile.path.parent / 'model-files')
    manifests = artifacts(profile)
    primary = directory / manifests[0].filename
    selected = _configured(profile.config, _argument(profile.config, '--model'))
    managed = profile.config.get('model_source') != 'local' and (selected is None or _key(selected) == _key(primary))
    intel = profile.config.get('backend') == 'sycl'
    metadata = dict(source='managed' if managed else 'local', can_delete=False, delete_reason=None,
                    disk_bytes=0, deletable_bytes=0, reclaimable_bytes=0, shared_bytes=0, hardlinked_bytes=0,
                    download_bytes=sum(a.size for a in manifests),
                    complete=False, can_download=False)
    # Readiness is independent of permission to remove a file. In particular,
    # benchmark hardlinks and custom paths can still be fully usable models.
    availability = []
    for index, artifact in enumerate(manifests):
        fixed_path = directory / artifact.filename
        path = (selected or fixed_path) if index == 0 else _artifact_path(profile, directory, artifact)
        try:
            present = path.is_file()
            size = path.stat().st_size if present else 0
            check_size = managed and (profile.arch == 'qwen4exp' or index == 0 and profile.arch == 'inkling2_loop'
                                      or intel and _key(path) == _key(fixed_path))
            required_size = artifact.size if check_size else None
            valid = present and (required_size is None or required_size == size)
            if artifact == FIXED_QWEN4_PROJECTOR:
                ready = qwen4_projector_asset_ready if profile.config.get('vision_mode') == 'no' else qwen4_projector_ready
                valid = valid and ready(profile.config, profile.path)
            availability.append(valid)
            metadata['disk_bytes'] += size
        except OSError:
            availability.append(False)
    metadata['complete'] = all(availability) and (profile.arch != 'qwen4exp' or
                                                qwen4_artifacts_ready(profile.config, profile.path))
    metadata['can_download'] = not metadata['complete'] and managed
    if not managed:
        # No fixed-bundle readiness assertion for arbitrary user model setups;
        # existing primary availability still decides picker eligibility.
        metadata['complete'] = None
        metadata['delete_reason'] = 'custom'
        return Inventory(metadata, ())
    others = tuple(peer for peer in peers if peer.id != profile.id)
    references = set().union(*(_references(peer) for peer in others))
    # Qwen3.6 and Clover share one projector. During a paused download
    # neither profile necessarily names it yet. Only a model with its own
    # weights (or their partial) can own the projector, and it must keep
    # both the final file and the resumable .part for any other such model.
    projector = projector_for_arch(profile.arch, profile.id)
    if projector is not None:
        for peer in others:
            if (projector_for_arch(peer.arch, peer.id) != projector or
                    _key(peer.path.parent) != _key(profile.path.parent)):
                continue
            other = directory / manifest_for_arch(peer.arch, peer.id).filename
            if (not (primary.is_file() or primary.with_name(primary.name + '.part').is_file()) or
                    other.is_file() or other.with_name(other.name + '.part').is_file()):
                references.add(_key(directory / projector.filename))
                break
    owned_artifacts = list(manifests)
    if profile.arch == 'qwen4exp' and not intel:
        from serve import proofread_model
        if proofread_model.include_in_download(profile.config):
            # The companion belongs to managed Qwen4. Its absence must not
            # disqualify a working installation from the chat picker.
            owned_artifacts.append(proofread_model.MODEL)
            metadata['proofread_installed'] = proofread_model.model_installed(profile.path)
            metadata['proofread_bytes'] = proofread_model.MODEL.size
            metadata['download_bytes'] += proofread_model.MODEL.size
    if intel or profile.arch in ('inkling2_loop', 'qwen4exp'):
        # Optional managed assets remain owned after disabling their capability.
        projector = projector_for_arch(profile.arch, profile.id)
        if projector is not None and projector not in owned_artifacts:
            owned_artifacts.append(projector)
        if profile.arch == 'gemma4' and FIXED_GEMMA4_ASSISTANT not in owned_artifacts:
            owned_artifacts.append(FIXED_GEMMA4_ASSISTANT)
    files = {}
    def add(path, root, shared=False, expected_size=None):
        info = _checked(path, root)
        if info is not None and (expected_size is None or info.st_size == expected_size):
            files[_key(path)] = ManagedFile(path, root, _signature(info), info.st_size, shared, info.st_nlink)
        return info
    try:
        primary_shared = False
        for artifact in owned_artifacts:
            path = directory / artifact.filename
            shared = _key(path) in references
            primary_shared |= path == primary and shared
            add(path, directory, shared)
            # The downloader owns only this exact resumable suffix.
            add(path.with_name(path.name + '.part'), directory, shared)
        # Tokenizer ownership is the same path/size/mtime identity used by
        # prepare_installed_model(). Unknown or stale cache folders stay put.
        primary_info = _checked(primary, directory)
        if profile.arch == 'qwen4exp':
            from serve.model_setup import QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST, qwen4_mtp_pack_path
            pack = qwen4_pack_path(profile.path, sycl=intel)
            shared = _key(pack) in references or _key(pack / 'tokenizer') in references
            for name in (*qwen4_pack_files(sycl=intel), QWEN4_PACK_MANIFEST):
                add(pack / name, pack.parent, shared)
            draft = qwen4_mtp_pack_path(profile.path, sycl=intel)
            for name in (*QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST):
                add(draft / name, pack.parent, shared or _key(draft) in references)
        elif primary_info is not None:
            identity = f'{primary.resolve()}\n{primary_info.st_size}\n{primary_info.st_mtime_ns}'
            cache_root = _absolute(profile.path.parent / 'models')
            cache = cache_root / hashlib.sha256(identity.encode()).hexdigest()[:16] / 'tokenizer'
            configured = _configured(profile.config, profile.config.get('tokenizer'))
            if configured is not None and _key(configured) == _key(cache):
                shared = _key(cache) in references
                for filename in (*TOKENIZER_FILES, 'merges.json'):
                    add(cache / filename, cache_root, shared)
        metadata['disk_bytes'] = sum(file.size for file in files.values())
        if profile.arch == 'inkling2_loop' and profile.config.get('inkling_previous_model'):
            from serve.model_download import LEGACY_INKLING_MODELS
            previous = next((asset for asset in LEGACY_INKLING_MODELS
                             if asset.filename == profile.config['inkling_previous_model']), None)
            if previous is not None:
                path = directory / previous.filename
                add(path, directory, _key(path) in references, expected_size=previous.size)
        metadata['shared_bytes'] = sum(file.size for file in files.values() if file.shared)
        metadata['hardlinked_bytes'] = sum(file.size for file in files.values() if file.links > 1)
        metadata['deletable_bytes'] = sum(file.size for file in files.values() if not file.shared)
        # Unlinking an owned name is safe even when another name references its
        # inode. Such an unlink does not free the data while that link survives.
        metadata['reclaimable_bytes'] = sum(file.size for file in files.values() if not file.shared and file.links == 1)
        metadata['delete_reason'] = 'shared' if primary_shared else None if any(not file.shared for file in files.values()) else 'not_downloaded'
        metadata['can_delete'] = metadata['delete_reason'] is None
        metadata['can_download'] = not metadata['complete'] or metadata.get('proofread_installed') is False
    except (OSError, UnsafeModelPath):
        metadata['delete_reason'] = 'unsafe_path'
        metadata['can_delete'] = metadata['can_download'] = False
        return Inventory(metadata, ())
    return Inventory(metadata, tuple(files.values()))


@contextmanager
def _pin_directories(paths):
    """On Windows deny directory rename/junction replacement during staging."""
    if os.name != 'nt':
        yield
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handles = []
    directories = {parent for path in paths for parent in _absolute(path).parents}
    try:
        for directory in sorted(directories, key=lambda item: len(item.parts)):
            if not directory.exists():
                continue
            _no_link(directory)
            # FILE_READ_ATTRIBUTES; FILE_SHARE_READ|WRITE, deliberately no DELETE.
            handle = create(str(directory), 0x80, 3, None, 3, 0x02000000 | 0x00200000, None)
            if handle == ctypes.c_void_p(-1).value:
                raise OSError(ctypes.get_last_error(), 'Cannot safely lock a managed model directory')
            handles.append(handle)
            _no_link(directory)
        yield
    finally:
        for handle in reversed(handles):
            close(handle)


def delete_files(plan):
    """Unlink exact owned names (including hardlinks); failed staging restores them.

    Return logical bytes of removed entries, not promised filesystem space freed.
    No write/truncate touches the inode or any other hardlink's contents.
    """
    if not plan.management['can_delete']:
        raise ValueError('This model has no safely removable managed files')
    files = [file for file in plan.files if not file.shared]
    token = uuid.uuid4().hex
    staged = []
    def restore_pending():
        failures = 0
        for file, temporary in reversed(staged):
            if os.path.lexists(temporary):
                if os.path.lexists(file.path):
                    failures += 1  # Never overwrite a newer file to restore an old one.
                    continue
                try:
                    temporary.rename(file.path)
                except OSError:
                    failures += 1
        return failures
    with _pin_directories(file.path for file in files):
        try:
            for index, file in enumerate(files):
                info = _checked(file.path, file.root)
                if info is None or _signature(info) != file.signature:
                    raise UnsafeModelPath('Model files changed while removing them; retry from the model list')
                if getattr(info, 'st_file_attributes', 0) & 1:
                    raise PermissionError('A managed model file is read-only; it was left unchanged')
                staged_path = file.path.with_name(f'.tinystrata-delete-{token}-{index}')
                file.path.rename(staged_path)
                staged.append((file, staged_path))
                moved = _checked(staged_path, file.root)
                # Rename can update ctime, so compare stable identity/data fields.
                if moved is None or _signature(moved)[:4] != file.signature[:4]:
                    raise UnsafeModelPath('A model file changed during removal; it was left unchanged')
        except BaseException:
            if restore_pending():
                raise OSError('Removal staging failed; some undeleted files could not be restored and remain in their private staging names') from None
            raise
        removed = 0
        try:
            for file, temporary in staged:
                current = _checked(temporary, file.root)
                if current is None or _signature(current)[:4] != file.signature[:4]:
                    raise UnsafeModelPath('A staged model file changed during removal')
                temporary.unlink()
                removed += file.size
        except BaseException as error:
            failures = restore_pending()
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            note = f'{failures} undeleted files remain in private staging names' if failures else 'all remaining undeleted files were restored'
            raise OSError(f'Removal stopped after deleting {removed} bytes; {note}: {error}') from None
    # Keep empty cache directories: deleting only explicit manifest files also
    # avoids a junction race during a separate directory-cleanup pass.
    return removed
