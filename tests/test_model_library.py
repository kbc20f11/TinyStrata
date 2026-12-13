"""Temporary fixed-model files and real loopback HTTP; no native process or GPU.

create_fixture(Path(tempdir)) is also usable by a private browser QA server.
Nothing in this fixture reads the real user's model/configuration directories.
"""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import http.client
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import model_download as D, model_library as L, model_setup
from serve.frontend import ChatTemplate
from serve.model_profiles import ModelProfiles
from serve.model_switch import ModelControlError, ModelSwitcher
from serve.server import ByteTokenizer, MockEngine, Server, Service, make_handler

QWEN = 'qwen3.6-35b-a3b'
GEMMA = 'gemma-4-26b-a4b-it'
CLOVER = 'clover-35b-a3b-preview'
TIEL = 'tiel-coder-35b-a3b'
INKLING = 'inkling-2-mini'
CATALOG_IDS = {QWEN, GEMMA, CLOVER, TIEL, INKLING, 'lfm2.5-24b-a2b'}


class NoInference(MockEngine):
    def generate(self, *args, **kwargs):
        raise AssertionError('Inference is forbidden in the model-library fixture')


def create_fixture(directory, api_key=''):
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    models = root / 'model-files'
    models.mkdir(exist_ok=True)
    cfg = dict(arch='qwen35moe', model_name=QWEN, backend='cuda', cwd=str(root),
               args=['--model', str(models / D.FIXED_MODEL.filename), '--max-context', 'auto', '--mtp', '3'],
               private_setting='preserve fixture settings')
    config = root / 'config.json'
    config.write_text(json.dumps(cfg), encoding='utf-8')
    with patch.object(model_setup, 'resolve_executable', return_value=None), \
         patch.object(model_setup, 'shared_library_dirs', side_effect=lambda value: value):
        profiles = ModelProfiles(config, cfg)
    tok = ByteTokenizer()
    svc = Service(NoInference(tok, 'forbidden'), tok, ChatTemplate(ROOT / 'serve/chat_template.jinja'))
    svc.api_key = api_key
    api = SimpleNamespace(responses_api=SimpleNamespace(_kept_prompt_tools=(None, None)))
    with patch('serve.model_switch.ModelProfiles', return_value=profiles):
        controller = ModelSwitcher(svc, cfg, config, api)
    svc.models = controller
    return SimpleNamespace(root=root, models=models, profiles=profiles, svc=svc, control=controller)


def install_fixture_download(fixture, model, url, content):
    """Owner-supplied tiny HTTP test artifact; never a public/HuggingFace URL."""
    profile = fixture.profiles.get(model)
    artifact = D.manifest_for_arch(profile.arch, profile.id)
    manifest = D._Manifest('fixture', 'fixture', artifact.filename, len(content), hashlib.sha256(content).hexdigest(), url)
    manager = D.FixedModelDownloader(fixture.models, _manifest=manifest)
    fixture.control._downloads[profile.id] = manager
    return manager


class LibraryTests(unittest.TestCase):
    def setUp(self):
        # Catalog requests can lazily resolve profiles after fixture creation.
        # Keep those metadata-only tests isolated from installed native builds.
        self.enterContext(patch.object(model_setup, 'resolve_executable', return_value=None))
        self.enterContext(patch.object(model_setup, 'shared_library_dirs', side_effect=lambda value: value))
        self.temp = tempfile.TemporaryDirectory(prefix='tinystrata-library-')
        self.addCleanup(self.temp.cleanup)
        self.f = create_fixture(self.temp.name)
        self.addCleanup(self.f.control.close)

    def file(self, artifact=D.FIXED_GEMMA4_MODEL, content=b'model fixture'):
        path = self.f.models / artifact.filename
        path.write_bytes(content)
        return path

    def inventory(self, model=GEMMA):
        return L.inventory(self.f.profiles.get(model), tuple(self.f.profiles._profiles.values()))

    def test_unknown_model_cannot_be_selected_downloaded_or_removed(self):
        for action in (self.f.profiles.get, self.f.control.start, self.f.control.delete,
                       lambda name: self.f.control.download(name, start=True)):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, 'Unknown TinyStrata model'):
                action('unsupported-model')
        self.assertFalse(self.f.control._downloads)

    def test_unknown_architecture_is_rejected_before_setup_or_device_selection(self):
        import run
        from serve import backend, tinyconfig
        path = self.f.root / 'unsupported.json'
        cfg = dict(arch='unsupported-architecture', args=['--model', 'existing.gguf'])
        original = json.dumps(cfg).encode()
        path.write_bytes(original)
        args = SimpleNamespace(model=None, model_family=None, config=path, configure_only=True)
        with patch.object(backend, 'hardware_backend', side_effect=AssertionError('Unexpected device probe')):
            with self.assertRaisesRegex(ValueError, 'Unsupported model architecture'):
                run.prepare(args)
            args.model_family = 'unknown'
            with self.assertRaisesRegex(ValueError, 'Unknown TinyStrata model family'):
                run.prepare(args)
        self.assertEqual(path.read_bytes(), original)
        for action in (tinyconfig.validate, tinyconfig.migrate_settings, backend.configure_backend,
                       lambda cfg: model_setup.configure_download(cfg, path)):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, 'Unsupported .*architecture'):
                action(cfg)
        for lookup in (D.manifest_for_arch, D.projector_for_arch):
            with self.subTest(lookup=lookup), self.assertRaisesRegex(ValueError, 'Unsupported .*architecture'):
                lookup(cfg['arch'])

    def test_unknown_gguf_architecture_is_rejected_from_the_local_header(self):
        model = self.f.root / 'existing.gguf'
        key = b'general.architecture'
        value = b'unsupported-architecture'
        # GGUF v3, no tensors and one string metadata field.
        model.write_bytes(struct.pack('<4sIQQQ', b'GGUF', 3, 0, 1, len(key)) + key +
                          struct.pack('<IQ', 8, len(value)) + value)
        with self.assertRaisesRegex(ValueError, 'Unsupported GGUF model architecture'):
            model_setup.model_architecture(model)

    def test_unknown_saved_ui_family_fails_without_changing_settings_or_starting_a_child(self):
        from ui import launch
        settings = self.f.root / 'runtime/ui/settings.json'
        settings.parent.mkdir(parents=True)
        for saved, family in (('unsupported-model', None), (['invalid'], None), ('qwen36', 'unsupported-model')):
            original = json.dumps({'model_family': saved}).encode()
            settings.write_bytes(original)
            args = SimpleNamespace(api_port=18080, port=3000, model_family=family)
            with self.subTest(saved=saved, family=family), patch('subprocess.Popen') as spawn:
                with self.assertRaisesRegex(ValueError, 'Unknown .*model family'):
                    launch.Launcher(args, ROOT, self.f.root)
                spawn.assert_not_called()
                self.assertEqual(settings.read_bytes(), original)
        self.assertEqual(launch.profile_path(self.f.root / 'runtime', 'qwen36').name, 'config.json')

    def test_catalog_metadata_is_cheap_and_missing_models_stay_downloadable(self):
        with patch('hashlib.file_digest', side_effect=AssertionError('No artifact hashing in catalog')):
            rows = {row['id']: row for row in self.f.control.catalog()}
        self.assertEqual(set(rows), CATALOG_IDS)
        meta = rows[GEMMA]['management']
        self.assertFalse(meta['can_delete']); self.assertTrue(meta['can_download'])
        self.assertEqual(meta['delete_reason'], 'not_downloaded')
        self.assertEqual(meta['download_bytes'], D.FIXED_GEMMA4_MODEL.size + D.FIXED_GEMMA4_MMPROJ.size + D.FIXED_GEMMA4_ASSISTANT.size)
        self.assertEqual(rows[QWEN]['management']['delete_reason'], 'active')
        self.assertEqual(rows[INKLING]['architecture']['input_modalities'], ['text', 'image'])
        self.assertEqual(rows[INKLING]['management']['download_bytes'], D.FIXED_INKLING_MODEL.size + D.FIXED_INKLING_VISION.size)
        self.assertEqual(rows[INKLING]['thinking']['default'], 'medium')

    def test_retired_inkling_iq4_is_unavailable_and_offers_an_iq3_download(self):
        state = self.f.models / 'Inkling-2-Mini-UD-IQ4_XS.gguf'
        state.write_bytes(b'legacy Inkling fixture')
        self.file(D.FIXED_INKLING_VISION, b'vision')
        profile = self.f.profiles.get(INKLING)
        saved = {**profile.config, 'model_source': 'managed', 'args': ['--model', str(state)]}
        self.f.profiles.update(INKLING, model_setup.configure_download(saved, profile.path))
        row = next(row for row in self.f.control.catalog() if row['id'] == INKLING)
        self.assertFalse(row['installed'])
        self.assertFalse(row['management']['complete'])
        self.assertNotIn('update_available', row['management'])
        self.assertTrue(row['management']['can_download'])
        self.assertTrue(row['management']['can_delete'])
        self.assertEqual(row['management']['download_bytes'],
                         D.FIXED_INKLING_MODEL.size + D.FIXED_INKLING_VISION.size)
        self.assertEqual(row['management']['disk_bytes'], len(b'vision'))
        self.assertEqual(row['management']['deletable_bytes'], len(b'vision'))
        self.assertEqual(state.read_bytes(), b'legacy Inkling fixture')

    def test_renamed_inkling_weight_from_a_different_revision_is_incomplete(self):
        self.file(D.FIXED_INKLING_MODEL, b'truncated or renamed weights')
        self.file(D.FIXED_INKLING_VISION, b'vision')
        row = next(row for row in self.f.control.catalog() if row['id'] == INKLING)
        self.assertFalse(row['management']['complete'])
        self.assertTrue(row['management']['can_download'])

    def test_normal_inkling_download_and_removal_leave_retired_iq4_unowned(self):
        new = D.FIXED_INKLING_MODEL
        previous = self.f.models / 'Inkling-2-Mini-UD-IQ4_XS.gguf'
        previous.write_bytes(b'legacy weights')
        current = self.f.models / new.filename
        contents = b'new pinned weights'
        unrelated = self.file(D.LEGACY_INKLING_MODELS[0], b'unowned IQ3 experiment')
        self.enterContext(patch.object(D, 'FIXED_INKLING_MODEL', replace(new, size=len(contents),
                            sha256=hashlib.sha256(contents).hexdigest())))
        profile = self.f.profiles.get(INKLING)
        controller = self.f.control
        config = {**profile.config, 'model_source': 'managed', 'vision_mode': 'no',
                  'inkling_previous_model': previous.name,
                  'args': ['--model', str(previous)]}
        self.f.profiles.update(INKLING, model_setup.configure_download(config, profile.path), save=True)
        active_engine = self.f.svc.engine

        def extract(_path, cache):
            directory = cache / 'tokenizer'
            directory.mkdir(parents=True)
            for fname in model_setup.TOKENIZER_FILES:
                (directory / fname).write_text('fixture', encoding='utf-8')

        with patch.object(model_setup, 'model_architecture', return_value='inkling2_loop'), \
             patch.object(model_setup, '_extract_tokenizer', side_effect=extract):
            # Files on disk take the downloader's same verified worker path.
            current.write_bytes(contents)
            controller.download(INKLING, start=True)
            controller._downloads[INKLING]._thread.join(timeout=3)
            report = controller.download(INKLING)
        self.assertEqual(report['state'], 'ready', report)
        self.assertIs(self.f.svc.engine, active_engine)
        self.assertEqual(controller.active_id, QWEN)
        self.assertTrue(previous.is_file())
        prepared = self.f.profiles.get(INKLING).config
        self.assertEqual(model_setup.model_path(prepared), current)
        self.assertNotIn('inkling_previous_model', prepared)
        row = next(row for row in controller.catalog() if row['id'] == INKLING)
        self.assertTrue(row['installed'])
        self.assertTrue(row['management']['complete'])
        self.assertNotIn('update_ready', row['management'])
        self.assertFalse(row['management']['can_download'])
        self.assertTrue(row['management']['can_delete'])
        self.assertEqual(row['management']['deletable_bytes'], row['management']['disk_bytes'])
        removed = controller.delete(INKLING)
        self.assertGreaterEqual(removed['deleted_bytes'], len(b'new pinned weights'))
        self.assertEqual(previous.read_bytes(), b'legacy weights')
        self.assertFalse(current.exists())
        self.assertEqual(unrelated.read_bytes(), b'unowned IQ3 experiment')

    def test_delete_bundle_partial_and_exact_tokenizer_preserves_unknown_files_and_settings(self):
        model = self.file()
        self.file(D.FIXED_GEMMA4_MMPROJ, b'projector')
        self.file(D.FIXED_GEMMA4_ASSISTANT, b'assistant')
        partial = model.with_name(model.name + '.part'); partial.write_bytes(b'partial')
        info = model.stat()
        identity = f'{model.resolve()}\n{info.st_size}\n{info.st_mtime_ns}'
        cache = self.f.root / 'models' / hashlib.sha256(identity.encode()).hexdigest()[:16] / 'tokenizer'
        cache.mkdir(parents=True)
        for name in (*model_setup.TOKENIZER_FILES, 'merges.json'):
            (cache / name).write_text('fixture', encoding='utf-8')
        unknown = cache / 'personal-note.txt'; unknown.write_text('keep')
        profile = self.f.profiles.get(GEMMA)
        self.f.profiles.update(GEMMA, {**profile.config, 'tokenizer': str(cache)})
        settings = self.f.root / 'config.json'; before = settings.read_bytes()
        history = self.f.root / 'chat-history.sqlite3'; history.write_bytes(b'keep history')
        key = self.f.root / 'search-settings.json'; key.write_text('keep keys')
        plan = self.inventory()
        result = self.f.control.delete(GEMMA)
        self.assertEqual(result['deleted_bytes'], plan.management['reclaimable_bytes'])
        self.assertFalse(model.exists()); self.assertFalse(partial.exists())
        self.assertTrue(unknown.is_file()); self.assertEqual(unknown.read_text(), 'keep')
        self.assertEqual(settings.read_bytes(), before)
        self.assertEqual(history.read_bytes(), b'keep history'); self.assertEqual(key.read_text(), 'keep keys')
        self.assertFalse(next(row for row in result['catalog'] if row['id'] == GEMMA)['installed'])

    def test_partial_only_is_removable_and_redownload_has_fresh_manager(self):
        partial = self.f.models / (D.FIXED_GEMMA4_MODEL.filename + '.part')
        partial.write_bytes(b'partial')
        manager = install_fixture_download(self.f, GEMMA, 'http://127.0.0.1:1/never', b'tiny')
        self.assertEqual(self.f.control.delete(GEMMA)['deleted_bytes'], 7)
        self.assertTrue(manager.closed); self.assertNotIn(GEMMA, self.f.control._downloads)
        self.assertTrue(self.inventory().management['can_download'])

    def test_shared_projector_and_tokenizer_references_are_retained(self):
        clover = self.file(D.FIXED_CLOVER_MODEL, b'clover')
        shared = self.file(D.FIXED_MMPROJ, b'shared projector')
        qwen = self.f.profiles.get(QWEN)
        self.f.profiles.update(QWEN, {**qwen.config, 'vision_mmproj': str(shared)})
        result = self.f.control.delete(CLOVER)
        self.assertFalse(clover.exists()); self.assertEqual(shared.read_bytes(), b'shared projector')
        self.assertEqual(result['retained_shared_bytes'], len(b'shared projector'))

    def test_paused_projector_does_not_grant_deletion_to_an_uninstalled_peer(self):
        model = self.file(D.FIXED_MODEL, b'qwen')
        shared = self.f.models / (D.FIXED_MMPROJ.filename + '.part')
        shared.write_bytes(b'paused projector')
        clover = self.inventory(CLOVER).management
        self.assertFalse(clover['can_delete'])
        self.assertTrue(clover['can_download'])
        self.assertEqual(clover['deletable_bytes'], 0)
        with self.assertRaises(ModelControlError):
            self.f.control.delete(CLOVER)
        part = self.f.models / (D.FIXED_CLOVER_MODEL.filename + '.part')
        part.write_bytes(b'own partial')
        removed = self.f.control.delete(CLOVER)
        self.assertEqual(removed['deleted_bytes'], len(b'own partial'))
        self.assertFalse(part.exists())
        self.assertEqual(shared.read_bytes(), b'paused projector')
        self.assertEqual(model.read_bytes(), b'qwen')

    def test_custom_models_even_at_fixed_filename_are_not_deleted(self):
        model = self.file()
        profile = self.f.profiles.get(GEMMA)
        self.f.profiles.update(GEMMA, {**profile.config, 'model_source': 'local'})
        self.assertEqual(self.inventory().management['delete_reason'], 'custom')
        self.assertIsNone(self.inventory().management['complete'])
        row = next(row for row in self.f.control.catalog() if row['id'] == GEMMA)
        self.assertTrue(row['installed'] and row['management']['complete'] is not False)
        with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
        self.assertTrue(model.exists())
        external = self.f.root / 'my-model.gguf'; external.write_bytes(b'custom')
        cfg = {**profile.config, 'args': ['--model', str(external)]}
        self.f.profiles.update(GEMMA, cfg)
        with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
        self.assertEqual(external.read_bytes(), b'custom')

    def test_owned_hardlink_unlinks_only_managed_name_and_reports_reclaimable_bytes(self):
        model = self.file()
        projector = self.file(D.FIXED_GEMMA4_MMPROJ, b'projector')
        assistant = self.file(D.FIXED_GEMMA4_ASSISTANT, b'assistant')
        alias = self.f.root / 'benchmark-alias.gguf'; os.link(model, alias)
        meta = self.inventory().management
        self.assertTrue(meta['complete']); self.assertGreater(meta['disk_bytes'], 0)
        self.assertTrue(meta['can_delete']); self.assertIsNone(meta['delete_reason'])
        self.assertEqual(meta['hardlinked_bytes'], len(b'model fixture'))
        self.assertEqual(meta['reclaimable_bytes'], len(b'projectorassistant'))
        self.assertEqual(meta['deletable_bytes'], len(b'model fixtureprojectorassistant'))
        row = next(row for row in self.f.control.catalog() if row['id'] == GEMMA)
        self.assertTrue(row['installed'] and row['management']['complete'] is not False)
        result = self.f.control.delete(GEMMA)
        self.assertEqual(result['deleted_bytes'], meta['disk_bytes'])
        self.assertEqual(alias.read_bytes(), b'model fixture'); self.assertFalse(model.exists())
        self.assertEqual(alias.stat().st_nlink, 1)
        self.assertFalse(projector.exists()); self.assertFalse(assistant.exists())
        self.assertFalse(list(self.f.models.glob('.tinystrata-delete-*')))

    def test_clover_hardlink_is_removable_with_shared_projector_retained(self):
        model = self.file(D.FIXED_CLOVER_MODEL, b'clover')
        projector = self.file(D.FIXED_MMPROJ, b'shared projector')
        alias = self.f.root / 'clover-benchmark-alias.gguf'; os.link(model, alias)
        qwen = self.f.profiles.get(QWEN)
        self.f.profiles.update(QWEN, {**qwen.config, 'vision_mmproj': str(projector)})
        meta = self.inventory(CLOVER).management
        self.assertTrue(meta['complete']); self.assertTrue(meta['can_delete'])
        self.assertEqual(meta['reclaimable_bytes'], 0)
        self.assertEqual(meta['deletable_bytes'], len(b'clover'))
        self.assertEqual(meta['hardlinked_bytes'], len(b'clover'))
        result = self.f.control.delete(CLOVER)
        self.assertEqual(result['deleted_bytes'], len(b'clover'))
        self.assertEqual(result['retained_shared_bytes'], len(b'shared projector'))
        self.assertFalse(model.exists()); self.assertEqual(alias.read_bytes(), b'clover')
        self.assertEqual(projector.read_bytes(), b'shared projector')

    def test_hardlinked_partial_file_and_tokenizer_do_not_touch_external_aliases(self):
        model = self.file()
        partial = model.with_name(model.name + '.part'); partial.write_bytes(b'partial')
        alias = self.f.root / 'partial-alias'; os.link(partial, alias)
        info = model.stat()
        identity = f'{model.resolve()}\n{info.st_size}\n{info.st_mtime_ns}'
        cache = self.f.root / 'models' / hashlib.sha256(identity.encode()).hexdigest()[:16] / 'tokenizer'
        cache.mkdir(parents=True)
        tokenizer = cache / 'tokenizer.json'; tokenizer.write_bytes(b'tokenizer')
        token_alias = self.f.root / 'tokenizer-alias'; os.link(tokenizer, token_alias)
        profile = self.f.profiles.get(GEMMA)
        self.f.profiles.update(GEMMA, {**profile.config, 'tokenizer': str(cache)})
        plan = self.inventory()
        self.assertEqual(plan.management['hardlinked_bytes'], len(b'partialtokenizer'))
        L.delete_files(plan)
        self.assertFalse(partial.exists()); self.assertFalse(tokenizer.exists())
        self.assertEqual(alias.read_bytes(), b'partial'); self.assertEqual(token_alias.read_bytes(), b'tokenizer')

    def test_hardlink_count_change_after_inventory_is_rejected_before_staging(self):
        model = self.file(); plan = self.inventory()
        alias = self.f.root / 'new-alias'; os.link(model, alias)
        with self.assertRaises(L.UnsafeModelPath): L.delete_files(plan)
        self.assertEqual(model.read_bytes(), b'model fixture'); self.assertEqual(alias.read_bytes(), b'model fixture')
        self.assertFalse(list(self.f.models.glob('.tinystrata-delete-*')))

    def test_another_profiles_explicit_vision_model_reference_is_shared(self):
        model = self.file()
        qwen = self.f.profiles.get(QWEN)
        self.f.profiles.update(QWEN, {**qwen.config, 'vision': {'model': str(model)}})
        self.assertEqual(self.inventory().management['delete_reason'], 'shared')
        with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
        self.assertTrue(model.exists())

    def test_active_rejected_even_unloaded_and_all_conflicts_leave_files_untouched(self):
        model = self.file()
        for name in (QWEN, 'qwen36'):
            with self.assertRaises(ModelControlError) as raised: self.f.control.delete(name)
            self.assertEqual(raised.exception.status, 409)
        for field, value in (('_requests', 1), ('_busy', True), ('_closed', True)):
            setattr(self.f.control, field, value)
            with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
            setattr(self.f.control, field, False if isinstance(value, bool) else 0)
            self.assertTrue(model.exists())
        manager = install_fixture_download(self.f, GEMMA, 'http://127.0.0.1:1/never', b'tiny')
        manager._state = 'verifying'
        with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
        manager._state = 'idle'
        for lock in (self.f.svc.fifo, self.f.svc.install_lock):
            lock.acquire()
            try:
                with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
            finally: lock.release()
        self.assertTrue(model.exists())

    def test_staging_failure_rolls_back_before_any_unlink(self):
        a = self.file(); b = self.file(D.FIXED_GEMMA4_ASSISTANT)
        original = Path.rename
        def fail(path, target):
            if path == b: raise PermissionError('fixture locked file')
            return original(path, target)
        with patch.object(Path, 'rename', fail), self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
        self.assertEqual(a.read_bytes(), b'model fixture'); self.assertEqual(b.read_bytes(), b'model fixture')
        self.assertFalse(list(self.f.models.glob('.tinystrata-delete-*')))

    def test_changed_file_between_inventory_and_removal_is_rejected(self):
        model = self.file(); plan = self.inventory()
        model.write_bytes(b'replaced content')
        with self.assertRaises(L.UnsafeModelPath): L.delete_files(plan)
        self.assertEqual(model.read_bytes(), b'replaced content')

    def test_partial_unlink_failure_restores_every_remaining_staged_file(self):
        model = self.file(); projector = self.file(D.FIXED_GEMMA4_MMPROJ, b'projector')
        assistant = self.file(D.FIXED_GEMMA4_ASSISTANT, b'assistant')
        manager = install_fixture_download(self.f, GEMMA, 'http://127.0.0.1:1/never', b'tiny')
        manager._state = 'ready'
        original = Path.unlink
        def fail(path, *args, **kwargs):
            if path.name.startswith('.tinystrata-delete-') and path.name.endswith('-1'):
                raise PermissionError('fixture transient unlink failure')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'unlink', fail), self.assertRaises(ModelControlError) as raised:
            self.f.control.delete(GEMMA)
        self.assertEqual(raised.exception.status, 500)
        self.assertIn(f'deleting {len(b"model fixture")} bytes', str(raised.exception))
        self.assertFalse(model.exists())
        self.assertEqual(projector.read_bytes(), b'projector'); self.assertEqual(assistant.read_bytes(), b'assistant')
        self.assertFalse(list(self.f.models.glob('.tinystrata-delete-*')))
        self.assertTrue(manager.closed); self.assertNotIn(GEMMA, self.f.control._downloads)

    def test_rollback_does_not_overwrite_a_concurrently_recreated_file(self):
        self.file(); projector = self.file(D.FIXED_GEMMA4_MMPROJ, b'projector')
        original = Path.unlink
        def fail(path, *args, **kwargs):
            if path.name.startswith('.tinystrata-delete-') and path.name.endswith('-1'):
                projector.write_bytes(b'newer user file')
                raise PermissionError('fixture occupied restoration destination')
            return original(path, *args, **kwargs)
        with patch.object(Path, 'unlink', fail), self.assertRaises(ModelControlError) as raised:
            self.f.control.delete(GEMMA)
        self.assertIn('1 undeleted files remain', str(raised.exception))
        self.assertEqual(projector.read_bytes(), b'newer user file')
        staged = list(self.f.models.glob('.tinystrata-delete-*'))
        self.assertEqual(len(staged), 1); self.assertEqual(staged[0].read_bytes(), b'projector')

    def test_ready_downloader_with_live_worker_blocks_deletion(self):
        model = self.file()
        manager = install_fixture_download(self.f, GEMMA, 'http://127.0.0.1:1/never', b'tiny')
        manager._state = 'ready'
        manager._thread = SimpleNamespace(is_alive=lambda: True, join=lambda timeout: None)
        try:
            self.assertEqual(self.f.control._library_conflict(), 'downloading')
            with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
            self.assertTrue(model.exists())
        finally: manager._thread = None

    def test_symlink_file_and_parent_refuse_deletion(self):
        target = self.f.root / 'unmanaged.gguf'; target.write_bytes(b'keep')
        path = self.f.models / D.FIXED_GEMMA4_MODEL.filename
        try: path.symlink_to(target)
        except OSError: self.skipTest('Host does not permit symlink creation')
        self.assertEqual(self.inventory().management['delete_reason'], 'unsafe_path')
        with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
        self.assertEqual(target.read_bytes(), b'keep')

    @unittest.skipUnless(os.name == 'nt', 'Windows junction containment')
    def test_junction_managed_directory_is_rejected(self):
        outside = self.f.root / 'outside'; outside.mkdir()
        target = outside / D.FIXED_GEMMA4_MODEL.filename; target.write_bytes(b'keep')
        self.f.models.rmdir()
        command = ['cmd', '/c', 'mklink', '/J', str(self.f.models), str(outside)]
        created = subprocess.run(command, capture_output=True)
        if created.returncode: self.skipTest('Junction fixture unavailable')
        try:
            self.assertEqual(self.inventory().management['delete_reason'], 'unsafe_path')
            with self.assertRaises(ModelControlError): self.f.control.delete(GEMMA)
            self.assertEqual(target.read_bytes(), b'keep')
        finally: self.f.models.rmdir()  # Remove the verified junction itself, never recurse.

    def test_admission_cannot_overlap_delete_transaction(self):
        self.file()
        entered, release, admitted = threading.Event(), threading.Event(), threading.Event()
        original = L.delete_files
        def held(plan):
            entered.set(); self.assertTrue(release.wait(3)); return original(plan)
        with patch.object(L, 'delete_files', held):
            deletion = threading.Thread(target=lambda: self.f.control.delete(GEMMA)); deletion.start()
            self.assertTrue(entered.wait(3))
            def request():
                with self.f.control.admit(): admitted.set()
            admission = threading.Thread(target=request); admission.start()
            self.assertFalse(admitted.wait(.05)); release.set()
            deletion.join(3); admission.join(3)
            self.assertFalse(deletion.is_alive()); self.assertTrue(admitted.is_set())


class LibraryHTTPTests(unittest.TestCase):
    # Only these route tests start a small CPU-only loopback HTTP listener.
    setUp = LibraryTests.setUp
    file = LibraryTests.file
    def start_http(self):
        self.httpd = Server(('127.0.0.1', 0), make_handler(self.f.svc))
        self.worker = threading.Thread(target=self.httpd.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        self.worker.start()
        self.addCleanup(lambda: (self.httpd.shutdown(), self.worker.join(3), self.httpd.server_close()))

    def http(self, method='POST', body=None, headers=None, path='/v1/model/delete'):
        connection = http.client.HTTPConnection('127.0.0.1', self.httpd.server_port, timeout=3)
        try:
            connection.request(method, path, json.dumps(body) if body is not None else None,
                               {'Content-Type': 'application/json', **(headers or {})})
            response = connection.getresponse(); return response.status, json.loads(response.read())
        finally: connection.close()

    def test_unknown_model_returns_404_before_loading_across_dialects(self):
        self.start_http()
        for path, body in (('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'test'}]}),
                           ('/v1/responses', {'input': 'test'}),
                           ('/v1/messages', {'messages': [{'role': 'user', 'content': 'test'}], 'max_tokens': 16})):
            with self.subTest(path=path), patch.object(self.f.svc, 'load') as load:
                status, result = self.http(path=path, body={'model': 'unsupported-model', **body})
                self.assertEqual(status, 404, result)
                self.assertIn('model not found', json.dumps(result))
                load.assert_not_called()

    def test_shared_settings_are_bound_to_the_displayed_model(self):
        svc = self.f.svc
        svc.model = QWEN
        current, other = (self.f.profiles.get(model).shared_path for model in (QWEN, TIEL))
        svc.shared_path = str(current)
        self.start_http()
        defaults = {'temperature': .1, 'reasoning_budget_tokens': 0}
        status, data = self.http(path='/settings', body={'model': QWEN, 'defaults': defaults})
        self.assertEqual(status, 200, data)
        # An older tab may still show a different model with the same architecture.
        for stale in ({'temperature': .8}, None):
            status, data = self.http(path='/settings', body={'model': TIEL, 'defaults': stale})
            self.assertEqual(status, 409, data)
            self.assertEqual(json.loads(current.read_text(encoding='utf-8')), defaults)
            self.assertFalse(other.exists())
        self.assertEqual(self.http(method='GET', path='/settings'),
                         (200, {'model': QWEN, 'shared': True, 'defaults': defaults}))
        # Clients predating the model field can still clear the active defaults.
        self.assertEqual(self.http(path='/settings', body={'defaults': None})[0], 200)
        self.assertFalse(current.exists())
        # A tab can also survive an API restart on a single profile.
        svc.models = None
        self.assertEqual(self.http(path='/settings', body={'model': TIEL, 'defaults': defaults})[0], 409)
        self.assertFalse(current.exists())
        self.assertEqual(self.http(path='/settings', body={'model': QWEN, 'defaults': defaults})[0], 200)
        self.assertEqual(svc.shared, defaults)

    def test_route_auth_origin_media_type_and_exact_model_only_body(self):
        model = self.file(); self.f.svc.api_key = 'fixture-key'; self.start_http()
        self.assertEqual(self.http(body={'model': GEMMA})[0], 401)
        auth = {'Authorization': 'Bearer fixture-key'}
        self.assertEqual(self.http(body={'model': GEMMA}, headers={**auth, 'Origin': 'http://foreign.invalid'})[0], 403)
        self.assertEqual(self.http(body={'model': GEMMA}, headers={**auth, 'Content-Type': 'text/plain'})[0], 415)
        for body in ({}, {'model': '../outside'}, {'model': GEMMA, 'path': str(model)}, {'model': False}):
            self.assertEqual(self.http(body=body, headers=auth)[0], 400)
            self.assertTrue(model.is_file())
        status, data = self.http(body={'model': GEMMA}, headers=auth)
        self.assertEqual(status, 200, data); self.assertEqual(data['model_id'], GEMMA)
        self.assertFalse(model.exists()); self.assertEqual({row['id'] for row in data['catalog']}, CATALOG_IDS)

    def test_control_route_does_not_admit_itself_and_busy_rejects_over_http(self):
        model = self.file(); self.start_http()
        self.f.control._requests = 1
        self.assertEqual(self.http(body={'model': GEMMA})[0], 409)
        self.f.control._requests = 0
        self.assertEqual(self.http(body={'model': QWEN})[0], 409)
        self.assertEqual(self.http(method='GET', path='/v1/models')[0], 200)
        self.assertEqual(self.http(body={'model': GEMMA})[0], 200)
        self.assertFalse(model.exists()); self.assertEqual(self.f.control._requests, 0)

    def test_hardlinked_managed_name_can_be_deleted_over_http_without_deleting_alias(self):
        model = self.file(D.FIXED_CLOVER_MODEL, b'clover')
        alias = self.f.root / 'external-clover-alias'; os.link(model, alias)
        self.start_http()
        status, catalog = self.http(method='GET', path='/v1/models')
        self.assertEqual(status, 200)
        management = next(row for row in catalog['data'] if row['id'] == CLOVER)['management']
        self.assertTrue(management['can_delete'])
        self.assertEqual(management['deletable_bytes'], len(b'clover'))
        self.assertEqual(management['reclaimable_bytes'], 0)
        status, result = self.http(body={'model': CLOVER})
        self.assertEqual(status, 200, result)
        self.assertEqual(result['deleted_bytes'], len(b'clover'))
        self.assertFalse(model.exists()); self.assertEqual(alias.read_bytes(), b'clover')
        self.assertEqual(alias.stat().st_nlink, 1)
        self.assertFalse(next(row for row in result['catalog'] if row['id'] == CLOVER)['installed'])

    def test_inkling_deletion_removes_managed_vision_even_when_disabled(self):
        weights = self.file(D.FIXED_INKLING_MODEL, b'weights')
        self.enterContext(patch.object(D, 'FIXED_INKLING_MODEL',
                                       replace(D.FIXED_INKLING_MODEL, size=weights.stat().st_size)))
        vision = self.file(D.FIXED_INKLING_VISION, b'vision')
        partial = vision.with_name(vision.name + '.part')
        partial.write_bytes(b'partial')
        profile = self.f.profiles.get(INKLING)
        self.f.profiles.update(INKLING, {**profile.config, 'vision_mode': 'no'})
        self.start_http()
        status, catalog = self.http(method='GET', path='/v1/models')
        self.assertEqual(status, 200, catalog)
        row = next(row for row in catalog['data'] if row['id'] == INKLING)
        self.assertEqual(row['architecture']['input_modalities'], ['text'])
        self.assertEqual(row['management']['download_bytes'], D.FIXED_INKLING_MODEL.size)
        self.assertTrue(row['management']['complete'])
        self.assertEqual(row['management']['deletable_bytes'], len(b'weightsvisionpartial'))
        status, result = self.http(body={'model': INKLING})
        self.assertEqual(status, 200, result)
        self.assertEqual(result['deleted_bytes'], len(b'weightsvisionpartial'))
        self.assertFalse(any(path.exists() for path in (weights, vision, partial)))
        row = next(row for row in result['catalog'] if row['id'] == INKLING)
        self.assertTrue(row['management']['can_download'])


if __name__ == '__main__': unittest.main()
