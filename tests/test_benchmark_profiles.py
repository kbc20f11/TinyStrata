"""CPU-only benchmark profile migration tests; no services, files or GPU work."""
import copy
import importlib.util
import json
import io
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import config, tinyconfig

spec = importlib.util.spec_from_file_location("benchmark_profile_test_module", ROOT / "benchmark/run.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
CASES = json.loads((ROOT / "benchmark/cases.json").read_text(encoding="utf-8"))


def original(model):
    cfg = {"arch": bench.model_definition(model)[1], "exe": "engine.exe", "tokenizer": "tokenizer",
           "args": ["--model", "model.gguf", "--max-context", "32768", "--chunk", "512"],
           "vision": {"exe": "vision.exe", "mmproj": "projector.gguf", "model": "model.gguf"}}
    if model == "gemma":
        cfg["args"] += ["--draft-model", "draft.gguf"]
    return cfg


def controlled(model):
    return bench.controlled_config(original(model), model, ROOT / "unused-test-output", 18001, CASES)


class BenchmarkProfileMigration(unittest.TestCase):
    def test_low_vram_is_not_a_pending_image_start(self):
        for cfg in ({"vision": {"gpu": True}}, {"arch": bench.INKLING_MODEL[1], "inkling_vision": "encoder"}):
            service = object.__new__(bench.Service)
            service.cfg = cfg
            service.process = Mock()
            service.process.poll.return_value = None
            service.json = Mock(return_value={"loaded": True, "images": False, "vision_paused_reason": "low_vram"})
            with self.assertRaisesRegex(ValueError, "VRAM不足"):
                service.ready(1)
            service.json.assert_called_once()

    def test_saved_profile_starts_unactivated_models_without_changing_source(self):
        for model in bench.benchmark_models('all', saved_profile=True):
            with self.subTest(model=model):
                before = original(model)
                before.update(model_bootstrap=True, lazy_load=True,
                              sampling={'temperature': .37, 'top_k': 17})
                snapshot = copy.deepcopy(before)
                cfg = bench.saved_config(before, model, ROOT / 'unused-private-output', 18019, CASES)
                self.assertNotIn('model_bootstrap', cfg)
                self.assertNotIn('lazy_load', cfg)
                for key in ('args', 'sampling', 'vision'):
                    self.assertEqual(cfg[key], snapshot[key])
                self.assertEqual(before, snapshot)

    def test_standard_profile_already_starts_unactivated_models(self):
        for model in bench.MODELS:
            with self.subTest(model=model):
                before = original(model)
                before.update(model_bootstrap=True, lazy_load=True)
                snapshot = copy.deepcopy(before)
                cfg = bench.controlled_config(before, model, ROOT / 'unused-private-output', 18019, CASES)
                self.assertNotIn('model_bootstrap', cfg)
                self.assertNotIn('lazy_load', cfg)
                self.assertEqual(before, snapshot)

    def test_saved_profile_preserves_native_sampler_vision_and_source(self):
        before = original('clover')
        before.update(api_key='private-production-key', backend='hip', enable_thinking=False,
                      sampling={'temperature': .37, 'top_p': .91, 'presence_penalty': .2, 'penalty_last_n': 128},
                      env={'STRATA_IQ_MT_MIN': '2', 'STRATA_API_KEY': 'private-key',
                           'tinystrata_api_key': 'private-key'}, vision_mode='gpu')
        before['args'] += ['--kv-type', 'fp8-mma', '--mtp', '0', '--vision', '--cpu-threads', '7']
        snapshot = copy.deepcopy(before)
        cfg = bench.saved_config(before, 'clover', ROOT / 'unused-private-output', 18019, CASES)
        self.assertEqual(cfg['args'], before['args'])
        self.assertEqual(cfg['sampling'], before['sampling'])
        self.assertEqual(cfg['vision'], before['vision'])
        self.assertFalse(cfg['enable_thinking'])
        self.assertEqual(cfg['env']['STRATA_IQ_MT_MIN'], '2')
        self.assertNotIn('api_key', cfg)
        self.assertNotIn('STRATA_API_KEY', cfg['env'])
        self.assertNotIn('tinystrata_api_key', cfg['env'])
        self.assertEqual(cfg['port'], 18019)
        cfg['vision']['gpu'] = False
        cfg['sampling']['temperature'] = 9
        self.assertEqual(before, snapshot)

    def test_api_keys_do_not_reach_benchmark_or_engine_override_report(self):
        import argparse
        for key in ('STRATA_API_KEY', 'TINYSTRATA_API_KEY', 'tinystrata_api_key'):
            self.assertNotIn(key, bench.child_environment({key: 'private'}))
            with self.assertRaises(argparse.ArgumentTypeError) as error:
                bench.engine_environment(f'{key}=private')
            self.assertNotIn('private', str(error.exception))

    def test_saved_profile_registry_and_generation_counts_are_separate(self):
        self.assertEqual(bench.benchmark_models('all'), list(bench.MODELS))
        self.assertEqual(bench.benchmark_models('all', True), [*bench.MODELS, 'tiel'])
        with self.assertRaisesRegex(ValueError, 'Unsupported benchmark model'):
            bench.benchmark_models('unknown')
        with self.assertRaises(ValueError): bench.benchmark_models('tiel')
        self.assertEqual(bench.generation_passes(False), (1, 2))
        self.assertEqual(bench.generation_passes(True), (1,))

    def test_qwen4_v3_preserves_both_shards_and_uses_application_settings(self):
        self.assertEqual(bench.benchmark_models('qwen4', v3=True), ['qwen4'])
        self.assertNotIn('qwen4', bench.benchmark_models('all', v3=True))
        with self.assertRaisesRegex(ValueError, 'application-default v3'):
            bench.benchmark_models('qwen4', v2=True)
        source = original('qwen4')
        source.update(backend='cuda', qwen4_engram='engram.gguf', qwen4_pack='pack',
                      reasoning_effort='xhigh', tokenizer='pack/tokenizer')
        source['args'] += ['--mtp', '0']
        with self.assertRaisesRegex(ValueError, 'managed CUDA or Windows HIP profile'):
            bench.controlled_config(source, 'qwen4', ROOT / 'unused', 18019, CASES)
        cfg = bench.controlled_config(source, 'qwen4', ROOT / 'unused', 18019, CASES,
                                      application_defaults=True)
        self.assertEqual((cfg['reasoning_effort'], cfg['enable_thinking'], cfg['vision_mode']), ('high', True, 'no'))
        self.assertNotIn('vision', cfg)
        self.assertEqual(config.value_of(cfg, 'kv_type'), 'auto')
        paths = bench.assets(cfg)
        for expected in ('model.gguf', 'engram.gguf', 'dense.bin', 'expert-profile-40x256.bin', 'ready.json'):
            self.assertIn(expected, [path.name for path in paths])
        self.assertEqual(cfg['qwen4_pack'], str(ROOT / 'pack'))
        hip_source = {**source, 'backend': 'hip', 'hip_ordinal': 1}
        hip_cfg = bench.controlled_config(hip_source, 'qwen4', ROOT / 'unused', 18019, CASES,
                                          application_defaults=True)
        self.assertEqual((hip_cfg['backend'], hip_cfg['hip_ordinal']), ('hip', 1))
        self.assertEqual(hip_cfg['args'], cfg['args'])
        request = bench.request_body('qwen4', 'text', 32, CASES, thinking=None, sampling=cfg['sampling'])
        self.assertNotIn('enable_thinking', request)
        self.assertNotIn('reasoning_effort', request)
        self.assertEqual(request['model'], 'qwen4-35b-a3b')
        self.assertEqual(source['reasoning_effort'], 'xhigh')

    def test_qwen4_v3_checks_effective_kv_and_drafting(self):
        info = {'arch': 'qwen4exp', 'kv': 'int8', 'mtp': 0, 'mtp_max': 0, 'spec': 2,
                'drafting': 'off', 'lookup_draft': 0, 'max_context': 32768, 'images': False}
        health = {'model': 'qwen4-35b-a3b', 'loaded': True, 'images': False, 'max_context': 32768}
        cfg = {'arch': 'qwen4exp', 'vision_mode': 'no', 'args': []}
        self.assertEqual(bench.validate_qwen4_engine(bench.engine_snapshot(info), health, cfg), 32768)
        for change in ({'kv': 'fp16'}, {'mtp_max': 2}, {'lookup_draft': 1}, {'arch': 'qwen35moe'}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'managed Vision mode'):
                bench.validate_qwen4_engine(bench.engine_snapshot({**info, **change}), health, cfg)
        cfg.update(vision_mode='gpu', vision={'gpu': True})
        with self.assertRaisesRegex(ValueError, 'managed Vision mode'):
            bench.validate_qwen4_engine(bench.engine_snapshot(info), health, cfg)
        self.assertEqual(bench.validate_qwen4_engine(bench.engine_snapshot({**info, 'vision': 1, 'images': True}),
                                                    {**health, 'images': True}, cfg), 32768)
        cfg['model_source'] = 'managed'
        info.update(vision=1, images=True, mtp=1, mtp_max=2, drafting='mtp')
        self.assertEqual(bench.validate_qwen4_engine(bench.engine_snapshot(info),
                                                    {**health, 'images': True}, cfg), 32768)
        with self.assertRaisesRegex(ValueError, 'MTP1'):
            bench.validate_qwen4_engine(bench.engine_snapshot({**info, 'mtp': 0}),
                                        {**health, 'images': True}, cfg)
        bench.validate_qwen4_drafts({'drafts_offered': 7, 'drafts_accepted': 5}, allow_drafts=True)
        bench.validate_qwen4_drafts({'drafts_offered': 0, 'drafts_accepted': 0}, allow_drafts=False)
        for offered, accepted, allow in ((1, 0, False), (0, 1, True), (True, 0, True), (None, 0, True)):
            with self.subTest(offered=offered, accepted=accepted, allow=allow), self.assertRaises(ValueError):
                bench.validate_qwen4_drafts({'drafts_offered': offered, 'drafts_accepted': accepted}, allow_drafts=allow)

    def test_qwen4_v3_uses_the_managed_draft_and_records_its_files(self):
        from serve.model_setup import QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft = root / 'pack' / 'mtp'
            draft.mkdir(parents=True)
            for name in (*QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST):
                (draft / name).write_text('sample', encoding='utf-8')
            source = original('qwen4')
            source.update(backend='hip', model_source='managed', cwd=str(root),
                          qwen4_engram='engram.gguf', qwen4_pack='pack', qwen4_mtp_pack='pack/mtp',
                          vision_mode='gpu')
            cfg = bench.controlled_config(source, 'qwen4', root / 'out', 18019, CASES,
                                          application_defaults=True)
            self.assertEqual(bench.qwen4_runtime.mtp_depth(cfg), 1)
            self.assertTrue(bench.qwen4_runtime.mtp_q4_head(cfg))
            self.assertEqual(bench.qwen4_runtime.mtp_pack(cfg), draft)
            self.assertEqual({p.name for p in bench.assets(cfg) if p.parent == draft},
                             {*QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST})
            source['args'] += ['--mtp', '0']
            text_only = bench.controlled_config(source, 'qwen4', root / 'out', 18019, CASES,
                                                application_defaults=True)
            self.assertEqual(bench.qwen4_runtime.mtp_depth(text_only), 0)
            self.assertIsNone(bench.qwen4_runtime.mtp_pack(text_only))

    def test_qwen4_v3_renders_its_own_settings_in_the_report(self):
        report = {'protocol': 'tinystrata-bench-v3-qwen4', 'complete': False, 'runs': 4,
                  'standard': True, 'qwen4_extension': True,
                  'models': {'qwen4': {'vision_mode': 'gpu', 'resolved_mtp': 1, 'runs': []}}}
        text = bench.render_report(report)
        self.assertIn('Short generation uses MTP1.', text)
        self.assertIn('GPU Vision encoder stays resident', text)
        report['models']['qwen4']['mtp_position_limit'] = 32768
        self.assertIn('within the 32,768-position limit. Images use causal generation.', bench.render_report(report))

    def test_qwen4_v3_allows_text_drafts_only_within_reported_limit(self):
        original = dict(backend='sycl', mtp=1, mtp_max=2)
        extended = bench.engine_snapshot({**original, 'mtp_position_limit': 32768})
        self.assertEqual(bench.qwen4_mtp_position_limit(original), 2048)
        self.assertEqual(bench.qwen4_mtp_position_limit(extended), 32768)
        for info, category, prompt_tokens, expected in (
                (original, 'generation', 512, True), (original, 'input_4k', 4096, False),
                (extended, 'input_4k', 4096, True), (extended, 'input_16k', 16384, True),
                (extended, 'generation', 32766, True), (extended, 'generation', 32767, False),
                (extended, 'image', 1024, False), ({**extended, 'mtp': 0}, 'generation', 1024, False),
                ({**original, 'backend': 'hip'}, 'input_4k', 4096, False),
                ({**extended, 'backend': 'cuda'}, 'input_4k', 4096, True),
                ({**extended, 'backend': 'hip'}, 'input_16k', 16384, True),
                ({**extended, 'backend': 'hip'}, 'image', 1024, False)):
            with self.subTest(info=info, category=category, prompt_tokens=prompt_tokens):
                self.assertEqual(bench.qwen4_case_allows_drafts(info, category, prompt_tokens), expected)
        for limit in (0, True, '32768', 8000, 65536):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'MTP position limit'):
                bench.qwen4_mtp_position_limit({**original, 'mtp_position_limit': limit})
        with self.assertRaisesRegex(ValueError, 'MTP position limit'):
            bench.qwen4_mtp_position_limit({**extended, 'mtp': 0})

    def test_qwen4_mtp_may_follow_reported_context_only_on_cuda_and_hip(self):
        for backend in ('cuda', 'hip'):
            for capacity in (65536, 131072, 196608, 262144):
                with self.subTest(backend=backend, capacity=capacity):
                    info = dict(backend=backend, mtp=1, mtp_max=2, max_context=capacity,
                                mtp_position_limit=capacity)
                    self.assertEqual(bench.qwen4_mtp_position_limit(info), capacity)
                    self.assertTrue(bench.qwen4_case_allows_drafts(info, 'generation', capacity - 2))
                    self.assertFalse(bench.qwen4_case_allows_drafts(info, 'generation', capacity - 1))
                    self.assertFalse(bench.qwen4_case_allows_drafts(info, 'image', 4096))
                    self.assertEqual(bench.qwen4_mtp_position_limit({**info, 'mtp_position_limit': 32768}), 32768)
        info = dict(backend='hip', mtp=1, mtp_max=2, max_context=262144, mtp_position_limit=262144)
        self.assertEqual(bench.qwen4_mtp_position_limit(
            {k: v for k, v in info.items() if k != 'backend'}), 262144)
        for change in ({'backend': 'sycl'}, {'backend': 'unknown'}, {'mtp': 0},
                       {'max_context': 65536}, {'mtp_position_limit': 131072},
                       {'max_context': 524288, 'mtp_position_limit': 524288},
                       {'max_context': True, 'mtp_position_limit': True},
                       {'max_context': '262144'}, {'mtp_position_limit': '262144'}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'MTP position limit'):
                bench.qwen4_mtp_position_limit({**info, **change})

    def test_qwen4_v3_keeps_the_installed_vision_mode_and_image_defaults(self):
        for mode in ('gpu', 'cpu'):
            with self.subTest(mode=mode):
                source = original('qwen4')
                source.update(backend='cuda', qwen4_engram='engram.gguf', qwen4_pack='pack', vision_mode=mode)
                source['args'] += ['--mtp', '0']
                cfg = bench.controlled_config(source, 'qwen4', ROOT / 'unused', 18019, CASES,
                                              application_defaults=True)
                self.assertEqual(cfg['vision_mode'], mode)
                self.assertIs(cfg['vision']['gpu'], mode == 'gpu')
                self.assertIn('--vision', cfg['args'])
                self.assertEqual(bench.image_encoder(cfg), 'external')
                self.assertIn(ROOT / 'projector.gguf', bench.assets(cfg))
                request = bench.request_body('qwen4', [{'type': 'text', 'text': CASES['image_prompt']}], None,
                                             CASES, thinking=None, sampling=cfg['sampling'])
                self.assertNotIn('max_tokens', request)
                self.assertNotIn('enable_thinking', request)
                self.assertNotIn('reasoning_effort', request)

    def test_saved_sampler_overrides_clover_protocol_without_replacing_workload_controls(self):
        sampling = {'temperature': .37, 'top_k': 17, 'penalty_last_n': 128,
                    'seed': 9, 'max_tokens': 99999, 'strata_checkpoint': True}
        request = bench.request_body('clover', 'question', 32, CASES, thinking=False, sampling=sampling)
        self.assertEqual((request['temperature'], request['top_k'], request['penalty_last_n']), (.37, 17, 128))
        self.assertEqual((request['seed'], request['max_tokens'], request['strata_checkpoint']), (1234, 32, False))
        self.assertFalse(request['enable_thinking'])
        self.assertEqual(sampling['seed'], 9)
        self.assertEqual(bench.request_body('tiel', 'q', 32, CASES)['model'], 'tiel-coder-35b-a3b')

    def test_service_requests_graceful_unload_before_force_cleanup(self):
        events = []
        class Process:
            ended = False
            def poll(self): return 0 if self.ended else None
            def kill(self): events.append('kill_api'); self.ended = True
            def wait(self, timeout): return 0
        service = bench.Service.__new__(bench.Service)
        service.process = Process()
        service.remember = Mock()
        service.stop, service.watcher = Mock(), Mock()
        service.owned, service.lock = {}, threading.Lock()
        service.stdout, service.stderr = io.StringIO(), io.StringIO()
        def json_call(path, body=None, timeout=None):
            events.append(path)
            if path == '/unload': return {'status': 'unloaded'}
            return {'loaded': events.count('/health') == 1}
        service.json = json_call
        with patch.object(bench.psutil, 'wait_procs', return_value=([], [])):
            service.close()
        self.assertLess(events.index('/unload'), events.index('kill_api'))
        self.assertTrue(service.cleanup['graceful_unloaded'])
        self.assertFalse(service.cleanup['forced_fallback'])

    def test_benchmark_requests_are_one_shot_without_parking(self):
        cases = json.loads((ROOT / 'benchmark/cases.json').read_text(encoding='utf-8'))
        for model in bench.MODELS:
            with self.subTest(model=model):
                body = bench.request_body(model, 'fresh input', 128, cases)
                self.assertIs(body['strata_checkpoint'], False)
                self.assertTrue(body['stream'])

    def test_explicit_expert_vram_survives_api_startup_migration(self):
        for model in bench.MODELS:
            with self.subTest(model=model):
                cfg = controlled(model)
                cfg["args"] += ["--expert-vram", "6"]
                after, _ = tinyconfig.migrate_settings(cfg)
                self.assertEqual(config.value_of(after, "expert_vram"), 6)

    def test_explicit_expert_slots_survive_api_startup_migration(self):
        cfg = controlled("qwen")
        cfg["args"] += ["--expert-slots", "64"]
        after, _ = tinyconfig.migrate_settings(cfg)
        at = after["args"].index("--expert-slots")
        self.assertEqual(after["args"][at + 1], "64")

    def test_manual_chunk512_is_not_migrated_to_auto(self):
        for model in bench.MODELS:
            with self.subTest(model=model):
                cfg = controlled(model)
                # A caller may already have protected its fixed Expert budget.
                cfg["memory_policy_version"] = tinyconfig.MEMORY_POLICY_VERSION
                cfg["args"][cfg["args"].index("--chunk") + 1] = "512"
                after, _ = tinyconfig.migrate_settings(cfg)
                self.assertEqual(config.value_of(after, "chunk"), 512)

    def test_markers_follow_the_current_policy_versions(self):
        with patch.object(tinyconfig, "MEMORY_POLICY_VERSION", 17), \
             patch.object(tinyconfig, "CHUNK_POLICY_VERSION", 18), \
             patch.object(tinyconfig, "GENERATION_POLICY_VERSION", 19):
            cfg = controlled("qwen")
            self.assertEqual((cfg.get("memory_policy_version"), cfg.get("chunk_policy_version"),
                              cfg.get("generation_policy_version")), (17, 18, 19))

    def test_sampling_and_automatic_defaults_are_retained_without_mutating_source(self):
        before = original("qwen")
        snapshot = copy.deepcopy(before)
        cfg = bench.controlled_config(before, "qwen", ROOT / "unused-test-output", 18001, CASES)
        cfg["sampling"].update(temperature=0.37, presence_penalty=0.12)
        after, _ = tinyconfig.migrate_settings(cfg)
        self.assertEqual(after["sampling"], cfg["sampling"])
        self.assertEqual(config.value_of(after, "chunk"), "auto")
        self.assertIsNone(config.value_of(after, "expert_vram"))
        self.assertEqual(before, snapshot)


class InklingBenchmarkExtension(unittest.TestCase):
    def original(self):
        return {'arch': 'inkling2_loop', 'model_name': 'inkling-2-mini', 'backend': 'cuda',
                'cwd': str(ROOT), 'exe': 'tinystrata-inkling2.exe', 'tokenizer': 'tokenizer',
                'args': ['--model', 'model.gguf', '--max-context', '32768', '--chunk', '512',
                         '--kv-type', 'fp16', '--draft-model', 'drafter.gguf'],
                'inkling_vision': 'vision.strata', 'vision_mode': 'gpu'}

    def test_inkling_keeps_the_v2_workloads_without_changing_the_existing_roster(self):
        self.assertEqual(bench.benchmark_models('all', v2=True), [*bench.MODELS, 'tiel'])
        self.assertEqual(bench.benchmark_models('inkling', v2=True), ['inkling'])
        self.assertEqual(bench.benchmark_models('inkling', saved_profile=True), ['inkling'])
        for options in ({}, {'intel_text': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                bench.benchmark_models('inkling', **options)
        request = bench.request_body('inkling', 'question', 128, CASES)
        self.assertEqual(request['model'], 'inkling-2-mini')
        self.assertEqual((request['temperature'], request['top_p'], request['top_k']), (1.0, 1.0, 0))
        self.assertEqual((request['seed'], request['max_tokens'], request['strata_checkpoint']), (1234, 128, False))

    def test_inkling_int8_kv_is_cuda_only(self):
        cfg = self.original()
        kv_index = cfg['args'].index('--kv-type') + 1
        cfg['args'][kv_index] = 'int8'
        tinyconfig.validate(cfg)
        cfg['backend'] = 'hip'
        with self.assertRaisesRegex(ValueError, 'HIP route supports auto, fp16 or fp8'):
            tinyconfig.validate(cfg)
        cfg['args'][kv_index] = 'fp8'
        tinyconfig.validate(cfg)

    def test_inkling_maps_the_saved_cpu_thread_count_to_the_expert_pool(self):
        from serve.server import inkling_engine_args

        for backend in ('cuda', 'hip'):
            with self.subTest(backend=backend):
                cfg = {**self.original(), 'backend': backend}
                self.assertNotIn('--threads', inkling_engine_args(cfg))
                cfg['args'] += ['--cpu-threads', '7']
                args = inkling_engine_args(cfg)
                self.assertEqual(args[args.index('--threads') + 1], '7')
                self.assertNotIn('--cpu-threads', args)

    def test_controlled_config_keeps_native_vision_and_rejects_a_missing_payload(self):
        source = self.original()
        with tempfile.TemporaryDirectory() as work:
            source['cwd'] = work
            for name in ('tinystrata-inkling2.exe', 'model.gguf', 'vision.strata'):
                (Path(work) / name).touch()
            snapshot = copy.deepcopy(source)
            cfg = bench.controlled_config(source, 'inkling', Path(work), 18019, CASES)
            tinyconfig.validate(cfg)
            saved_source = copy.deepcopy(source)
            saved_source['args'] = saved_source['args'][:-2]
            saved = bench.saved_config(saved_source, 'inkling', Path(work), 18020, CASES)
            self.assertTrue(all(path.is_file() for path in bench.assets(saved)))
        self.assertEqual(source, snapshot)
        self.assertEqual(config.value_of(cfg, 'kv_type'), 'auto')
        self.assertNotIn('--kv-grow', cfg['args'])
        self.assertNotIn('--mtp', cfg['args'])
        self.assertNotIn('--draft-model', cfg['args'])
        self.assertNotIn('vision', cfg)
        self.assertEqual(bench.image_encoder(cfg), 'native')
        self.assertEqual({p.name for p in bench.assets(cfg)}, {'model.gguf', 'tinystrata-inkling2.exe', 'vision.strata'})
        source.pop('inkling_vision')
        with self.assertRaisesRegex(ValueError, 'native Inkling Vision'):
            bench.controlled_config(source, 'inkling', ROOT / 'unused', 18019, CASES)

    def test_runtime_requires_native_image_support_and_does_not_estimate_cache_bytes(self):
        source = self.original()
        info = dict(arch='inkling2_loop', layers=24, visits=48, backend='cuda', images=True,
                    max_context=32768, drafting='off', kv='fp16', expert_slots=700, expert_total=3072)
        bench.validate_inkling_engine(bench.engine_snapshot(info), source, 32, controlled=True)
        for change in ({'images': False}, {'drafting': 'dspark'}, {'max_context': 16384}, {'visits': 24}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.validate_inkling_engine({**info, **change}, source, 32, controlled=True)
        runs = [dict(complete=True, records=[], startup_engine=info, after_16k_engine=info)]
        cache = bench.aggregate_model(runs)['expert_cache']
        self.assertEqual(cache['startup_engine'], [None])
        self.assertEqual(cache['after_16k_engine_counts'], [{'resident': 700, 'total': 3072}])

    def test_native_memory_is_recorded_and_validated_at_both_measurements(self):
        source = self.original()
        info = dict(arch='inkling2_loop', layers=24, visits=48, backend='cuda', images=True,
                    max_context=131072, drafting='off', kv='k8v8', expert_slots=624, expert_total=3072,
                    expert_cache_bytes=2_822_926_912, expert_cache_mib=2692,
                    expert_cache_full_bytes=14_035_509_248, expert_cache_full_mib=13385,
                    kv_logical_bytes=2_344_353_792, kv_mapped_bytes=2_344_353_792,
                    kv_grow=0, kv_host_bytes=0, kv_committed_rows=131072)
        after = {**info, 'expert_slots': 625, 'expert_cache_bytes': 2_827_405_904, 'expert_cache_mib': 2696}
        for measured in (info, after):
            bench.validate_inkling_engine(bench.engine_snapshot(measured), source, 32, controlled=True)
        runs = [dict(complete=True, records=[], startup_engine=info, after_16k_engine=after)]
        cache = bench.aggregate_model(runs)['expert_cache']
        self.assertEqual(cache['startup_engine'], [info['expert_cache_bytes']])
        self.assertEqual(cache['after_16k_engine'], [after['expert_cache_bytes']])
        self.assertEqual(cache['after_16k_engine_counts'], [{'resident': 625, 'total': 3072}])
        for change in ({'expert_slots': True}, {'expert_cache_full_bytes': 1}, {'expert_cache_mib': 0},
                       {'kv_mapped_bytes': 0}, {'kv_committed_rows': 32768}, {'kv_host_bytes': 4096}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'Inkling'):
                bench.validate_inkling_engine(bench.engine_snapshot({**after, **change}), source, 32,
                                               controlled=True)


class IntelTextBenchmarkVariant(unittest.TestCase):
    def original(self):
        from serve.intel_backend import configure_backend
        return configure_backend({'backend': 'sycl', 'intel_profile': 'b390-qwen36',
            'arch': 'qwen35moe', 'model_name': 'qwen3.6-35b-a3b', 'gpu': 0,
            'exe': 'runtime/tinystrata-intel.exe', 'tokenizer': 'model/tokenizer', 'lib_dirs': ['runtime'],
            'cwd': str(ROOT), 'args': ['--model', 'models/qwen.gguf', '--max-context', 'auto', '--chunk', 'auto',
                                     '--kv-type', 'auto', '--mtp', '3'],
            'sampling': {'temperature': .37, 'presence_penalty': .12}, 'api_key': 'production-key',
            'lazy_load': True, 'model_bootstrap': True, 'history': {'saved': True}})

    def configured(self, original=None):
        return bench.intel_text_config(self.original() if original is None else original,
                                       'qwen', ROOT / 'unused-private-output', 18019, CASES)

    def engine(self):
        return {'backend': 'sycl', 'model': 'qwen3.6-35b-a3b', 'memory_model': 'uma', 'kv': 'int8',
                'mtp': 3, 'max_context': 32768, 'vision': 0, 'device_vendor': 32902, 'device_integrated': 1,
                'expert_cache_bytes': None, 'expert_cache_mib': None, 'kv_grow': None}

    def health(self):
        return {'backend': 'sycl', 'intel_profile': 'b390-qwen36', 'experimental': True,
                'model': 'qwen3.6-35b-a3b', 'images': False}

    def test_explicit_variant_is_separate_and_only_admitted_models_are_allowed(self):
        self.assertEqual(bench.MODELS['qwen'][0], 'config.json')
        self.assertEqual(bench.INTEL_TEXT_CONFIGS['qwen'], 'config-sycl.json')
        self.assertEqual(bench.benchmark_models('qwen', intel_text=True), ['qwen'])
        self.assertEqual(bench.benchmark_models('tiel', intel_text=True), ['tiel'])
        for model in ('gemma', 'lfm', 'clover'):
            self.assertEqual(bench.benchmark_models(model, intel_text=True), [model])
        for model in ('all', 'qwen4', 'unknown'):
            with self.subTest(model=model), self.assertRaises(ValueError):
                bench.benchmark_models(model, intel_text=True)
        with patch('serve.intel_backend.supports_model', return_value=False), self.assertRaises(ValueError):
            bench.benchmark_models('tiel', intel_text=True)

    def test_qwen4_intel_v3_fits_only_the_dedicated_ready_profile(self):
        from serve.intel_models import QWEN4_PROFILE

        self.assertEqual(bench.benchmark_models('qwen4', intel=True, v3=True), ['qwen4'])
        self.assertEqual(bench.INTEL_CONFIGS['qwen4'], 'config-qwen4-sycl.json')
        cfg = dict(backend='sycl', arch='qwen4exp', model_name='qwen4-35b-a3b', intel_profile=QWEN4_PROFILE,
                   model_source='managed', vision_mode='no', args=['--mtp', '1'])
        health = dict(backend='sycl', model=cfg['model_name'], intel_profile=QWEN4_PROFILE,
                      images=False, loaded=True, max_context=24576)
        info = dict(backend='sycl', arch=cfg['arch'], images=False, vision=0, kv='int8', mtp=1, mtp_max=2,
                    drafting='mtp', lookup_draft=0, max_context=24576, device_vendor=0x8086,
                    device_id=0xB082, device_integrated=1, memory_model='uma', single_weight_store=1, chunk=512)
        self.assertEqual(bench.validate_intel_engine(info, health, cfg, ['--prefill', '512']), 24576)
        with self.assertRaisesRegex(ValueError, 'managed Intel Qwen4 B390'):
            bench.validate_intel_engine({**info, 'single_weight_store': 0}, health, cfg, ['--prefill', '512'])

    def test_tiel_variant_uses_model_specific_profile_and_sampling(self):
        from serve.intel_backend import configure_backend, engine_args
        original = self.original()
        original.update(model_name='tiel-coder-35b-a3b', intel_profile='b390-tiel-coder')
        original = configure_backend(original)
        cfg = bench.intel_text_config(original, 'tiel', ROOT / 'unused', 18019, CASES)
        self.assertEqual(cfg['sampling'], tinyconfig.TIEL_SAMPLING)
        self.assertEqual(cfg['sampling']['presence_penalty'], 0.0)
        self.assertIn('--experimental-tiel', engine_args(cfg))
        self.assertEqual(bench.INTEL_TEXT_CONFIGS['tiel'], 'config-tiel-coder-sycl.json')
        for planner in (bench.controlled_config, bench.saved_config):
            with self.assertRaisesRegex(ValueError, '--intel-text'):
                planner(self.original(), 'qwen', ROOT / 'unused', 18019, CASES)

    def test_fixed_context_retains_profile_and_canonical_workload_without_source_mutation(self):
        from serve.intel_backend import engine_args
        before = self.original()
        snapshot = copy.deepcopy(before)
        with patch.object(bench.subprocess, 'Popen', side_effect=AssertionError('No process')):
            cfg = self.configured(before)
        actual = engine_args(cfg)
        for flag, value in (('--max-context', '32768'), ('--chunk', '1024'), ('--kv-type', 'int8'),
                            ('--mtp', '3'), ('--draft-vocab', '2048')):
            self.assertEqual(actual[actual.index(flag) + 1], value)
        self.assertEqual(config.value_of(cfg, 'chunk'), 1024)
        self.assertNotIn('--kv-grow', actual)
        self.assertNotIn('--vision', actual)
        self.assertNotIn('vision', cfg)
        self.assertEqual(cfg['vision_mode'], 'no')
        self.assertEqual(cfg['sampling'], CASES['sampling']['qwen'])
        self.assertEqual(cfg['intel_profile'], before['intel_profile'])
        for key in ('api_key', 'model_bootstrap', 'lazy_load', 'history'):
            self.assertNotIn(key, cfg)
        self.assertEqual(before, snapshot)
        self.assertEqual(bench.generation_passes(False), (1, 2))
        body = bench.request_body('qwen', CASES['generation'][0]['text'], CASES['generation_max_tokens'], CASES)
        self.assertEqual((body['seed'], body['max_tokens'], body['temperature']), (1234, 128, .7))
        self.assertEqual(body['presence_penalty'], 1.5)
        self.assertFalse(body['strata_checkpoint'])
        self.assertTrue(body['enable_thinking'])

    def test_incompatible_saved_flags_and_backends_are_rejected(self):
        changes = [{'backend': 'cuda'}, {'backend': 'hip'}, {'intel_profile': 'generic'},
                   {'vision_mode': 'unsupported'}, {'env': {'STRATA_TUNING': '1'}}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.configured({**self.original(), **change})
        for setting, value in (('mtp', 0), ('kv_type', 'fp32'), ('chunk', 128), ('chunk', 512), ('chunk', 2048)):
            with self.subTest(setting=setting, value=value), self.assertRaises(ValueError):
                modified, _ = config.apply(self.original(), {setting: value})
                self.configured(modified)
        for flag in ('--profile', '--no-graph', '--verify-graph'):
            modified = self.original()
            modified['args'].append(flag)
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.configured(modified)
        modified = self.original()
        modified['args'] += ['--draft-vocab', '4096']
        with self.assertRaisesRegex(ValueError, 'draft-vocab'):
            self.configured(modified)

    def test_image_capable_saved_profile_becomes_an_isolated_text_benchmark(self):
        from serve.intel_backend import engine_args
        source = self.original()
        source.update(vision_mode='gpu', vision_exe='runtime/vision.exe', vision_mmproj='models/mmproj.gguf',
                      vision={'exe': 'runtime/vision.exe', 'mmproj': 'models/mmproj.gguf', 'gpu': True, 'elastic': False},
                      intel_vision_contract={'version': 1, 'protocol': 'geni_sve1'})
        before = copy.deepcopy(source)
        cfg = self.configured(source)
        self.assertEqual(cfg['vision_mode'], 'no')
        for key in ('vision', 'vision_exe', 'vision_mmproj', 'intel_vision_contract'):
            self.assertNotIn(key, cfg)
        self.assertNotIn('--vision', engine_args(cfg, allow_uninstalled=True))
        self.assertEqual(source, before)

    def test_conflicting_cli_options_fail_before_output_or_service_creation(self):
        conflicts = [('--saved-profile',), ('--include-64k',), ('--clover-vision',),
                     ('--clover-mode', 'self-spec'), ('--thinking', 'off'), ('--kv-type', 'int8'),
                     ('--chunk', '512'), ('--cpu-workers', '2'), ('--engine-env', 'STRATA_X=1')]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'must-not-exist'
            for extra in conflicts:
                command = ['benchmark/run.py', '--intel-text', '--model', 'qwen', '--output', str(output), *extra]
                with self.subTest(extra=extra), patch.object(sys, 'argv', command), \
                     patch.object(bench, 'Service', side_effect=AssertionError('No service')), \
                     patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit) as stop:
                    bench.main()
                self.assertEqual(stop.exception.code, 2)
                self.assertFalse(output.exists())

    def test_actual_api_profile_fixed_kv_and_uma_metadata_are_required(self):
        cfg, info, health = self.configured(), self.engine(), self.health()
        bench.validate_intel_text_engine(info, health, cfg)
        for change in ({'backend': 'cuda'}, {'intel_profile': 'generic'}, {'experimental': 'false'}, {'images': True}):
            with self.subTest(health=change), self.assertRaises(ValueError):
                bench.validate_intel_text_engine(info, {**health, **change}, cfg)
        for change in ({'backend': 'cuda'}, {'mtp': 0}, {'kv': 'fp32'}, {'max_context': 8192},
                       {'kv_grow': 1}, {'memory_model': 'discrete'}, {'expert_cache_bytes': 0},
                       {'device_integrated': 0}):
            with self.subTest(engine=change), self.assertRaises(ValueError):
                bench.validate_intel_text_engine({**info, **change}, health, cfg)

    def test_uma_cache_stays_unavailable_and_rate_pooling_is_unchanged(self):
        info = self.engine()
        self.assertIsNone(bench.cache_bytes(info, intel_text=True))
        with self.assertRaises(ValueError):
            bench.cache_bytes(info)
        runs = [{'complete': True, 'startup_engine': info, 'after_16k_engine': info, 'records': [
            {'category': 'generation', 'native': {'engine_generated': 128, 'decode_ms': 4000}},
            {'category': 'input_4k', 'native': {'prompt_read': 4096, 'prompt_ms': 1000}},
            {'category': 'input_16k', 'native': {'prompt_read': 16384, 'prompt_ms': 4000}}]}]
        result = bench.aggregate_model(runs, intel_text=True)
        self.assertEqual(result['generation']['tok_s'], 32)
        self.assertEqual(result['input_16k']['tok_s'], 4096)
        self.assertFalse(result['expert_cache']['applicable'])
        self.assertEqual(result['expert_cache']['startup_engine'], [None])
        report = {'protocol': 'tinystrata-bench-v1-intel-text', 'standard': False, 'intel_text': True,
                  'complete': True, 'runs': 4, 'models': {'qwen': {'intel_text': True, 'runs': runs}}}
        text = bench.render_report(report)
        self.assertIn('N/A (UMA)', text)
        self.assertIn('Image is N/A', text)
        self.assertIn('32.00', text)

    def test_current_capability_proof_and_stage_hash_are_recorded_without_model_hashing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / '.tinystrata-intel-runtime.json'
            manifest.write_text('{"fixture":true}', encoding='utf-8')
            cfg = self.configured()
            cfg.update(exe=str(root / 'tinystrata-intel.exe'), lib_dirs=[str(root)])
            proof = SimpleNamespace(executable=cfg['exe'], sha256='a' * 64, report={'capabilities_schema': 1})
            with patch('serve.model_setup.validate_intel_executable', return_value=proof) as gate:
                record = bench.intel_text_build(cfg)
            gate.assert_called_once_with(cfg, allow_legacy=False)
            self.assertEqual(record['executable_sha256'], 'a' * 64)
            self.assertEqual(record['stage_manifests'][0]['sha256'], bench.sha256(manifest))
            manifest.unlink()
            with patch('serve.model_setup.validate_intel_executable', return_value=proof), self.assertRaises(ValueError):
                bench.intel_text_build(cfg)

    def test_native_identity_excludes_capability_probes_and_refuses_changed_arguments(self):
        from serve.intel_backend import engine_args
        cfg = self.configured()
        service = bench.Service.__new__(bench.Service)
        service.cfg, service.lock, service.owned = cfg, threading.Lock(), {10: 1.0, 11: 2.0}
        service.remember = Mock()
        probe = Mock()
        probe.create_time.return_value = 1.0
        probe.is_running.return_value = True
        probe.exe.return_value = cfg['exe']
        probe.cmdline.return_value = [cfg['exe'], '--capabilities']
        resident = Mock()
        resident.create_time.return_value = 2.0
        resident.is_running.return_value = True
        resident.exe.return_value = cfg['exe']
        resident.cmdline.return_value = [cfg['exe'], '--serve', *engine_args(cfg)]
        with patch.object(bench.psutil, 'Process', side_effect=lambda pid: {10: probe, 11: resident}[pid]):
            identity = service.intel_native_identity()
            self.assertEqual(identity['pid'], 11)
            resident.cmdline.return_value[-1] = '999'
            with self.assertRaisesRegex(ValueError, 'arguments differ'):
                service.intel_native_identity()

    def test_prepare_only_writes_four_separate_nonstandard_plans_without_starting_services(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = self.original()
            native, model = root / 'tinystrata-intel.exe', root / 'model.gguf'
            native.write_bytes(b'CPU-only fixture')
            model.write_bytes(b'CPU-only model placeholder')
            cfg.update(exe=str(native), cwd=str(root), lib_dirs=[str(root)])
            cfg['args'][cfg['args'].index('--model') + 1] = str(model)
            profile = root / 'config-sycl.json'
            profile.write_text(json.dumps(cfg), encoding='utf-8')
            before = profile.read_bytes()
            output = root / 'plans'
            argv = ['benchmark/run.py', '--intel-text', '--model', 'qwen', '--prepare-only',
                    '--config-dir', str(root), '--output', str(output)]
            proof = {'executable_sha256': 'f' * 64, 'stage_manifests': [{'sha256': 'a' * 64}]}
            with patch.object(sys, 'argv', argv), patch.object(bench, 'intel_text_build', return_value=proof), \
                 patch.object(bench.subprocess, 'check_output', return_value='fixture-head\n'), \
                 patch.object(bench, 'Service', side_effect=AssertionError('No service/native/model allowed')):
                bench.main()
            report = json.loads((output / 'result.json').read_text(encoding='utf-8'))
            self.assertEqual(report['protocol'], 'tinystrata-bench-v1-intel-text')
            self.assertFalse(report['standard'])
            self.assertTrue(report['prepared_only'])
            self.assertTrue(report['configs_unchanged'])
            self.assertEqual((report['runs'], report['generation_passes'], report['seed']), (4, 2, 1234))
            self.assertFalse(report['protocol_differences']['expert_placement']['applicable'])
            self.assertEqual(len(list(output.glob('qwen-*/config.json'))), 4)
            self.assertFalse(report['models']['qwen']['image_supported'])
            self.assertEqual(report['models']['qwen']['unsupported_cases'][0]['status'], 'unsupported')
            self.assertEqual(profile.read_bytes(), before)

    def test_tiel_main_prepare_uses_its_sampler_before_any_service_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = self.original()
            native, model = root / 'tinystrata-intel.exe', root / 'Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf'
            native.write_bytes(b'CPU-only fixture')
            model.write_bytes(b'CPU-only model placeholder')
            cfg.update(exe=str(native), cwd=str(root), lib_dirs=[str(root)],
                       model_name='tiel-coder-35b-a3b', intel_profile='b390-tiel-coder')
            cfg['args'][cfg['args'].index('--model') + 1] = str(model)
            profile = root / 'config-tiel-coder-sycl.json'
            profile.write_text(json.dumps(cfg), encoding='utf-8')
            output = root / 'plans'
            argv = ['benchmark/run.py', '--intel-text', '--model', 'tiel', '--prepare-only',
                    '--config-dir', str(root), '--output', str(output)]
            with patch.object(sys, 'argv', argv), patch.object(bench, 'intel_text_build', return_value={'fixture': True}), \
                 patch.object(bench.subprocess, 'check_output', return_value='fixture-head\n'), \
                 patch.object(bench, 'Service', side_effect=AssertionError('No service/native/model allowed')):
                bench.main()
            report = json.loads((output / 'result.json').read_text(encoding='utf-8'))
            self.assertFalse(report['standard'])
            self.assertEqual(report['models']['tiel']['sampling'], tinyconfig.TIEL_SAMPLING)
            self.assertEqual(len(list(output.glob('tiel-*/config.json'))), 4)


class IntelTargetOnlyBenchmark(unittest.TestCase):
    def original(self, model):
        from serve.intel_backend import configure_backend, MODEL_PROFILES
        _, arch, name = bench.model_definition(model)
        return configure_backend({'backend': 'sycl', 'arch': arch, 'model_name': name,
            'intel_profile': MODEL_PROFILES[name], 'exe': 'dedicated/tinystrata-intel.exe',
            'cwd': str(ROOT), 'lib_dirs': ['dedicated'], 'tokenizer': 'models/tokenizer',
            'args': ['--model', 'models/target.gguf', '--max-context', 'auto', '--chunk', 'auto',
                     '--kv-type', 'auto', '--mtp', '0'],
            'sampling': {'temperature': .37}, 'api_key': 'private-fixture-key',
            'max_tokens': 777, 'history': {'retained': True}, 'model_bootstrap': True})

    def configured(self, model):
        return bench.intel_text_config(self.original(model), model, ROOT / 'unused-plan', 18019, CASES)

    def report(self, model):
        from serve.intel_models import MODEL_CONTRACTS
        cfg = self.original(model)
        return {'backend': 'sycl', 'experimental': True, 'model_families': [],
                'experimental_models': [cfg['model_name']], 'experimental_profiles': {cfg['intel_profile']: 1},
                'experimental_model_contracts': {cfg['model_name']: copy.deepcopy(MODEL_CONTRACTS[cfg['model_name']])},
                'capabilities_schema': 1, 'serve': True, 'mtp': False, 'experimental_mtp_max_depth': 0,
                'images': False, 'kv_types': ['int8'],
                'build': {'mkl': True, 'int8_xmx': False, 'aot_target': 'intel_gpu_ptl_h'},
                'weight_types': {'scalar': [0, 2, 14], 'dp4a': [], 'int8_xmx': []}}

    def test_fixed_inputs_and_limits_retain_the_original_protocol_bytes(self):
        self.assertEqual(bench.sha256(ROOT / 'benchmark/cases.json'),
                         'aa49a07349a72542a089222c755d4aa8203ab44b35e22fb3166838ef086eabde')
        self.assertEqual(bench.sha256(ROOT / 'benchmark/image.png'),
                         'b6983fe5adacff8a4fc2f8b7b0cd3b235d8961550e9f9bca7a669396b3d33138')
        self.assertEqual((CASES['runs'], CASES['seed'], CASES['generation_max_tokens'], CASES['prefill_max_tokens']),
                         (4, 1234, 128, 32))
        self.assertEqual(len(CASES['generation']), 3)
        self.assertEqual(bench.generation_passes(False), (1, 2))

    def test_new_profiles_are_target_only_and_preserve_the_source(self):
        from serve.intel_backend import engine_args
        for model in bench.INTEL_TARGET_ONLY:
            source = self.original(model); before = copy.deepcopy(source)
            with self.subTest(model=model), patch.object(bench.subprocess, 'Popen', side_effect=AssertionError('No native')):
                cfg = bench.intel_text_config(source, model, ROOT / 'unused-plan', 18019, CASES)
                params = bench.intel_text_parameters(cfg); args = engine_args(cfg)
                self.assertEqual((params['mtp'], params['kv'], params['context_tokens'], params['chunk_tokens']), (0, 'int8', 32768, 1024))
                self.assertEqual(config.value_of(cfg, 'chunk'), 1024)
                self.assertEqual(params['draft_vocab'], 0)
                self.assertFalse(params['assistant'])
                self.assertEqual(params['mode'], 'causal_d0' if model == 'clover' else 'target_only')
                for key in ('api_key', 'draft_model', 'vision', 'history', 'model_bootstrap'):
                    self.assertNotIn(key, cfg)
                self.assertNotIn('--draft-model', args)
                self.assertNotIn('--mtp-stochastic', args)
                if model == 'clover':
                    self.assertIn('--decode-dp4a', args)
                else:
                    self.assertNotIn('--decode-dp4a', args)
                if model == 'clover':
                    for flag, value in (('--clover-mode', 'causal'), ('--clover-draft', '0'), ('--draft-vocab', '0')):
                        self.assertEqual(args[args.index(flag) + 1], value)
                else:
                    self.assertNotIn('--draft-vocab', args)
                self.assertEqual(source, before)

    def test_model_samplers_and_all_text_requests_are_fixed_v1(self):
        for model, temperature in (('gemma', 1.0), ('lfm', .1), ('clover', 0.0)):
            cfg = self.configured(model)
            self.assertEqual(cfg['sampling'], bench.model_sampling(model, CASES))
            self.assertEqual(cfg['sampling']['temperature'], temperature)
            for text, limit in [(CASES['warmup_text'], CASES['warmup_max_tokens']),
                                *[(p['text'], CASES['generation_max_tokens']) for p in CASES['generation']],
                                (CASES['long_question'], CASES['prefill_max_tokens'])]:
                body = bench.request_body(model, text, limit, CASES, sampling=cfg['sampling'])
                self.assertEqual(body['messages'], [{'role': 'user', 'content': text}])
                self.assertEqual((body['seed'], body['max_tokens']), (1234, limit))
                self.assertTrue(body['enable_thinking'])
                self.assertFalse(body['strata_checkpoint'])
                for key, value in bench.model_sampling(model, CASES).items():
                    self.assertEqual(body[key], value)

    def test_text_diagnostic_pins_chunk_even_when_source_uses_auto(self):
        for model in bench.INTEL_TARGET_ONLY:
            cfg = self.configured(model)
            self.assertEqual(bench.intel_text_parameters(cfg)['chunk_policy'], 'fixed C1024')
            self.assertEqual(config.value_of(cfg, 'chunk'), 1024)

    def test_generic_wrong_model_and_unsupported_saved_choices_fail_closed(self):
        for model in bench.INTEL_TARGET_ONLY:
            for change in ({'intel_profile': 'generic'}, {'intel_profile': 'unknown'},
                           {'intel_profile': 'b390-qwen36'}, {'backend': 'cuda'},
                           {'draft_model': 'assistant.gguf'}, {'vision_mode': 'unsupported'}):
                with self.subTest(model=model, change=change), self.assertRaises(ValueError):
                    bench.intel_text_config({**self.original(model), **change}, model, ROOT / 'unused', 18019, CASES)
            for key, value in (('mtp', 3), ('kv_type', 'fp32'), ('chunk', 128), ('chunk', 2048)):
                with self.subTest(model=model, key=key), self.assertRaises(ValueError):
                    source, _ = config.apply(self.original(model), {key: value})
                    bench.intel_text_config(source, model, ROOT / 'unused', 18019, CASES)
        source = self.original('clover'); source['args'] += ['--clover-mode', 'self-spec', '--clover-draft', '3']
        with self.assertRaises(ValueError):
            bench.intel_text_config(source, 'clover', ROOT / 'unused', 18019, CASES)

    def test_image_capable_target_profiles_disable_images_only_in_the_benchmark_copy(self):
        from serve.intel_backend import engine_args
        for model in ('gemma', 'clover'):
            source = self.original(model)
            source.update(vision_mode='gpu', vision_exe='runtime/vision.exe', vision_mmproj='models/mmproj.gguf',
                          vision={'exe': 'runtime/vision.exe', 'mmproj': 'models/mmproj.gguf', 'gpu': True, 'elastic': False})
            before = copy.deepcopy(source)
            cfg = bench.intel_text_config(source, model, ROOT / 'unused', 18019, CASES)
            with self.subTest(model=model):
                self.assertEqual(cfg['vision_mode'], 'no')
                for key in ('vision', 'vision_exe', 'vision_mmproj'):
                    self.assertNotIn(key, cfg)
                self.assertNotIn('--vision', engine_args(cfg, allow_uninstalled=True))
                self.assertEqual(source, before)
        with self.assertRaisesRegex(ValueError, 'text-only'):
            bench.intel_text_config({**self.original('lfm'), 'vision_mode': 'gpu'},
                                   'lfm', ROOT / 'unused', 18019, CASES)

    def test_native_info_identity_and_target_only_mode_are_checked(self):
        for model in bench.INTEL_TARGET_ONLY:
            cfg = self.configured(model)
            health = dict(backend='sycl', intel_profile=cfg['intel_profile'], experimental=True, model=cfg['model_name'], images=False)
            info = dict(backend='sycl', model=cfg['model_name'], family=cfg['arch'], memory_model='uma',
                        kv='int8', mtp=0, max_context=32768, vision=0, device_vendor=32902, device_integrated=1,
                        single_weight_store=1, expert_cache_bytes=None, expert_cache_mib=None)
            if model == 'lfm': info['mandatory_thinking'] = 1
            bench.validate_intel_text_engine(info, health, cfg)
            for change in ({'mtp': 3}, {'mtp': False}, {'kv': 'fp32'}, {'family': 'qwen35moe'},
                           {'single_weight_store': None}, {'model': 'another-model'}, {'chunk': 512}):
                with self.subTest(model=model, change=change), self.assertRaises(ValueError):
                    bench.validate_intel_text_engine({**info, **change}, health, cfg)
            if model == 'clover':
                clover = dict(info); del clover['family']; clover['model_family'] = 'clover_moe'
                bench.validate_intel_text_engine(clover, health, cfg)
                with self.assertRaises(ValueError):
                    bench.validate_intel_text_engine({**clover, 'clover_draft': 3}, health, cfg)

    def test_runtime_proof_requires_exact_new_model_contract_before_benchmarking(self):
        for model in bench.INTEL_TARGET_ONLY:
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp); (folder / '.tinystrata-intel-runtime.json').write_text('{"fixture":true}', encoding='utf-8')
                cfg = self.configured(model); cfg.update(exe=str(folder / 'tinystrata-intel.exe'), lib_dirs=[str(folder)])
                report = self.report(model)
                proof = SimpleNamespace(executable=cfg['exe'], sha256='a' * 64, report=report)
                with patch('serve.model_setup.validate_intel_executable', return_value=proof) as gate:
                    recorded = bench.intel_text_build(cfg)
                gate.assert_called_once_with(cfg, allow_legacy=False)
                self.assertEqual(recorded['capabilities'], report)
                report.pop('experimental_model_contracts')
                with patch('serve.model_setup.validate_intel_executable', return_value=proof), self.assertRaises(ValueError):
                    bench.intel_text_build(cfg)

    def test_prepare_only_each_new_model_records_four_plans_without_service_start(self):
        for model in bench.INTEL_TARGET_ONLY:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp); cfg = self.original(model)
                native, target = root / 'tinystrata-intel.exe', root / 'target.gguf'
                native.write_bytes(b'CPU fixture; never execute'); target.write_bytes(b'CPU fixture; never open as GGUF')
                cfg.update(exe=str(native), cwd=str(root), lib_dirs=[str(root)])
                cfg['args'][cfg['args'].index('--model') + 1] = str(target)
                path = root / bench.INTEL_TEXT_CONFIGS[model]
                path.write_text(json.dumps(cfg), encoding='utf-8'); before = path.read_bytes()
                output = root / 'plans'
                argv = ['benchmark/run.py', '--intel-text', '--model', model, '--prepare-only', '--config-dir', str(root), '--output', str(output)]
                with patch.object(sys, 'argv', argv), patch.object(bench, 'intel_text_build', return_value={'fixture': True}), \
                     patch.object(bench.subprocess, 'check_output', return_value='fixture-head\n'), \
                     patch.object(bench, 'Service', side_effect=AssertionError('No actual benchmark/model/native')), \
                     patch.object(bench.subprocess, 'Popen', side_effect=AssertionError('No process')):
                    bench.main()
                report = json.loads((output / 'result.json').read_text(encoding='utf-8'))
                self.assertTrue(report['prepared_only']); self.assertFalse(report['standard'])
                self.assertTrue(report['configs_unchanged']); self.assertEqual(path.read_bytes(), before)
                self.assertEqual((report['runs'], report['generation_passes'], report['seed']), (4, 2, 1234))
                self.assertEqual(len(list(output.glob(model + '-*/config.json'))), 4)
                self.assertEqual(report['models'][model]['sampling'], bench.model_sampling(model, CASES))
                params = report['models'][model]['native_profile_parameters']
                self.assertEqual((params['mtp'], params['chunk_tokens']), (0, 1024))
                self.assertEqual(report['protocol_differences']['chunk_tokens'], params['chunk_tokens'])
                self.assertNotIn('MTP3', report['protocol_differences']['native_profile'])
                self.assertIn('MTP0', (output / 'report.md').read_text(encoding='utf-8'))
                self.assertFalse(report['models'][model]['image_supported'])
                self.assertEqual(report['models'][model]['unsupported_cases'][0]['status'], 'unsupported')


class IntelApplicationBenchmarkTests(unittest.TestCase):
    def test_v3_auto_ranks_all_six_intel_profiles_after_admission(self):
        from serve.intel_models import MODEL_PROFILES, VISION_MODELS
        from serve.intel_chunks import B390_ORDER
        for model in bench.INTEL_CONFIGS:
            _, arch, name = bench.model_definition(model)
            mtp = {'qwen': 3, 'tiel': 3, 'qwen4': 1}.get(model, 0)
            images = name in VISION_MODELS
            cfg = dict(backend='sycl', model_name=name, arch=arch, intel_profile=MODEL_PROFILES[name],
                       args=['--max-context', 'auto', '--chunk', 'auto', '--mtp', str(mtp)])
            if images:
                cfg['vision'] = {'gpu': True}
            health = dict(backend='sycl', model=name, intel_profile=cfg['intel_profile'], loaded=True, images=images)
            args = ['--prefill', '1024'] if model == 'qwen4' else ['--chunk', '1024', '--kv-type', 'int8', '--mtp', str(mtp)]
            info = dict(backend='sycl', arch=arch, memory_model='uma', device_id=0xB082, device_vendor=0x8086,
                        device_integrated=1, single_weight_store=1, kv='int8', mtp=mtp, mtp_max=mtp + 1 if mtp else 0,
                        drafting='mtp' if mtp else 'off', lookup_draft=0, images=images, vision=int(images), chunk_auto=1)
            for order, sizes, choice in (((4096, 2048, 1024), (131072, 81920, 65536), 4096),
                                         ((2048, 4096, 1024), (131072, 81920, 65536), 2048),
                                         ((4096, 2048, 1024), (81920, 65536, 63488), 2048),
                                         ((4096, 2048, 1024), (65536, 63488, 0), 1024),
                                         ((4096, 2048, 1024), (32768, 16384, 0), 1024)):
                with self.subTest(model=model, sizes=sizes, order=order), patch.dict(B390_ORDER, {name: order}):
                    capacities = dict(zip(bench.INTEL_CHUNK_KEYS, sizes))
                    context = capacities[f'chunk_context_{choice}']
                    native = dict(info, **capacities, chunk=choice, max_context=context)
                    ready = bench.engine_snapshot(native)
                    metrics = bench.intel_measurement({'engine': native})
                    for key, expected in capacities.items():
                        self.assertEqual(ready[key], expected)
                        self.assertEqual(metrics[key], expected)
                    self.assertEqual(bench.validate_intel_engine(ready, dict(health, max_context=context), cfg, args,
                                     capabilities={'chunk_policy_version': 1}), context)

    def test_v3_rejects_missing_or_inconsistent_auto_evidence_and_silent_resizing(self):
        from serve.intel_chunks import B390_ORDER
        name = 'qwen3.6-35b-a3b'
        cfg = dict(model_name=name, args=['--chunk', 'auto'])
        args = ['--chunk', '1024']
        info = dict(chunk=4096, chunk_auto=1, max_context=65536,
                    chunk_context_1024=98304, chunk_context_2048=81920, chunk_context_4096=65536)
        proof = {'chunk_policy_version': 1}
        with patch.dict(B390_ORDER, {name: (4096, 2048, 1024)}):
            for change in ({'chunk_auto': 0}, {'chunk': 512}, {'chunk': None}, {'chunk': 2048, 'max_context': 81920},
                           {'max_context': 81920}, {'chunk_context_1024': False}, {'chunk_context_2048': -1},
                           {'chunk_context_4096': 63488, 'max_context': 63488}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    bench.validate_intel_chunk(dict(info, **change), cfg, args, proof)
            for key in bench.INTEL_CHUNK_KEYS:
                invalid = info.copy()
                del invalid[key]
                with self.subTest(missing=key), self.assertRaises(ValueError):
                    bench.validate_intel_chunk(invalid, cfg, args, proof)
            manual = dict(cfg, args=['--chunk', '4096'])
            low = dict(info, chunk_auto=0, chunk_context_4096=32768, max_context=32768)
            bench.validate_intel_chunk(low, manual, manual['args'], proof)
            fixed = dict(cfg, args=['--chunk', 'auto', '--max-context', '32768'])
            bench.validate_intel_chunk(dict(low, chunk_auto=1), fixed, args, proof)
            with self.assertRaises(ValueError):
                bench.validate_intel_chunk(dict(low, chunk=1024, max_context=98304), manual, manual['args'], proof)
            with self.assertRaises(ValueError):
                bench.validate_intel_chunk(info, cfg, args, {})

    def test_qwen4_uma_expert_allocation_remains_available_as_native_info(self):
        engine = bench.engine_snapshot(dict(backend='sycl', memory_model='uma', arch='qwen4exp', device_id=0xB082,
                                           expert_cache_mib=13520, expert_slots=10240, os_headroom_bytes=1073741824))
        run = {'complete': True, 'records': [], 'startup_engine': engine, 'after_16k_engine': engine}
        self.assertIsNone(bench.cache_bytes(engine, intel_text=True))
        cache = bench.aggregate_model([run], intel_text=True)['expert_cache']
        self.assertEqual(cache['startup_engine'], [None])
        self.assertEqual(engine['expert_cache_mib'], 13520)
        self.assertEqual(engine['expert_slots'], 10240)
        self.assertEqual(bench.intel_measurement({'engine': engine})['os_headroom_bytes'], 1073741824)
        for invalid in (dict(engine, arch='qwen35moe'), dict(engine, device_id=0xE20B)):
            with self.assertRaises(ValueError):
                bench.cache_bytes(invalid, intel_text=True)

    def test_qwen4_startup_records_budget_and_allocated_context_separately(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / 'engine.log'
            log.write_text(
                'Intel Qwen4 context_auto=204800 ready_budget=2394431488 remaining_kv_budget=2327322624\n'
                'memory_pools stage=engine_ready model=uma os_headroom_bytes=4294967296\n',
                encoding='utf-8',
            )
            self.assertEqual(bench.intel_memory_from_log(log), {
                'context_planner': {'context_auto': 204800, 'ready_budget': 2394431488,
                                    'remaining_kv_budget': 2327322624},
                'ready_memory_pools': {'model': 'uma', 'os_headroom_bytes': 4294967296},
            })

    @staticmethod
    def configured_vision(cfg, model):
        return {**cfg, 'vision': {'exe': cfg['vision_exe'], 'mmproj': cfg['vision_mmproj'],
                                  'model': str(model), 'backend': 'sycl', 'gpu': True}}

    def test_prepare_all_with_managed_defaults_and_installed_assets(self):
        from serve.intel_models import MODEL_PROFILES

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for filename in ('engine.exe', 'model.gguf', 'encoder.exe', 'projector.gguf'):
                (root / filename).write_bytes(b'fixture')
            for model, filename in bench.INTEL_TEXT_CONFIGS.items():
                _, arch, name = bench.model_definition(model)
                source = dict(arch=arch, model_name=name, backend='sycl', intel_profile=MODEL_PROFILES[name],
                              cwd=temp, exe='engine.exe', vision_mode='no', api_key='private',
                              lazy_load=True, sampling={'temperature': 0.5}, max_tokens=42,
                              args=['--model', 'model.gguf', '--max-context', '8192', '--chunk', '128', '--mtp', '0'])
                if model != 'lfm':
                    source.update(vision_exe='encoder.exe', vision_mmproj='projector.gguf')
                bench.save(root / filename, source)

            output = root / 'plans'
            argv = ['benchmark/run.py', '--intel', '--model', 'all', '--runs', '1', '--prepare-only',
                    '--config-dir', temp, '--output', str(output)]
            with patch.object(sys, 'argv', argv), \
                 patch('serve.model_setup.configure_vision', side_effect=self.configured_vision), \
                 patch('serve.model_setup.configure_assistant', side_effect=lambda cfg: cfg), \
                 patch('serve.intel_capabilities.probe_capabilities', return_value=SimpleNamespace(report={})), \
                 patch.object(bench, 'intel_runtime_build', return_value={'fixture': True}), \
                 patch.object(bench, 'Service', side_effect=AssertionError('No native service in a plan')):
                bench.main()

            report = json.loads((output / 'result.json').read_text(encoding='utf-8'))
            self.assertEqual(report['protocol'], 'tinystrata-bench-v3-intel')
            self.assertEqual(report['kv_policy'], 'application-default')
            self.assertTrue(report['configs_unchanged'])
            self.assertFalse(report['standard'])
            self.assertEqual((report['runs'], report['generation_passes']), (1, 2))
            for model, data in report['models'].items():
                with self.subTest(model=model):
                    self.assertEqual(data['source_settings']['max_context'], 8192)
                    self.assertEqual(data['requested_context'], 'auto')
                    self.assertEqual(data['requested_chunk'], 'auto')
                    argv = data['resolved_native_arguments']
                    self.assertEqual(argv[argv.index('--chunk') + 1],
                                     '512' if model in ('gemma', 'lfm', 'clover') else '1024')
                    self.assertEqual(data['requested_kv'], 'auto')
                    self.assertEqual(data['requested_mtp'], 3 if model in ('qwen', 'tiel') else 0)
                    self.assertEqual(data['image_supported'], model != 'lfm')
                    self.assertNotEqual(data['sampling']['temperature'], 0.5)
                    self.assertNotEqual(data['max_tokens'], 42)
                    private = json.loads((output / f'{model}-1/config.json').read_text(encoding='utf-8'))
                    self.assertNotIn('api_key', private)
                    self.assertNotIn('lazy_load', private)

    def test_short_ready_context_preserves_feasible_results_and_continues_other_models(self):
        from serve.intel_models import MODEL_PROFILES

        class PrivateService:
            def __init__(self, cfg, folder, timeout):
                self.cfg = cfg
                self.model = cfg['model_name']
                self.clover = cfg['arch'] == 'clover_moe'
                self.run = int(folder.name.split('-')[-1])
                self.capacity = (4096 if self.run == 1 else 8192) if self.clover else 32768
                self.info = dict(model=self.model, backend='sycl', device_vendor=0x8086, device_integrated=1,
                                 memory_model='uma', kv='int8', mtp=0 if self.clover else 3,
                                 vision=1, images=True, adapter_luid='00000000:00000001', max_context=self.capacity)

            def ready(self, timeout):
                return self.vision_identity()

            def engine(self):
                return self.info

            def json(self, path, body=None):
                if path == '/health':
                    return dict(backend='sycl', intel_profile=self.cfg['intel_profile'], model=self.model, images=True)
                if path == '/metrics':
                    return {'engine': self.info}
                return {'input_tokens': len(body['messages'][0]['content']) // 4 + 7}

            def intel_native_identity(self):
                return {'pid': 1234}

            def vision_identity(self):
                return {'adapter_luid': self.info['adapter_luid']}

            def generate(self, body, *, intel):
                image = isinstance(body['messages'][0]['content'], list)
                if image and self.clover and self.run == 2:
                    raise bench.ContextCapacityError('request exceeds the context window: image leaves no room')
                count = 512 if image else self.json('/v1/messages/count_tokens', body)['input_tokens']
                if not image and bench.required_context(count, body['max_tokens']) > self.capacity:
                    raise AssertionError('The runner sent a known oversized text input')
                return dict(native=dict(engine_generated=4, prompt_read=count, prompt_total=count,
                                        reused=0, prompt_ms=100, decode_ms=100, finish='stop'),
                            response=dict(content='fixture', first_output_s=0.1, elapsed_s=0.2))

            def close(self):
                self.cleanup = {'graceful_unloaded': True}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for filename in ('engine.exe', 'model.gguf', 'encoder.exe', 'projector.gguf'):
                (root / filename).write_bytes(b'fixture')
            models = ['clover', 'tiel']
            for model in models:
                _, arch, name = bench.model_definition(model)
                source = dict(arch=arch, model_name=name, backend='sycl', intel_profile=MODEL_PROFILES[name],
                              cwd=temp, exe='engine.exe', vision_mode='no', args=['--model', 'model.gguf'],
                              vision_exe='encoder.exe', vision_mmproj='projector.gguf')
                bench.save(root / bench.INTEL_TEXT_CONFIGS[model], source)
            output = root / 'results'
            argv = ['benchmark/run.py', '--intel', '--model', 'all', '--config-dir', temp, '--output', str(output)]
            with patch.object(sys, 'argv', argv), patch.object(bench, 'benchmark_models', return_value=models), \
                 patch('serve.model_setup.configure_vision', side_effect=self.configured_vision), \
                 patch('serve.intel_capabilities.probe_capabilities', return_value=SimpleNamespace(report={})), \
                 patch.object(bench, 'intel_runtime_build', return_value={'fixture': True}), \
                 patch.object(bench, 'intel_memory_from_log', return_value={}), \
                 patch.object(bench, 'Service', PrivateService), patch('builtins.print'):
                bench.main()

            report = json.loads((output / 'result.json').read_text(encoding='utf-8'))
            self.assertFalse(report['complete'])
            self.assertFalse(report['standard'])
            self.assertTrue(report['configs_unchanged'])
            self.assertTrue(report['capacity_limited'])
            clover = report['models']['clover']
            self.assertEqual(clover['aggregate']['partial_runs'], 4)
            self.assertEqual(clover['aggregate']['generation']['requests'], 24)
            self.assertEqual(clover['aggregate']['input_4k']['requests'], 3)
            self.assertEqual(clover['aggregate']['image']['requests'], 3)
            self.assertNotIn('input_16k', clover['aggregate'])
            first_run = clover['runs'][0]
            self.assertNotIn('after_16k_engine', first_run)
            self.assertEqual([case['required_context'] for case in first_run['skipped_cases']], [4136, 16424])
            self.assertEqual(report['models']['tiel']['aggregate']['complete_runs'], 4)
            self.assertIn('Context capacity skips', (output / 'report.md').read_text(encoding='utf-8'))

    def test_actual_intel_fields_and_capacity_are_reported(self):
        cfg = {'intel_profile': 'b390-qwen36', 'model_name': 'qwen3.6-35b-a3b', 'vision': {'gpu': True}}
        health = {'intel_profile': cfg['intel_profile'], 'model': cfg['model_name'], 'backend': 'sycl', 'images': True}
        info = {'backend': 'sycl', 'device_vendor': 0x8086, 'device_integrated': 1, 'memory_model': 'uma',
                'images': True, 'vision': 1, 'mtp': 3, 'kv': 'int8', 'max_context': 32768, 'kv_used_tokens': 16384}
        args = ['--mtp', '3', '--kv-type', 'int8', '--chunk', '1024']
        bench.validate_intel_engine(info, health, cfg, args, 32)
        bench.validate_intel_engine({**info, 'chunk': 512, 'chunk_auto': 1}, health, cfg, args, 32)
        large = {**info, 'chunk': 2048, 'chunk_auto': 1, 'device_id': 0xB082}
        self.assertEqual(bench.validate_intel_engine(large, health, cfg, args, 32), 32768)
        for change in ({'device_id': 0xB081}, {'chunk_auto': 0}):
            with self.subTest(large_chunk=change), self.assertRaises(ValueError):
                bench.validate_intel_engine({**large, **change}, health, cfg, args, 32)
        with self.assertRaises(ValueError):
            bench.validate_intel_engine(large, health, {**cfg, 'args': args}, args, 32)
        tiel = {**cfg, 'intel_profile': 'b390-tiel-coder', 'model_name': 'tiel-coder-35b-a3b'}
        tiel_health = {**health, 'intel_profile': tiel['intel_profile'], 'model': tiel['model_name']}
        self.assertEqual(bench.validate_intel_engine(large, tiel_health, tiel, args, 32), 32768)
        with self.assertRaises(ValueError):
            bench.validate_intel_engine(large, tiel_health, {**tiel, 'args': args}, args, 32)
        for change in ({'backend': 'cuda'}, {'max_context': 16384}, {'vision': 0}, {'kv': 'fp32'}, {'chunk': 512}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.validate_intel_engine({**info, **change}, health, cfg, args, 32)
        actual = bench.intel_measurement({'engine': info, 'hardware': {'ram_used': 100, 'gpu_shared_mem_used': 40}})
        self.assertEqual(actual['kv_used_tokens'], 16384)
        self.assertIsNone(actual['kv_allocated_bytes'])
        self.assertIsNone(actual['prefill_attention_route'])
        self.assertEqual(actual['hardware']['ram_used'], 100)
        self.assertEqual(actual['hardware']['gpu_shared_mem_used'], 40)
        info.update(prefill_attention_route='tiled_int8', kv_allocated_bytes=512)
        actual = bench.intel_measurement({'engine': info})
        self.assertEqual(actual['prefill_attention_route'], 'tiled_int8')
        self.assertEqual(actual['kv_allocated_bytes'], 512)


if __name__ == "__main__":
    unittest.main()
