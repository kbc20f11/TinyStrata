"""Loopback HTTP and real model profiles, with a CPU-only stand-in for native READY."""
from copy import deepcopy
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_model_library as fixtures
from test_model_library import QWEN, INKLING
from test_expert_placement_control import Download, Engine
from serve import config, frontend
from serve.model_switch import ModelBundle
from serve.server import Service, engine_args

ROUTE = '/v1/model/context'
LFM = 'lfm2.5-24b-a2b'


class ContextTests(unittest.TestCase):
    http = fixtures.LibraryHTTPTests.http

    def setUp(self):
        fixtures.LibraryHTTPTests.setUp(self)
        self.svc, self.control = self.f.svc, self.f.control
        self.old = self.svc.engine = Engine(self.svc.tok)
        for model in (QWEN, LFM, INKLING):
            profile = self.f.profiles.get(model)
            cfg = deepcopy(profile.config)
            cfg.pop('model_bootstrap', None)
            cfg['vision_mode'] = 'no'
            if model == QWEN:
                cfg['args'] += ['--kv-type', 'int8', '--kv-grow', '--expert-slots', '32']
                cfg.update(expert_gpu_count=1280, placement_reserve_mib=256)
            Path(cfg['args'][cfg['args'].index('--model') + 1]).touch()
            self.f.profiles.update(model, cfg, save=True)
            self.control._downloads[model] = Download()
        self.path = self.f.profiles.get(QWEN).path
        self.original = self.path.read_bytes()
        self.enterContext(patch.object(frontend, 'ENV_TO_USER', frontend.ENV_TO_USER))
        self.enterContext(patch.dict(frontend._TOOL_ORDERS))
        self.prepare = self.enterContext(patch.object(self.control, '_prepare', side_effect=self.bundle))
        fixtures.LibraryHTTPTests.start_http(self)

    def bundle(self, model, configuration=None):
        profile = self.f.profiles.get(model)
        cfg = deepcopy(profile.config if configuration is None else configuration)
        args = engine_args(cfg)
        requested = args[args.index('--max-context') + 1]
        engine = Engine(self.svc.tok, loaded=False)
        engine.max_context = 8192 if requested == 'auto' else int(requested)
        fresh = Service(engine, self.svc.tok, self.svc.template, model_name=model, generation_defaults=cfg)
        return ModelBundle(model, cfg, profile.path, fresh)

    def post(self, value, model=QWEN, **kwargs):
        return self.http(path=ROUTE, body={'model': model, 'max_context': value}, **kwargs)

    def read(self):
        status, data = self.http(method='GET', path=ROUTE)
        self.assertEqual(status, 200, data)
        return data

    def finish(self, state='ready'):
        self.control._worker.join(5)
        result = self.read()
        self.assertEqual(result['operation']['state'], state, result)
        self.assertFalse(result['operation']['switching'])
        self.assertIsNone(result['context']['pending'])
        return result

    def test_auto_manual_reset_and_noop_preserve_other_settings(self):
        initial = self.read()['context']
        self.assertEqual(initial, dict(model=QWEN, requested='auto', model_limit=262144,
                                       allocated_tokens=8192, pending=None))
        self.assertEqual(self.post('auto')[0], 200)
        self.prepare.assert_not_called()
        saved = config.load(self.path)
        self.assertEqual(self.post(65536)[0], 202)
        self.assertEqual(self.finish()['context'], dict(initial, requested=65536, allocated_tokens=65536))
        self.assertEqual(config.load(self.path), config.apply(saved, {'max_context': 65536})[0])
        self.assertEqual(self.http(method='GET', path='/health')[1]['max_context'], 65536)
        self.assertEqual(self.post(65536)[0], 200)
        self.assertEqual(self.prepare.call_count, 1)
        self.assertEqual(self.post('auto')[0], 202)
        self.assertEqual(self.finish()['context'], initial)
        self.assertEqual(config.load(self.path), saved)

    def test_unloaded_capacity_is_unknown_until_reload(self):
        self.old.unload()
        self.assertIsNone(self.read()['context']['allocated_tokens'])
        self.assertEqual(self.post('auto')[0], 200)
        self.assertFalse(self.svc.loaded())
        self.assertEqual(self.post(4096)[0], 202)
        self.assertEqual(self.finish()['context']['allocated_tokens'], 4096)

    def test_model_limits_and_profile_isolation(self):
        for model, minimum, limit in ((LFM, 16, 131072), (INKLING, 256, 1048576)):
            with self.subTest(model=model):
                self.assertEqual(self.http(path='/v1/model/switch', body={'model': model})[0], 202)
                self.assertEqual(self.finish()['context']['model_limit'], limit)
                self.assertEqual(self.post(limit + 1, model)[0], 400)
                self.assertEqual(self.post(minimum - 1, model)[0], 400)
                self.assertEqual(self.post(limit, model)[0], 202)
                self.assertEqual(self.finish()['context']['allocated_tokens'], limit)
                self.assertEqual(config.value_of(config.load(self.f.profiles.get(model).path), 'max_context'), limit)
                self.assertEqual(self.path.read_bytes(), self.original)

    def test_invalid_requests_never_unload_or_save(self):
        for value in (None, False, 8192.0, '8192', '', [], {}, 0, -1, 15, 262145):
            with self.subTest(value=value):
                self.assertEqual(self.post(value)[0], 400)
        for body in ({'model': QWEN}, {'max_context': 4096},
                     {'model': QWEN, 'max_context': 4096, 'kv_type': 'fp16'}):
            self.assertEqual(self.http(path=ROUTE, body=body)[0], 400)
        self.assertEqual(self.post(4096, LFM)[0], 409)
        self.svc.model_available = False
        self.assertEqual(self.post(4096)[0], 409)
        self.assertEqual(self.old.unloads, 0)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.prepare.assert_not_called()

    def test_authentication_json_and_origin(self):
        self.svc.api_key = 'fixture-secret'
        auth = {'Authorization': 'Bearer fixture-secret'}
        self.assertEqual(self.http(method='GET', path=ROUTE)[0], 401)
        self.assertEqual(self.http(method='GET', path=ROUTE, headers=auth)[0], 200)
        self.assertEqual(self.post(4096)[0], 401)
        self.assertEqual(self.post(4096, headers={**auth, 'Content-Type': 'text/plain'})[0], 415)
        self.assertEqual(self.post(4096, headers={**auth, 'Origin': 'https://foreign.invalid'})[0], 403)
        self.prepare.assert_not_called()

    def test_busy_then_pending_context_is_not_published_early(self):
        with self.control.admit():
            self.assertEqual(self.post(4096)[0], 409)
        with self.svc.fifo:
            self.assertEqual(self.post(4096)[0], 409)
        with patch.object(self.control._downloads[QWEN], 'state', 'verifying'):
            self.assertEqual(self.post(4096)[0], 409)
        self.prepare.assert_not_called()
        release = threading.Event()
        activate = self.control._activate

        def delayed(*args, **kwargs):
            if not release.wait(5):
                raise TimeoutError('fixture release')
            activate(*args, **kwargs)

        with patch.object(self.control, '_activate', side_effect=delayed):
            try:
                self.assertEqual(self.post(4096)[0], 202)
                pending = self.read()
                self.assertTrue(pending['operation']['switching'])
                self.assertEqual(pending['context']['pending'], 4096)
                self.assertEqual(pending['context']['requested'], 'auto')
                self.assertIsNone(pending['context']['allocated_tokens'])
                self.assertEqual(self.path.read_bytes(), self.original)
                self.assertEqual(self.post(8192)[0], 409)
                self.assertEqual(self.http(path='/v1/load', body={})[0], 503)
            finally:
                release.set()
            self.assertEqual(self.finish()['context']['allocated_tokens'], 4096)

    def test_wrong_ready_restores_old_engine_then_retry_succeeds(self):
        def wrong_ready(bundle, **kwargs):
            bundle.engine.restart()
            bundle.engine.max_context = 2048

        with patch.object(self.control, '_activate', side_effect=wrong_ready):
            self.assertEqual(self.post(16384)[0], 202)
            result = self.finish('error')
        self.assertTrue(result['operation']['rolled_back'])
        self.assertIs(self.svc.engine, self.old)
        self.assertTrue(self.old.alive())
        self.assertEqual(result['context']['allocated_tokens'], 8192)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(self.post(16384)[0], 202)
        self.assertEqual(self.finish()['context']['requested'], 16384)

    def test_losing_active_image_support_aborts_the_change(self):
        vision = self.svc.vision = Mock(startup_error='')
        self.assertTrue(self.svc.vision_available())
        self.assertEqual(self.post(4096)[0], 202)  # the candidate is text-only
        self.assertTrue(self.finish('error')['operation']['rolled_back'])
        self.assertIs(self.svc.vision, vision)
        vision.restart.assert_called_once()
        self.assertEqual(self.path.read_bytes(), self.original)


if __name__ == '__main__':
    unittest.main()
