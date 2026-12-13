"""Legacy image-generation config must not obstruct image understanding or change user data."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import tinyconfig
from serve.model_switch import MODEL_FIELDS


class GeneratorRetirement(unittest.TestCase):
    def test_full_settings_migration_preserves_vision_sampling_and_nested_images(self):
        for backend in ('cuda', 'hip', 'sycl'):
            for mode in ('gpu', 'cpu', 'no'):
                with self.subTest(backend=backend, mode=mode):
                    cfg = {'backend': backend, 'arch': 'qwen35moe', 'model_name': 'qwen3.6-35b-a3b',
                           'args': ['--max-context', '32768'], 'vision_mode': mode,
                           'vision': {'exe': 'vision.exe', 'mmproj': 'mmproj.gguf', 'model': 'model.gguf',
                                      'gpu': mode == 'gpu'},
                           'sampling': {'temperature': 0.7}, 'api_key': 'private',
                           'private_state': {'images': [{'url': 'data:image/png;base64,AAAA'}]}}
                    before = deepcopy(cfg)
                    after, _ = tinyconfig.migrate_settings(cfg)
                    self.assertEqual(cfg, before)
                    self.assertEqual(after['private_state'], before['private_state'])
                    self.assertEqual(after['sampling']['temperature'], 0.7)
                    again, changed = tinyconfig.migrate_settings(after)
                    self.assertFalse(changed)
                    self.assertEqual(again, after)

    def test_switch_keeps_image_understanding_without_retired_worker_state(self):
        for key in ('restore_after_load', 'last_image_at', 'vision_held', 'vram_reserve', 'vram_reserve_asked'):
            self.assertNotIn(key, MODEL_FIELDS)
        self.assertIn('vision', MODEL_FIELDS)


if __name__ == '__main__':
    unittest.main(verbosity=2)
