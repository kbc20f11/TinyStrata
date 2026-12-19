"""Managed Intel input chunk policy, independent of a local GPU."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from serve import config, intel_backend, intel_chunks as chunks, intel_models, server, tinyconfig


class IntelChunkSettings(unittest.TestCase):
    def test_six_profiles_retire_small_sizes_but_keep_saved_supported_choices(self):
        self.assertEqual(set(chunks.B390_ORDER), set(intel_models.MODEL_PROFILES))
        for model, profile in intel_models.MODEL_PROFILES.items():
            cfg = dict(backend="sycl", model_name=model, arch=intel_models.MODEL_ARCHES[model],
                       intel_profile=profile, args=["--chunk", "512"], vision_mode="no")
            original = deepcopy(cfg)
            with self.subTest(model=model):
                self.assertEqual(sorted(chunks.B390_ORDER[model]), list(chunks.SIZES))
                auto, changed = tinyconfig.migrate_settings(cfg)
                self.assertTrue(changed)
                self.assertEqual(config.value_of(auto, "chunk"), "auto")
                self.assertEqual(cfg, original)
                for selection in ("auto", *chunks.SIZES):
                    saved, _ = config.apply(auto, {"chunk": selection})
                    self.assertEqual(chunks.requested(chunks.migrate(saved)), selection)
                    inherited = {chunks.AUTO_ENV.lower(): "wrong", chunks.ORDER_ENV: "512"}
                    child = intel_backend.runtime_environment(saved, inherited)
                    self.assertEqual(child[chunks.AUTO_ENV.lower()], str(int(selection == "auto")))
                    self.assertEqual(child[chunks.ORDER_ENV], ",".join(map(str, chunks.B390_ORDER[model])))
                for value in (128, 512, 1025, 8192):
                    with self.assertRaises(ValueError):
                        config.apply(auto, {"chunk": value})
                for separate in ({**cfg, "intel_profile": "generic"}, {**cfg, "backend": "hip"}):
                    self.assertIs(chunks.migrate(separate), separate)

    def test_at_64k_floor_and_below_with_unavailable_largest_size(self):
        model = intel_models.QWEN_MODEL
        cfg = dict(intel_profile=intel_models.MODEL_PROFILES[model], args=["--chunk", "auto"])
        info = dict(chunk=2048, chunk_context_1024=98304, chunk_context_2048=65536, chunk_context_4096=0)
        with patch.dict(chunks.B390_ORDER, {model: (4096, 2048, 1024)}):
            estimates = chunks.settings(cfg, model, info)["estimated_contexts"]
            self.assertEqual(estimates, {"1024": 98304, "2048": 65536, "auto": 65536})
            forced = chunks.settings(cfg, model, info, forced=True)
            self.assertEqual(forced["estimated_contexts"]["auto"], 98304)
            info.update(chunk_context_1024=63488, chunk_context_2048=57344)
            self.assertEqual(chunks.settings(cfg, model, info)["estimated_contexts"]["auto"], 63488)
            cfg["args"].extend(["--max-context", "32768"])
            self.assertEqual(chunks.settings(cfg, model, info)["estimated_contexts"]["auto"], 57344)

    def test_image_pause_forces_minimum_only_for_current_load(self):
        for flag in ("--prefill", "--chunk"):
            for saved, mode in (("4096", "0"), ("1024", "1")):
                engine = object.__new__(server.StrataEngine)
                engine._sycl_images = True
                env = {chunks.AUTO_ENV.lower(): mode, "OTHER": "value"}
                engine.spawn = ("engine", ["--vision", flag, saved], None, None, env, False)
                original = deepcopy(engine.spawn)
                with patch.object(server.StrataEngine, "__init__", return_value=None) as start:
                    engine._start_text_only()
                    self.assertEqual(start.call_args.args[1], [flag, "1024"])
                    self.assertEqual(start.call_args.args[4], {chunks.AUTO_ENV: "0", "OTHER": "value"})
                self.assertEqual(engine.spawn, original)


if __name__ == "__main__":
    unittest.main()
