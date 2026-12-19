"""Run the TinyStrata benchmark protocols documented in benchmark/README.md.

Uses the installed model profiles, isolated localhost API processes and the
existing TinyStrata Python dependencies. Results stay outside the source tree.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Also support `python benchmark/run.py` when the repository is not on PYTHONPATH.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from serve import config, qwen4_runtime, tinyconfig

GIB = 1 << 30
MODELS = {
    'qwen': ('config.json', 'qwen35moe', 'qwen3.6-35b-a3b'),
    'gemma': ('config-gemma4.json', 'gemma4', 'gemma-4-26b-a4b-it'),
    'lfm': ('config-lfm2.json', 'lfm2moe', 'lfm2.5-24b-a2b'),
    'clover': ('config-clover.json', 'clover_moe', 'clover-35b-a3b-preview'),
}
TEXT_ONLY_MODELS = ('lfm', 'clover')
TIEL_MODEL = ('config-tiel-coder.json', 'qwen35moe', 'tiel-coder-35b-a3b')
INKLING_MODEL = ('config-inkling2.json', 'inkling2_loop', 'inkling-2-mini')
QWEN4_MODEL = ('config-qwen4.json', qwen4_runtime.ARCH, qwen4_runtime.MODEL)
INTEL_TEXT_CONFIGS = {'qwen': 'config-sycl.json', 'tiel': 'config-tiel-coder-sycl.json',
                      'gemma': 'config-gemma4-sycl.json', 'lfm': 'config-lfm2-sycl.json',
                      'clover': 'config-clover-sycl.json'}
INTEL_CONFIGS = {**INTEL_TEXT_CONFIGS, 'qwen4': 'config-qwen4-sycl.json'}
INTEL_TARGET_ONLY = ('gemma', 'lfm', 'clover')
# Adding a model must not change the existing v1 texts/image or their hashes.
CLOVER_SAMPLING = {'temperature': 0.0, 'top_p': 1.0, 'top_k': 64, 'min_p': 0.0,
                   'presence_penalty': 0.9, 'repetition_penalty': 1.05, 'frequency_penalty': 0.0}
ENGINE_KEYS = ('model', 'family', 'version', 'kv', 'kv_grow', 'mtp', 'clover_draft', 'clover_mode',
               'mtp_auto', 'lookup_draft', 'lookup_capacity', 'last_lookup_draft',
               'lookup_rounds', 'lookup_skipped', 'lookup_ms_short', 'lookup_ms_strong',
               'clover_accept', 'clover_accept_ratio', 'clover_accept_delta',
               'clover_draft_penalty_gpu', 'clover_gpu_exact_verify',
               'clover_block_size', 'clover_threshold', 'clover_blocks', 'clover_passes',
               'clover_preview_ms', 'clover_replay_ms', 'clover_select_ms', 'clover_copy_bytes',
               'clover_preview_cpu_entries', 'clover_preview_gpu_entries', 'clover_preview_cpu_ms',
               'clover_preview_wmma_calls', 'clover_preview_simt_calls',
               'clover_query_tile', 'clover_query_shared_calls',
               'clover_last_mode', 'clover_last_block_size', 'clover_last_threshold',
               'clover_last_accept', 'clover_last_accept_ratio', 'clover_last_accept_delta',
               'clover_last_draft_penalty_gpu', 'clover_last_gpu_exact_verify',
               'cpu_workers', 'cpu_threads', 'vision', 'images',
               'max_context', 'context_auto', 'chunk', 'chunk_auto', 'expert_auto',
               'expert_slots', 'expert_total', 'expert_cache_bytes', 'expert_cache_mib',
               'expert_cache_full_bytes', 'expert_cache_full_mib',
               'kv_logical_bytes', 'kv_mapped_bytes', 'kv_host_bytes', 'kv_committed_rows', 'gpu_cc',
               'q36_mmvq_il', 'q36_mmvq_il_auto', 'q36_int8_fdec',
               'q36_main_mmq', 'q36_main_mmq_auto', 'q36_mtp_mmq',
               'q36_mmq_min_rows', 'q36_mmq_auto_workspace_bytes',
               'hip_vmm_family', 'hip_vmm_verified', 'hip_vmm_driver_min_kib', 'hip_vmm_quantum_kib',
               'hip_runtime_version', 'hip_compiled_version', 'hip_vmm_reason')
ENGINE_KEYS += ('backend', 'experimental', 'intel_profile', 'memory_model', 'single_weight_store', 'model_family', 'mandatory_thinking',
                'lfm_q4_fp32_blocks', 'lfm_q4_dp4a', 'lfm_prefill_q4_dp4a', 'gemma_pv_split', 'gemma_q6_head_fp32', 'gemma_q4_dp4a', 'clover_fused_t1_hint',
                'device_vendor', 'device_id', 'device_integrated', 'device_architecture',
                'adapter_luid', 'adapter_node_mask')
ENGINE_KEYS += ('arch', 'layers', 'visits', 'drafting', 'drafter', 'vision_backend')
ENGINE_KEYS += ('requested_mtp', 'assistant', 'mtp_fallback', 'assistant_weight_bytes')
ENGINE_KEYS += ('spec', 'mtp_max', 'mtp_position_limit', 'kv_resident', 'prefill_cap', 'vram_free_mib')
ENGINE_KEYS += ('os_headroom_bytes',)
INTEL_CHUNK_KEYS = ('chunk_context_1024', 'chunk_context_2048', 'chunk_context_4096')
ENGINE_KEYS += INTEL_CHUNK_KEYS
INTEL_ENGINE_KEYS = INTEL_CHUNK_KEYS + ('kv_used_tokens', 'kv_allocated_bytes', 'context_budget_device', 'context_bytes_device',
                     'context_bytes', 'allocation_host_available_bytes', 'allocation_gpu_limit_bytes',
                     'context_bytes_host_visible', 'context_bytes_host_only', 'context_wddm_known',
                     'context_wddm_available_raw', 'context_wddm_headroom', 'context_wddm_usable',
                     'attention_route', 'prefill_attention_route', 'decode_attention_route', 'os_headroom_bytes')
CLOVER_INFO_FLOATS = ('clover_threshold', 'clover_last_threshold', 'clover_preview_ms',
                      'clover_replay_ms', 'clover_select_ms', 'clover_preview_cpu_ms',
                      'clover_accept_ratio', 'clover_accept_delta', 'clover_last_accept_ratio', 'clover_last_accept_delta')
CLOVER_INFO_PROBABILITIES = ('clover_threshold', 'clover_last_threshold', 'clover_accept_ratio',
                            'clover_accept_delta', 'clover_last_accept_ratio', 'clover_last_accept_delta')


def engine_snapshot(info):
    """Keep public benchmark fields; native INFO's known decimal fields can be strings."""
    result = {key: value for key, value in info.items() if key in ENGINE_KEYS}
    for key in CLOVER_INFO_FLOATS:
        value = result.get(key)
        if isinstance(value, str):
            try:
                parsed = float(value)
            except ValueError:
                continue
            if math.isfinite(parsed):
                result[key] = parsed
    return result


def validate_engine_snapshot(info):
    for key in CLOVER_INFO_FLOATS:
        if key not in info:
            continue
        value = info[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid native Clover INFO number: {key}={value!r}')
        if key in CLOVER_INFO_PROBABILITIES and value > 1:
            raise ValueError(f'Invalid native Clover probability setting: {key}={value!r}')


def validate_clover_self_spec(info, profile, *, after_request=False):
    """Require native confirmation of an explicitly labelled self-spec profile."""
    if info.get('clover_mode') != 'self-spec' or info.get('clover_draft') != profile['draft'] or \
            info.get('clover_accept') != profile['accept']:
        raise ValueError(f'Clover self-spec settings differ from requested profile: {info}')
    for field in ('accept_ratio', 'accept_delta'):
        value = info.get('clover_' + field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or \
                not math.isfinite(value) or abs(value - profile[field]) > 1e-6:
            raise ValueError(f'Clover self-spec {field} differs from requested profile: {info}')
    if after_request:
        if info.get('clover_last_mode') != 'self-spec' or info.get('clover_last_accept') != profile['accept']:
            raise ValueError(f'Clover request did not use the selected self-spec acceptance rule: {info}')
        for field in ('accept_ratio', 'accept_delta'):
            value = info.get('clover_last_' + field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or \
                    not math.isfinite(value) or abs(value - profile[field]) > 1e-6:
                raise ValueError(f'Clover request used a different {field}: {info}')


def save(path, value):
    with Path(path).open('w', encoding='utf-8') as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.flush()
        os.fsync(out.fileno())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def child_environment(environ=None):
    # Library discovery stays available; experimental engine tuning does not.
    source = os.environ if environ is None else environ
    discovery = {'CUDA_PATH', 'CUDA_HOME', 'HIP_PATH', 'HIP_CLANG_PATH', 'ROCM_PATH', 'ROCM_HOME'}
    tuning = ('STRATA_', 'TINYSTRATA_', 'ROCBLAS_', 'HIPBLAS', 'TENSILE_',
              'CUDA_', 'HIP_', 'HSA_', 'ROCR_', 'AMD_', 'GPU_')
    return {k: v for k, v in source.items() if k in discovery or k.startswith('CUDA_PATH_V')
            or not k.upper().startswith(tuning)}


def model_sampling(model, cases):
    if model == 'tiel':
        return dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                    presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
    if model == 'inkling':
        return dict(tinyconfig.INKLING_SAMPLING)
    if model == 'qwen4':
        return dict(qwen4_runtime.THINKING_SAMPLING)
    return dict(CLOVER_SAMPLING if model == 'clover' else cases['sampling'][model])


def model_definition(model):
    if model == 'inkling':
        return INKLING_MODEL
    if model == 'qwen4':
        return QWEN4_MODEL
    return TIEL_MODEL if model == 'tiel' else MODELS[model]


def benchmark_models(model, saved_profile=False, *, intel_text=False, intel=False, v2=False, v3=False):
    if intel_text or intel:
        if model == 'all' and intel:
            return benchmark_models(model, v2=True)
        profiles = INTEL_CONFIGS if intel else INTEL_TEXT_CONFIGS
        if model not in profiles:
            raise ValueError('Select qwen, tiel, gemma, lfm or clover with --intel-text; --intel also supports qwen4 and all')
        from serve.intel_backend import supports_model
        _, arch, name = model_definition(model)
        if not supports_model({'arch': arch, 'model_name': name}):
            raise ValueError(f'{name} is not enabled by the public Intel backend; private port checks do not admit it')
        return [model]
    if model not in (*MODELS, 'tiel', 'inkling', 'qwen4', 'all'):
        raise ValueError(f'Unsupported benchmark model: {model}')
    if model == 'tiel' and not (saved_profile or v2):
        raise ValueError('Tiel benchmarking requires v2, v3 or --saved-profile')
    if model == 'inkling' and not (saved_profile or v2):
        raise ValueError('Inkling benchmarking requires v2, v3 or --saved-profile')
    if model == 'qwen4' and not v3:
        raise ValueError('Qwen4 benchmarking requires application-default v3')
    return [*MODELS, *(['tiel'] if saved_profile or v2 else [])] if model == 'all' else [model]


def generation_passes(saved_profile=False):
    return (1,) if saved_profile else (1, 2)


def saved_config(original, model, folder, port, cases, *, copy_profiles=False):
    """Retain actual native/model choices; isolate only benchmark side effects."""
    if original.get('backend') == 'sycl':
        raise ValueError('Select --intel for application-default v3 or --intel-text for the fixed-context diagnostic')
    file, arch, name = model_definition(model)
    if original.get('arch', 'qwen35moe') != arch:
        raise ValueError(f'{file} does not select {arch}')
    cfg = copy.deepcopy(original)
    # Benchmark startup must load the already-installed model, even if the app
    # has never activated it or normally loads it lazily. Keep these lifecycle
    # changes private; native arguments and the source profile stay untouched.
    cfg.pop('model_bootstrap', None)
    cfg.pop('lazy_load', None)
    cfg.update(host='127.0.0.1', port=port, log=str(Path(folder) / 'engine.log'))
    cfg.setdefault('model_name', name)
    cfg.setdefault('sampling', model_sampling(model, cases))
    # Private loopback requests need no production authentication. The source
    # profile and every original key remain untouched.
    cfg.pop('api_key', None)
    cfg['env'] = config.without_api_keys(cfg.get('env') or {})
    prior = Path(cfg['env'].get('TINYSTRATA_Q36_EXPERT_PROFILE_DIR') or
                 (Path(original.get('log') or ROOT / 'engine.log').parent / 'expert-profiles'))
    private = Path(folder) / 'expert-profiles'
    if copy_profiles:
        if prior.is_dir(): shutil.copytree(prior, private)
        else: private.mkdir(parents=True, exist_ok=False)
    cfg['env']['TINYSTRATA_Q36_EXPERT_PROFILE_DIR'] = str(private)
    if cfg.get('expert_profile_save'):
        cfg['expert_profile_save'] = str(Path(folder) / 'expert-profile-save.bin')
    args = list(cfg.get('args') or [])
    if '--expert-profile-save' in args:
        args[args.index('--expert-profile-save') + 1] = str(Path(folder) / 'expert-profile-native.bin')
    cfg['args'] = args
    return cfg


def intel_text_config(original, model, folder, port, cases):
    """Retain the approved Intel native profile with explicit fixed-context differences.

    This is a pure configuration plan. Runtime build metadata and installed
    assets are checked separately before starting any benchmark service.
    """
    benchmark_models(model, intel_text=True)
    from serve import config as engine_config
    from serve.intel_backend import configure_backend, engine_args, validate_config, canonical_model, MODEL_PROFILES
    if original.get('backend') != 'sycl':
        raise ValueError('--intel-text requires an explicitly installed sycl profile')
    _, arch, name = model_definition(model)
    if model == 'gemma':
        from serve.intel_gemma_mtp import resolution
        if (original.get('draft_model') or '--draft-model' in original.get('args', []) or
                resolution(original)['requested_mtp']):
            raise ValueError('The fixed Intel text diagnostic is target-only; use --intel for the Gemma assistant policy')
    if original.get('arch', 'qwen35moe') != arch:
        raise ValueError('The Intel profile does not match the selected model architecture')
    validate_config(original, allow_uninstalled=True)
    selected = configure_backend(original)
    if canonical_model(selected) != name or selected.get('intel_profile') != MODEL_PROFILES[name]:
        raise ValueError('--intel-text requires the installed model-specific Intel profile')
    actual = engine_args(selected, allow_uninstalled=True)
    required = {'--kv-type': 'int8', '--mtp': '3', '--chunk': '1024',
                '--weight-memory': 'host', '--draft-vocab': '2048'}
    if model in INTEL_TARGET_ONLY:
        required = {'--kv-type': 'int8', '--mtp': '0', '--chunk': '1024',
                    '--weight-memory': 'host'}
        if model == 'clover':
            required.update({'--clover-mode': 'causal', '--clover-draft': '0', '--draft-vocab': '0'})
    if selected.get('intel_profile', 'generic') == 'generic':
        raise ValueError('--intel-text requires the approved optimized Intel MTP3 profile')
    for flag, expected in required.items():
        if flag not in actual or actual[actual.index(flag) + 1] != expected:
            raise ValueError(f'Intel text profile requires {flag} {expected}')
    if any(flag in actual for flag in ('--profile', '--no-graph', '--verify-graph')):
        raise ValueError('Intel text benchmarking does not combine profiling or manual graph variants')
    env = config.without_api_keys(selected.get('env') or {})
    if any(key.upper() not in ('ONEAPI_DEVICE_SELECTOR', 'UR_LOADER_PRELOAD_FILTER') for key in env):
        raise ValueError('Intel text benchmarking does not combine saved tuning environment overrides')
    cfg = {key: copy.deepcopy(selected[key]) for key in
           ('exe', 'tokenizer', 'backend', 'lib_dirs', 'gpu', 'intel_profile', 'args') if key in selected}
    base = Path(original.get('cwd') or ROOT).expanduser().resolve()
    def resolved(value):
        path = Path(value).expanduser()
        return str((path if path.is_absolute() else base / path).resolve())
    cfg, _ = engine_config.apply(cfg, {'max_context': 32768, 'chunk': 1024, 'kv_type': 'int8',
                                     'mtp': 0 if model in INTEL_TARGET_ONLY else 3})
    model_at = cfg['args'].index('--model') + 1
    cfg['args'][model_at] = resolved(cfg['args'][model_at])
    for key in ('exe', 'tokenizer'):
        if key in cfg:
            cfg[key] = resolved(cfg[key])
    cfg['lib_dirs'] = [resolved(path) for path in cfg.get('lib_dirs', [])]
    cfg.update(arch=arch, model_name=name, cwd=str(ROOT), host='127.0.0.1', port=port,
               log=str(Path(folder) / 'engine.log'), parallel=1, vision_mode='no',
               enable_thinking=True, max_tokens=32768,
               sampling=dict(tinyconfig.TIEL_SAMPLING) if model == 'tiel' else model_sampling(model, cases),
               env=env,
               memory_policy_version=tinyconfig.MEMORY_POLICY_VERSION,
               chunk_policy_version=tinyconfig.CHUNK_POLICY_VERSION,
               generation_policy_version=tinyconfig.GENERATION_POLICY_VERSION)
    validate_config(cfg, allow_uninstalled=True)
    return cfg


def intel_text_parameters(cfg):
    """Record the effective model profile; auto is resolved from current source.

    This is a configuration plan, not native INFO or a hardware measurement.
    Exact resident argv and available INFO are checked separately at runtime.
    """
    from serve.intel_backend import engine_args, canonical_model
    from serve.intel_models import TARGET_ONLY_MODELS, CLOVER_MODEL
    args = engine_args(cfg, allow_uninstalled=True)
    value = lambda flag, default=None: args[args.index(flag) + 1] if flag in args else default
    model = canonical_model(cfg)
    target = model in TARGET_ONLY_MODELS
    return {'model': model, 'profile': cfg['intel_profile'], 'context_tokens': int(value('--max-context')),
            'kv': value('--kv-type'), 'mtp': int(value('--mtp')), 'chunk_tokens': int(value('--chunk')),
            'chunk_policy': 'fixed C1024', 'draft_vocab': int(value('--draft-vocab', '0')),
            'mode': 'causal_d0' if model == CLOVER_MODEL else 'target_only' if target else 'mtp',
            'assistant': False,
            'native_profile': ('Dedicated Intel causal D0/INT8/MTP0; no assistant, draft, lookup or images'
                               if model == CLOVER_MODEL else
                               'Dedicated Intel target-only INT8/MTP0; no assistant or images' if target else
                               'Retained approved Intel MTP3/INT8/draft2048; graphs use profile defaults')}


def validate_intel_text_engine(info, health, cfg):
    """Confirm the actual API/device and the fixed-context text variant."""
    if (health.get('backend') != 'sycl' or health.get('intel_profile') != cfg['intel_profile'] or
            not isinstance(health.get('experimental'), bool) or health.get('model') != cfg['model_name'] or
            health.get('images') is not False):
        raise ValueError('The owned API does not identify the selected Intel text profile')
    from serve.intel_backend import canonical_model
    from serve.intel_models import TARGET_ONLY_MODELS
    target = canonical_model(cfg) in TARGET_ONLY_MODELS
    expected_mtp = 0 if target else 3
    expected_chunk = intel_text_parameters(cfg)['chunk_tokens'] if target else 1024
    if (info.get('backend') != 'sycl' or info.get('memory_model') != 'uma' or
            info.get('kv') != 'int8' or info.get('mtp') != expected_mtp or info.get('max_context') != 32768 or
            info.get('vision') != 0 or info.get('device_vendor') != 32902 or info.get('device_integrated') != 1 or
            info.get('kv_grow') not in (None, False, 0)):
        raise ValueError(f'Intel engine does not match the fixed INT8/MTP{expected_mtp} UMA text variant: {info}')
    if info.get('chunk') not in (None, expected_chunk):
        raise ValueError('Intel engine reports a different input chunk size')
    if target:
        if (info.get('model') != cfg['model_name'] or info.get('family', info.get('model_family')) != cfg['arch'] or
                type(info.get('mtp')) is not int or info.get('single_weight_store') != 1):
            raise ValueError('Intel target-only engine identity/one-arena contract differs from its model profile')
        if cfg['arch'] == 'lfm2moe' and info.get('mandatory_thinking') != 1:
            raise ValueError('Intel LFM benchmark requires the native mandatory-thinking contract')
        if cfg['arch'] == 'clover_moe' and (info.get('clover_mode') not in (None, 'causal') or
                                           info.get('clover_draft') not in (None, 0)):
            raise ValueError('Intel Clover benchmark requires causal D0')
    cache_bytes(info, intel_text=True)


def intel_runtime_build(cfg, option):
    from serve.model_setup import validate_intel_executable
    proof = validate_intel_executable(cfg, allow_legacy=False)
    if proof is None:
        raise ValueError(f'{option} requires an installed native build with current capability metadata')
    from serve.intel_backend import canonical_model
    from serve.intel_models import TARGET_ONLY_MODELS
    if canonical_model(cfg) in TARGET_ONLY_MODELS:
        from serve.intel_capabilities import validate_capabilities
        validate_capabilities(proof.report, model=canonical_model(cfg), profile=cfg['intel_profile'], allow_legacy=False)
    folders = [Path(cfg['exe']).parent, *(Path(path) for path in cfg.get('lib_dirs', []))]
    manifests = list(dict.fromkeys(path / '.tinystrata-intel-runtime.json' for path in folders
                                  if (path / '.tinystrata-intel-runtime.json').is_file()))
    if not manifests:
        raise ValueError(f'{option} requires an app-local staged/imported runtime manifest')
    return {'executable': proof.executable, 'executable_sha256': proof.sha256,
            'capabilities': proof.report,
            'stage_manifests': [{'path': str(path), 'sha256': sha256(path)} for path in manifests]}


def intel_text_build(cfg):
    return intel_runtime_build(cfg, '--intel-text')


def intel_config(original, model, folder, port, *, gemma_mtp=None):
    """Use managed defaults with the installed model, device and image assets."""
    from serve import model_setup
    from serve.intel_backend import canonical_model, configure_backend, engine_args
    from serve.intel_models import MODEL_PROFILES, VISION_MODELS
    from serve.model_profiles import fresh_profile_defaults

    _, arch, name = model_definition(model)
    if (original.get('backend') != 'sycl' or canonical_model(original) != name or
            original.get('intel_profile') != MODEL_PROFILES[name]):
        raise ValueError('--intel requires the installed model-specific SYCL profile')
    original_args = engine_args(original)
    device = int(original_args[original_args.index('--device') + 1])
    base = Path(original.get('cwd') or ROOT).expanduser().resolve()

    def resolved(value):
        return str((base / Path(value).expanduser()).resolve())

    model_path = model_setup.model_path(original)
    if model_path is None or not model_path.is_file():
        raise ValueError(f'{INTEL_CONFIGS[model]} needs its installed SYCL GGUF')
    cfg = fresh_profile_defaults(name, arch)
    # Intel resolves MTP from the runtime and the model's managed policy.
    if '--mtp' in cfg['args']:
        index = cfg['args'].index('--mtp')
        del cfg['args'][index:index + 2]
    cfg['args'] += ['--model', str(model_path)]
    cfg.update(backend='sycl', intel_profile=original['intel_profile'], gpu=device,
               cwd=str(ROOT), host='127.0.0.1', port=port, log=str(Path(folder) / 'engine.log'),
               parallel=1, vision_mode='gpu' if name in VISION_MODELS else 'no',
               download_dir=resolved(original.get('download_dir') or model_path.parent),
               lib_dirs=[resolved(path) for path in original.get('lib_dirs', [])],
               env={key: value for key, value in (original.get('env') or {}).items()
                    if key.upper() in ('ONEAPI_DEVICE_SELECTOR', 'UR_LOADER_PRELOAD_FILTER')})
    for key in ('exe', 'tokenizer'):
        if original.get(key):
            cfg[key] = resolved(original[key])
    if model == 'qwen4':
        for key in ('qwen4_engram', 'qwen4_pack', 'qwen4_mtp_pack'):
            if not original.get(key):
                raise ValueError(f'{INTEL_CONFIGS[model]} needs the managed {key} for v3')
            cfg[key] = resolved(original[key])
    if model == 'gemma' and original.get('draft_model'):
        cfg['draft_model'] = resolved(original['draft_model'])
    cfg, _ = tinyconfig.migrate_settings(configure_backend(cfg))
    if name in VISION_MODELS:
        vision = original.get('vision') or {}
        for key, nested in (('vision_exe', 'exe'), ('vision_mmproj', 'mmproj')):
            if value := original.get(key) or vision.get(nested):
                cfg[key] = resolved(value)
        cfg = model_setup.configure_vision(cfg, model_path)
        if not cfg.get('vision'):
            raise ValueError(f'{name} needs its verified SYCL image encoder and projector for v3')
    if model == 'gemma':
        if gemma_mtp is not None:
            cfg = intel_gemma_override(cfg, gemma_mtp)
        cfg = model_setup.configure_assistant(cfg)
    return cfg


def intel_gemma_override(cfg, depth):
    """One diagnostic override; canonical managed defaults remain independent."""
    from serve.intel_models import GEMMA_MODEL
    from serve.intel_gemma_mtp import explicit
    if cfg.get('backend') != 'sycl' or cfg.get('model_name') != GEMMA_MODEL:
        raise ValueError('--gemma-mtp requires the Intel Gemma profile')
    new = explicit(cfg, depth)
    args = new['args']
    if '--mtp' in args:
        args[args.index('--mtp') + 1] = str(depth)
    else:
        args.extend(('--mtp', str(depth)))
    return new


def validate_intel_chunk(info, cfg, arguments, capabilities):
    """Check the effective native size, not just the compatibility launch argument."""
    from serve.intel_chunks import AUTO_TARGET, B390_ORDER, SIZES
    from serve.intel_models import MODEL_CONTEXT_LIMITS, MODEL_PROFILES, QWEN_MODEL, TIEL_MODEL

    model = cfg['model_name']
    qwen4 = model == qwen4_runtime.MODEL
    preferred = int(arguments[arguments.index('--prefill' if qwen4 else '--chunk') + 1])
    actual = info.get('chunk')
    saved = config.value_of(cfg, 'chunk')
    automatic = saved in (None, 'auto', 0)
    version = capabilities.get('chunk_policy_version')
    if version is None:
        # Older stages have no per-size estimates. Only Qwen/Tiel allowed
        # a larger automatic size, and their B390 profile capped it at 2048.
        valid = {preferred}
        if not qwen4:
            valid.add(None)
            if automatic and info.get('chunk_auto'):
                if preferred in (512, 1024):
                    valid.update(size for size in (128, 256, 512) if size < preferred)
                if (preferred == 1024 and info.get('device_id') == 0xB082 and
                        model in (QWEN_MODEL, TIEL_MODEL) and cfg['intel_profile'] == MODEL_PROFILES[model]):
                    valid.add(2048)
        if actual not in valid:
            raise ValueError('Unexpected Intel chunk for the installed legacy profile')
        return
    if type(version) is not int or version != 1:
        raise ValueError(f'Unsupported Intel chunk policy version: {version!r}')
    if (type(actual) is not int or actual not in SIZES or type(info.get('chunk_auto')) is not int or
            info['chunk_auto'] != int(automatic) or preferred != (1024 if automatic else saved)):
        raise ValueError('Intel chunk mode or startup size differs from the requested profile')
    estimates = {size: info.get(f'chunk_context_{size}') for size in SIZES}
    if any(type(n) is not int or not 0 <= n <= MODEL_CONTEXT_LIMITS[model] for n in estimates.values()):
        raise ValueError(f'Invalid Intel chunk context estimates: {estimates}')
    context = config.value_of(cfg, 'max_context')
    fixed = type(context) is int and context > 0
    target = context if fixed else AUTO_TARGET
    expected = saved
    if automatic:
        expected = next((size for size in B390_ORDER[model] if estimates[size] >= target), 1024)
    if actual != expected or info.get('max_context') != (context if fixed else estimates[actual]):
        raise ValueError(f'Intel chunk or KV capacity differs from the measured profile: {actual}, {estimates}')


def validate_intel_engine(info, health, cfg, arguments, output_limit=None, *, capabilities=None):
    """Bind measured READY/INFO to the private application's resolved profile."""
    has_images = bool(cfg.get('vision'))
    if (health.get('backend') != 'sycl' or health.get('intel_profile') != cfg['intel_profile'] or
            health.get('model') != cfg['model_name'] or health.get('images') is not has_images):
        raise ValueError('The owned API does not identify the selected managed Intel profile')
    model = cfg['model_name']
    validate_intel_chunk(info, cfg, arguments, capabilities or {})
    if model == qwen4_runtime.MODEL:
        capacity = validate_qwen4_engine(info, health, cfg)
        if (info.get('backend') != 'sycl' or info.get('device_vendor') != 0x8086 or
                info.get('device_id') != 0xB082 or info.get('device_integrated') != 1 or
                info.get('memory_model') != 'uma' or info.get('single_weight_store') != 1):
            raise ValueError(f'Native INFO does not match the managed Intel Qwen4 B390 profile: {info}')
        return capacity
    resolved = {flag: arguments[arguments.index(flag) + 1] for flag in ('--kv-type', '--mtp')}
    from serve.intel_gemma_mtp import configured, validate_actual
    gemma_mtp = configured(cfg)
    if gemma_mtp:
        validate_actual(info, int(resolved['--mtp']))
    if (info.get('backend') != 'sycl' or info.get('device_vendor') != 0x8086 or
            info.get('device_integrated') != 1 or info.get('memory_model') != 'uma' or
            info.get('kv') != resolved['--kv-type'] or (not gemma_mtp and info.get('mtp') != int(resolved['--mtp'])) or
            info.get('vision') != int(has_images) or info.get('images') is not has_images):
        raise ValueError(f'Native INFO does not match the managed Intel UMA profile: {info}')
    capacity = info.get('max_context')
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(f'Invalid native READY context: {capacity!r}')
    if output_limit is not None:
        required = required_context(16384, output_limit)
        if capacity < required:
            raise ValueError(f'Application-selected context is {capacity:,}; the request needs {required:,} tokens')
    return capacity


def required_context(input_tokens, output_tokens):
    from serve.server import CTX_SLACK
    return input_tokens + output_tokens + CTX_SLACK


def intel_measurement(metrics):
    """Expose observed counters and mark missing native measurements unavailable."""
    engine = metrics['engine']
    hardware = metrics.get('hardware', {})
    return {**{key: engine.get(key) for key in ('backend', 'max_context', 'chunk', 'chunk_auto', 'kv', 'mtp', 'vision', 'images',
                                               'requested_mtp', 'assistant', 'mtp_fallback', 'assistant_weight_bytes')},
            **{key: engine.get(key) for key in INTEL_ENGINE_KEYS},
            'hardware': {key: hardware.get(key) for key in (
                'ram_used', 'ram_total', 'gpu_shared_mem_used', 'gpu_memory_usage_scope', 'gpu_metric_status')}}


def intel_memory_from_log(path):
    """Read the startup planner and native memory pool facts from the private log."""
    snapshots = {}
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        if line.startswith(('Intel context_auto=', 'Intel Qwen4 context_auto=')):
            key, start = 'context_planner', 2 if line.startswith('Intel Qwen4 ') else 1
        elif line.startswith('memory_pools stage=engine_ready '):
            key, start = 'ready_memory_pools', 2
        else:
            continue
        values = (field.split('=', 1) for field in line.split()[start:] if '=' in field)
        snapshots[key] = {name: int(value) if value.isdecimal() else value for name, value in values}
    return snapshots


def chunk_option(value):
    if value == 'auto':
        return 'auto'
    try:
        number = int(value)
        if 1 <= number <= 4096:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected auto or an input chunk from 1 to 4096')


def engine_environment(value):
    key, separator, text = value.partition('=')
    if key.upper() in config.API_KEY_VARIABLES:
        raise argparse.ArgumentTypeError('API keys are not engine tuning options')
    if not separator or re.fullmatch(r'(?:STRATA_|TINYSTRATA_)[A-Z0-9_]+', key) is None or any(c in text for c in '\x00\r\n'):
        raise argparse.ArgumentTypeError('expected STRATA_*/TINYSTRATA_*=VALUE without newlines')
    return key, text


def controlled_config(original, model, folder, port, cases, *, clover_mode='causal',
                      clover_block_size=32, clover_threshold=0.95, clover_kv='int8',
                      clover_workers=None, clover_chunk='auto', clover_env=None, clover_thinking=True,
                      clover_draft=None, clover_accept='exact', clover_accept_ratio=0.9, clover_accept_delta=0.6,
                      clover_vision=False, application_defaults=False):
    if original.get('backend') == 'sycl':
        raise ValueError('Select --intel for application-default v3 or --intel-text for the fixed-context diagnostic')
    file, arch, name = model_definition(model)
    if original.get('arch', 'qwen35moe') != arch:
        raise ValueError(f'{file} does not select {arch}')
    if model == 'qwen4' and (not application_defaults or original.get('backend', 'cuda') not in qwen4_runtime.BACKENDS):
        raise ValueError('Qwen4 v3 requires a managed CUDA or Windows HIP profile')
    if clover_vision and (model != 'clover' or clover_mode == 'diffusion' or clover_accept != 'exact'):
        raise ValueError('Clover Vision requires causal or exact self-spec decoding')
    managed = {}
    if application_defaults:
        from serve.model_profiles import fresh_profile_defaults
        managed = fresh_profile_defaults(name, arch)
        if model == 'qwen4':
            # Qwen4's optional installed Vision is part of the profile under test.
            managed['vision_mode'] = original.get('vision_mode', 'no')
        managed = tinyconfig.clover_vision_defaults(tinyconfig.clover_decode_defaults(managed, process_env={}))
        managed, _ = tinyconfig.migrate_generation_settings(managed)
        vision_mode = tinyconfig.check_vision_options(managed)
    else:
        vision_mode = 'gpu' if model not in TEXT_ONLY_MODELS or (model == 'clover' and clover_vision) else 'no'
    # Rebuild the native arguments rather than retain manual tuning flags.
    args = original.get('args', [])
    base = Path(original.get('cwd') or ROOT).expanduser().resolve()
    def resolved(path):
        path = Path(path).expanduser()
        return str((path if path.is_absolute() else base / path).resolve())
    def value(flag):
        if flag not in args or args.index(flag) + 1 >= len(args):
            raise ValueError(f'{file} is missing {flag}')
        return resolved(args[args.index(flag) + 1])
    native = ['--model', value('--model')]
    if application_defaults:
        native += managed['args']
        if vision_mode != 'no' and model != 'inkling':
            native += ['--vision']
    else:
        native += ['--max-context', 'auto', '--chunk', 'auto',
                   '--kv-type', 'auto' if model == 'inkling' else 'int8']
        if model != 'inkling':
            native += ['--kv-grow']
    if model == 'gemma':
        native += ['--draft-model', value('--draft-model')]
    if not application_defaults and model not in (*TEXT_ONLY_MODELS, 'inkling'):
        native += ['--mtp', '3', '--vision']
    elif not application_defaults and model == 'clover':
        if clover_mode not in ('causal', 'self-spec', 'diffusion'):
            raise ValueError('Benchmark Clover modes are causal, self-spec or diffusion')
        if clover_accept not in ('exact', 'threshold'):
            raise ValueError('Clover acceptance must be exact or threshold')
        for key, value in (('ratio', clover_accept_ratio), ('delta', clover_accept_delta)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Clover acceptance {key} must be finite and in [0,1]')
        if clover_draft is not None and (isinstance(clover_draft, bool) or not isinstance(clover_draft, int) or not 0 <= clover_draft <= 31):
            raise ValueError('Clover drafts must be an integer in 0..31')
        if clover_mode != 'self-spec' and (clover_draft not in (None, 0) or clover_accept != 'exact' or
                                         clover_accept_ratio != .9 or clover_accept_delta != .6):
            raise ValueError('Clover draft/acceptance overrides require self-spec mode')
        native[native.index('--kv-type') + 1] = clover_kv
        native[native.index('--chunk') + 1] = str(clover_chunk)
        native += ['--clover-mode', clover_mode]
        if clover_workers is not None:
            native += ['--cpu-threads', str(clover_workers)]
        if clover_mode == 'diffusion':
            native += ['--clover-block-size', str(clover_block_size), '--clover-threshold', str(clover_threshold)]
        elif clover_mode == 'self-spec':
            draft = 3 if clover_draft is None else clover_draft
            if isinstance(draft, bool) or not isinstance(draft, int) or not 1 <= draft <= 31:
                raise ValueError('Clover self-spec drafts must be an integer in 1..31')
            native += ['--clover-draft', str(draft), '--clover-accept', clover_accept,
                       '--clover-accept-ratio', str(clover_accept_ratio), '--clover-accept-delta', str(clover_accept_delta)]
        else:
            native += ['--clover-draft', '0']
        if clover_vision:
            native += ['--vision']
    cfg = {**managed, **{key: copy.deepcopy(original[key]) for key in
           ('exe', 'tokenizer', 'backend', 'lib_dirs', 'gpu', 'hip_ordinal', 'cuda_device') if key in original}}
    if model == 'qwen4':
        if 'model_source' in original:
            cfg['model_source'] = original['model_source']
        for key in ('qwen4_engram', 'qwen4_pack'):
            if not original.get(key):
                raise ValueError(f'{file} is missing the prepared {key}')
            cfg[key] = resolved(original[key])
        if original.get('qwen4_mtp_pack'):
            cfg['qwen4_mtp_pack'] = resolved(original['qwen4_mtp_pack'])
        if config.value_of(original, 'mtp') == 0:
            native += ['--mtp', '0']
    cfg.update(arch=arch, model_name=name, args=native, cwd=str(ROOT),
               host='127.0.0.1', port=port, log=str(Path(folder) / 'engine.log'),
               parallel=1, vision_mode=vision_mode,
               # These are deliberate benchmark choices, not legacy app defaults.
               memory_policy_version=tinyconfig.MEMORY_POLICY_VERSION,
               chunk_policy_version=tinyconfig.CHUNK_POLICY_VERSION,
               generation_policy_version=tinyconfig.GENERATION_POLICY_VERSION)
    if not application_defaults:
        cfg.update(env=dict(clover_env or {}) if model == 'clover' else {},
                   enable_thinking=clover_thinking if model == 'clover' else True,
                   max_tokens=24576 if model == 'clover' else 32768,
                   sampling=model_sampling(model, cases))
        if model == 'clover':
            cfg['clover_vision_policy_version'] = tinyconfig.CLOVER_VISION_POLICY_VERSION
    for key in ('exe', 'tokenizer'):
        if key in cfg:
            cfg[key] = resolved(cfg[key])
    if cfg.get('lib_dirs'):
        cfg['lib_dirs'] = [resolved(path) for path in cfg['lib_dirs']]
    if model == 'inkling' and vision_mode != 'no':
        vision = original.get('inkling_vision') or original.get('vision_mmproj')
        if not vision:
            raise ValueError(f'{file} needs its installed native Inkling Vision payload')
        cfg['inkling_vision'] = resolved(vision)
    elif vision_mode != 'no':
        vision = original.get('vision')
        if not isinstance(vision, dict) or not all(vision.get(k) for k in ('exe', 'mmproj', 'model')):
            raise ValueError(f'{file} needs its installed Vision encoder and projector')
        cfg['vision'] = {k: resolved(vision[k]) for k in ('exe', 'mmproj', 'model')}
        cfg['vision'].update(gpu=vision_mode == 'gpu', elastic=False)
        if application_defaults:
            from serve.model_setup import apply_vision_token_defaults
            apply_vision_token_defaults(cfg, cfg['vision'])
        elif model == 'clover':
            cfg['vision'].update(min_tokens=1024, max_tokens=4096)
        cfg['vision_exe'] = cfg['vision']['exe']
    return cfg


def request_body(model, text, limit, cases, thinking=True, sampling=None):
    sampling = {'frequency_penalty': 0.0, **(model_sampling(model, cases) if sampling is None else sampling)}
    request = dict(sampling)
    # Workload limits/seed and fresh-input measurement remain explicit even if
    # a saved sampler also carries generic request defaults.
    request.update(model=model_definition(model)[2], messages=[dict(role='user', content=text)],
                   max_tokens=limit, stream=True, enable_thinking=thinking,
                   strata_checkpoint=False, seed=cases['seed'])
    if thinking is None:
        request.pop('enable_thinking')
    if limit is None:
        request.pop('max_tokens')
    return request


def read_sse(response, started, clock=time.perf_counter):
    """Measure streamed output, ignoring headers, pings and empty deltas."""
    text, reasoning, first, reason = [], [], None, None
    data = []
    for raw in response:
        line = raw.decode('utf-8').rstrip('\r\n')
        if line.startswith('data:'):
            data.append(line[5:].lstrip())
        if line or not data:
            continue
        event = json.loads('\n'.join(data))
        data.clear()
        kind = event.get('type')
        if kind == 'error':
            raise RuntimeError(f'API stream error: {event.get("error")}')
        if kind in ('content_block_delta', 'content_block_start'):
            if kind == 'content_block_start':
                block = event.get('content_block', {})
                delta = {'type': 'text_delta' if block.get('type') == 'text' else 'thinking_delta',
                         'text': block.get('text'), 'thinking': block.get('thinking')}
            else:
                delta = event.get('delta', {})
            piece = delta.get('text') if delta.get('type') == 'text_delta' else \
                    delta.get('thinking') if delta.get('type') == 'thinking_delta' else None
            if isinstance(piece, str) and piece:
                if first is None:
                    first = clock() - started
                (text if delta.get('type') == 'text_delta' else reasoning).append(piece)
        elif kind == 'message_delta':
            reason = event.get('delta', {}).get('stop_reason', reason)
        elif kind == 'message_stop':
            ended = clock() - started
            if first is None:
                raise RuntimeError('The stream finished without output text or thinking')
            if not isinstance(reason, str) or not reason:
                raise RuntimeError('The stream has no completion reason')
            return dict(content=''.join(text), reasoning=''.join(reasoning),
                        first_output_s=first, elapsed_s=ended, stop_reason=reason, complete=True)
    raise RuntimeError('The stream ended before message_stop')


def validate_native(native, target=None):
    for key in ('engine_generated', 'prompt_read', 'prompt_total', 'reused', 'prompt_ms', 'decode_ms'):
        value = native.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Missing or nonfinite native timing/count: {key}')
    if native['engine_generated'] <= 0 or native['decode_ms'] <= 0 or native['prompt_ms'] <= 0:
        raise ValueError('A measured request needs generated tokens and positive native timings')
    for key in ('engine_generated', 'prompt_read', 'prompt_total', 'reused'):
        if int(native[key]) != native[key] or native[key] < (0 if key == 'reused' else 1):
            raise ValueError(f'Invalid token count: {key}')
    if native['reused'] != 0 or native['prompt_read'] != native['prompt_total']:
        raise ValueError('KV prefix was reused; this is not a fresh-input measurement')
    if target is not None and native['prompt_read'] != target:
        raise ValueError(f'Expected{target} input tokens, read{native["prompt_read"]}')
    if native.get('finish') in ('cancel', 'error'):
        raise ValueError(f'Incomplete request: {native.get("finish")}')


def exact_length_text(count_fn, paragraph, question, target):
    """Count the complete Messages request, including the model's template."""
    filler = ''.join(paragraph.format(i=i) for i in range(target // 16 + 128))
    if count_fn(filler + question) < target:
        raise ValueError('The canonical document is too short for the target')
    lo, hi, found = 0, len(filler), None
    while lo <= hi:
        middle = (lo + hi) // 2
        candidate = filler[:middle] + question
        n = count_fn(candidate)
        if n == target:
            return candidate, n
        if n < target:
            found = middle
            lo = middle + 1
        else:
            hi = middle - 1
    # BPE token counts need not be monotonic at every character boundary.
    # Check adjacent cut points, then small canonical ASCII suffixes.
    for cut in range(max(0, (found or 0) - 96), min(len(filler), (found or 0) + 96) + 1):
        candidate = filler[:cut] + question
        if count_fn(candidate) == target:
            return candidate, target
    for suffix in (' ', '\n', '.', ' x', ' 0', '\n0'):
        for n in range(1, 17):
            candidate = filler[:found or 0] + suffix * n + question
            if count_fn(candidate) == target:
                return candidate, target
    raise ValueError(f'Could not construct exactly{target} complete input tokens')


def cache_bytes(info, *, intel_text=False):
    if intel_text:
        # Qwen4 reports the resident Expert allocation inside the shared UMA arena.
        # Preserve that native INFO, but keep the separate-cache column unavailable.
        qwen4_arena = info.get('arch') == qwen4_runtime.ARCH and info.get('device_id') == 0xB082
        reports_cache_bytes = info.get('expert_cache_bytes') is not None or info.get('expert_cache_mib') is not None
        if (info.get('backend') != 'sycl' or info.get('memory_model') != 'uma' or
                (reports_cache_bytes and not qwen4_arena)):
            raise ValueError('Intel UMA has no separately reported Expert cache; do not substitute arena or RAM usage')
        return None
    value = info.get('expert_cache_bytes')
    if value is None and info.get('expert_cache_mib') is not None:
        value = info['expert_cache_mib'] * (1 << 20)
    if value is None and info.get('arch') == INKLING_MODEL[1]:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('This engine does not report its Expert cache size; update TinyStrata')
    return int(value)


def validate_64k_context(info, output_limit):
    capacity = info.get('max_context')
    required = 65536 + output_limit
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < required:
        raise ValueError(f'--include-64k needs at least {required:,} context tokens '
                         f'(65,536 input + {output_limit} output); engine reports {capacity!r}')


def aggregate_model(runs, *, intel_text=False):
    records = [x for run in runs if run.get('complete') or run.get('partial') for x in run['records']]
    out = {}
    for category in ('generation', 'input_4k', 'input_16k', 'input_64k'):
        selected = [r for r in records if r['category'] == category]
        if not selected:
            continue
        tokens = sum(r['native']['engine_generated' if category == 'generation' else 'prompt_read'] for r in selected)
        ms = sum(r['native']['decode_ms' if category == 'generation' else 'prompt_ms'] for r in selected)
        out[category] = dict(tokens=tokens, milliseconds=ms, tok_s=tokens * 1000 / ms,
                             requests=len(selected))
        if category == 'input_64k':
            generated = sum(r['native']['engine_generated'] for r in selected)
            decode_ms = sum(r['native']['decode_ms'] for r in selected)
            out['decode_after_64k'] = dict(tokens=generated, milliseconds=decode_ms,
                                           tok_s=generated * 1000 / decode_ms, requests=len(selected))
    images = [r for r in records if r['category'] == 'image']
    out['image'] = dict(requests=len(images), first_output_s=statistics.median(r['response']['first_output_s'] for r in images),
                        elapsed_s=statistics.median(r['response']['elapsed_s'] for r in images)) if images else None
    complete = [r for r in runs if r.get('complete')]
    out['expert_cache'] = {key: [cache_bytes(r[key], intel_text=intel_text) for r in complete]
                           for key in ('startup_engine', 'after_16k_engine')}
    if intel_text:
        out['expert_cache'].update(applicable=False, reason='UMA: independent Expert cache is not reported')
    elif complete and complete[0]['startup_engine'].get('arch') == INKLING_MODEL[1]:
        for key in ('startup_engine', 'after_16k_engine'):
            out['expert_cache'][key + '_counts'] = [
                {'resident': r[key].get('expert_slots'), 'total': r[key].get('expert_total')} for r in complete]
    if any('after_64k_engine' in r for r in complete):
        out['expert_cache']['after_64k_engine'] = [cache_bytes(r['after_64k_engine']) for r in complete]
    out['complete_runs'] = len(complete)
    if partial := sum(bool(run.get('partial')) for run in runs):
        out['partial_runs'] = partial
    return out


def image_encoder(cfg):
    if cfg.get('arch') == INKLING_MODEL[1]:
        return 'native' if cfg.get('inkling_vision') and cfg.get('vision_mode') != 'no' else None
    return 'external' if cfg.get('vision') else None


def validate_controlled_engine(info, cfg, *, application_defaults=False):
    requested_kv = config.value_of(cfg, 'kv_type') or 'auto'
    if requested_kv == 'clover-auto':
        valid_kv = ('int8',) if cfg.get('backend') == 'hip' else ('int8', 'fp8-mma')
    elif requested_kv == 'auto':
        valid_kv = tuple(fmt for fmt in config.ENGINE_OPTIONS['kv_type'][1] if fmt not in ('auto', 'clover-auto'))
    else:
        valid_kv = (requested_kv,)
    valid_growth = (0, 1) if application_defaults else (1,)
    requested_mtp = config.value_of(cfg, 'mtp') or 0
    if (info.get('kv') not in valid_kv or info.get('kv_grow') not in valid_growth or
            info.get('mtp') != requested_mtp):
        raise ValueError(f'Engine does not match protocol settings (requested KV {requested_kv}): {info}')


def validate_inkling_engine(info, cfg, output_limit, *, controlled=False):
    if (info.get('arch') != INKLING_MODEL[1] or (info.get('layers'), info.get('visits')) != (24, 48) or
            info.get('backend') not in ('cuda', 'hip') or info.get('backend') != cfg.get('backend', 'cuda')):
        raise ValueError(f'Unexpected Inkling engine identity: {info}')
    if bool(info.get('images')) != bool(image_encoder(cfg)):
        raise ValueError('Native Inkling image capability differs from the benchmark configuration')
    context = info.get('max_context')
    if type(context) is not int or context < 16384 + output_limit:
        raise ValueError(f'Inkling benchmark requires 16,384 input tokens plus {output_limit} output tokens')
    if controlled and (info.get('drafting') != 'off' or info.get('kv') not in ('fp16', 'fp8', 'int8', 'k8v8', 'k8v4')):
        raise ValueError(f'Inkling engine does not report the expected automatic KV and disabled drafting: {info}')
    if 'expert_cache_full_bytes' not in info and 'kv_host_bytes' not in info:
        return  # Older Inkling binaries report counts and a context limit only.
    for key in ('expert_slots', 'expert_total', 'expert_cache_bytes', 'expert_cache_mib',
                'expert_cache_full_bytes', 'expert_cache_full_mib', 'kv_grow',
                'kv_logical_bytes', 'kv_mapped_bytes', 'kv_host_bytes', 'kv_committed_rows'):
        value = info.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f'Invalid native Inkling memory field: {key}={value!r}')
    if not 0 <= info['expert_slots'] <= info['expert_total'] or not info['expert_total']:
        raise ValueError('Native Inkling Expert counts are inconsistent')
    if not 0 <= info['expert_cache_bytes'] <= info['expert_cache_full_bytes'] or not info['expert_cache_full_bytes']:
        raise ValueError('Native Inkling Expert cache bytes are inconsistent')
    if (info['expert_cache_mib'] != info['expert_cache_bytes'] >> 20 or
            info['expert_cache_full_mib'] != info['expert_cache_full_bytes'] >> 20):
        raise ValueError('Native Inkling Expert cache MiB differ from reported bytes')
    if (info['kv_grow'] not in (0, 1) or not info['kv_logical_bytes'] or not info['kv_mapped_bytes'] or
            info['kv_committed_rows'] > context or (not info['kv_grow'] and info['kv_committed_rows'] != context)):
        raise ValueError('Native Inkling KV capacity and backing are inconsistent')
    if controlled and info['kv_host_bytes']:
        raise ValueError('Controlled Inkling profiles require device KV without host backing')


def validate_qwen4_engine(info, health, cfg):
    has_images = bool(image_encoder(cfg))
    depth = qwen4_runtime.mtp_depth(cfg)
    if (health.get('model') != qwen4_runtime.MODEL or health.get('loaded') is not True or
            health.get('images') is not has_images or info.get('images') is not has_images or
            bool(info.get('vision')) != has_images or info.get('arch') != qwen4_runtime.ARCH or
            info.get('kv') != 'int8' or info.get('mtp') != depth or
            info.get('mtp_max') != (depth + 1 if depth else 0) or
            info.get('drafting') != ('mtp' if depth else 'off') or info.get('lookup_draft') != 0):
        raise ValueError(f'Native Qwen4 did not match the managed Vision mode, INT8 KV and MTP{depth}: {info}')
    capacity = info.get('max_context')
    if type(capacity) is not int or not 0 < capacity <= qwen4_runtime.CONTEXT_LIMIT or health.get('max_context') != capacity:
        raise ValueError(f'Unexpected Qwen4 READY context: {capacity!r}')
    qwen4_mtp_position_limit(info)
    return capacity


def qwen4_mtp_position_limit(info):
    limits = qwen4_runtime.MTP_POSITION_LIMITS if info['mtp'] else (0,)
    capacity = info.get('max_context')
    if (info['mtp'] and info.get('backend', 'cuda') in qwen4_runtime.BACKENDS
            and type(capacity) is int and 0 < capacity <= qwen4_runtime.CONTEXT_LIMIT):
        limits += (capacity,)
    # Earlier engines did not advertise the limit and drafted only in the dense prefix.
    limit = info.get('mtp_position_limit', limits[0])
    if type(limit) is not int or limit not in limits:
        raise ValueError(f'Unexpected native Qwen4 MTP position limit: {limit!r}')
    return limit


def qwen4_case_allows_drafts(info, category, prompt_tokens):
    if not info['mtp'] or category == 'image':
        return False
    return prompt_tokens + info['mtp_max'] <= qwen4_mtp_position_limit(info)


def validate_qwen4_drafts(native, *, allow_drafts):
    offered = native.get('drafts_offered')
    accepted = native.get('drafts_accepted')
    if (type(offered) is not int or type(accepted) is not int or not 0 <= accepted <= offered or
            (not allow_drafts and offered)):
        raise ValueError(f'Qwen4 reported unexpected or unavailable native draft counts: {offered=}, {accepted=}')


class ContextCapacityError(RuntimeError):
    """The API explicitly rejected an inference request for context capacity."""


class Service:
    def __init__(self, cfg, folder, timeout):
        self.cfg, self.folder, self.timeout = cfg, Path(folder), timeout
        self.base = f'http://127.0.0.1:{cfg["port"]}'
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.stdout = (self.folder / 'api.stdout.log').open('w', encoding='utf-8')
        self.stderr = (self.folder / 'api.stderr.log').open('w', encoding='utf-8')
        self.owned, self.lock, self.stop = {}, threading.Lock(), threading.Event()
        environment = child_environment()
        if cfg.get('backend') == 'sycl':
            from serve.intel_capabilities import capability_environment
            environment = capability_environment(cfg, environment)
        self.process = subprocess.Popen([sys.executable, '-B', '-m', 'serve.server',
            '--engine', 'tinystrata', '--config', str(self.folder / 'config.json'),
            '--host', '127.0.0.1', '--port', str(cfg['port'])], cwd=ROOT,
            stdout=self.stdout, stderr=self.stderr, env=environment,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.remember()
        self.watcher = threading.Thread(target=self.watch, daemon=True)
        self.watcher.start()

    def remember(self):
        if self.process.poll() is not None:
            return
        try:
            root = psutil.Process(self.process.pid)
            for child in [root] + root.children(recursive=True):
                with self.lock:
                    self.owned[child.pid] = child.create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def watch(self):
        while not self.stop.wait(.2):
            self.remember()

    def owns_listener(self):
        if self.process.poll() is not None:
            return False
        self.remember()
        with self.lock:
            identities = dict(self.owned)
        try:
            root = psutil.Process(self.process.pid)
            created = identities.get(root.pid)
            if created is None or abs(root.create_time() - created) >= .001:
                return False
            # On Windows a venv's python.exe can be a redirector: its actual
            # interpreter child, rather than the Popen PID, owns the socket.
            for pid, created in identities.items():
                try:
                    proc = psutil.Process(pid)
                    if abs(proc.create_time() - created) >= .001 or not proc.is_running():
                        continue
                    if any(c.status == psutil.CONN_LISTEN and c.laddr.port == self.cfg['port']
                           for c in proc.net_connections(kind='tcp')):
                        return True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            return False
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False

    def request(self, path, body=None):
        if not self.owns_listener():
            raise RuntimeError('The benchmark API is not listening on its owned port')
        return urllib.request.Request(self.base + path,
            data=json.dumps(body, ensure_ascii=False).encode('utf-8') if body is not None else None,
            headers={'Content-Type': 'application/json', 'anthropic-version': '2023-06-01'})

    def json(self, path, body=None, timeout=None):
        try:
            with self.opener.open(self.request(path, body), timeout=timeout or self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f'{path}: HTTP{error.code}: {error.read().decode("utf-8", "replace")[:1200]}') from error

    def engine(self):
        metrics = self.json('/metrics')
        return engine_snapshot(metrics['engine'])

    def intel_native_identity(self):
        """Record the real --serve child, excluding model-free capability probes."""
        from serve.server import engine_args
        self.remember()
        expected = os.path.normcase(os.path.realpath(self.cfg['exe']))
        arguments = engine_args(self.cfg)
        matches = []
        with self.lock:
            owned = dict(self.owned)
        for pid, created in owned.items():
            try:
                proc = psutil.Process(pid)
                if (abs(proc.create_time() - created) < .001 and proc.is_running() and
                        os.path.normcase(os.path.realpath(proc.exe())) == expected):
                    command = proc.cmdline()
                    if command[1:] == ['--capabilities']:
                        continue
                    if command[1:] != ['--serve', *arguments]:
                        raise ValueError(f'The Intel native child arguments differ from its selected profile: {command}')
                    matches.append(dict(pid=pid, created=created, executable=proc.exe(), arguments=command[1:]))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if len(matches) != 1:
            raise ValueError('Expected one owned Intel --serve model process')
        return matches[0]

    def vision_identity(self):
        if not self.cfg.get('vision'):
            return None
        self.remember()
        expected = os.path.normcase(os.path.realpath(self.cfg['vision']['exe']))
        matches = []
        with self.lock:
            owned = dict(self.owned)
        for pid, created in owned.items():
            try:
                proc = psutil.Process(pid)
                if abs(proc.create_time() - created) < .001 and proc.is_running() and \
                        os.path.normcase(os.path.realpath(proc.exe())) == expected:
                    identity = dict(pid=pid, created=created)
                    if self.cfg.get('backend') == 'sycl':
                        args = proc.cmdline()[1:]
                        if '--gpu' not in args or '--device-luid' not in args[:-1]:
                            continue  # model-free encoder capability process
                        identity.update(executable=proc.exe(), arguments=args,
                                        adapter_luid=args[args.index('--device-luid') + 1])
                    elif self.cfg.get('arch') == qwen4_runtime.ARCH:
                        args = proc.cmdline()[1:]
                        mode = 'gpu' if '--gpu' in args else 'cpu'
                        if mode != self.cfg['vision_mode']:
                            raise ValueError(f'Qwen4 Vision started with {mode}, expected {self.cfg["vision_mode"]}')
                        identity.update(executable=proc.exe(), arguments=args, mode=mode)
                    matches.append(identity)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if len(matches) != 1:
            raise RuntimeError('Expected one live image encoder owned by this benchmark API')
        return matches[0]

    def ready(self, timeout):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if self.process.poll() is not None:
                raise RuntimeError(f'Benchmark API exited; see{self.folder / "api.stderr.log"}')
            try:
                health = self.json('/health', timeout=1)
                if health.get('loaded') and health.get('vision_paused_reason') == 'low_vram' and image_encoder(self.cfg):
                    raise ValueError('VRAM不足で画像機能が停止しています。画像ありのベンチマークは実行できません。')
                if health.get('loaded') and (not image_encoder(self.cfg) or health.get('images')):
                    return self.vision_identity()
            except (OSError, RuntimeError):
                pass
            time.sleep(.2)
        raise TimeoutError(f'API startup exceeded{timeout}s')

    def generate(self, body, *, intel=False):
        before_metrics = self.json('/metrics')
        before = engine_snapshot(before_metrics['engine'])
        request = self.request('/v1/messages', body)
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                streamed = read_sse(response, started)
        except urllib.error.HTTPError as error:
            detail = error.read().decode('utf-8', 'replace')[:1200]
            if error.code == 400:
                try:
                    message = json.loads(detail)['error']['message']
                except (ValueError, TypeError, KeyError):
                    message = None
                if isinstance(message, str) and message.startswith('request exceeds the context window:'):
                    raise ContextCapacityError(message) from error
            raise RuntimeError(f'Generation HTTP{error.code}: {detail}') from error
        metrics = self.json('/metrics')
        if not metrics.get('requests'):
            raise RuntimeError('No native timing record after generation')
        after = engine_snapshot(metrics['engine'])
        validate_engine_snapshot(after)
        record = dict(response=streamed, native=metrics['requests'][0], engine_before=before,
                      engine_after=after)
        if intel:
            record['intel_before'] = intel_measurement(before_metrics)
            record['intel_after'] = intel_measurement(metrics)
        return record

    def close(self):
        # Release native GPU mappings through the normal lifecycle before
        # stopping the private API. A small-grain HIP pool can need tens of
        # seconds to release its handles; force-killing it then waiting five
        # seconds confuses normal driver cleanup with a surviving process.
        started = time.monotonic()
        self.cleanup = {'graceful_unloaded': False, 'forced_fallback': False}
        interrupted = None
        if self.process.poll() is None:
            try:
                health = self.json('/health', timeout=3)
                if health.get('loaded'):
                    self.cleanup['unload_response'] = self.json('/unload', {}, timeout=90)
                    health = self.json('/health', timeout=3)
                self.cleanup['unload_health'] = health
                self.cleanup['graceful_unloaded'] = health.get('loaded') is False
            except (OSError, RuntimeError, ValueError) as error:
                self.cleanup['unload_error'] = repr(error)
            except KeyboardInterrupt as error:
                interrupted = error
                self.cleanup['unload_error'] = 'interrupted'
        self.cleanup['unload_wall_s'] = time.monotonic() - started
        self.cleanup['forced_fallback'] = not self.cleanup['graceful_unloaded']
        self.remember()
        self.stop.set()
        self.watcher.join(timeout=2)
        targets, errors = [], []
        with self.lock:
            identities = dict(self.owned)
        for pid, created in identities.items():
            try:
                proc = psutil.Process(pid)
                if abs(proc.create_time() - created) < .001:
                    targets.append(proc)
            except psutil.NoSuchProcess:
                pass
        for proc in sorted(targets, key=lambda p: p.pid == self.process.pid):
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
            except Exception as error:
                errors.append(f'PID{proc.pid}: {error!r}')
        if self.process.poll() is None:
            self.process.kill()  # Popen retains this exact process handle.
        _, alive = psutil.wait_procs(targets, timeout=5)
        errors += [f'Owned PID{p.pid} survived cleanup' for p in alive]
        self.process.wait(timeout=5)
        self.stdout.close()
        self.stderr.close()
        if errors:
            self.cleanup['errors'] = errors
            raise RuntimeError('; '.join(errors))
        if interrupted is not None:
            raise interrupted


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def assets(cfg):
    base = Path(cfg.get('cwd') or ROOT)
    args = cfg['args']
    names = [cfg['exe']]
    names += [args[args.index('--model') + 1]] if '--model' in args else []
    if cfg.get('arch') != qwen4_runtime.ARCH and '--draft-model' in args:
        names.append(args[args.index('--draft-model') + 1])
    if cfg.get('vision'):
        names += [cfg['vision']['exe'], cfg['vision']['mmproj']]
    if image_encoder(cfg) == 'native':
        names.append(cfg['inkling_vision'])
    if cfg.get('arch') == qwen4_runtime.ARCH:
        from serve.model_setup import QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST, QWEN4_PACK_MANIFEST, qwen4_pack_files
        pack = base / cfg['qwen4_pack']
        names += [cfg['qwen4_engram'], *(pack / name for name in (*qwen4_pack_files(sycl=cfg.get('backend') == 'sycl'), QWEN4_PACK_MANIFEST))]
        if draft := qwen4_runtime.mtp_pack(cfg):
            if qwen4_runtime.managed_mtp(cfg):
                names.extend(draft / name for name in (*QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST))
            else:
                names.extend(draft / name for name in qwen4_runtime.MTP_PACK_FILES)
                if qwen4_runtime.mtp_q4_head(cfg):
                    names.append(draft / 'draft_vocab.bin')
    return list(dict.fromkeys(base / name for name in names))


def render_report(report):
    kv_policy = report.get('kv_policy')
    model_header = '| Model | KV |' if kv_policy else '| Model |'
    model_rule = '|---|---|' if kv_policy else '|---|'
    lines = [f'# {report["protocol"]}', '', f'Status: {"complete" if report["complete"] else "incomplete"}.',
             f'Runs per model: {report["runs"]} ({"standard" if report["standard"] else "variant/diagnostic"}).',
             '', f'{model_header} Generation tok/s | 4K input tok/s | 16K input tok/s | Image first output / complete, s | Expert cache GiB: startup → after16K |',
             f'{model_rule}---:|---:|---:|---:|---|']
    if report.get('include_64k'):
        lines[5] = (f'{model_header} Generation tok/s | 4K input tok/s | 16K input tok/s | 64K input tok/s | '
                    'Generation after64K tok/s | Image first output / complete, s | '
                    'Expert cache GiB: startup → after16K → after64K |')
        lines[6] = f'{model_rule}---:|---:|---:|---:|---:|---:|---|'
    if kv_policy:
        lines[4:4] = [f'KV policy `{kv_policy}`. The table shows the formats reported by the engine.', '']
    profile = report.get('clover_profile')
    if report.get('saved_profile'):
        lines[4:4] = ['Saved-profile variant: native settings and samplers are retained; each canonical generation text runs once per start.', '']
    if report.get('intel_text'):
        selected = [f'{model}: MTP{params["mtp"]}, profile chunk{params["chunk_tokens"]}'
                    for model, data in report['models'].items() if (params := data.get('native_profile_parameters'))]
        profiles = '; '.join(selected) or 'model-specific MTP and input chunk profiles'
        lines[4:4] = [f'Intel text variant: fixed context32768, INT8 KV, {profiles}; '
                      'GPU Vision, dynamic KV growth and independent Expert cache are unsupported. '
                      'Image is N/A. Canonical v1 text inputs, sampler, seed, warmup and repetitions are retained.', '']
    if report.get('intel'):
        model_scope = ('Qwen4 keeps its GPU Vision encoder resident and reads PLE directly from SSD. '
                       if report.get('qwen4_extension') else 'Four models keep GPU Vision resident. LFM is text-only. ')
        lines[4:4] = ['Intel SYCL uses the installed model and runtime assets with managed v3 settings. '
                      + model_scope + 'See result.json for READY capacity, actual KV and MTP, request memory samples and '
                      'native Attention counters when available.', '']
    if report.get('inkling_extension'):
        lines[4:4] = ['Inkling extension: canonical v2 workloads, backend-selected KV, drafting off and in-process Vision. '
                      'Image timings include the in-process encoder. CPU fallback is possible.', '']
    if report.get('qwen4_extension'):
        qwen4_profile = report.get('models', {}).get('qwen4', {})
        mode = qwen4_profile.get('vision_mode')
        path = ({'no': 'The installed profile is text-only.',
                 'gpu': 'The GPU Vision encoder stays resident throughout the text tests and the canonical image case.',
                 'cpu': 'The CPU Vision encoder stays resident throughout the text tests and the canonical image case.'}
                .get(mode, ''))
        depth = qwen4_profile.get('resolved_mtp')
        draft = f' Short generation uses MTP{depth}.' if depth else ' Drafting is off.'
        if depth and (limit := qwen4_profile.get('mtp_position_limit', 0)) > 2048:
            draft = f' Text generation uses MTP{depth} within the {limit:,}-position limit. Images use causal generation.'
        lines[4:4] = [('Qwen4 uses the managed GPU profile and canonical v3 workloads.' + draft + ' ' + path).rstrip(), '']
    if profile:
        details = (f'Clover profile: {profile["mode"]}, KV {profile["kv"]}, '
                   f'workers {profile["cpu_workers"]}, chunk {profile["chunk"]}, '
                   f'thinking {"on" if profile.get("thinking", True) else "off"}, '
                   f'Vision {"GPU" if profile.get("vision") else "off"}')
        if profile['mode'] == 'diffusion':
            details += f', block {profile["block_size"]}, confidence > {profile["threshold"]}'
        elif profile['mode'] == 'self-spec':
            details += (f', drafts {profile["draft"]}, acceptance {profile["accept"]}, '
                        f'ratio {profile["accept_ratio"]}, delta {profile["accept_delta"]}')
        details += ', environment ' + (', '.join(f'{key}={value}' for key, value in profile['env'].items()) or 'none') + '.'
        lines[4:4] = [details, '']
    capacity_lines = []
    for model, data in report['models'].items():
        intel_cache = bool(data.get('intel_text') or data.get('intel'))
        result = aggregate_model(data['runs'], intel_text=intel_cache)
        def rate(key):
            return f'{result[key]["tok_s"]:.2f}' if key in result else '—'
        image = result['image']
        image_text = f'{image["first_output_s"]:.2f} / {image["elapsed_s"]:.2f}' if image else (
            '—' if data.get('image_supported') else 'N/A')
        def span(values):
            if intel_cache:
                return 'N/A (UMA)'
            values = [v / GIB for v in values if v is not None]
            if not values:
                return '—'
            low, high = f'{min(values):.2f}', f'{max(values):.2f}'
            return low if low == high else f'{low}–{high}'
        cache = result['expert_cache']
        model_cell = f'| {model_definition(model)[2]} |'
        if kv_policy:
            formats = ' / '.join(data.get('observed_kv', ())) or '—'
            model_cell += f' {formats} |'
        if report.get('include_64k'):
            lines.append(f'{model_cell} {rate("generation")} | {rate("input_4k")} | {rate("input_16k")} | '
                         f'{rate("input_64k")} | {rate("decode_after_64k")} | {image_text} | '
                         f'{span(cache["startup_engine"])} → {span(cache["after_16k_engine"])} → '
                         f'{span(cache.get("after_64k_engine", []))} |')
        else:
            lines.append(f'{model_cell} {rate("generation")} | {rate("input_4k")} | {rate("input_16k")} | '
                         f'{image_text} | {span(cache["startup_engine"])} → {span(cache["after_16k_engine"])} |')
        if data.get('error'):
            lines.append(f'\n{model}: ERROR — {data["error"]}')
        for run in data['runs']:
            for case in run.get('skipped_cases', []):
                capacity_lines.append(f'- {model} run {run["number"]}, {case["name"]}. {case["reason"]}')
    if capacity_lines:
        lines += ['', '### Context capacity skips', '', *capacity_lines]
    if report.get('error'):
        lines += ['', f'ERROR: {report["error"]}']
    lines += ['', 'Text rates pool actual native token counts and times. Image values are medians of client wall times.',
              'Image timings include image encoding; startup/model loading is excluded. Other-app usage is not collected.',
              'See result.json for request counts, actual output lengths, settings, hashes and individual measurements.']
    return '\n'.join(lines) + '\n'


def main():
    local = Path(os.environ.get('LOCALAPPDATA', Path.home() / '.local/share'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=(*MODELS, 'tiel', 'inkling', 'qwen4', 'all'), default='all')
    parser.add_argument('--protocol', choices=('v1', 'v2', 'v3'),
                        help='v3 measures application defaults. v1 and v2 reproduce earlier fixed profiles. Diagnostics default to v1')
    parser.add_argument('--saved-profile', action='store_true',
                        help='Nonstandard variant: retain saved native/sampling/Vision settings, include Tiel in all, run each generation text once')
    intel_options = parser.add_mutually_exclusive_group()
    intel_options.add_argument('--intel', action='store_true', help='Use the installed SYCL models with managed v3 settings')
    intel_options.add_argument('--intel-text', action='store_true',
                               help='Nonstandard explicit SYCL text variant; fixed context32768, no Vision/dynamic KV/independent Expert cache')
    parser.add_argument('--gemma-mtp', type=int, choices=(0, 1, 2, 3),
                        help='Intel Gemma-only diagnostic MTP override; omitted uses the managed assistant policy')
    parser.add_argument('--config-dir', type=Path)
    parser.add_argument('--output', type=Path, default=local / 'TinyStrata-work/benchmarks' / time.strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--runs', type=int, default=4, help='Standard protocols use four starts; other counts are diagnostic')
    parser.add_argument('--request-timeout', type=float, default=600)
    parser.add_argument('--startup-timeout', type=float, default=300)
    parser.add_argument('--label', default='', help='Optional GPU/system label for the report')
    parser.add_argument('--include-64k', action='store_true',
                        help='Clover-only nonstandard extension: add a fresh 65,536-token input after 16K')
    parser.add_argument('--clover-mode', choices=('causal', 'self-spec', 'diffusion'), default='causal',
                        help='causal is standard; self-spec/diffusion are separately labelled Clover-only variants')
    parser.add_argument('--clover-block-size', type=int, choices=(1, 2, 4, 8, 16, 32), default=32)
    parser.add_argument('--clover-threshold', type=float, default=0.95)
    parser.add_argument('--clover-draft', type=int, metavar='N',
                        help='self-spec drafts, 1..31 (default:3 when self-spec is selected)')
    parser.add_argument('--clover-vision', action='store_true',
                        help='Clover-only variant: keep the GPU image encoder resident and run the image benchmark')
    parser.add_argument('--clover-accept', choices=('exact', 'threshold'),
                        help='self-spec acceptance (default:exact); threshold is approximate and greedy-only')
    parser.add_argument('--clover-accept-ratio', type=float, metavar='P',
                        help='self-spec entropy acceptance cap in [0,1] (default:0.9)')
    parser.add_argument('--clover-accept-delta', type=float, metavar='P',
                        help='self-spec entropy acceptance multiplier in [0,1] (default:0.6)')
    parser.add_argument('--thinking', choices=('on', 'off'), default='on',
                        help='thinking on retains v1; off is a separately labelled Clover-only variant')
    parser.add_argument('--kv-type', choices=('int8', 'fp8-mma'),
                        help='Clover-only v1 diagnostic KV override')
    parser.add_argument('--cpu-workers', type=int, metavar='N',
                        help='Clover-only Expert workers (0 = auto); the engine reports its total threads separately')
    parser.add_argument('--chunk', type=chunk_option, metavar='auto|N',
                        help='Clover-only chunk override; leaves the saved model configuration untouched')
    parser.add_argument('--engine-env', type=engine_environment, action='append', default=[], metavar='NAME=VALUE',
                        help='Clover-only STRATA_*/TINYSTRATA_* engine override (repeatable)')
    parser.add_argument('--prepare-only', action='store_true', help='Validate configs and write plans without starting an API')
    options = parser.parse_args()
    intel_route = options.intel or options.intel_text
    if options.gemma_mtp is not None and (not options.intel or options.model != 'gemma'):
        parser.error('--gemma-mtp requires --intel --model gemma')
    if intel_route and (options.saved_profile or options.include_64k or options.clover_vision or
            options.clover_mode != 'causal' or options.clover_block_size != 32 or options.clover_threshold != .95 or
            options.thinking != 'on' or options.engine_env or
            any(value is not None for value in (options.kv_type, options.cpu_workers, options.chunk,
                options.clover_draft, options.clover_accept, options.clover_accept_ratio, options.clover_accept_delta))):
        option = '--intel' if options.intel else '--intel-text'
        parser.error(f'{option} does not combine saved-profile, Clover, KV, worker, chunk, environment or thinking overrides')
    if options.intel and options.protocol not in (None, 'v3'):
        parser.error('--intel requires v3')
    if options.config_dir is None:
        config_root = 'TinyStrata-Intel-work' if options.intel else 'TinyStrata-work'
        options.config_dir = local / config_root / 'runtime/.tinystrata'
    if not 1 <= options.runs <= 20 or options.request_timeout <= 0 or options.startup_timeout <= 0:
        parser.error('runs must be1..20 and timeouts must be positive')
    if not math.isfinite(options.clover_threshold) or not 0 <= options.clover_threshold <= 1:
        parser.error('clover-threshold must be finite and in [0,1]')
    if options.clover_mode != 'causal' and options.model != 'clover':
        parser.error('--clover-mode self-spec/diffusion requires --model clover')
    if options.include_64k and options.model != 'clover':
        parser.error('--include-64k requires --model clover')
    spec_options = (options.clover_draft, options.clover_accept, options.clover_accept_ratio, options.clover_accept_delta)
    if any(value is not None for value in spec_options) and options.clover_mode != 'self-spec':
        parser.error('draft/acceptance overrides require --clover-mode self-spec')
    if options.clover_draft is not None and not 1 <= options.clover_draft <= 31:
        parser.error('clover-draft must be in 1..31')
    for key in ('clover_accept_ratio', 'clover_accept_delta'):
        value = getattr(options, key)
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            parser.error(key.replace('_', '-') + ' must be finite and in [0,1]')
    options.clover_accept = options.clover_accept or 'exact'
    options.clover_accept_ratio = .9 if options.clover_accept_ratio is None else options.clover_accept_ratio
    options.clover_accept_delta = .6 if options.clover_accept_delta is None else options.clover_accept_delta
    if options.clover_mode == 'self-spec' and options.clover_draft is None:
        options.clover_draft = 3
    if options.clover_vision and (options.model != 'clover' or options.clover_mode == 'diffusion' or options.clover_accept != 'exact'):
        parser.error('--clover-vision requires --model clover and causal or exact self-spec decoding')
    if options.thinking == 'off' and options.model != 'clover':
        parser.error('--thinking off requires --model clover')
    manual_variant = (any(value is not None for value in (options.kv_type, options.cpu_workers, options.chunk))
                      or bool(options.engine_env) or options.thinking == 'off')
    if manual_variant and options.model != 'clover':
        parser.error('KV/worker/chunk/environment overrides require --model clover')
    if options.cpu_workers is not None and not 0 <= options.cpu_workers <= 1024:
        parser.error('cpu-workers must be in 0..1024')
    if options.clover_mode != 'diffusion' and (options.clover_block_size != 32 or options.clover_threshold != 0.95):
        parser.error('block size and threshold overrides require --clover-mode diffusion')
    if options.saved_profile and (manual_variant or options.clover_mode != 'causal' or options.clover_vision or
                                 any(value is not None for value in spec_options)):
        parser.error('--saved-profile retains the saved settings; do not combine it with profile overrides')
    options.config_dir, options.output = options.config_dir.resolve(), options.output.resolve()
    cases = json.loads((HERE / 'cases.json').read_text(encoding='utf-8'))
    if cases['protocol'] != 'tinystrata-bench-v1' or cases['seed'] != 1234 or len(cases['generation']) != 3:
        parser.error('Unexpected benchmark case manifest')
    if options.include_64k and cases['prefill_max_tokens'] != 32:
        parser.error('--include-64k requires the canonical 32-token long-input output limit')
    legacy_variant = (options.intel_text or options.saved_profile or options.clover_mode != 'causal'
                      or manual_variant or options.include_64k or options.clover_vision)
    protocol_version = options.protocol or ('v1' if legacy_variant else 'v3')
    modern_workload = protocol_version in ('v2', 'v3')
    if modern_workload and legacy_variant:
        parser.error('v2 and v3 use controlled settings; use v1 for diagnostic overrides')
    application_defaults = protocol_version == 'v3'
    base_protocol = f'tinystrata-bench-{protocol_version}'
    try:
        models = benchmark_models(options.model, options.saved_profile, intel_text=options.intel_text, intel=options.intel,
                                  v2=modern_workload, v3=application_defaults)
    except ValueError as error:
        parser.error(str(error))
    options.output.mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True,
                                        stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    diffusion_variant = options.clover_mode == 'diffusion'
    self_spec_variant = options.clover_mode == 'self-spec'
    inkling_extension = options.model == 'inkling' and not options.saved_profile
    qwen4_extension = options.model == 'qwen4'
    variant = (options.intel_text or options.saved_profile or diffusion_variant or self_spec_variant or
               manual_variant or options.include_64k or inkling_extension)
    variant_suffix = ('-intel-text' if options.intel_text else '-saved-profile' if options.saved_profile else '-clover-diffusion' if diffusion_variant else '-clover-self-spec' if self_spec_variant
                      else '-clover-causal-variant' if manual_variant else '')
    if options.intel:
        variant_suffix = '-intel'
    if options.gemma_mtp is not None:
        variant = True
        variant_suffix += f'-gemma-mtp{options.gemma_mtp}'
    if options.include_64k:
        variant_suffix = (variant_suffix or '-clover-causal') + '-64k'
    if options.clover_vision:
        variant = True
        variant_suffix = (variant_suffix or '-clover-causal') + '-vision'
    if inkling_extension:
        variant_suffix = '-inkling'
    if qwen4_extension:
        variant_suffix += '-qwen4'
    clover_vision = modern_workload or options.clover_vision
    clover_profile = dict(mode=options.clover_mode, kv=options.kv_type or 'int8',
                          block_size=options.clover_block_size, threshold=options.clover_threshold,
                          cpu_workers=options.cpu_workers if options.cpu_workers is not None else 'auto',
                          chunk=options.chunk if options.chunk is not None else 'auto', env=dict(options.engine_env),
                          thinking=options.thinking == 'on', vision=clover_vision)
    if self_spec_variant:
        clover_profile.update(draft=options.clover_draft, accept=options.clover_accept,
                              accept_ratio=options.clover_accept_ratio, accept_delta=options.clover_accept_delta)
    if options.include_64k:
        clover_profile['include_64k'] = True
    kv_policy = ('saved-profile' if options.saved_profile else 'application-default' if application_defaults
                 else 'engine-auto' if inkling_extension else 'explicit' if options.kv_type else 'fixed-int8')
    report = dict(protocol=base_protocol + variant_suffix, kv_policy=kv_policy,
                  base_protocol=base_protocol, standard=options.runs == cases['runs'] and not variant,
                  clover_mode=options.clover_mode, clover_block_size=options.clover_block_size,
                  clover_threshold=options.clover_threshold, clover_profile=clover_profile if options.model == 'clover' and not options.saved_profile and not intel_route else None,
                  complete=False,
                  label=options.label, source_commit=commit, benchmark_sha256=sha256(__file__),
                  cases_sha256=sha256(HERE / 'cases.json'), image_sha256=sha256(HERE / 'image.png'),
                  platform=platform.platform(), cpu=platform.processor(), ram_bytes=psutil.virtual_memory().total,
                  runs=options.runs, seed=cases['seed'], models={}, started=time.time())
    if options.saved_profile:
        report.update(saved_profile=True, generation_passes=1, configuration_scope='saved native profile; eager private startup; private logs/ports/authentication/profile writes',
                      config_hashes_before={str(p): sha256(p) for p in options.config_dir.glob('config*.json')})
    if inkling_extension:
        report['inkling_extension'] = True
    if qwen4_extension:
        report['qwen4_extension'] = True
    if options.intel:
        from serve.telemetry import windows_display_adapters
        report.update(intel=True, generation_passes=2, configuration_scope='managed SYCL defaults with installed assets',
                      display_adapters=windows_display_adapters('intel'),
                      config_hashes_before={str(p): sha256(p) for p in options.config_dir.glob('config*.json')})
    if options.intel_text:
        report.update(intel_text=True, generation_passes=2,
                      config_hashes_before={str(p): sha256(p) for p in options.config_dir.glob('config*.json')},
                      protocol_differences={'vision': {'supported': False, 'image_case': 'unsupported'},
                          'kv_growth': {'supported': False, 'mode': 'fixed'}, 'context_tokens': 32768,
                          'chunk_tokens': 1024, 'chunk_policy': 'fixed C1024',
                          'expert_cache': {'applicable': False, 'reason': 'UMA; no independent Expert cache'},
                          'expert_placement': {'applicable': False, 'reason': 'UMA single weight store; no discrete Expert VRAM budget'},
                          'cpu_workers': {'applicable': False, 'reason': 'Intel does not expose the CUDA/HIP Expert worker setting'},
                          'native_profile': ('Model-specific target-only profile; effective arguments recorded after planning'
                                             if options.model in INTEL_TARGET_ONLY else
                                             'Retained approved Intel MTP3/INT8/draft2048; graphs use profile defaults')})
    if options.include_64k:
        report['include_64k'] = True
    if self_spec_variant:
        report.update(clover_draft=options.clover_draft, clover_accept=options.clover_accept,
                      clover_accept_ratio=options.clover_accept_ratio, clover_accept_delta=options.clover_accept_delta)
    def persist():
        save(options.output / 'result.json', report)
        (options.output / 'report.md').write_text(render_report(report), encoding='utf-8')
    persist()
    all_hashes = {}
    try:
        for model in models:
            profile_path = options.config_dir / (INTEL_CONFIGS[model] if intel_route else model_definition(model)[0])
            original = json.loads(profile_path.read_text(encoding='utf-8-sig'))
            sampling = (dict(tinyconfig.TIEL_SAMPLING) if options.intel_text and model == 'tiel' else
                        copy.deepcopy(original.get('sampling') or model_sampling(model, cases)) if options.saved_profile else model_sampling(model, cases))
            data = dict(runs=[], sampling=sampling, assets=[], observed_kv=[])
            if options.intel:
                source = {key: config.value_of(original, key) for key in ('max_context', 'chunk', 'kv_type', 'mtp')}
                source['vision_mode'] = original.get('vision_mode')
                data.update(intel=True, profile_path=str(profile_path), source_config_sha256=sha256(profile_path),
                            intel_profile=original.get('intel_profile'), source_settings=source)
            if options.intel_text:
                data.update(intel_text=True, profile_path=str(profile_path), source_config_sha256=sha256(profile_path),
                            intel_profile=original.get('intel_profile'),
                            unsupported_cases=[{'category': 'image', 'status': 'unsupported',
                                                'reason': 'The Intel native text backend has no image encoder'}])
            if options.saved_profile:
                data.update(saved_config_sha256=sha256(profile_path), native_args=original.get('args', []),
                            saved_enable_thinking=original.get('enable_thinking', True), saved_vision_mode=original.get('vision_mode'))
            if model == 'qwen4':
                from serve.model_setup import qwen4_artifacts_ready, qwen4_projector_ready
                if not qwen4_artifacts_ready(original, profile_path):
                    raise ValueError(f'{profile_path} needs both verified Qwen4 shards and the prepared pack')
                if original.get('vision_mode') in ('cpu', 'gpu') and not qwen4_projector_ready(original, profile_path):
                    raise ValueError(f'{profile_path} needs the verified Qwen4 image projector for its Vision mode')
            report['models'][model] = data
            profile_options = dict(clover_mode=options.clover_mode, clover_block_size=options.clover_block_size,
                                   clover_threshold=options.clover_threshold, clover_kv=options.kv_type or 'int8',
                                   clover_workers=options.cpu_workers, clover_chunk=options.chunk if options.chunk is not None else 'auto',
                                   clover_env=dict(options.engine_env), clover_thinking=options.thinking == 'on',
                                   clover_vision=model == 'clover' and clover_vision, application_defaults=application_defaults)
            if self_spec_variant:
                profile_options.update(clover_draft=options.clover_draft, clover_accept=options.clover_accept,
                                       clover_accept_ratio=options.clover_accept_ratio, clover_accept_delta=options.clover_accept_delta)
            prepared = intel_config(original, model, options.output, free_port(), gemma_mtp=options.gemma_mtp) if options.intel else \
                intel_text_config(original, model, options.output, free_port(), cases) if options.intel_text else \
                saved_config(original, model, options.output, free_port(), cases) if options.saved_profile else \
                controlled_config(original, model, options.output, free_port(), cases, **profile_options)
            sys.path.insert(0, str(ROOT))
            tinyconfig.validate(prepared)
            if application_defaults:
                sampling = data['sampling'] = prepared['sampling']
                data['requested_mtp'] = config.value_of(prepared, 'mtp') or 0
                data['reasoning_default'] = prepared.get('reasoning_effort', prepared.get('enable_thinking'))
            data['requested_kv'] = config.value_of(prepared, 'kv_type')
            if model == 'clover' and report['clover_profile'] is not None:
                clover_profile.update(mode=config.clover_mode(prepared), kv=data['requested_kv'], env=prepared['env'])
            data['image_supported'] = bool(image_encoder(prepared))
            if options.intel:
                from serve.server import engine_args as intel_args
                data.update(native_build=intel_runtime_build(prepared, '--intel'),
                            resolved_native_arguments=intel_args(prepared), vision_mode=prepared['vision_mode'],
                            max_tokens=prepared['max_tokens'], requested_context=config.value_of(prepared, 'max_context'),
                            requested_chunk=config.value_of(prepared, 'chunk'))
                if model == 'gemma':
                    from serve.intel_gemma_mtp import resolution
                    data['gemma_mtp'] = resolution(prepared)
                    data['requested_mtp'] = data['gemma_mtp']['requested_mtp']
                    data['resolved_mtp'] = data['gemma_mtp']['resolved_mtp']
                    data['gemma_mtp_override'] = options.gemma_mtp
                    if options.gemma_mtp is not None:
                        report['standard'] = False
                        report.setdefault('protocol_differences', {})['gemma_mtp_override'] = options.gemma_mtp
            if model == 'inkling':
                from serve.server import inkling_engine_args
                data['resolved_native_arguments'] = inkling_engine_args(prepared)
                data['vision_encoder'] = image_encoder(prepared)
            if model == 'qwen4':
                data.update(resolved_native_arguments=qwen4_runtime.engine_args(prepared),
                            source_config_sha256=sha256(profile_path),
                            vision_mode=prepared['vision_mode'], vision_encoder=image_encoder(prepared),
                            resolved_mtp=qwen4_runtime.mtp_depth(prepared))
                if not data['image_supported']:
                    data['unsupported_cases'] = [{'category': 'image', 'status': 'unsupported',
                                                  'reason': 'Vision is off in the installed Qwen4 profile'}]
            if options.intel_text:
                data['native_build'] = intel_text_build(prepared)
                from serve.intel_backend import engine_args as intel_args
                data['resolved_native_arguments'] = intel_args(prepared)
                data['native_profile_parameters'] = intel_text_parameters(prepared)
                if model in INTEL_TARGET_ONLY:
                    report['protocol_differences'].update({key: data['native_profile_parameters'][key]
                        for key in ('chunk_tokens', 'native_profile')})
                    report['protocol_differences']['mtp_depth'] = 0
            for path in assets(prepared):
                if not path.is_file():
                    raise FileNotFoundError(f'Install the model/binary before benchmarking: {path}')
                if path not in all_hashes and not options.prepare_only:
                    print(f'Hashing {path.name}', flush=True)
                    all_hashes[path] = sha256(path)
                data['assets'].append(dict(file=path.name, size=path.stat().st_size,
                                           sha256=all_hashes.get(path)))
            for number in range(1, options.runs + 1):
                folder = options.output / f'{model}-{number}'
                folder.mkdir()
                cfg = {**prepared, 'port': free_port(), 'log': str(folder / 'engine.log')} if options.intel else \
                    intel_text_config(original, model, folder, free_port(), cases) if options.intel_text else \
                    saved_config(original, model, folder, free_port(), cases, copy_profiles=not options.prepare_only) if options.saved_profile else \
                    controlled_config(original, model, folder, free_port(), cases, **profile_options)
                tinyconfig.validate(cfg)
                if options.intel_text and model in INTEL_TARGET_ONLY:
                    if (intel_args(cfg) != data['resolved_native_arguments'] or
                            intel_text_parameters(cfg) != data['native_profile_parameters']):
                        raise ValueError('The model-specific Intel source profile changed after benchmark preparation')
                save(folder / 'config.json', cfg)
                if options.prepare_only:
                    continue
                run = dict(number=number, complete=False, records=[])
                data['runs'].append(run)
                service = None
                try:
                    service = Service(cfg, folder, options.request_timeout)
                    identity = service.ready(options.startup_timeout)
                    run['vision_start'] = identity
                    run['startup_engine'] = service.engine()
                    info = run['startup_engine']
                    validate_engine_snapshot(info)
                    if options.intel:
                        run['api_identity'] = service.json('/health')
                        run['native_identity'] = service.intel_native_identity()
                        if identity is not None and identity['adapter_luid'].lower() != str(info.get('adapter_luid')).lower():
                            raise ValueError('The Intel image encoder and language engine use different adapters')
                        metrics = service.json('/metrics')
                        run['startup_measurement'] = intel_measurement(metrics)
                        run['hardware_static'] = metrics.get('hardware_static', {})
                        adapters = [adapter for adapter in report['display_adapters']
                                    if adapter['name'] == run['hardware_static'].get('gpu_name')]
                        run['display_driver'] = adapters[0]['driver'] if len(adapters) == 1 else None
                        run['native_memory'] = intel_memory_from_log(cfg['log'])
                        capabilities = data['native_build'].get('capabilities', {})
                        context_capacity = validate_intel_engine(info, run['api_identity'], cfg,
                                                                 data['resolved_native_arguments'], capabilities=capabilities)
                    if options.intel_text:
                        run['api_identity'] = service.json('/health')
                        validate_intel_text_engine(info, run['api_identity'], cfg)
                        run['native_identity'] = service.intel_native_identity()
                        if model in INTEL_TARGET_ONLY:
                            run['native_profile_parameters'] = copy.deepcopy(data['native_profile_parameters'])
                            run['native_info_observations'] = {
                                'chunk_tokens': info.get('chunk'),
                                'chunk_verification': 'native INFO and exact --serve argv' if info.get('chunk') is not None else
                                                      'exact --serve argv; native INFO does not report chunk',
                                'mode': info.get('clover_mode'), 'draft': info.get('clover_draft')}
                        run['native_build'] = intel_text_build(cfg)
                        if run['native_build'] != data['native_build']:
                            raise ValueError('Intel native/runtime metadata changed after benchmark preparation')
                        run['kv_growth'] = {'supported': False, 'mode': 'fixed', 'native_reported': info.get('kv_grow')}
                        run['unsupported_cases'] = copy.deepcopy(data['unsupported_cases'])
                    if options.include_64k:
                        validate_64k_context(info, cases['prefill_max_tokens'])
                    if model == 'inkling':
                        validate_inkling_engine(info, cfg, cases['prefill_max_tokens'], controlled=not options.saved_profile)
                    elif model == 'qwen4':
                        run['api_identity'] = service.json('/health')
                        context_capacity = validate_qwen4_engine(info, run['api_identity'], cfg)
                        position_limit = qwen4_mtp_position_limit(info)
                        if data.setdefault('mtp_position_limit', position_limit) != position_limit:
                            raise ValueError('Native Qwen4 MTP position limit changed between runs')
                    elif not options.saved_profile and not intel_route:
                        validate_controlled_engine(info, cfg, application_defaults=application_defaults)
                    observed_kv = info.get('kv')
                    if isinstance(observed_kv, str) and observed_kv not in data['observed_kv']:
                        data['observed_kv'].append(observed_kv)
                    if model == 'clover' and not options.saved_profile and not intel_route:
                        expected_draft = config.value_of(cfg, 'clover_draft') if application_defaults else 0
                        if not self_spec_variant and info.get('clover_draft') != expected_draft:
                            raise ValueError(f'Clover draft depth differs from the benchmark profile: {info}')
                        if options.cpu_workers and info.get('cpu_workers') != options.cpu_workers:
                            raise ValueError(f'Clover worker count differs from requested profile: {info}')
                        if isinstance(options.chunk, int) and info.get('chunk') != options.chunk:
                            raise ValueError(f'Clover chunk differs from requested profile: {info}')
                        # Older causal-only binaries may not report a mode; an
                        # explicit diffusion request must always be confirmed.
                        actual_mode = info.get('clover_mode', 'causal')
                        if actual_mode != config.clover_mode(cfg):
                            raise ValueError(f'Clover generation mode differs from requested profile: {info}')
                        if options.clover_mode == 'diffusion' and (
                                info.get('clover_block_size') != options.clover_block_size or
                                abs(float(info.get('clover_threshold', -1)) - options.clover_threshold) > 1e-6):
                            raise ValueError(f'Clover diffusion settings differ from requested profile: {info}')
                        if self_spec_variant:
                            validate_clover_self_spec(info, clover_profile)
                    cache_bytes(info, intel_text=intel_route)
                    thinking = (None if application_defaults else cfg.get('enable_thinking', True) if options.saved_profile
                                else options.thinking == 'on' if model == 'clover' else True)
                    def body(text, limit, *, thinking=thinking):
                        return request_body(model, text, limit, cases, thinking=thinking,
                                            sampling=sampling if application_defaults or options.saved_profile or options.intel_text else None)
                    warmup = body(cases['warmup_text'], cases['warmup_max_tokens'])
                    measurement_options = {'intel': True} if options.intel else {}
                    def skip_capacity(category, name, reason, **requirements):
                        run.setdefault('skipped_cases', []).append(dict(category=category, name=name,
                            status='insufficient_context', context_capacity=context_capacity, reason=reason, **requirements))
                        report.update(capacity_limited=True, standard=False)
                        print(f'{model} run{number} {name}: skipped. {reason}', flush=True)
                        persist()
                    try:
                        save(folder / 'warmup.json', service.generate(warmup, **measurement_options))
                    except ContextCapacityError as error:
                        if not options.intel and model != 'qwen4':
                            raise
                        skip_capacity('warmup', 'warmup', str(error))
                    def measure(category, name, body, target=None):
                        save(folder / f'{name}-request.json', body)
                        try:
                            record = dict(category=category, name=name, **service.generate(body, **measurement_options))
                        except ContextCapacityError as error:
                            if not options.intel and model != 'qwen4':
                                raise
                            skip_capacity(category, name, str(error))
                            return
                        validate_native(record['native'], target)
                        if model == 'qwen4':
                            native = record['native']
                            if any(qwen4_mtp_position_limit(record[key]) != position_limit
                                   for key in ('engine_before', 'engine_after')):
                                raise ValueError('Native Qwen4 MTP position limit changed during a request')
                            validate_qwen4_drafts(native, allow_drafts=qwen4_case_allows_drafts(
                                info, category, native['prompt_total']))
                        if model == 'clover' and self_spec_variant:
                            validate_clover_self_spec(record['engine_after'], clover_profile, after_request=True)
                            native = record['native']
                            offered, accepted = native.get('drafts_offered'), native.get('drafts_accepted')
                            if any(isinstance(v, bool) or not isinstance(v, int) for v in (offered, accepted)) or not 0 <= accepted <= offered:
                                raise ValueError(f'Invalid self-spec accepted/offered counts: {native}')
                        output_limit = body.get('max_tokens')
                        if output_limit is not None and record['native']['engine_generated'] > output_limit:
                            raise ValueError('Engine generated more than the requested output limit')
                        if identity is not None and service.vision_identity() != identity:
                            raise RuntimeError('The image encoder restarted during the benchmark')
                        if category == 'image' and not record['response']['content'].strip():
                            save(folder / f'{name}-result.json', record)
                            raise ValueError('Image test produced no description')
                        run['records'].append(record)
                        save(folder / f'{name}-result.json', record)
                        persist()
                        if category == 'image':
                            print(f'{model} run{number} image: {record["response"]["first_output_s"]:.3f}s first, '
                                  f'{record["response"]["elapsed_s"]:.3f}s complete', flush=True)
                        else:
                            native = record['native']
                            print(f'{model} run{number} {name}: {native["engine_generated"]}output, '
                                  f'PP{native["prompt_read"]}/{native["prompt_ms"]}ms, TG{native["decode_ms"]}ms', flush=True)
                    for repeat in generation_passes(options.saved_profile):
                        for prompt in cases['generation']:
                            measure('generation', f'{prompt["name"]}-{repeat}',
                                    body(prompt['text'], cases['generation_max_tokens']))
                    if (model == 'qwen4' and qwen4_runtime.mtp_depth(cfg) and not run.get('skipped_cases') and
                            not any(record['native']['drafts_offered'] for record in run['records'])):
                        raise ValueError('Qwen4 MTP loaded but offered no drafts over the generation cases')
                    for length, category in ((4096, 'input_4k'), (16384, 'input_16k')):
                        if options.intel or model == 'qwen4':
                            output_tokens = cases['prefill_max_tokens']
                            required = required_context(length, output_tokens)
                            if context_capacity < required:
                                skip_capacity(category, category, f'Native READY had {context_capacity:,} tokens. '
                                              f'The workload needs {required:,} with output and engine slack.',
                                              input_tokens=length, output_tokens=output_tokens, required_context=required)
                                continue
                        def count(text):
                            return service.json('/v1/messages/count_tokens', body(text, cases['prefill_max_tokens']))['input_tokens']
                        text, _ = exact_length_text(count, cases['long_paragraph'], cases['long_question'], length)
                        measure(category, category, body(text, cases['prefill_max_tokens']), length)
                    if not any(case['category'] == 'input_16k' for case in run.get('skipped_cases', [])):
                        run['after_16k_engine'] = service.engine()
                    if model == 'inkling':
                        validate_inkling_engine(run['after_16k_engine'], cfg, cases['prefill_max_tokens'],
                                               controlled=not options.saved_profile)
                    elif model == 'qwen4' and 'after_16k_engine' in run:
                        validate_qwen4_engine(run['after_16k_engine'], service.json('/health'), cfg)
                    if options.include_64k:
                        text, _ = exact_length_text(count, cases['long_paragraph'], cases['long_question'], 65536)
                        measure('input_64k', 'input_64k', body(text, cases['prefill_max_tokens']), 65536)
                        run['after_64k_engine'] = service.engine()
                    if image_encoder(cfg):
                        image = dict(type='image', source=dict(type='base64', media_type='image/png',
                                     data=base64.b64encode((HERE / 'image.png').read_bytes()).decode('ascii')))
                        image_limit = None if application_defaults else cases['image_max_tokens']
                        image_body = body([image, dict(type='text', text=cases['image_prompt'])], image_limit,
                                          thinking=None if application_defaults else False)
                        measure('image', 'image', image_body)
                    run['vision_end'] = service.vision_identity()
                    if options.intel_text:
                        validate_intel_text_engine(run['after_16k_engine'], service.json('/health'), cfg)
                        if service.intel_native_identity() != run['native_identity'] or intel_text_build(cfg) != run['native_build']:
                            raise ValueError('Intel native identity changed during the benchmark')
                    if options.intel:
                        validate_intel_engine(service.engine(), service.json('/health'), cfg,
                                              data['resolved_native_arguments'], capabilities=capabilities)
                        if service.intel_native_identity() != run['native_identity']:
                            raise ValueError('Intel native identity changed during the benchmark')
                    if run.get('skipped_cases'):
                        run['partial'] = True
                    else:
                        run['complete'] = True
                except BaseException as error:
                    run['error'] = repr(error)
                    raise
                finally:
                    if service is not None:
                        try:
                            service.close()
                        finally:
                            if hasattr(service, 'cleanup'):
                                run['cleanup'] = service.cleanup
                                if (run.get('complete') or run.get('partial')) and (not service.cleanup.get('graceful_unloaded') or
                                        service.cleanup.get('forced_fallback') or service.cleanup.get('errors')):
                                    run.update(inference_complete=run['complete'], complete=False, partial=False,
                                               lifecycle_error='Inference completed, but normal unload/API cleanup did not complete cleanly')
                    persist()
                    if run.get('lifecycle_error'):
                        raise RuntimeError(run['lifecycle_error'])
            data['aggregate'] = aggregate_model(data['runs'], intel_text=intel_route)
            persist()
        report['complete'] = not options.prepare_only and not report.get('capacity_limited', False)
        report['prepared_only'] = options.prepare_only
    except BaseException as error:
        report['error'] = repr(error)
        raise
    finally:
        report['finished'] = time.time()
        if options.saved_profile or intel_route:
            report['configs_unchanged'] = report['config_hashes_before'] == {str(p): sha256(p) for p in options.config_dir.glob('config*.json')}
            if not report['configs_unchanged']: report['complete'] = False
        persist()
        if (options.saved_profile or intel_route) and not report['configs_unchanged']:
            raise RuntimeError('Saved model configurations changed during benchmarking; results are incomplete')
    print(f'Results: {options.output / "report.md"}', flush=True)


if __name__ == '__main__':
    main()
