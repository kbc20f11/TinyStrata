"""Switch supported model profiles without restarting the HTTP server."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time

from serve.model_profiles import ModelProfiles
from serve import config as engine_config
from serve import intel_memory_reserve
from serve import qwen4_runtime as qwen4
from serve.expert_placement import geometry as expert_geometry
from serve.tinyconfig import automatic_experts, check_vision_options, wants_vision_assets
from serve import thinking as thinking_api


class ModelControlError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class ModelBundle:
    model_id: str
    config: dict
    path: Path
    fresh: object

    @property
    def engine(self):
        return self.fresh.engine

    @property
    def vision(self):
        return self.fresh.vision


@dataclass
class PlacementChange:
    config: dict
    previous_profile: object
    previous_content: bytes | None
    public: dict
    geometry: dict | None = None
    mode: str = 'percent'
    choice: int | None = None
    save_attempted: bool = False


@dataclass
class MemoryReserveChange:
    gib: int
    path: Path
    previous_content: bytes | None
    saved: bool = False

    def save(self):
        if intel_memory_reserve.read(self.path) != self.previous_content:
            raise ValueError('Intel memory settings changed during the reload; the newer settings were left unchanged')
        intel_memory_reserve.write(self.path, intel_memory_reserve.serialize(self.gib))
        self.saved = True

    def restore(self):
        if self.saved:
            if intel_memory_reserve.read(self.path) != intel_memory_reserve.serialize(self.gib):
                raise ValueError('Intel memory settings changed; the newer settings were left unchanged')
            intel_memory_reserve.write(self.path, self.previous_content)


@dataclass
class ContextChange:
    config: dict
    requested: int | str
    previous_profile: object
    previous_content: bytes | None
    save_attempted: bool = False


@dataclass
class VisionChange:
    enabled: bool
    previous_profile: object
    previous_content: bytes | None
    save_attempted: bool = False


# HTTP authentication, origins, listening address, telemetry and synchronization
# stay attached to the server. These fields belong to a particular model.
MODEL_FIELDS = (
    'engine', 'vision', 'tok', 'template', 'model', 'template_tokens', 'call_format',
    'literals', 'stop_ids', 'aliases', 'sampling_defaults', 'default_enable_thinking',
    'default_max_tokens', 'fit_max_tokens', 'shared', 'shared_path', 'config_effort',
    'effort_end', 'reasoning_close_retry', 'reasoning_loop_recovery',
    'reasoning_budget_tokens', 'repeat_stop_tokens', 'anthropic_think_unasked',
    'tool_call_recovery', 'codex_compaction_cache', 'codex_thread_titles',
    'slot_save_path', 'embeddings', 'conv_log', 'rate', 'live_reqs', 'history',
    'totals', 'last_timings', 'latencies', 'last_request_at', 'status',
    'intel_gemma_mtp', 'intel_gemma_mtp_resolved',
    'intel_memory_reserve_supported', 'intel_allocation_budget_supported',
    'intel_chunk_supported',
)


class ModelSwitcher:
    def __init__(self, svc, cfg: dict, config_path, api):
        self.svc, self.api = svc, api
        self._intel = cfg.get('backend') == 'sycl'
        self._intel_env = api.child_env(cfg) if self._intel else None
        self._config_path = config_path
        self.profiles = ModelProfiles(config_path, cfg)
        self.active_id = self.profiles.current_id
        self._lock = threading.RLock()
        self._requests_drained = threading.Condition(self._lock)
        self._requests = 0
        self._closed = False
        self._worker = None
        self._busy = False
        self._state = 'idle'
        self._phase = 'idle'
        self._target = None
        self._error = None
        self._rollback = None
        self._started = self._finished = None
        self._downloads = {}
        self._placement_pending = None
        self._reserve_pending = None
        self._vision_pending = None
        self._context_pending = None
        if svc.downloads is not None:
            self._downloads[self.active_id] = svc.downloads

    def status(self) -> dict:
        with self._lock:
            downloading = self._download_active()
            return {'state': self._state, 'phase': self._phase, 'model': self.active_id,
                    'target': self._target, 'loaded': self.svc.loaded(), 'error': self._error,
                    'context': self.context_info(),
                    'rolled_back': self._rollback, 'started_at': self._started,
                    'finished_at': self._finished, 'in_flight': self._requests,
                    'switching': self._busy,
                    'downloading': downloading}

    def _open(self, *, allow_update=False):
        if self._closed or self.svc.stopping.is_set():
            raise ModelControlError(503, 'the API is stopping')
        if not allow_update:
            from serve.install_guard import assert_installation_ready, UpdateInProgressError
            try:
                assert_installation_ready(config_path=getattr(self, '_config_path', None))
            except UpdateInProgressError as error:
                raise ModelControlError(503, str(error)) from None

    @contextmanager
    def admit(self, *, allow_update=False):
        """Lease the model from request parsing through the last SSE event.

        The generation FIFO alone is too late: tokenization and parser creation
        happen before taking it. A switch starts only with no such leases.
        """
        with self._lock:
            # Read-only status and graceful unload remain available to the
            # installer. New work must not race its idle check and shutdown.
            self._open(allow_update=allow_update)
            if self._busy:
                raise ModelControlError(503, 'a model switch is in progress; poll GET /v1/model/switch')
            self._requests += 1
        try:
            yield
        finally:
            with self._requests_drained:
                self._requests -= 1
                self._requests_drained.notify_all()

    def check_model(self, req):
        name = req.get('model')
        if name is None:
            return
        if not isinstance(name, str):
            raise ValueError('model must be a string')
        with self._lock:
            try:
                target = self.profiles.get(name).id
            except ValueError:
                if name in self.svc.model_names():
                    return
                raise ModelControlError(404, 'model not found') from None
            if target != self.active_id:
                raise ModelControlError(409, 'model is not active; POST /v1/model/switch with its model id first')

    def context_info(self, model=None):
        """Only a loaded active model has an observed allocated KV capacity."""
        with self._lock:
            try:
                target = self.profiles.resolve(model) if model is not None else self.active_id
            except ValueError:
                if model not in self.svc.model_names():
                    raise
                target = self.active_id
            context = self.profiles.context_info(target)
            if (target == self.active_id and self._intel and
                    getattr(self.svc, 'intel_chunk_supported', False)):
                from serve import intel_chunks
                loaded = not self._busy and self.svc.loaded()
                info = getattr(self.svc.engine, 'info', {}) if loaded else {}
                chunk = intel_chunks.settings(self.profiles.get(target).config, target, info,
                    forced=loaded and getattr(self.svc, 'vision_paused_reason', None) == 'low_vram')
                if chunk:
                    context['chunk'] = chunk
            if target == self.active_id and not self._busy and self.svc.loaded():
                # reported_ctx() may return a previous READY while restarting.
                # Discovery of an allocation must use this engine's actual value.
                actual = getattr(self.svc.engine, 'max_context', 0)
                if isinstance(actual, int) and not isinstance(actual, bool) and actual > 0:
                    context['allocated_tokens'] = actual
            return context

    def context_settings(self):
        with self._lock:
            operation = self.status()
            return {'context': {**operation['context'], 'model': self.active_id,
                                'pending': self._context_pending},
                    'operation': operation}

    def start_context(self, model, max_context=..., *, chunk=None):
        """Reload once for both controls, saving only after a successful READY."""
        if max_context is not ... and max_context != 'auto' and type(max_context) is not int:
            raise ValueError('max_context must be an integer token count or "auto"')
        with self._lock:
            self._require_idle_reload(model, 'context settings')
            if not self.svc.model_available:
                raise ModelControlError(409, 'install the model before changing its context')
            profile = self.profiles.get(self.active_id)
            current = self.profiles.context_info(self.active_id)
            changes = {}
            if chunk is not None:
                from serve import intel_chunks
                intel_chunks.validate(chunk)
                if not self._intel or not getattr(self.svc, 'intel_chunk_supported', False):
                    raise ValueError('The current model does not support prompt chunk selection')
                if getattr(self.svc, 'vision_paused_reason', None) == 'low_vram' and self.svc.loaded():
                    raise ModelControlError(409, 'The prompt chunk is fixed at 1024 while images are paused')
                if intel_chunks.requested(profile.config) != chunk:
                    changes['chunk'] = chunk
            if max_context is ...:
                max_context = current['requested']
            if max_context != current['requested']:
                changes['max_context'] = max_context
            if not changes:
                return self.context_settings()
            if max_context != 'auto' and max_context > current['model_limit']:
                raise ValueError(f"{model} supports at most {current['model_limit']} context tokens")
            cfg, _ = engine_config.apply(profile.config, changes)
            self._validate_intel_runtime(self.active_id, cfg)
            try:
                previous_content = profile.path.read_bytes() if profile.path.is_file() else None
            except OSError as error:
                raise ModelControlError(409, 'the model settings could not be read') from error
            change = ContextChange(cfg, max_context, deepcopy(profile), previous_content)
            self._context_pending = max_context
            self._busy, self._state, self._phase = True, 'switching', 'preparing'
            self._target, self._error, self._rollback = self.active_id, None, None
            self._started, self._finished = time.time(), None
            self._worker = threading.Thread(target=self._switch, args=(self.active_id,), kwargs={'context': change},
                                            name='model-context', daemon=True)
            self._worker.start()
            return self.context_settings()

    def catalog(self):
        with self._lock:
            from serve.model_library import inventory
            items = []
            rows = self.profiles.list()
            peers = tuple(self.profiles.get(row['id']) for row in rows)
            conflict = self._library_conflict()
            download_conflict = self._busy or self._download_active()
            for row in rows:
                model = row['id']
                active = model == self.active_id
                loaded = active and not self._busy and self.svc.loaded()
                value = 'loaded' if loaded else 'unloaded' if row['installed'] else 'not_installed'
                if self._busy and model == self._target:
                    value = 'loading'
                context = self.context_info(model)
                profile = self.profiles.get(model)
                management = inventory(profile, peers).management
                if active:
                    management.update(can_delete=False, delete_reason='active')
                elif conflict and management['can_delete']:
                    management.update(can_delete=False, delete_reason=conflict)
                if download_conflict:
                    management['can_download'] = False
                images = self.svc.vision_available() if active else row['vision']
                if active and not loaded and row['arch'] == 'inkling2_loop':
                    # The first request can start an already configured native
                    # encoder even though INFO is absent until that startup.
                    images = bool(profile.config.get('inkling_vision'))
                vision = self._vision_state(profile)
                items.append({'id': model, 'arch': row['arch'], 'installed': row['installed'],
                              'object': 'model', 'active': active,
                              'status': {'value': value},
                              'architecture': {'input_modalities': ['text', 'image'] if images else ['text'],
                                               'output_modalities': ['text']},
                              'context': context,
                              'thinking': thinking_api.capabilities(model),
                              'vision': vision,
                              'management': management,
                              'meta': {'n_ctx': context['allocated_tokens'] or 0}})
                if self._intel:
                    from serve.intel_models import runtime_features
                    from serve.intel_gemma_mtp import configured
                    items[-1]['features'] = runtime_features(model, images=vision['enabled'],
                                                            gemma_mtp=configured(profile.config))
            return items

    def _vision_state(self, profile):
        from serve.model_download import projector_for_arch
        from serve.model_setup import installed_projector_available
        from serve.intel_capabilities import configured_images
        cfg = profile.config
        projector = projector_for_arch(profile.arch, profile.id)
        enabled = check_vision_options(cfg) != 'no'
        supported = (projector is not None and (not self._intel or configured_images(cfg)) and
                     (enabled or wants_vision_assets(cfg) or installed_projector_available(cfg, profile.path, projector)))
        paused = getattr(self.svc.engine, 'vision_paused_reason', None) if profile.id == self.active_id else None
        return {'model': profile.id, 'supported': supported,
                'enabled': supported and enabled and not paused,
                **({'paused_reason': paused} if paused else {}),
                'pending': self._vision_pending if profile.id == self.active_id else None}

    def vision(self):
        with self._lock:
            return {'vision': self._vision_state(self.profiles.get(self.active_id)), 'operation': self.status()}

    def start_vision(self, model, enabled):
        if type(enabled) is not bool:
            raise ValueError('enabled must be a boolean')
        with self._lock:
            self._require_idle_reload(model, 'image settings')
            profile = self.profiles.get(self.active_id)
            state = self._vision_state(profile)
            if state.get('paused_reason'):
                if enabled:
                    raise ModelControlError(409, self.svc.vision_off_reason())
                return self.vision()
            if not state['supported']:
                raise ModelControlError(400, 'this model runtime does not support image input')
            if not self.svc.model_available:
                raise ModelControlError(409, 'the model is not ready; install it before changing its image settings')
            if enabled == state['enabled'] and (not enabled or self.svc.vision_available() or not self.svc.loaded()):
                return self.vision()
            try:
                previous_content = profile.path.read_bytes() if profile.path.is_file() else None
            except OSError as error:
                raise ModelControlError(409, 'the model settings could not be read') from error
            change = VisionChange(enabled, deepcopy(profile), previous_content)
            self._vision_pending = enabled
            self._busy, self._state, self._phase = True, 'switching', 'preparing'
            self._target, self._error, self._rollback = self.active_id, None, None
            self._started, self._finished = time.time(), None
            self._worker = threading.Thread(target=self._switch, args=(self.active_id,), kwargs={'vision': change},
                                            name='model-vision', daemon=True)
            self._worker.start()
            return self.vision()

    def _library_conflict(self):
        if self._busy or self._requests:
            return 'busy'
        if self._download_active():
            return 'downloading'
        return None

    def _download_active(self, model=None):
        """Include verification, activation and worker cleanup, scoped to a target if supplied."""
        managers = self._downloads.values() if model is None else (self._downloads.get(model),)
        for manager in managers:
            if manager is None:
                continue
            running = getattr(manager, 'running', False)
            if (running() if callable(running) else running) or manager.status().get('state') in ('downloading', 'verifying', 'loading'):
                return True
        return False

    def prepare_download(self, model, path, projector=None, assistant=None, *, engram=None):
        """Prepare files/profile only, serialized with switches and profile publication."""
        with self._lock:
            self._open(allow_update=True)  # Finish already accepted work during an update's drain.
            profile = self.profiles.get(model)
            if getattr(self, '_intel', False):
                self._validate_intel_runtime(model)
            extra = {}
            if profile.arch == 'gemma4':
                extra.update(assistant=assistant, assistant_verified=True)
            if profile.arch == 'qwen4exp':
                extra.update(engram=engram, engram_verified=True)
            return self.profiles.prepare(model, model_path=path, projector=projector,
                                         projector_verified=True, **extra)

    @contextmanager
    def download_activation(self, model):
        """Reserve live bootstrap activation, or leave an inactive download as files only.

        Reserve before native/tokenizer work, then drain accepted requests with
        no FIFO held. Their parsing can still be using the old tokenizer before
        reaching that FIFO. The reservation rejects new requests and switches;
        the condition releases the controller lock while old requests finish.
        """
        with self._lock:
            self._open(allow_update=True)
            activate = model == self.active_id and not self._busy
            if activate:
                self._busy, self._state, self._phase = True, 'switching', 'preparing'
                self._target, self._error, self._rollback = model, None, None
                self._started, self._finished = time.time(), None
        try:
            if activate:
                with self._requests_drained:
                    while self._requests:
                        self._open(allow_update=True)
                        # A stopping Event has no condition notification.
                        self._requests_drained.wait(timeout=.25)
                    self._open(allow_update=True)
            yield activate
        except BaseException as error:
            if activate:
                with self._lock:
                    self._state, self._phase, self._error = 'error', 'error', str(error)
            raise
        else:
            if activate:
                with self._lock:
                    self._state, self._phase = 'ready', 'ready'
        finally:
            if activate:
                with self._lock:
                    self._busy = False
                    self._finished = time.time()

    def delete(self, model):
        """Remove only an inactive model's explicit managed artifact manifest."""
        from serve.model_library import delete_files, inventory
        target = self.profiles.resolve(model)
        with self._lock:
            self._open()
            if target == self.active_id:
                raise ModelControlError(409, 'switch to another model before deleting this model, even if it is unloaded')
            conflict = self._library_conflict()
            if conflict:
                raise ModelControlError(409, 'a model request, switch or download is running; retry after it finishes')
            # Acquire without waiting while holding the controller lock. Normal
            # non-HTTP lifecycle work uses the same FIFO/install lock order.
            if not self.svc.fifo.acquire(blocking=False):
                raise ModelControlError(409, 'the model is busy')
            install = getattr(self.svc, 'install_lock', None)
            locked = False
            try:
                if install is not None:
                    locked = install.acquire(blocking=False)
                    if not locked:
                        raise ModelControlError(409, 'a model installation is running')
                peers = tuple(self.profiles.get(row['id']) for row in self.profiles.list())
                plan = inventory(self.profiles.get(target), peers)
                if not plan.management['can_delete']:
                    reason = plan.management['delete_reason']
                    raise ModelControlError(400, {'custom': 'custom local model files are not deleted by the model library',
                        'unsafe_path': 'model files contain an unsafe or unreadable path; no files were deleted',
                        'shared': 'another model profile references these model weights',
                        'not_downloaded': 'there are no managed model files to delete'}.get(reason, 'this model cannot be deleted'))
                # Retire verified-path caches before removal too: a partial
                # filesystem failure must still permit a fresh repair/download.
                manager = self._downloads.pop(target, None)
                if manager is not None:
                    manager.close()
                try:
                    removed = delete_files(plan)
                except (OSError, ValueError) as error:
                    raise ModelControlError(500, f'managed model removal failed: {error}') from None
                return {'model_id': target, 'deleted_bytes': removed,
                        'retained_shared_bytes': plan.management['shared_bytes'], 'catalog': self.catalog()}
            finally:
                if locked:
                    install.release()
                self.svc.fifo.release()

    def start(self, model) -> dict:
        target = self.profiles.resolve(model)
        with self._lock:
            self._open()
            if self._busy:
                if target == self._target:
                    return self.status()
                raise ModelControlError(409, 'another model switch is in progress')
            if target == self.active_id and self.svc.loaded():
                self._state, self._phase = 'ready', 'ready'
                self._target, self._error, self._rollback = target, None, None
                return self.status()
            if self._requests:
                raise ModelControlError(409, 'a request is preparing, running or queued; retry after it finishes')
            if self._download_active(target):
                raise ModelControlError(409, 'the selected model is still downloading or being prepared; wait for it first')
            self._validate_intel_runtime(target)
            # Also cover non-HTTP work such as idle unload and session actions.
            if not self.svc.fifo.acquire(blocking=False):
                raise ModelControlError(409, 'the model is busy')
            self.svc.fifo.release()
            self._busy, self._state, self._phase = True, 'switching', 'preparing'
            self._placement_pending = None
            self._target, self._error, self._rollback = target, None, None
            self._started, self._finished = time.time(), None
            self._worker = threading.Thread(target=self._switch, args=(target,),
                                            name='model-switch', daemon=True)
            self._worker.start()
            return self.status()

    @staticmethod
    def _placement_percent(value):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or
                                  value < 0 or value > 100 or value % 10):
            raise ValueError('gpu_percent must be null (automatic) or a whole percentage from 0 to 100 in steps of 10')
        return value

    @staticmethod
    def _placement_fixed_slots(cfg, native_info):
        """Fixed slots are physically clamped only on the verified VMM path."""
        if cfg.get('arch', 'qwen35moe') not in ('qwen35moe', 'clover_moe'):
            return False
        try:
            if int((native_info or {}).get('kv_grow', 0)) != 1:
                return False
        except (TypeError, ValueError, OverflowError):
            return False
        args = cfg.get('args') or []
        if '--kv-whole' in args or '--no-kv-grow' in args:
            return False
        if '--kv-grow' in args:
            return True  # The native command-line flag overrides STRATA_KV_GROW.
        setting = (cfg.get('env') or {}).get('STRATA_KV_GROW', os.environ.get('STRATA_KV_GROW'))
        if setting is not None:
            try:
                if int(str(setting)) == 0:
                    return False
            except (TypeError, ValueError, OverflowError):
                return False
        return True

    @staticmethod
    def _placement_count_step(cfg, sizes):
        if cfg.get('arch', 'qwen35moe') in ('qwen35moe', 'clover_moe'):
            total, per_layer = sizes.get('expert_total'), sizes.get('experts_per_layer')
            if isinstance(total, int) and isinstance(per_layer, int) and per_layer > 0 and total % per_layer == 0:
                return max(1, total // per_layer)
        return 1

    @staticmethod
    def _placement_count(value, total, step):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0 or
                                  value > total or value % step):
            raise ValueError(f'gpu_experts must be null (automatic) or a whole count from 0 to {total} in steps of {step}')
        return value

    def _placement_requested_count(self, cfg, sizes):
        total = sizes['expert_total']
        step = self._placement_count_step(cfg, sizes)
        if 'expert_gpu_count' in cfg:
            return self._placement_count(cfg['expert_gpu_count'], total, step)
        percent = self._placement_percent(cfg.get('expert_gpu_percent'))
        return total * percent // (100 * step) * step if percent is not None else None

    def _placement_configuration(self, original, choice, sizes, native_info, *, mode='percent', reserve_mib=None):
        total_bytes = sizes['total_expert_bytes']
        total = sizes['expert_total']
        step = self._placement_count_step(original, sizes)
        if mode == 'count':
            count = self._placement_count(choice, total, step)
            percent = None
        else:
            percent = self._placement_percent(choice)
            count = total * percent // (100 * step) * step if percent is not None else None
        requested_bytes = round(total_bytes * count / total) if count is not None else None
        # Qwen4's globally ranked cache takes a count ceiling. Its mixed-size
        # slots and automatic VRAM reserve are resolved by the native engine.
        budget = (requested_bytes / 2 ** 30
                  if original.get('arch') != qwen4.ARCH and count not in (None, total) else None)
        slots = None
        # A GiB budget includes a permanent staging pair on some Qwen paths.
        # Fixed slots express the requested Expert count directly, while VMM
        # still reduces the count if its physical pages exceed available VRAM.
        if count not in (None, 0, total) and self._placement_fixed_slots(original, native_info):
            per_layer = sizes.get('experts_per_layer')
            if isinstance(per_layer, int) and not isinstance(per_layer, bool) and per_layer > 0:
                slots = count // step
                budget = None if slots > 0 else 0
        base = automatic_experts(original)
        base['args'] = [arg for arg in base.get('args', []) if arg != '--no-gpu-experts']
        cfg, _ = engine_config.apply(base, {'expert_vram': budget})
        if slots is not None and slots > 0:
            cfg['args'] += ['--expert-slots', str(slots)]
        if mode == 'count' and count is not None:
            cfg['expert_gpu_count'] = count
        elif percent is not None:
            cfg['expert_gpu_percent'] = percent
        if count is not None:
            reserve_mib = original.get('placement_reserve_mib') if reserve_mib is None else reserve_mib
            if reserve_mib is not None:
                cfg['placement_reserve_mib'] = reserve_mib
        public = {'gpu_percent': percent, 'gpu_experts': count, 'count_step': step,
                  'requested_percent': 100 * count / total if count is not None else None,
                  'expert_vram_gib': budget, 'requested_expert_bytes': requested_bytes,
                  'expert_slots_per_layer': slots, 'placement_reserve_mib': cfg.get('placement_reserve_mib')}
        return cfg, public

    def expert_placement(self) -> dict:
        """Requested placement and observed expert residency are separate figures."""
        if getattr(self, '_intel', False):
            raise ModelControlError(400, 'Intel UMA expert placement is unsupported')
        with self._lock:
            self._open()
            profile = self.profiles.get(self.active_id)
            cfg = profile.config
            percent = self._placement_percent(cfg.get('expert_gpu_percent'))
            budget = engine_config.value_of(cfg, 'expert_vram')
            explicit = isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget >= 0
            args = cfg.get('args') or []
            fixed_slots = None
            if '--expert-slots' in args[:-1]:
                try:
                    fixed_slots = max(0, int(args[args.index('--expert-slots') + 1])) or None
                except (TypeError, ValueError, OverflowError):
                    pass
            cpu_only = '--no-gpu-experts' in args
            total_bytes = total = requested_count = None
            count_step = 1
            error = None
            try:
                sizes = expert_geometry(cfg)
                total_bytes, total = sizes['total_expert_bytes'], sizes['expert_total']
                count_step = self._placement_count_step(cfg, sizes)
                requested_count = self._placement_requested_count(cfg, sizes)
            except (OSError, ValueError, KeyError, TypeError) as ex:
                error = str(ex)
            slots = actual = None
            if not self._busy and self.svc.loaded():
                info = getattr(self.svc.engine, 'info', {}) or {}
                try:
                    observed_total = int(info.get('expert_total', info.get('experts')))
                    observed_slots = int(info['expert_slots'])
                    if observed_total > 0 and 0 <= observed_slots <= observed_total:
                        total, slots = observed_total, observed_slots
                        actual = 100 * slots / total
                except (KeyError, TypeError, ValueError, OverflowError):
                    pass
                if cfg.get('arch') == qwen4.ARCH and 'expert_cache_max_slots' not in info:
                    error = error or 'Update the Qwen4 engine to change Expert placement'
            controlled = percent is not None or cfg.get('expert_gpu_count') is not None
            requested_bytes = (round(total_bytes * requested_count / sizes['expert_total'])
                               if total_bytes is not None and requested_count is not None
                               else round(budget * 2 ** 30) if explicit else None)
            supported = error is None and total_bytes is not None and total_bytes > 0
            reserve_supported = supported and engine_config.supports_expert_placement_reserve(cfg)
            return {'placement': {'model': self.active_id, 'gpu_percent': percent,
                    'gpu_experts': requested_count, 'count_step': count_step,
                    'requested_percent': 100 * requested_count / sizes['expert_total']
                        if requested_count is not None and total_bytes is not None else None,
                    'auto': not controlled and not (explicit or fixed_slots or cpu_only),
                    'legacy_budget': not controlled and bool(explicit or fixed_slots or cpu_only),
                    'legacy_expert_slots': fixed_slots if not controlled else None,
                    'expert_slots_per_layer': fixed_slots if controlled else None,
                    'expert_vram_gib': budget if explicit else None, 'total_expert_bytes': total_bytes,
                    'requested_expert_bytes': requested_bytes, 'actual_percent': actual,
                    'expert_slots': slots, 'expert_total': total, 'pending': deepcopy(self._placement_pending),
                    'min_reserve_mib': engine_config.MIN_EXPERT_PLACEMENT_RESERVE_MIB if reserve_supported else None,
                    'default_reserve_mib': engine_config.DEFAULT_EXPERT_PLACEMENT_RESERVE_MIB if reserve_supported else None,
                    'placement_reserve_mib': cfg.get('placement_reserve_mib'),
                    'supported': supported, 'error': error},
                    'operation': self.status()}

    def start_expert_placement(self, model, gpu_percent) -> dict:
        return self._start_expert_placement(model, self._placement_percent(gpu_percent), mode='percent')

    def start_expert_count(self, model, gpu_experts, *, reserve_mib=None) -> dict:
        if reserve_mib is not None:
            engine_config.require_expert_placement_reserve(reserve_mib)
            if gpu_experts is None:
                raise ValueError('reserve_mib requires a GPU Expert count')
        return self._start_expert_placement(model, gpu_experts, mode='count', reserve_mib=reserve_mib)

    def _require_idle_reload(self, model, setting):
        self._open()
        if model != self.active_id:
            raise ModelControlError(409, f'the selected model changed; reopen {setting} for the active model')
        if self._busy:
            raise ModelControlError(409, 'a model reload or switch is in progress')
        if self._requests:
            raise ModelControlError(409, 'a request is preparing, running or queued; retry after it finishes')
        if self._download_active(self.active_id):
            raise ModelControlError(409, 'the active model is still downloading or being prepared; wait for it first')
        if not self.svc.fifo.acquire(blocking=False):
            raise ModelControlError(409, 'the model is busy')
        self.svc.fifo.release()

    def memory_reserve(self, *, probe_unloaded=True):
        with self._lock:
            self._open()
            supported = getattr(self.svc, 'intel_memory_reserve_supported', False)
            error = None
            model = self.active_id
            default_gib = intel_memory_reserve.default_gib(model)
            gib = default_gib
            try:
                if self._config_path is not None:
                    path = intel_memory_reserve.settings_path(self._config_path, model=model)
                    gib = intel_memory_reserve.value(intel_memory_reserve.read(path), model=model)
            except OSError:
                error = 'The Intel Windows memory reserve settings could not be read.'
            reserve = {'model': model,
                       'supported': bool(supported and self._config_path is not None and error is None),
                       'loaded': self.svc.loaded(),
                       'gib': gib, 'default_gib': default_gib,
                       'min_gib': intel_memory_reserve.MIN_GIB, 'max_gib': intel_memory_reserve.MAX_GIB,
                       'pending_gib': self._reserve_pending, 'error': error}
            result = {'reserve': reserve, 'operation': self.status()}
            if not reserve['supported'] or self._busy:
                return result
            engine = self.svc.engine
            if reserve['loaded']:
                budget = intel_memory_reserve.allocation(getattr(engine, 'info', {}) or {})
                if budget is not None:
                    reserve['allocation'] = budget
                return result
            if (not probe_unloaded or not getattr(self.svc, 'intel_allocation_budget_supported', False) or
                    self._requests or getattr(engine, 'starting', False) or self._download_active(self.active_id)):
                return result
            profile = self.profiles.get(self.active_id)

        # A device query can initialize the driver. Keep it outside the model
        # lock and discard its sample if the engine starts or changes.
        try:
            env = intel_memory_reserve.environment(self.api.child_env(profile.config), profile.path, model=model, gib=gib)
            budget = intel_memory_reserve.probe_allocation(profile.config, env)
        except (OSError, ValueError):
            budget = None
        with self._lock:
            if (self._busy or self.active_id != profile.id or self.svc.engine is not engine or
                    self._requests or getattr(engine, 'starting', False) or self.svc.loaded() or
                    self._download_active(self.active_id)):
                return self.memory_reserve(probe_unloaded=False)
            if budget is not None:
                reserve['allocation'] = budget
        return result

    def start_memory_reserve(self, model, gib):
        gib = intel_memory_reserve.require_gib(gib)
        with self._lock:
            if not getattr(self.svc, 'intel_memory_reserve_supported', False) or self._config_path is None:
                raise ModelControlError(400, 'This Intel runtime does not support changing the Windows memory reserve')
            self._require_idle_reload(model, 'Windows memory reserve')
            path = intel_memory_reserve.settings_path(self._config_path, model=model)
            try:
                previous_content = intel_memory_reserve.read(path)
            except OSError as error:
                raise ModelControlError(409, 'The Intel Windows memory reserve settings could not be read') from error
            if intel_memory_reserve.value(previous_content, model=model) == gib:
                return self.memory_reserve(probe_unloaded=False)
            change = MemoryReserveChange(gib, path, previous_content)
            if not self.svc.model_available:
                # A fresh installation has no engine to reload. The next
                # model activation will use the saved reserve.
                try:
                    change.save()
                except (OSError, ValueError) as error:
                    raise ModelControlError(409, f'The Intel Windows memory reserve could not be saved: {error}') from error
                self._state, self._phase = 'ready', 'ready'
                self._target, self._error, self._rollback = self.active_id, None, None
                self._started = self._finished = time.time()
                return self.memory_reserve(probe_unloaded=False)
            self._reserve_pending = gib
            self._busy, self._state, self._phase = True, 'switching', 'preparing'
            self._target, self._error, self._rollback = self.active_id, None, None
            self._started, self._finished = time.time(), None
            self._worker = threading.Thread(target=self._switch, args=(self.active_id,),
                                            kwargs={'reserve': change}, name='intel-memory-reserve', daemon=True)
            self._worker.start()
            return self.memory_reserve(probe_unloaded=False)

    def _start_expert_placement(self, model, choice, *, mode, reserve_mib=None) -> dict:
        if getattr(self, '_intel', False):
            raise ModelControlError(400, 'Intel UMA expert placement is unsupported')
        with self._lock:
            self._require_idle_reload(model, 'expert placement')
            profile = self.profiles.get(self.active_id)
            if reserve_mib is not None and not engine_config.supports_expert_placement_reserve(profile.config):
                raise ModelControlError(400, 'This runtime does not support a VRAM reserve for Expert placement')
            sizes = expert_geometry(profile.config)
            total_bytes = sizes['total_expert_bytes']
            if not isinstance(total_bytes, int) or total_bytes <= 0:
                raise ValueError('the model routed-expert size is unavailable')
            info = getattr(self.svc.engine, 'info', {}) or {}
            if profile.config.get('arch') == qwen4.ARCH and self.svc.loaded() and 'expert_cache_max_slots' not in info:
                raise ModelControlError(400, 'Update the Qwen4 engine to change Expert placement')
            cfg, public = self._placement_configuration(profile.config, choice, sizes, info, mode=mode,
                                                        reserve_mib=reserve_mib)
            if cfg == profile.config:
                return self.expert_placement()
            previous_content = profile.path.read_bytes() if profile.path.is_file() else None
            change = PlacementChange(cfg, deepcopy(profile), previous_content, public, geometry=sizes,
                                     mode=mode, choice=choice)
            self._placement_pending = public
            self._busy, self._state, self._phase = True, 'switching', 'preparing'
            self._target, self._error, self._rollback = self.active_id, None, None
            self._started, self._finished = time.time(), None
            self._worker = threading.Thread(target=self._switch, args=(self.active_id, change),
                                            name='expert-placement', daemon=True)
            self._worker.start()
            return self.expert_placement()

    def _set_phase(self, phase):
        with self._lock:
            self._open()
            self._phase = phase

    def _validate_intel_runtime(self, model, configuration=None, *, allow_missing=False):
        """Reject an incompatible build before jobs, profile saves or unloads."""
        if not getattr(self, '_intel', False):
            return
        if configuration is None:
            profile = self.profiles.get(model)
            saved = engine_config.load(profile.path) if profile.path.is_file() else profile.config
            # Use the same read-only normalization as prepare(), including the
            # pinned app-local executable/device, without saving a profile.
            cfg = self.profiles._settings(saved, profile)
        else:
            cfg = configuration
        if cfg.get('backend') != 'sycl':
            raise ValueError('An Intel model reload must keep its sycl runtime')
        from serve.intel_backend import validate_config
        from serve.model_setup import validate_intel_executable
        validate_config(cfg, allow_uninstalled=True)
        proof = validate_intel_executable(cfg, allow_legacy=True)
        if proof is None and not allow_missing:
            raise ValueError('Install the selected model dedicated Intel runtime before switching')

    def _prepare(self, model, configuration=None, *, reserve_gib=None) -> ModelBundle:
        api, svc = self.api, self.svc
        self._validate_intel_runtime(model, configuration)
        if configuration is None:
            with self._lock:
                cfg = self.profiles.prepare(model)
        else:
            # A same-model reconfiguration is already prepared/installed. Do
            # not persist its new settings before the candidate reaches READY.
            from serve import tinyconfig
            cfg = deepcopy(configuration)
            tinyconfig.validate(cfg, allow_uninstalled=True)
            tinyconfig.check_files(cfg, allow_uninstalled=True)
        if getattr(self, '_intel', False):
            from serve.intel_backend import validate_config
            if cfg.get('backend') != 'sycl':
                raise ValueError('An Intel model reload must keep its sycl runtime')
            validate_config(cfg, allow_uninstalled=True)
        profile = self.profiles.get(model)
        from serve.model_setup import resolve_executable
        exe = resolve_executable(cfg)
        if exe is None:
            raise ValueError('the selected model engine has not been built')
        want_vision = profile.arch in ('qwen35moe', 'gemma4', 'clover_moe', 'qwen4exp') and cfg.get('vision_mode', 'gpu') != 'no'
        if cfg.get('vision_download_required') or (want_vision and not cfg.get('vision')):
            raise ValueError('the image projector or vision executable is missing; download or build image support first')
        from serve.intel_gemma_mtp import configured as gemma_mtp_configured
        if cfg.get('assistant_download_required') and not gemma_mtp_configured(cfg):
            raise ValueError('the matching Gemma QAT assistant is missing or invalid; download the model bundle first')
        if (api.gpu_list(cfg) or [0]) != (getattr(svc, 'gpu_indices', None) or [0]):
            raise ValueError('live switching requires both model profiles to use this server GPU')
        native_env = api.child_env(cfg)
        if getattr(self, '_intel', False):
            native_env = intel_memory_reserve.environment(native_env, profile.path, model=model, gib=reserve_gib)
            def value(environment, key):
                return next((value for name, value in (environment or {}).items() if name.upper() == key), None)
            if any(value(native_env, key) != value(self._intel_env, key)
                   for key in ('ONEAPI_DEVICE_SELECTOR', 'UR_LOADER_PRELOAD_FILTER')):
                raise ValueError('Live Intel switching requires the same Level Zero selection; restart the API to change it')
        live_env = getattr(svc, 'telemetry_env', None)
        if cfg.get('backend') == 'hip' and live_env:
            if any(native_env.get(key) != live_env.get(key)
                   for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES')):
                raise ValueError('Live switching requires the same HIP device selection; restart the API to change GPUs')
            current_identity = live_env.get('TINYSTRATA_HIP_RUNTIME_FINGERPRINT')
            next_identity = native_env.get('TINYSTRATA_HIP_RUNTIME_FINGERPRINT')
            if current_identity and next_identity and current_identity != next_identity:
                raise ValueError('Live switching requires the same HIP SDK dependencies; restart the API after updating it')
            current_dll = live_env.get('TINYSTRATA_HIP_RUNTIME_DLL')
            next_dll = native_env.get('TINYSTRATA_HIP_RUNTIME_DLL')
            if current_dll and next_dll and Path(current_dll).resolve() != Path(next_dll).resolve():
                import hashlib
                if hashlib.sha256(Path(current_dll).read_bytes()).digest() != hashlib.sha256(Path(next_dll).read_bytes()).digest():
                    raise ValueError('Live switching requires the same HIP runtime; restart the API after updating it')
        tok = api.model_tokenizer(Path(cfg['tokenizer']))
        template = api.ChatTemplate(Path(cfg['tokenizer']) / 'chat_template.jinja',
                                    clover_vision=want_vision and profile.arch == 'clover_moe')
        effort = api.effort_end_args(cfg, str(exe), tok)
        engine = api.StrataEngine(str(exe), api.engine_args(cfg) + (effort or []),
                                  cwd=cfg.get('cwd'), log=cfg.get('log'), env=native_env, lazy=True)
        engine.hip_adapter = getattr(svc, 'hip_adapter', None)
        engine.silence_s = api.engine_silence_s(cfg)
        vision = None
        try:
            if cfg.get('vision'):
                vision_config = api.vision_config(cfg, native_env)
                vision = api.Vision(vision_config,
                                    log=open(cfg['log'], 'a', encoding='utf-8') if cfg.get('log') else None,
                                    env=api.vision_env(cfg, native_env), lazy=True, model_cfg=cfg,
                                    hip_adapter=engine.hip_adapter)
            fresh = api.Service(engine, tok, template, model_name=api.default_model_name(cfg),
                                vision=vision, sampling_defaults=api.sampling_defaults_from_config(cfg),
                                fit_max_tokens=cfg.get('fit_max_tokens') is True, generation_defaults=cfg)
            fresh.set_aliases(cfg.get('aliases'))
            if cfg.get('slot_save_path'):
                fresh.slot_save_path = api.slot_save_dir(cfg['slot_save_path'], cfg.get('cwd'))
            fresh.effort_end = bool(effort)
            policy = thinking_api.capabilities(fresh.model)
            fresh.config_effort = (thinking_api.normalize_effort(cfg['reasoning_effort'], policy) if policy else
                                   api.clean_shared_defaults({'reasoning_effort': cfg['reasoning_effort']}).get('reasoning_effort')) if cfg.get('reasoning_effort') is not None else None
            for key in ('reasoning_close_retry', 'tool_call_recovery', 'codex_compaction_cache', 'codex_thread_titles'):
                setattr(fresh, key, cfg.get(key) is True)
            fresh.reasoning_budget_tokens = cfg.get('reasoning_budget_tokens', 0)
            fresh.reasoning_budget({})
            fresh.repeat_stop_tokens = cfg.get('repeat_stop_tokens', api.REPEAT_STOP_TOKENS)
            if isinstance(fresh.repeat_stop_tokens, bool) or not isinstance(fresh.repeat_stop_tokens, int) or fresh.repeat_stop_tokens < 0:
                raise ValueError('repeat_stop_tokens must be a nonnegative integer')
            fresh.reasoning_loop_recovery = cfg.get('reasoning_loop_recovery', False)
            if fresh.reasoning_loop_recovery is True:
                fresh.reasoning_loop_recovery = 'recover'
            if fresh.reasoning_loop_recovery not in (False, 'stop', 'recover'):
                raise ValueError('invalid reasoning_loop_recovery')
            mode = cfg.get('anthropic_thinking', 'model')
            if mode not in ('model', 'on_request'):
                raise ValueError('invalid anthropic_thinking')
            fresh.anthropic_think_unasked = mode == 'model'
            fresh.shared_path = str(profile.shared_path)
            try:
                fresh.shared = api.clean_shared_defaults(json.loads(profile.shared_path.read_text(encoding='utf-8')), fresh.model)
            except (OSError, ValueError):
                fresh.shared = {}
            if getattr(svc, 'telemetry', None) is not None:
                engine.gpu_busy = lambda: (svc.telemetry.snapshot()['now'].get('gpu_util') or 0) >= 10
            return ModelBundle(model, cfg, profile.path, fresh)
        except BaseException:
            engine.close()
            if vision is not None:
                vision.shutdown()
            raise

    def _activate(self, bundle, *, require_vision=False):
        self.svc.check_load_policy()
        if bundle.vision is not None:
            self._set_phase('loading_vision')
            try:
                bundle.vision.restart()
            except (RuntimeError, OSError) as error:
                bundle.vision.startup_error = str(error)
                if require_vision and not (getattr(bundle.engine, '_gpu_encoder', None) is not None
                                           and self.api.image_memory_shortage(bundle.engine, str(error))):
                    raise
                print(f'[tinystrata] images are unavailable: {error}; continuing with text only', flush=True)
            else:
                bundle.vision.startup_error = ''
        self._set_phase('loading')
        bundle.engine.restart(tries=1)
        if bundle.fresh.intel_gemma_mtp:
            from serve.intel_gemma_mtp import validate_actual
            validate_actual(bundle.engine.info, bundle.fresh.intel_gemma_mtp_resolved)
        if bundle.vision is not None and not self.api.image_contract_ready(bundle.engine):
            raise ValueError('the selected engine does not support image embeddings')
        if require_vision and not bundle.fresh.vision_available() and not bundle.fresh.vision_paused_reason:
            raise ValueError(bundle.fresh.vision_off_reason())

    def _publish(self, bundle):
        import serve.frontend as frontend
        svc = self.svc
        with svc.status_lock:
            for name in MODEL_FIELDS:
                setattr(svc, name, getattr(bundle.fresh, name))
            if getattr(self, '_intel', False):
                svc.intel_profile = bundle.fresh.intel_profile
            svc.model_available = True
        frontend.ENV_TO_USER = bundle.config.get('env_to_user') is True
        with frontend._TOOL_ORDERS_LOCK:
            frontend._TOOL_ORDERS.clear()
        self.api.responses_api._kept_prompt_tools = (None, None)

    @staticmethod
    def _dispose(engine, vision):
        try:
            engine.close()
        finally:
            if vision is not None:
                vision.shutdown()

    def _restore_profile_config(self, change):
        profile = change.previous_profile
        if change.save_attempted:
            if change.previous_content is None:
                profile.path.unlink(missing_ok=True)
            else:
                temporary = profile.path.with_name(profile.path.name + '.reload-rollback.tmp')
                temporary.write_bytes(change.previous_content)
                os.replace(temporary, profile.path)
        self.profiles.update(profile.id, profile.config)

    def _adjust_placement_bundle(self, bundle, change):
        if change is None or change.geometry is None:
            return bundle
        count = change.public['gpu_experts']
        if bundle.config.get('arch') == qwen4.ARCH:
            info = bundle.engine.info
            if (info.get('expert_cache_max_slots') != (-1 if count is None else count)
                    or count is not None and not 0 <= info.get('expert_slots', -1) <= count):
                raise ValueError('The Qwen4 engine did not apply the requested Expert placement')
            return bundle
        if count in (None, 0, change.geometry['expert_total']):
            return bundle
        # A cold/unloaded API may not yet know whether this device supports
        # VMM. Once READY reports the capability, use fixed slots when safe.
        # The reverse adjustment also covers a driver falling back from VMM.
        cfg, public = self._placement_configuration(change.config, change.choice,
                                                     change.geometry, getattr(bundle.engine, 'info', {}) or {}, mode=change.mode)
        if cfg == bundle.config:
            return bundle
        self._dispose(bundle.engine, bundle.vision)
        change.config, change.public = cfg, public
        with self._lock:
            self._placement_pending = public
        self._set_phase('preparing')
        candidate = self._prepare(bundle.model_id, cfg)
        try:
            self._activate(candidate)
            return candidate
        except BaseException:
            self._dispose(candidate.engine, candidate.vision)
            raise

    def _switch(self, target, placement=None, *, reserve=None, vision=None, context=None):
        import serve.frontend as frontend
        svc = self.svc
        bundle = None
        old_engine, old_vision = svc.engine, svc.vision
        was_loaded, was_available = svc.loaded(), svc.model_available
        old_fields = {name: getattr(svc, name) for name in MODEL_FIELDS}
        old_id, old_downloads = self.active_id, svc.downloads
        old_intel_profile = getattr(svc, 'intel_profile', None)
        old_env_to_user = frontend.ENV_TO_USER
        profile_change = placement or vision or context
        released, published = False, False
        try:
            with svc.fifo:
                try:
                    if placement is not None or context is not None:
                        bundle = self._prepare(target, profile_change.config)
                    elif vision is not None:
                        from serve.model_setup import configure_vision_toggle
                        profile = vision.previous_profile
                        bundle = self._prepare(target, configure_vision_toggle(profile.config, profile.path,
                                                                               enabled=vision.enabled))
                    elif reserve is not None:
                        bundle = self._prepare(target, self.profiles.get(target).config, reserve_gib=reserve.gib)
                        if not bundle.fresh.intel_memory_reserve_supported:
                            raise ValueError('This Intel runtime does not support changing the Windows memory reserve')
                    else:
                        bundle = self._prepare(target)
                    with self._lock:
                        downloads = old_downloads if vision is not None or context is not None else self._downloader(target)
                    keep_images = context is not None and was_loaded and svc.vision_available()
                    self._set_phase('unloading')
                    if target != self.active_id and getattr(svc, 'proofreader', None) is not None:
                        svc.proofreader.unload()
                    released = True  # Even a partial unload must restore the old process.
                    if hasattr(old_engine, 'unload'):
                        old_engine.unload()
                    else:
                        old_engine.close()
                    if old_vision is not None:
                        old_vision.unload()
                    svc.model_available = False
                    if keep_images or (vision is not None and vision.enabled):
                        self._activate(bundle, require_vision=True)
                    elif was_loaded or (reserve is None and vision is None):
                        self._activate(bundle)
                    if context is not None and context.requested != 'auto' and bundle.engine.max_context != context.requested:
                        raise ValueError(f'engine reported {bundle.engine.max_context} context tokens, '
                                         f'expected {context.requested}')
                    if context is not None and self._intel and getattr(bundle.fresh, 'intel_chunk_supported', False):
                        from serve import intel_chunks
                        expected = intel_chunks.requested(context.config)
                        if getattr(bundle.fresh, 'vision_paused_reason', None) == 'low_vram':
                            expected = 1024
                        actual = bundle.engine.info.get('chunk')
                        if actual not in intel_chunks.SIZES or expected not in ('auto', actual):
                            raise ValueError(f'engine reported prompt chunk {actual}, expected {expected}')
                    if (reserve is not None and was_loaded and
                            bundle.engine.info.get('os_headroom_bytes') != reserve.gib * 2 ** 30):
                        raise ValueError('The Intel engine did not apply the requested Windows memory reserve')
                    bundle = self._adjust_placement_bundle(bundle, placement)
                    # Same order as download activation: FIFO, then install_lock.
                    with svc.install_lock, self._lock:
                        self._open()
                        if profile_change is not None:
                            current_content = bundle.path.read_bytes() if bundle.path.is_file() else None
                            if current_content != profile_change.previous_content:
                                raise ValueError('model settings changed during the reload; the newer settings were left unchanged')
                            bundle.config.pop('model_bootstrap', None)
                            profile_change.save_attempted = True
                            self.profiles.update(target, bundle.config, save=True)
                        elif reserve is None and bundle.config.get('model_bootstrap'):
                            bundle.config.pop('model_bootstrap')
                            self.profiles.update(target, bundle.config, save=True)
                        if reserve is not None:
                            reserve.save()
                        self._publish(bundle)
                        self.active_id = target
                        svc.downloads = downloads
                        published = True
                        self._phase = 'finishing'
                    try:
                        self._dispose(old_engine, old_vision)
                    except Exception as ex:
                        print(f'[tinystrata] old model cleanup: {ex}', flush=True)
                except Exception as ex:
                    cleanup_error = None
                    config_error = None
                    if bundle is not None and not published:
                        try:
                            self._dispose(bundle.engine, bundle.vision)
                        except Exception as stop_error:
                            cleanup_error = str(stop_error)
                    # Restore fields even if publication failed part way through.
                    with self._lock, svc.status_lock:
                        for name, value in old_fields.items():
                            setattr(svc, name, value)
                        self.active_id, svc.downloads = old_id, old_downloads
                        if getattr(self, '_intel', False):
                            svc.intel_profile = old_intel_profile
                        frontend.ENV_TO_USER = old_env_to_user
                        if profile_change is not None:
                            try:
                                self._restore_profile_config(profile_change)
                            except Exception as restore_config_error:
                                config_error = f'previous model settings could not be restored: {restore_config_error}'
                        if reserve is not None:
                            try:
                                reserve.restore()
                            except (OSError, ValueError) as restore_config_error:
                                config_error = f'previous Intel memory reserve could not be restored: {restore_config_error}'
                    rollback = not released
                    # The FIFO remains held until restoration completes. Never
                    # reload the old model while a failed candidate still runs.
                    if released and not self._closed and not svc.stopping.is_set() and cleanup_error is None:
                        try:
                            if was_loaded:
                                if old_vision is not None:
                                    try:
                                        old_vision.restart()
                                    except (RuntimeError, OSError) as vision_error:
                                        old_vision.startup_error = str(vision_error)
                                        print(f'[tinystrata] previous image encoder is unavailable: {vision_error}; '
                                              'restoring text only', flush=True)
                                    else:
                                        old_vision.startup_error = ''
                                old_engine.restart(tries=1)
                            svc.model_available = was_available
                            rollback = True
                        except Exception as restore_error:
                            cleanup_error = f'old model restoration failed: {restore_error}'
                            svc.model_available = False
                    if config_error is not None:
                        rollback = False
                        cleanup_error = '; '.join(error for error in (cleanup_error, config_error) if error)
                    with self._lock:
                        self._state, self._phase = 'error', 'error'
                        self._rollback = rollback
                        self._error = str(ex) + (f'; {cleanup_error}' if cleanup_error else '')
                        self._finished = time.time()
                    print(f'[tinystrata] model switch failed: {self._error}', flush=True)
        finally:
            with self._lock:
                self._busy = False
                self._placement_pending = None
                self._reserve_pending = None
                self._vision_pending = None
                self._context_pending = None
                if published:
                    self._state, self._phase = 'ready', 'ready'
                    self._finished = time.time()

    def _downloader(self, model, *, management=None):
        from serve import proofread_model
        from serve.model_download import (FixedGemma4BundleDownloader, FixedModelBundleDownloader, FixedModelDownloader,
                                          FixedQwen4BundleDownloader,
                                          manifest_for_arch, projector_for_arch)
        current = self._downloads.get(model)
        qwen_jobs = (FixedQwen4BundleDownloader, proofread_model.ProofreadDownloader)
        if current is not None and (not isinstance(current, qwen_jobs) or current.running):
            return current
        from serve.model_setup import model_path, prepare_qwen4_artifacts
        profile = self.profiles.get(model)
        cfg = profile.config
        vision_assets = wants_vision_assets(cfg)
        addon = isinstance(current, proofread_model.ProofreadDownloader)
        if addon and (management is None or management['complete']):
            return current
        if management and management['complete'] and management.get('proofread_installed') is False:
            # Existing users add just the missing CPU weights. No Qwen hash
            # pass, re-packing, switch or reload when the language model is ready.
            if current is not None:
                current.close()
            manager = proofread_model.ProofreadDownloader(cfg['download_dir'])
            self._downloads[model] = manager
            return manager
        if current is not None:
            if not addon and current.vision == vision_assets:
                return current
            current.close()
        self._validate_intel_runtime(model)
        artifact = manifest_for_arch(profile.arch, profile.id)
        projector_artifact = projector_for_arch(profile.arch, profile.id)
        existing = model_path(cfg)
        directory = cfg['download_dir']

        def prepared(path, projector=None, assistant=None):
            # Inactive download completion only prepares its profile. The
            # selected model and native processes are changed by start().
            self.prepare_download(model, path, projector, assistant)

        def prepared_qwen4(path, engram, projector=None):
            # The conversion runs without the controller lock. Only publishing
            # its completed profile needs serialization with other model operations.
            prepare_qwen4_artifacts(cfg, profile.path, path, engram, verified=True)
            if projector is not None:
                self.prepare_download(model, path, projector=projector, engram=engram)
            else:
                self.prepare_download(model, path, engram=engram)

        from serve.intel_gemma_mtp import wants_assistant
        if profile.arch == 'qwen4exp':
            from serve.model_setup import qwen4_trunk_ready
            manager = FixedQwen4BundleDownloader(directory, on_ready=prepared_qwen4, vision=vision_assets,
                                                proofread=proofread_model.include_in_download(cfg),
                                                split_trunk=cfg.get('backend') == 'sycl' and not qwen4_trunk_ready(cfg, profile.path),
                                                existing_paths=(existing,) if existing is not None else ())
        elif cfg.get('backend') == 'sycl' and profile.arch == 'gemma4' and wants_assistant(cfg) and vision_assets:
            projector = (cfg.get('vision') or {}).get('mmproj') or cfg.get('vision_mmproj')
            assistant = cfg.get('draft_model')
            manager = FixedGemma4BundleDownloader(directory, on_ready=prepared,
                                                 existing_paths=(existing,) if existing is not None else (),
                                                 projector_paths=(Path(projector),) if projector else (),
                                                 assistant_paths=(Path(assistant),) if assistant else ())
        elif cfg.get('backend') == 'sycl' and profile.arch == 'gemma4' and wants_assistant(cfg):
            from serve.model_download import FIXED_GEMMA4_ASSISTANT
            assistant = cfg.get('draft_model')
            manager = FixedModelBundleDownloader(directory,
                                                 on_ready=lambda target, draft: prepared(target, None, draft),
                                                 existing_paths=(existing,) if existing is not None else (),
                                                 projector_paths=(Path(assistant),) if assistant else (),
                                                 _manifests=(artifact, FIXED_GEMMA4_ASSISTANT))
        elif cfg.get('backend') == 'sycl' and vision_assets and projector_artifact is not None:
            projector = (cfg.get('vision') or {}).get('mmproj') or cfg.get('vision_mmproj')
            manager = FixedModelBundleDownloader(directory, on_ready=prepared,
                                                 existing_paths=(existing,) if existing is not None else (),
                                                 projector_paths=(Path(projector),) if projector else (),
                                                 _manifests=(artifact, projector_artifact))
        elif cfg.get('backend') == 'sycl':
            manager = FixedModelDownloader(directory, on_ready=prepared,
                                           existing_paths=(existing,) if existing is not None else (),
                                           _manifest=artifact)
        elif profile.arch in ('clover_moe', 'inkling2_loop') and vision_assets:
            projector = (cfg.get('vision') or {}).get('mmproj') or cfg.get('vision_mmproj')
            manager = FixedModelBundleDownloader(directory, on_ready=prepared,
                                                 existing_paths=(existing,) if existing is not None else (),
                                                 projector_paths=(Path(projector),) if projector else (),
                                                 _manifests=(artifact, projector_artifact))
        elif profile.arch in ('lfm2moe', 'clover_moe', 'inkling2_loop'):
            manager = FixedModelDownloader(directory, on_ready=prepared,
                                           existing_paths=(existing,) if existing is not None else (),
                                           _manifest=artifact)
        elif profile.arch == 'gemma4':
            projector = (cfg.get('vision') or {}).get('mmproj') or cfg.get('vision_mmproj')
            assistant = cfg.get('draft_model')
            manager = FixedGemma4BundleDownloader(directory, on_ready=prepared,
                                                 existing_paths=(existing,) if existing is not None else (),
                                                 projector_paths=(Path(projector),) if projector else (),
                                                 assistant_paths=(Path(assistant),) if assistant else ())
        else:
            projector = (cfg.get('vision') or {}).get('mmproj') or cfg.get('vision_mmproj')
            manager = FixedModelBundleDownloader(directory, on_ready=prepared,
                                                 existing_paths=(existing,) if existing is not None else (),
                                                 projector_paths=(Path(projector),) if projector else (),
                                                 _manifests=(artifact, projector_artifact))
        self._downloads[model] = manager
        return manager

    def download(self, model=None, *, start=False, cancel=False):
        from serve.model_download import FixedModelDownloader
        with self._lock:
            self._open()
            target = self.profiles.resolve(model) if model is not None else self.active_id
            if self._busy and start:
                raise ModelControlError(409, 'a model switch is running')
            if start:
                self._validate_intel_runtime(target, allow_missing=True)
                # Transfers can share a projector and its .part name. Keep one
                # file job at a time without taking the inference FIFO.
                if any(name != target and self._download_active(name) for name in self._downloads):
                    raise ModelControlError(409, 'another model download is running; wait for it first')
            profile = self.profiles.get(target)
            management = None
            if (self._intel or profile.arch == 'qwen4exp') and not self._download_active(target):
                from serve.model_library import inventory
                management = inventory(profile, ()).management
                if start and not self._intel and management['delete_reason'] == 'unsafe_path':
                    raise ModelControlError(400, 'model files contain an unsafe or unreadable path')
            manager = self._downloader(target, management=management)
            if management and isinstance(manager, FixedModelDownloader) and not manager.running:
                managed = management['source'] == 'managed' and management['delete_reason'] != 'unsafe_path'
                directory = profile.path.parent.resolve() / 'model-files' if managed else None
                manager.configure_managed_repair(directory, incomplete=managed and management['can_download'])
            result = manager.cancel() if cancel else manager.start() if start else manager.status()
            return {**result, 'model_id': target, 'active': target == self.active_id}

    def close(self):
        with self._requests_drained:
            self._closed = True
            self._requests_drained.notify_all()
            managers = list(self._downloads.values())
            worker = self._worker
        # Never join a download while holding the generation FIFO: its active
        # callback may itself be waiting to acquire that FIFO.
        if getattr(self.svc, 'proofreader', None) is not None:
            self.svc.proofreader.unload()
        for manager in managers:
            manager.close()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=10)
