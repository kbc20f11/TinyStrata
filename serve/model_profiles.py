"""Local profiles for TinyStrata's fixed model families.

Model names select these records, never an arbitrary path or download URL.
This module prepares files/configuration only; it never starts a native process.
The model controller owns admission, download jobs and runtime switching.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from serve import config, model_setup, tinyconfig
from serve.model_download import manifest_for_arch, reject_retired_model
from serve.thinking import capabilities
from serve import qwen4_runtime as qwen4


def fresh_profile_defaults(name: str, arch: str) -> dict:
    """Common settings for a fresh profile, before backend and asset setup."""
    args = ["--max-context", "auto", "--kv-type", "auto", "--chunk", "auto"]
    if arch in ("qwen35moe", "gemma4"):
        args += ["--mtp", "3"]
    result = {"arch": arch, "model_name": name, "cwd": str(model_setup.ROOT),
              "args": args, "memory_policy_version": tinyconfig.MEMORY_POLICY_VERSION}
    if arch == qwen4.ARCH:
        result.update(vision_mode="gpu", model_source="managed")
    thinking = capabilities(name)
    if thinking and thinking["mode"] in ("effort", "effort_always"):
        result["reasoning_effort"] = thinking["default"]
    elif thinking:
        result["enable_thinking"] = True
    return result


_MODELS = {
    "qwen3.6-35b-a3b": "qwen35moe",
    "lfm2.5-24b-a2b": "lfm2moe",
    "gemma-4-26b-a4b-it": "gemma4",
    "clover-35b-a3b-preview": "clover_moe",
    "tiel-coder-35b-a3b": "qwen35moe",
    "inkling-2-mini": "inkling2_loop",
    qwen4.MODEL: qwen4.ARCH,
}
_PROFILE_FILES = {
    "qwen3.6-35b-a3b": ("config.json", "config-qwen36.json"),
    "lfm2.5-24b-a2b": ("config-lfm2.json", "config-lfm2-profile.json"),
    "gemma-4-26b-a4b-it": ("config-gemma4.json", "config-gemma4-profile.json"),
    "clover-35b-a3b-preview": ("config-clover.json", "config-clover-profile.json"),
    "tiel-coder-35b-a3b": ("config-tiel-coder.json", "config-tiel-coder-profile.json"),
    "inkling-2-mini": ("config-inkling2.json", "config-inkling2-profile.json"),
    qwen4.MODEL: ("config-qwen4.json", "config-qwen4-profile.json"),
}
from serve.intel_models import MODEL_CONFIGS as _INTEL_PROFILE_FILES, QWEN_ENGINE_MODELS
# TinyStrata engine ceilings, not automatically allocated KV capacities. Clover's
# 256K capacity extends its official 128K limit; general long-context quality is unverified.
_CONTEXT_LIMITS = {"qwen35moe": 262144, "lfm2moe": 131072, "gemma4": 262144, "clover_moe": 262144,
                   "inkling2_loop": 1048576, qwen4.ARCH: qwen4.CONTEXT_LIMIT}
_ALIASES = {
    "qwen36": "qwen3.6-35b-a3b", "qwen3.6": "qwen3.6-35b-a3b",
    "qwen35moe": "qwen3.6-35b-a3b",
    "lfm2": "lfm2.5-24b-a2b", "lfm2.5": "lfm2.5-24b-a2b",
    "lfm2moe": "lfm2.5-24b-a2b",
    "gemma4": "gemma-4-26b-a4b-it", "gemma-4": "gemma-4-26b-a4b-it",
    "gemma4-26b-a4b": "gemma-4-26b-a4b-it", "gemma4-26b-a4b-it": "gemma-4-26b-a4b-it",
    "clover": "clover-35b-a3b-preview", "clover_moe": "clover-35b-a3b-preview",
    "tiel": "tiel-coder-35b-a3b", "tiel-coder": "tiel-coder-35b-a3b",
    "inkling2": "inkling-2-mini", "inkling2_loop": "inkling-2-mini",
    "qwen4": qwen4.MODEL, qwen4.ARCH: qwen4.MODEL,
}


@dataclass(frozen=True)
class ModelProfile:
    id: str
    arch: str
    path: Path
    config: dict

    @property
    def shared_path(self) -> Path:
        return Path(str(self.path.with_suffix("")) + ".shared-settings.json")


class ModelProfiles:
    """Keep model settings separate while sharing the selected GPU/runtime."""

    def __init__(self, config_path: str | Path, cfg: dict):
        cfg, _ = tinyconfig.migrate_image_generation_settings(cfg)
        current_path = Path(config_path).expanduser().resolve()
        self._intel = cfg.get("backend") == "sycl"
        self._generic_intel = self._intel and cfg.get("intel_profile", "generic") == "generic"
        if self._intel:
            from serve.intel_backend import validate_config
            validate_config(cfg, allow_uninstalled=True)
            # Keep the class-level alias resolver for existing CUDA/HIP callers,
            # but reject unsupported Intel jobs before the controller starts one.
            self.resolve = self._resolve_intel
        current_arch = cfg.get("arch", "qwen35moe")
        reject_retired_model(current_arch, cfg.get("model_name"))
        if current_arch not in _MODELS.values():
            raise ValueError(f"Unsupported model profile architecture: {current_arch}")
        self.current_id = self._configured_model(cfg)
        if current_arch == "inkling2_loop" and self._intel:
            raise ValueError("Inkling 2 Mini is unavailable in the shared Intel API catalog")
        # The initial runtime belongs to this model/group for the API lifetime.
        # current_id changes after a switch and must not reassign that ownership.
        self._runtime_model = self.current_id
        parent = current_path.parent
        self._managed_work = (parent.parent.parent if parent.name.lower() == ".tinystrata"
                              and parent.parent.name.lower() == "runtime" else None)
        hardware_keys = (("gpu", "backend", "lib_dirs", "exe") if self._intel else
                         ("gpu", "hip_ordinal", "backend", "lib_dirs"))
        self._hardware = {key: deepcopy(cfg[key]) for key in hardware_keys if key in cfg}
        if self._intel:
            from serve.intel_backend import engine_args
            native_args = engine_args(cfg, allow_uninstalled=True)
            self._hardware["gpu"] = int(native_args[native_args.index("--device") + 1])
            self._hardware.setdefault("lib_dirs", [])
        self._engine = model_setup.resolve_executable(cfg)
        qwen4_exe = self._engine
        if not self._intel and current_arch != qwen4.ARCH and self._engine is not None:
            qwen4_exe = self._engine.with_name("tinystrata-qwen4" + self._engine.suffix)
        if current_arch == qwen4.ARCH:
            qwen4.validate_runtime(cfg, qwen4_exe)
            qwen4_available = True
        elif not self._intel:
            qwen4_available = qwen4.runtime_available(cfg, qwen4_exe)
        else:
            qwen4_available = False
        if self._intel and self._engine is not None:
            self._hardware["exe"] = str(self._engine)
        self._profiles = {self.current_id: ModelProfile(self.current_id, current_arch, current_path, deepcopy(cfg))}
        for name, arch in _MODELS.items():
            if name == self.current_id or self._intel and name not in _INTEL_PROFILE_FILES:
                continue
            path = (current_path.parent / _INTEL_PROFILE_FILES[name] if self._intel else
                    self._profile_path(current_path.parent, arch, current_path, name))
            if arch == qwen4.ARCH and not qwen4_available:
                if not self._intel or self._generic_intel or not path.is_file():
                    continue
                try:
                    loaded = {**config.load(path), "gpu": self._hardware["gpu"]}
                    self._check_arch(path, loaded, arch, name)
                    if loaded.get("backend") != "sycl":
                        continue
                    validate_config(loaded, allow_uninstalled=True)
                    if not qwen4.runtime_available(loaded, model_setup.resolve_executable(loaded)):
                        continue
                except (OSError, ValueError):
                    continue
            else:
                loaded = config.load(path) if path.is_file() else self._defaults(name, arch)
            if path == current_path:
                raise ValueError("Intel models require separate configuration files")
            self._check_arch(path, loaded, arch, name)
            self._profiles[name] = ModelProfile(name, arch, path, loaded)
        # Both configured download directories and model folders can contain
        # the other pinned artifact. Look only for its exact fixed filename.
        directories = []
        for profile in self._profiles.values():
            existing = model_setup.model_path(profile.config)
            if existing is not None:
                directories.append(existing.parent)
            if profile.config.get("download_dir"):
                directory = Path(profile.config["download_dir"]).expanduser()
                if not directory.is_absolute():
                    directory = Path(profile.config.get("cwd") or model_setup.ROOT) / directory
                directories.append(directory)
            directories.append(profile.path.parent / "model-files")
        self._directories = tuple(dict.fromkeys(path.resolve() for path in directories))
        for name, profile in tuple(self._profiles.items()):
            prepared = self._settings(profile.config, profile)
            self._profiles[name] = ModelProfile(name, profile.arch, profile.path, prepared)

    @staticmethod
    def resolve(name: str) -> str:
        reject_retired_model(model_name=name)
        if not isinstance(name, str):
            raise ValueError("model must be one of TinyStrata's supported model names")
        key = name.strip().lower()
        if key in _MODELS:
            return key
        if key in _ALIASES:
            return _ALIASES[key]
        raise ValueError(f"Unknown TinyStrata model: {name!r}")

    @staticmethod
    def _resolve_intel(name: str) -> str:
        selected = ModelProfiles.resolve(name)
        if selected not in _INTEL_PROFILE_FILES:
            raise ValueError("Intel requires a pinned model")
        return selected

    @classmethod
    def _configured_model(cls, cfg: dict) -> str:
        """Model identity is independent of its shared native architecture.

        Old configs, including custom API names, retain the original family
        default. A recognized explicit model name must agree with its engine.
        """
        arch = cfg.get("arch", "qwen35moe")
        reject_retired_model(arch, cfg.get("model_name"))
        try:
            selected = cls.resolve(cfg.get("model_name"))
        except ValueError:
            selected = next((name for name, family in _MODELS.items() if family == arch), None)
        if selected is None or _MODELS[selected] != arch:
            raise ValueError("The configured model name belongs to another model architecture")
        return selected

    @classmethod
    def _check_arch(cls, path: Path, cfg: dict, arch: str, model: str | None = None) -> None:
        if cfg.get("arch", "qwen35moe") != arch:
            raise ValueError(f"Model profile {path.name} belongs to another model family")
        if model is not None and cls._configured_model(cfg) != model:
            raise ValueError(f"Model profile {path.name} belongs to another model")

    @staticmethod
    def _profile_path(parent: Path, arch: str, current: Path, model: str | None = None) -> Path:
        selected = model or next(name for name, family in _MODELS.items() if family == arch)
        names = _PROFILE_FILES[selected]
        for filename in names:
            path = parent / filename
            if path == current:
                continue
            if not path.exists():
                return path
            if path.is_file():
                loaded = config.load(path)
                if loaded.get("arch", "qwen35moe") != arch:
                    continue
                try:
                    actual = ModelProfiles._configured_model(loaded)
                except ValueError:
                    continue
                if actual == selected:
                    return path
        raise ValueError(f"No separate configuration path is available for {selected}")

    def _defaults(self, name: str, arch: str) -> dict:
        result = {**fresh_profile_defaults(name, arch), **deepcopy(self._hardware)}
        if self._intel:
            from serve.intel_backend import configure_backend, MODEL_PROFILES, TARGET_ONLY_MODELS
            args = result["args"]
            if (self._generic_intel or name in TARGET_ONLY_MODELS) and "--mtp" in args:
                args[args.index("--mtp") + 1] = "0"
            if name == "gemma-4-26b-a4b-it":
                from serve.intel_gemma_mtp import POLICY
                result[POLICY] = {"version": 1, "mode": "auto"}
            result.update(intel_profile="generic" if self._generic_intel else MODEL_PROFILES[name],
                          vision_mode="no",
                          sampling=tinyconfig.migrate_generation_settings(result)[0]["sampling"])
            share = name == self._runtime_model or {name, self._runtime_model} <= QWEN_ENGINE_MODELS
            if self._engine is not None and share:
                result["exe"] = str(self._engine)
            elif not share:
                result.pop("exe", None)
                result.pop("lib_dirs", None)
            return configure_backend(result)
        result = tinyconfig.clover_vision_defaults(tinyconfig.clover_decode_defaults(result))
        if self._engine is not None:
            filename = model_setup.NATIVE_ENGINE_NAMES.get(arch, "tinystrata")
            sibling = self._engine.with_name(filename + self._engine.suffix)
            if sibling.is_file():
                result["exe"] = str(sibling)
        return result

    def _managed_executable(self, value, cfg: dict, filenames: tuple[str, ...]) -> bool:
        """Recognize installer-owned paths, without adopting custom binaries."""
        if self._managed_work is None or not isinstance(value, (str, Path)) or not value:
            return False
        path = Path(value).expanduser()
        if path.name.lower() not in filenames:
            return False
        if not path.is_absolute():
            path = Path(cfg.get("cwd") or model_setup.ROOT) / path
        try:
            relative = path.resolve().relative_to(self._managed_work)
        except (OSError, ValueError):
            return False
        parts = tuple(part.lower() for part in relative.parts)
        if len(parts) >= 2 and parts[0] == "native":
            return True
        return (parts[0] in ("build", "build-hip", "build-cuda", "build-cuda-132") and
                (len(parts) == 2 or len(parts) == 3 and parts[1] == "release"))

    def _settings(self, cfg: dict, profile: ModelProfile) -> dict:
        cfg, _ = tinyconfig.migrate_image_generation_settings(cfg)
        if self._intel:
            from serve.intel_backend import configure_backend, validate_config
            if cfg.get("backend") != "sycl":
                raise ValueError("The Intel profile must keep the sycl backend; use a separate CUDA/HIP config")
            validate_config(cfg, allow_uninstalled=True)
            self._check_arch(profile.path, cfg, profile.arch, profile.id)
            source = deepcopy(cfg)
            shared_runtime = profile.id == self._runtime_model or {profile.id, self._runtime_model} <= QWEN_ENGINE_MODELS
            source.update({key: deepcopy(value) for key, value in self._hardware.items()
                           if shared_runtime or key not in ("exe", "lib_dirs")})
            source["model_name"] = profile.id
            if self._generic_intel:
                source["intel_profile"] = "generic"
            result = configure_backend(source)
            if "--model" not in result.get("args", []):
                result = model_setup.configure_download(result, profile.path)
            existing = model_setup.model_path(result)
            if existing is None or not existing.is_file():
                artifact = manifest_for_arch(profile.arch, profile.id)
                found = next((directory / artifact.filename for directory in self._directories
                              if (directory / artifact.filename).is_file()), None)
                if found is not None:
                    result["args"][result["args"].index("--model") + 1] = str(found)
            return result
        from serve.backend import configure_backend
        self._check_arch(profile.path, cfg, profile.arch, profile.id)
        source = deepcopy(cfg)
        # All profiles in one API process share the same device/runtime. A saved
        # CUDA profile must not switch an AMD installation back to CUDA.
        backend_changed = (self._hardware.get("backend") is not None and
                           source.get("backend", "cuda") != self._hardware["backend"])
        filename = model_setup.NATIVE_ENGINE_NAMES.get(profile.arch, "tinystrata")
        sibling = self._engine.with_name(filename + self._engine.suffix) if self._engine is not None else None
        standard = ("tinystrata.exe", "tinystrata-lfm2.exe", "tinystrata-gemma4.exe", "tinystrata-inkling2.exe",
                    "tinystrata-qwen4.exe")
        managed_alignment = (sibling is not None and sibling.is_file() and
                             self._managed_executable(self._engine, cfg, standard) and
                             (not source.get("exe") or self._managed_executable(source["exe"], source, standard)))
        # Normalize KV while the profile still names its original backend.
        # Overwriting it first would mistake a CUDA FP8 setting for a deliberate
        # HIP choice and bypass the migration's engine auto policy.
        source = configure_backend(source, self._hardware.get("backend"))
        if self._hardware.get("backend") == "hip" or backend_changed or managed_alignment:
            for key in ("gpu", "hip_ordinal", "backend", "lib_dirs"):
                source.pop(key, None)
            source.update(deepcopy(self._hardware))
        if backend_changed:
            source.pop("exe", None)
            source.pop("vision_exe", None)
            source.pop("vision", None)
        if sibling is not None and sibling.is_file() and (backend_changed or managed_alignment):
            # A successful update's current generation supplies every managed
            # family, including inactive CUDA profiles. Reading the catalog
            # changes no saved files; explicit custom executables stay pinned.
            source["exe"] = str(sibling)
            vision = sibling.with_name("tinystrata-vision" + sibling.suffix)
            previous = source.get("vision") or {}
            configured_vision = source.get("vision_exe") or previous.get("exe")
            if vision.is_file() and (not configured_vision or self._managed_executable(
                    configured_vision, source, ("tinystrata-vision.exe",))):
                source["vision_exe"] = str(vision)
                if previous and (not previous.get("exe") or self._managed_executable(
                        previous["exe"], source, ("tinystrata-vision.exe",))):
                    source["vision"] = {**previous, "exe": str(vision)}
        source.setdefault("arch", profile.arch)
        source.setdefault("model_name", profile.id)
        # Normalize supported aliases while retaining historical custom API names.
        try:
            self.resolve(source["model_name"])
        except ValueError:
            pass
        else:
            source["model_name"] = profile.id
        # Resolve verified managed artifacts before searching existing files.
        source = model_setup.migrate_managed_model(source, profile.path)
        result, _ = tinyconfig.migrate_settings(source)
        selected = model_setup.model_path(result)
        artifact = manifest_for_arch(profile.arch, profile.id)
        managed = profile.path.parent / "model-files" / artifact.filename
        local_model = (profile.arch in ("clover_moe", "inkling2_loop") and selected is not None and
                       (result.get("model_source") == "local" or
                        (result.get("model_source") != "managed" and selected != managed.resolve())))
        # Retain an explicitly configured download directory as a lookup source
        # before configure_download normalizes the managed destination.
        candidates = [model_setup.model_path(result)]
        if result.get("download_dir"):
            directory = Path(result["download_dir"]).expanduser()
            if not directory.is_absolute():
                directory = Path(result.get("cwd") or model_setup.ROOT) / directory
            candidates.append(directory / artifact.filename)
        result = model_setup.shared_library_dirs(model_setup.configure_download(result, profile.path))
        candidates += [model_setup.model_path(result)]
        candidates += [directory / artifact.filename for directory in self._directories]
        if local_model:
            # A missing custom model must not silently become the fixed model.
            candidates = [selected]
        elif profile.arch == qwen4.ARCH and result.get("model_source") == "managed":
            # Its verified Engram, Vision and prepared packs belong to this
            # profile's model directory. Do not borrow another bundle's trunk.
            candidates = [managed]
        existing = next((path for path in candidates if path is not None and path.is_file()), None)
        if existing is not None:
            index = result["args"].index("--model") + 1
            result["args"][index] = str(existing.resolve())
        else:
            result["model_bootstrap"] = True
        if profile.arch == "clover_moe" and result.get("vision_mode") != "no" and not result.get("vision_mmproj"):
            from serve.model_download import FIXED_MMPROJ
            folders = ((existing.parent,) if existing is not None else ()) + self._directories
            found = next((folder / FIXED_MMPROJ.filename for folder in folders if (folder / FIXED_MMPROJ.filename).is_file()), None)
            if found is not None:
                result["vision_mmproj"] = str(found)
        if profile.arch == "gemma4":
            from serve.model_download import FIXED_GEMMA4_ASSISTANT, FIXED_GEMMA4_MMPROJ
            for field, artifact in (("draft_model", FIXED_GEMMA4_ASSISTANT), ("vision_mmproj", FIXED_GEMMA4_MMPROJ)):
                if not result.get(field):
                    folders = ((existing.parent,) if existing is not None else ()) + self._directories
                    found = next((folder / artifact.filename for folder in folders if (folder / artifact.filename).is_file()), None)
                    if found is not None:
                        result[field] = str(found)
        return result

    def get(self, name: str) -> ModelProfile:
        selected = self.resolve(name)
        if selected not in self._profiles:
            raise ValueError(f"{selected} is unavailable on the selected backend")
        return self._profiles[selected]

    def context_info(self, name: str) -> dict:
        """Configured context and model ceiling; allocation requires native READY."""
        profile = self.get(name)
        if self._intel:
            from serve.intel_backend import context_limit, context_tokens
            context_tokens(profile.config)
            requested = config.value_of(profile.config, "max_context")
            return {"allocated_tokens": None, "model_limit": context_limit(profile.config),
                    "requested": "auto" if requested in (None, "auto", 0) else int(requested)}
        limit = _CONTEXT_LIMITS[profile.arch]
        requested = config.value_of(profile.config, "max_context")
        if requested in (None, "auto", 0):
            requested = "auto"
        else:
            requested = config.check("max_context", requested, profile.config)
            if requested > limit:
                raise ValueError(f"{profile.id} supports at most {limit} context tokens")
        return {"allocated_tokens": None, "model_limit": limit, "requested": requested}

    def list(self) -> list[dict]:
        """Cheap availability metadata; no checksums, GGUF reads or processes."""
        from serve.intel_capabilities import configured_images
        entries = []
        for profile in self._profiles.values():
            model = model_setup.model_path(profile.config)
            exe = model_setup.resolve_executable(profile.config)
            installed = model_setup.installed_model_path(profile.config, profile.path) is not None
            vision = (profile.arch in ("qwen35moe", "gemma4", "clover_moe", "inkling2_loop") and
                      profile.config.get("vision_mode", "gpu") != "no" and
                      (not self._intel or configured_images(profile.config)))
            if profile.arch == qwen4.ARCH and profile.config.get("vision_mode", "no") != "no":
                vision = (installed and model_setup.qwen4_projector_ready(profile.config, profile.path) and
                          (not self._intel or configured_images(profile.config)))
            entries.append({"id": profile.id, "arch": profile.arch, "installed": installed,
                            "path": str(model) if model is not None else None,
                            "executable": str(exe) if exe is not None else None,
                            "config_path": str(profile.path), "shared_settings_path": str(profile.shared_path),
                            "context": self.context_info(profile.id), "vision": vision})
        return entries

    def update(self, name: str, cfg: dict, *, save: bool = False) -> ModelProfile:
        """Update the controller's profile cache; optionally persist that profile."""
        current = self.get(name)
        self._check_arch(current.path, cfg, current.arch, current.id)
        if self._intel:
            cfg = self._settings(cfg, current)
        profile = ModelProfile(current.id, current.arch, current.path, deepcopy(cfg))
        if save:
            model_setup.save_settings(profile.path, profile.config)
        self._profiles[profile.id] = profile
        return profile

    def prepare(self, name: str, model_path: str | Path | None = None, *,
                projector: str | Path | None = None, projector_verified: bool = False,
                assistant: str | Path | None = None, assistant_verified: bool = False,
                engram: str | Path | None = None, engram_verified: bool = False) -> dict:
        """Prepare and save only the chosen profile; no native process is started.

        Missing executables remain a downloadable/prepared bootstrap profile.
        The controller must verify native/Vision readiness before unloading the
        old model. A supplied model_path is used by a verified download callback.
        """
        profile = self.get(name)
        if self._intel:
            from serve.intel_models import VISION_MODELS
            from serve.intel_models import GEMMA_MODEL
            if (assistant is not None and profile.id != GEMMA_MODEL) or (projector is not None and profile.id not in VISION_MODELS):
                raise ValueError("This Intel model does not support the requested projector or assistant")
        saved = config.load(profile.path) if profile.path.is_file() else profile.config
        cfg = self._settings(saved, profile)
        if model_path is not None:
            model = Path(model_path).expanduser().resolve()
        else:
            model = model_setup.installed_model_path(cfg, profile.path) if self._intel else model_setup.model_path(cfg)
        if model is None or not model.is_file():
            raise ValueError(f"{profile.id} is not installed; download it before switching")
        if model_path is not None:
            if self._intel and "--model" not in cfg["args"]:
                cfg["args"] += ["--model", str(model)]
            else:
                cfg["args"][cfg["args"].index("--model") + 1] = str(model)
        tinyconfig.validate(cfg, allow_uninstalled=True)
        if self._intel:
            model_setup.validate_intel_executable(cfg)
        extra = {"assistant": Path(assistant) if assistant is not None else None,
                 "assistant_verified": assistant_verified} if profile.arch == "gemma4" else {}
        if profile.arch == qwen4.ARCH:
            extra.update(engram=Path(engram) if engram is not None else None, engram_verified=engram_verified,
                         refresh_qwen4_mtp=True)
        prepared = model_setup.prepare_installed_model(cfg, profile.path, model,
                    projector=Path(projector) if projector is not None else None,
                    projector_verified=projector_verified, **extra)
        tinyconfig.validate(prepared, allow_uninstalled=True)
        tinyconfig.check_files(prepared, allow_uninstalled=True)
        self.update(profile.id, prepared)
        return deepcopy(prepared)
