"""Evaluation settings, backend defaults and per-run overrides."""

from __future__ import annotations

import json
import os
from argparse import Namespace
from copy import deepcopy
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

TASKS = ("vqa", "closed", "open")
STAGES = (
    "Visual Perception",
    "Clinical Interpretation",
    "Disease Diagnosis",
    "Clinical Management",
)


@dataclass
class RunConfig:
    """Options shared by the CLI and Python API. None leaves a backend option automatic."""

    task: str
    model: str
    data: str
    backend: str = "auto"
    family: str | None = None
    image_root: str | None = None

    # Generation and sample selection
    max_tokens: int = 1024
    temperature: float = 0.0
    seed: int = 0
    start_index: int = 0
    max_samples: int | None = None

    # Local inference
    tensor_parallel_size: int | None = None
    gpu_memory_utilization: float = 0.8
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    enforce_eager: bool | None = None
    trust_remote_code: bool | None = None
    device: str = "auto"
    dtype: str = "auto"
    fix_mistral_regex: bool = True

    # API connections
    api_base: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = 120.0
    retries: int = 5
    retry_backoff: float = 2.0

    # Error handling
    continue_on_error: bool = False
    invalid_samples: str = "error"

    # Extra keyword arguments for the selected backend
    engine_options: dict[str, Any] = field(default_factory=dict)
    sampling_options: dict[str, Any] = field(default_factory=dict)
    processor_options: dict[str, Any] = field(default_factory=dict)
    model_options: dict[str, Any] = field(default_factory=dict)
    request_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {self.task!r}")
        if not self.model or not self.data:
            raise ValueError("model and data are required")
        if self.invalid_samples not in {"error", "record"}:
            raise ValueError("invalid_samples must be error or record")
        for key in ("max_tokens", "retries"):
            if not isinstance(getattr(self, key), int) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("start_index", "max_samples"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ValueError(f"{key} must be a nonnegative integer")
        if self.temperature < 0 or not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("Invalid temperature or gpu_memory_utilization")
        if self.timeout <= 0 or self.retry_backoff < 0:
            raise ValueError("timeout must be positive; retry_backoff must be nonnegative")
        if self.dtype not in {"auto", "bfloat16", "float16", "float32"}:
            raise ValueError("dtype must be auto, bfloat16, float16 or float32")
        for key in ("tensor_parallel_size", "max_model_len", "max_num_seqs"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, int) or value <= 0):
                raise ValueError(f"{key} must be a positive integer")
        for key in (
            "engine_options",
            "sampling_options",
            "processor_options",
            "model_options",
            "request_options",
        ):
            if not isinstance(getattr(self, key), dict):
                raise ValueError(f"{key} must be a JSON object")
        # Credentials must come from the environment, never from saved run files.
        for options in (self.engine_options, self.model_options, self.request_options):
            if any(
                k in options
                for k in ("api_key", "token", "access_token", "headers", "extra_headers")
            ):
                raise ValueError("Put credentials in environment variables, not configuration")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_QWEN_DEFAULTS = {"max_num_seqs": 5, "trust_remote_code": True}
VLLM_FAMILY_DEFAULTS = {
    "qwen": _QWEN_DEFAULTS.copy(),
    "qwen-vl-chat": {
        "max_model_len": 1024,
        "max_num_seqs": 2,
        "trust_remote_code": True,
        "hf_overrides": {"architectures": ["QwenVLForConditionalGeneration"]},
    },
    "ovis2.5": {"max_model_len": 8192, "max_num_seqs": 2, "trust_remote_code": True},
    "med-r1": _QWEN_DEFAULTS.copy(),
    "internvl": {"trust_remote_code": True, "mm_processor_kwargs": {"max_dynamic_patch": 4}},
    "llava": {"max_num_seqs": 16},
    "phi3": {"max_model_len": 16384, "max_num_seqs": 2, "trust_remote_code": True},
    "phi4": {"max_num_seqs": 2, "trust_remote_code": True},
    "idefics3": {
        "max_model_len": 8192,
        "max_num_seqs": 16,
        "enforce_eager": True,
        "mm_processor_kwargs": {"size": {"longest_edge": 728}},
    },
    "mistral": {
        "max_model_len": 8192,
        "max_num_seqs": 2,
        "tensor_parallel_size": 2,
        "tokenizer_mode": "mistral",
        "config_format": "mistral",
        "load_format": "mistral",
        "mm_processor_cache_gb": 4,
    },
    "glm": {"max_model_len": 45082, "max_num_seqs": 2, "enforce_eager": True},
    "r4b": {"max_num_seqs": 16, "trust_remote_code": True},
    "lingshu": {**_QWEN_DEFAULTS, "enforce_eager": True},
}
VLLM_FAMILIES = tuple(VLLM_FAMILY_DEFAULTS)

CHIRON_MODEL_DEFAULTS = {
    "input_size": 448,
    "max_patches": 12,
    "oom_retry_patches": 8,
    "use_flash_attn": True,
}


def load_config(args: Namespace) -> RunConfig:
    """Merge project defaults, an optional experiment file, and explicit CLI values."""
    values = {}
    if args.config:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object")
        base_dir = args.config.resolve().parent
        path_fields = ["data", "image_root"]
        model = values.get("model")
        if isinstance(model, str) and model.startswith(("./", "../", "~/")):
            path_fields.append("model")
        for key in path_fields:
            if values.get(key):
                values[key] = str(base_dir / Path(values[key]).expanduser())
    config_fields = fields(RunConfig)
    field_names = {item.name for item in config_fields}
    for key in field_names:
        value = getattr(args, key, None)
        if value is not None:
            values[key] = value
    required = {
        item.name
        for item in config_fields
        if item.default is MISSING and item.default_factory is MISSING
    }
    missing = required - values.keys()
    if missing:
        raise ValueError("Required configuration: " + ", ".join(sorted(missing)))
    unknown = values.keys() - field_names
    if unknown:
        raise ValueError("Unknown configuration fields: " + ", ".join(sorted(unknown)))
    return RunConfig(**values)


def resolve_api_config(config: RunConfig) -> RunConfig:
    """Resolve endpoint and credential environment names for API clients and run metadata."""
    if config.backend == "openai":
        base = (
            config.api_base
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("OPENAI_API_BASE_URL")
            or "https://api.openai.com/v1"
        )
        return replace(config, api_base=base)
    if config.backend == "zhipu":
        base = (
            config.api_base or os.getenv("ZAI_BASE_URL") or "https://open.bigmodel.cn/api/paas/v4"
        )
        key_env = "ZHIPU_API_KEY" if config.api_key_env == "OPENAI_API_KEY" else config.api_key_env
        return replace(config, api_base=base, api_key_env=key_env)
    return config


def build_engine_options(config: RunConfig, max_images: int) -> dict:
    family = config.family
    options = {
        "model": config.model,
        "limit_mm_per_prompt": {"image": max_images},
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "seed": config.seed,
        "dtype": config.dtype,
        "max_model_len": 32768,
        "tensor_parallel_size": 1,
        "trust_remote_code": False,
    }
    if family == "llava" and "1.5" in config.model:
        options["max_model_len"] = 4096
    if family == "phi3" and max_images:
        options["mm_processor_kwargs"] = {"num_crops": 4}
    elif family == "phi4" and max_images:
        options.update(enable_lora=True, max_lora_rank=320, mm_processor_kwargs={"dynamic_hd": 4})
    options.update(deepcopy(VLLM_FAMILY_DEFAULTS[family]))
    for name in (
        "tensor_parallel_size",
        "max_model_len",
        "max_num_seqs",
        "enforce_eager",
        "trust_remote_code",
    ):
        value = getattr(config, name)
        if value is not None:
            options[name] = value
    forbidden = {"model", "tokenizer", "seed", "limit_mm_per_prompt"} & config.engine_options.keys()
    if forbidden:
        raise ValueError(f"engine_options cannot override {sorted(forbidden)}")
    options.update(config.engine_options)
    return options


def vllm_sampling_options(config: RunConfig, **prompt_options) -> dict:
    options = {
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "stop": ["</answer>", "<|end_of_box|>"],
        "include_stop_str_in_output": True,
    }
    if config.family == "glm" and config.task == "open":
        options.update(
            repetition_penalty=1.12,
            frequency_penalty=0.2,
            bad_words=["<think>", "<analysis>", "Got it", "Wait"],
        )
    return {**options, **prompt_options, **config.sampling_options}


def device_and_dtype(config: RunConfig):
    import torch

    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        return device, torch.float32
    dtype = torch.bfloat16 if config.dtype == "auto" else getattr(torch, config.dtype)
    return device, dtype


def transformers_generation_options(config: RunConfig, **model_defaults) -> dict:
    options = {
        "max_new_tokens": config.max_tokens,
        "do_sample": config.temperature > 0,
        **model_defaults,
    }
    if config.temperature > 0:
        options["temperature"] = config.temperature
    return {**options, **config.sampling_options}
