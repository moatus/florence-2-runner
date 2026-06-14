"""Runtime settings for the local Florence-2 runner."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_CAPABILITY_NAME = "florence-2"
DEFAULT_MODEL_NAME = "florence-2-large"
DEFAULT_HF_MODEL_ID = "microsoft/Florence-2-large"
DEFAULT_PROMPT = "<CAPTION>"
DEFAULT_MAX_NEW_TOKENS = 512
TRUST_REMOTE_CODE = True


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


@dataclass(frozen=True)
class RunnerSettings:
    runner_port: int = _int_env("RUNNER_PORT", 8080)
    device: str = os.getenv("DEVICE", "cuda")
    capability_name: str = field(default=DEFAULT_CAPABILITY_NAME, init=False)
    metrics_enabled: bool = _bool_env("METRICS_ENABLED", False)
    max_queue_size: int = _int_env("MAX_QUEUE_SIZE", 1)
    max_image_mb: int = _int_env("MAX_IMAGE_MB", 20)
    request_timeout_seconds: int = _int_env("REQUEST_TIMEOUT_SECONDS", 20)
    model_cache_dir: Path = Path(os.getenv("MODEL_CACHE_DIR", "/models"))
    work_dir: Path = Path(os.getenv("WORK_DIR", "/tmp/florence-2-runner"))
    default_model: str = field(default=DEFAULT_MODEL_NAME, init=False)
    default_hf_model: str = field(default=DEFAULT_HF_MODEL_ID, init=False)
    default_prompt: str = field(default=DEFAULT_PROMPT, init=False)
    default_max_new_tokens: int = field(default=DEFAULT_MAX_NEW_TOKENS, init=False)
    trust_remote_code: bool = field(default=TRUST_REMOTE_CODE, init=False)
    preload_model_on_startup: bool = _bool_env("PRELOAD_MODEL_ON_STARTUP", True)


def configure_cache_environment(settings: RunnerSettings) -> None:
    cache_dir = str(settings.model_cache_dir)
    huggingface_dir = settings.model_cache_dir / "huggingface"
    os.environ.setdefault("HF_HOME", str(huggingface_dir))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(huggingface_dir / "transformers"))
    os.environ.setdefault("TORCH_HOME", str(settings.model_cache_dir / "torch"))
