"""Environment-backed settings for the local Florence-2 runner."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CAPABILITY_NAME = "florence-2"
DEFAULT_MODEL_NAME = "florence-2-large"
DEFAULT_HF_MODEL_ID = "microsoft/Florence-2-large"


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
    capability_name: str = os.getenv("CAPABILITY_NAME", DEFAULT_CAPABILITY_NAME)
    metrics_enabled: bool = _bool_env("METRICS_ENABLED", False)
    max_queue_size: int = _int_env("MAX_QUEUE_SIZE", 1)
    max_image_mb: int = _int_env("MAX_IMAGE_MB", 20)
    request_timeout_seconds: int = _int_env("REQUEST_TIMEOUT_SECONDS", 20)
    model_cache_dir: Path = Path(os.getenv("MODEL_CACHE_DIR", "/models"))
    work_dir: Path = Path(os.getenv("WORK_DIR", "/tmp/florence-2-runner"))
    default_model: str = os.getenv("DEFAULT_MODEL", DEFAULT_MODEL_NAME)
    default_hf_model: str = os.getenv("DEFAULT_HF_MODEL", DEFAULT_HF_MODEL_ID)
    default_prompt: str = os.getenv("DEFAULT_PROMPT", "<CAPTION>")
    default_max_new_tokens: int = _int_env("DEFAULT_MAX_NEW_TOKENS", 512)
    trust_remote_code: bool = _bool_env("TRUST_REMOTE_CODE", True)


def configure_cache_environment(settings: RunnerSettings) -> None:
    cache_dir = str(settings.model_cache_dir)
    huggingface_dir = settings.model_cache_dir / "huggingface"
    os.environ.setdefault("HF_HOME", str(huggingface_dir))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(huggingface_dir / "transformers"))
    os.environ.setdefault("TORCH_HOME", str(settings.model_cache_dir / "torch"))
