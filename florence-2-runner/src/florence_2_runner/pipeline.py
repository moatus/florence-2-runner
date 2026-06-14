"""Florence-2 image analysis pipeline wrapper."""

from __future__ import annotations

import base64
import binascii
import io
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

from .schemas import FlorenceAnalysisRequest, ImageReference
from .settings import RunnerSettings, configure_cache_environment


DATA_URL_PATTERN = re.compile(r"^data:(?P<mime>[-\w.+/]+)?;base64,(?P<data>.+)$", re.DOTALL)


class RunnerInputError(ValueError):
    status_code = 400
    error_type = "invalid_request_error"


class UnsupportedParameterError(RunnerInputError):
    status_code = 422


class CudaOutOfMemoryError(RuntimeError):
    status_code = 507
    error_type = "cuda_out_of_memory"


@dataclass
class LoadedFlorenceModel:
    model_id: str
    hf_model_id: str
    device: str
    torch_dtype: Any
    torch: Any
    model: Any
    processor: Any


_loaded_model: Optional[LoadedFlorenceModel] = None


def assert_runtime_ready(settings: RunnerSettings) -> Dict[str, Any]:
    """Fail fast for unsupported CUDA startup and return health device facts."""
    configure_cache_environment(settings)
    settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
    settings.work_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch
    except ImportError as error:
        if settings.device == "cuda":
            raise RuntimeError("CUDA requested but PyTorch is not installed") from error
        return {"cuda_available": False, "torch_version": None}

    cuda_available = bool(torch.cuda.is_available())
    if settings.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA requested but not available inside container")
    return {
        "cuda_available": cuda_available,
        "torch_version": getattr(torch, "__version__", None),
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def preload_florence_model(settings: RunnerSettings) -> Dict[str, Any]:
    """Download and load the configured default model before serving traffic."""
    bundle = _ensure_model(settings.default_model, settings)
    return {
        "model_loaded": True,
        "model": bundle.model_id,
        "hf_model": bundle.hf_model_id,
        "device": bundle.device,
    }


def loaded_model_facts() -> Dict[str, Any]:
    if _loaded_model is None:
        return {"model_loaded": False}
    return {
        "model_loaded": True,
        "model": _loaded_model.model_id,
        "hf_model": _loaded_model.hf_model_id,
        "device": _loaded_model.device,
    }


def run_florence_analysis(
    request: FlorenceAnalysisRequest,
    settings: RunnerSettings,
) -> Dict[str, Any]:
    validate_request(request)
    image, image_facts = load_image(request.image, settings)
    started = time.monotonic()
    try:
        raw_response = _run_prompt(
            image=image,
            prompt=request.prompt,
            model_id=request.model,
            max_new_tokens=request.max_new_tokens,
            settings=settings,
        )
    except RuntimeError as error:
        if _is_cuda_oom(error):
            raise CudaOutOfMemoryError(str(error)) from error
        raise
    elapsed = time.monotonic() - started
    text = normalize_visual_text(_extract_text(raw_response))
    result = {
        "id": f"florence-2_{uuid.uuid4().hex[:12]}",
        "status": "success",
        "capability": settings.capability_name,
        "mode": "local-direct",
        "model": request.model,
        "prompt": request.prompt,
        "response": text,
        "image": image_facts,
        "usage": {
            "images": 1,
            "work_units": 1,
            "elapsed_seconds": round(elapsed, 3),
        },
    }
    if request.include_raw_response:
        result["raw_response"] = raw_response
    return result


def validate_request(request: FlorenceAnalysisRequest) -> None:
    if not request.prompt.strip():
        raise UnsupportedParameterError("prompt must not be empty")
    if request.max_new_tokens <= 0:
        raise UnsupportedParameterError("max_new_tokens must be positive")


def load_image(reference: str | ImageReference, settings: RunnerSettings) -> Tuple[Image.Image, Dict[str, Any]]:
    data, source = _load_image_bytes(reference, settings)
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except UnidentifiedImageError as error:
        raise RunnerInputError("image could not be decoded") from error
    image = _square_pad_image(image)
    return image, {
        "source": source,
        "width": image.width,
        "height": image.height,
        "bytes": len(data),
    }


def _square_pad_image(image: Image.Image) -> Image.Image:
    """Normalize Florence inputs to a square canvas to satisfy the vision backbone."""
    if image.width == image.height:
        return image
    side = max(image.width, image.height)
    left = (side - image.width) // 2
    top = (side - image.height) // 2
    right = side - image.width - left
    bottom = side - image.height - top
    return ImageOps.expand(image, border=(left, top, right, bottom), fill=(0, 0, 0))


def normalize_image_references(
    image: Optional[str | ImageReference | List[str | ImageReference]],
    images: Optional[List[str | ImageReference]] = None,
) -> List[str | ImageReference]:
    refs: List[str | ImageReference] = []
    if images:
        refs.extend(images)
    if image is not None:
        if isinstance(image, list):
            refs.extend(image)
        else:
            refs.append(image)
    if not refs:
        raise RunnerInputError("at least one image is required")
    return refs


def normalize_analysis_inputs(
    input_payload: Optional[Dict[str, Any]],
    image: Optional[str | ImageReference | List[str | ImageReference]],
    images: Optional[List[str | ImageReference]],
) -> List[str | ImageReference]:
    if input_payload:
        payload_type = str(input_payload.get("type") or "").strip().lower()
        if payload_type in {"image_url", "url"}:
            return [ImageReference(type="url", value=str(input_payload.get("url") or input_payload.get("value") or ""))]
        if payload_type in {"image_base64", "base64"}:
            return [ImageReference(type="base64", value=str(input_payload.get("data") or input_payload.get("value") or ""))]
        if payload_type == "frame_batch":
            frames = input_payload.get("frames")
            if not isinstance(frames, list):
                raise RunnerInputError("frame_batch input requires a frames array")
            refs: List[str | ImageReference] = []
            for frame in frames:
                if not isinstance(frame, dict):
                    raise RunnerInputError("frame_batch items must be objects")
                refs.extend(normalize_analysis_inputs(frame, None, None))
            return refs
        raise RunnerInputError(f"unsupported input.type: {payload_type}")
    return normalize_image_references(image, images)


def normalize_visual_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        parts = [normalize_visual_text(item) for item in value.values()]
        return " ".join(part for part in parts if part).strip()
    if isinstance(value, list):
        parts = [normalize_visual_text(item) for item in value]
        return " ".join(part for part in parts if part).strip()
    return re.sub(r"\s+", " ", str(value)).strip()


def resolve_hf_model_id(model_id: str, settings: RunnerSettings) -> str:
    normalized = (model_id or "").strip()
    if normalized.startswith("microsoft/") or normalized.startswith("florence-community/"):
        return normalized
    if normalized == "florence-2-large":
        return settings.default_hf_model
    if normalized == "florence-2-base":
        return "microsoft/Florence-2-base"
    return normalized or settings.default_hf_model


def normalize_task_to_prompt(task: Optional[str], prompt: Optional[str], text: Optional[str]) -> str:
    normalized_task = (task or "").strip().lower().replace("-", "_")
    if not normalized_task:
        return (prompt or text or "").strip() or "<CAPTION>"
    mapping = {
        "caption": "<CAPTION>",
        "detailed_caption": "<DETAILED_CAPTION>",
        "more_detailed_caption": "<MORE_DETAILED_CAPTION>",
        "ocr": "<OCR>",
        "ocr_with_region": "<OCR_WITH_REGION>",
        "object_detection": "<OD>",
        "dense_region_caption": "<DENSE_REGION_CAPTION>",
        "region_proposal": "<REGION_PROPOSAL>",
        "phrase_grounding": "<CAPTION_TO_PHRASE_GROUNDING>",
        "open_vocabulary_detection": "<OPEN_VOCABULARY_DETECTION>",
        "region_to_description": "<REGION_TO_DESCRIPTION>",
        "region_to_ocr": "<REGION_TO_OCR>",
        "custom": (text or prompt or "").strip(),
    }
    prompt_text = mapping.get(normalized_task)
    if not prompt_text:
        raise UnsupportedParameterError(f"unsupported Florence task: {task}")
    if normalized_task == "custom" and not prompt_text:
        raise UnsupportedParameterError("custom Florence task requires prompt or text")
    return prompt_text


def _load_image_bytes(reference: str | ImageReference, settings: RunnerSettings) -> Tuple[bytes, str]:
    if isinstance(reference, ImageReference):
        value = reference.value
        ref_type = reference.type
    else:
        value = reference
        ref_type = _infer_reference_type(value)

    if ref_type == "url":
        data = _fetch_url(value, settings)
        return _ensure_max_image_bytes(data, settings), "url"
    if ref_type == "data_url":
        data = _decode_data_url(value)
        return _ensure_max_image_bytes(data, settings), "data_url"
    if ref_type == "base64":
        data = _decode_base64(value)
        return _ensure_max_image_bytes(data, settings), "base64"
    if ref_type == "path":
        path = Path(value)
        if not path.exists():
            raise RunnerInputError(f"image path does not exist: {path}")
        data = path.read_bytes()
        return _ensure_max_image_bytes(data, settings), "path"
    raise RunnerInputError(f"unsupported image reference type: {ref_type}")


def _infer_reference_type(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("data:"):
        return "data_url"
    if stripped.startswith("http://") or stripped.startswith("https://"):
        return "url"
    if Path(stripped).exists():
        return "path"
    return "base64"


def _fetch_url(url: str, settings: RunnerSettings) -> bytes:
    try:
        response = httpx.get(url, timeout=settings.request_timeout_seconds, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise RunnerInputError(f"failed to fetch image URL: {error}") from error
    return response.content


def _decode_data_url(value: str) -> bytes:
    match = DATA_URL_PATTERN.match(value.strip())
    if not match:
        raise RunnerInputError("data URL image must be base64 encoded")
    return _decode_base64(match.group("data"))


def _decode_base64(value: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except binascii.Error as error:
        raise RunnerInputError("image must be a URL, path, data URL, or base64 string") from error


def _ensure_max_image_bytes(data: bytes, settings: RunnerSettings) -> bytes:
    max_bytes = settings.max_image_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise RunnerInputError(f"image exceeds MAX_IMAGE_MB={settings.max_image_mb}")
    return data


def _run_prompt(
    *,
    image: Image.Image,
    prompt: str,
    model_id: str,
    max_new_tokens: int,
    settings: RunnerSettings,
) -> Any:
    bundle = _ensure_model(model_id, settings)
    processor = bundle.processor
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    input_ids = inputs["input_ids"].to(bundle.device)
    pixel_values = inputs["pixel_values"].to(device=bundle.device, dtype=bundle.torch_dtype)
    with bundle.torch.inference_mode():
        generated_ids = bundle.model.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            use_cache=False,
        )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(
        generated_text,
        task=prompt,
        image_size=(image.width, image.height),
    )


def _ensure_model(model_id: str, settings: RunnerSettings) -> LoadedFlorenceModel:
    global _loaded_model
    if _loaded_model is not None and _loaded_model.model_id == model_id:
        return _loaded_model

    configure_cache_environment(settings)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Florence-2 analysis requires `torch` and `transformers`. "
            "Install the Florence runtime dependencies in the container first."
        ) from error

    cuda_available = bool(torch.cuda.is_available())
    if settings.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA requested but not available inside container")
    device = "cuda:0" if settings.device == "cuda" else "cpu"
    torch_dtype = torch.float16 if device.startswith("cuda") else torch.float32
    hf_model_id = resolve_hf_model_id(model_id, settings)
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        torch_dtype=torch_dtype,
        attn_implementation="eager",
        trust_remote_code=settings.trust_remote_code,
    ).to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(
        hf_model_id,
        trust_remote_code=settings.trust_remote_code,
    )
    _loaded_model = LoadedFlorenceModel(
        model_id=model_id,
        hf_model_id=hf_model_id,
        device=device,
        torch_dtype=torch_dtype,
        torch=torch,
        model=model,
        processor=processor,
    )
    return _loaded_model


def _extract_text(result: Any) -> str:
    payload = result
    if isinstance(payload, list) and payload:
        payload = payload[0]
    if hasattr(payload, "response"):
        return normalize_visual_text(getattr(payload, "response"))
    if hasattr(payload, "text"):
        return normalize_visual_text(getattr(payload, "text"))
    if isinstance(payload, dict):
        for key in ("response", "text", "raw_output"):
            if key in payload:
                return normalize_visual_text(payload[key])
        if "parsed_output" in payload:
            return normalize_visual_text(payload["parsed_output"])
    return normalize_visual_text(payload)


def _is_cuda_oom(error: BaseException) -> bool:
    return "out of memory" in str(error).lower() and "cuda" in str(error).lower()
