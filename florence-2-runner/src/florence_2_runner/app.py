"""HTTP surface for the local Florence-2 runner."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .pipeline import (
    CudaOutOfMemoryError,
    RunnerInputError,
    UnsupportedParameterError,
    assert_runtime_ready,
    normalize_analysis_inputs,
    normalize_image_references,
    normalize_task_to_prompt,
    loaded_model_facts,
    preload_florence_model,
    run_florence_analysis,
)
from .schemas import (
    ChatCompletionRequest,
    FlorenceAnalysisRequest,
    LMMInferenceRequest,
    VisionAnalyzeRequest,
)
from .settings import RunnerSettings


WORK_UNITS_HEADER = "X-Livepeer-Work-Units"

settings = RunnerSettings()
startup_error: Optional[str] = None
runtime_facts = {"cuda_available": False}
model_facts = {"model_loaded": False}
metrics = {
    "requests_total": 0,
    "requests_failed_total": 0,
    "images_total": 0,
    "work_units_total": 0,
}
_queue_lock = asyncio.Lock()
_inflight = 0


app = FastAPI(title="Livepeer Florence-2 Vision Runner")


@app.on_event("startup")
async def startup() -> None:
    global startup_error, runtime_facts, model_facts
    try:
        runtime_facts = assert_runtime_ready(settings)
        if settings.preload_model_on_startup:
            model_facts = await run_in_threadpool(preload_florence_model, settings)
        else:
            model_facts = loaded_model_facts()
        startup_error = None
    except Exception as error:
        startup_error = str(error)
        raise


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail:
        return JSONResponse(status_code=exc.status_code, content=detail)
    return _error_response(str(detail), exc.status_code, "request_error")


@app.exception_handler(RunnerInputError)
async def runner_input_exception_handler(_: Request, exc: RunnerInputError) -> JSONResponse:
    return _error_response(str(exc), exc.status_code, exc.error_type)


@app.get("/healthz")
def healthz() -> JSONResponse:
    if startup_error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "device": settings.device,
                "cuda_available": runtime_facts.get("cuda_available", False),
                "model_loaded": model_facts.get("model_loaded", False),
                "error": startup_error,
            },
        )
    return JSONResponse(
        {
            "status": "ok",
            "device": settings.device,
            "cuda_available": runtime_facts.get("cuda_available", False),
            "torch_version": runtime_facts.get("torch_version"),
            "cuda_device_count": runtime_facts.get("cuda_device_count", 0),
            "cuda_device_name": runtime_facts.get("cuda_device_name"),
            "model": settings.default_model,
            **model_facts,
        }
    )


@app.get("/v1/models")
def models() -> dict:
    created = 0
    return {
        "object": "list",
        "data": [
            {"id": "florence-2-large", "object": "model", "created": created, "owned_by": "livepeer"},
            {"id": "florence-2-base", "object": "model", "created": created, "owned_by": "livepeer"},
        ],
    }


@app.get("/openai:vision/options")
def options() -> dict:
    return {
        "capability": settings.capability_name,
        "modes": [
            "openai-chat-completions-vision@v1",
            "openai-vision-analyze@v1",
            "roboflow-infer-lmm@v1",
        ],
        "models": ["florence-2-large", "florence-2-base"],
        "defaults": {
            "model": settings.default_model,
            "prompt": settings.default_prompt,
            "max_new_tokens": settings.default_max_new_tokens,
        },
        "prompts": ["<CAPTION>", "<DETAILED_CAPTION>", "<OCR>", "<OD>", "<DENSE_REGION_CAPTION>"],
        "limits": {
            "max_image_mb": settings.max_image_mb,
            "max_queue_size": settings.max_queue_size,
        },
        "endpoints": {
            "models": "GET /v1/models",
            "chat_completions": "POST /v1/chat/completions",
            "vision_analyze": "POST /v1/vision/analyze",
            "roboflow_lmm": "POST /infer/lmm",
            "roboflow_lmm_model": "POST /infer/lmm/{model_id}",
        },
        "openai_compatible": {
            "endpoint": "POST /v1/chat/completions",
            "additive": True,
            "streaming": True,
            "content_types": ["text", "image_url"],
            "extension_fields": ["usage", "model", "capability", "analysis", "x_livepeer"],
        },
        "work_units": {
            "unit": "image",
            "response_header": WORK_UNITS_HEADER,
        },
    }


@app.get("/metrics")
def metrics_endpoint() -> Response:
    if not settings.metrics_enabled:
        raise HTTPException(status_code=404, detail="metrics disabled")
    lines = [
        f"livepeer_florence_2_requests_total {metrics['requests_total']}",
        f"livepeer_florence_2_requests_failed_total {metrics['requests_failed_total']}",
        f"livepeer_florence_2_images_total {metrics['images_total']}",
        f"livepeer_florence_2_work_units_total {metrics['work_units_total']}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n")


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest = Body(...)) -> Response:
    prompt, images = _extract_openai_vision_inputs(body.messages)
    response, headers = await _run_many(
        images=images,
        prompt=normalize_task_to_prompt(None, prompt, prompt),
        model=body.model or settings.default_model,
        max_new_tokens=body.max_completion_tokens or body.max_tokens or settings.default_max_new_tokens,
        include_raw_response=False,
    )
    if body.stream:
        return StreamingResponse(
            _single_chunk_chat_stream(response, model=body.model or settings.default_model),
            media_type="text/event-stream",
            headers=headers,
        )
    text = _combined_response_text(response)
    return JSONResponse(
        {
            "id": response["id"],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.model or settings.default_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "work_units": response["usage"]["work_units"],
            },
            "capability": settings.capability_name,
            "analysis": response,
            "x_livepeer": {
                "capability": settings.capability_name,
                "task_prompt": response["results"][0]["prompt"] if response.get("results") else "",
            },
        },
        headers=headers,
    )


@app.post("/v1/vision/analyze")
async def vision_analyze(body: VisionAnalyzeRequest = Body(...)) -> JSONResponse:
    images = normalize_analysis_inputs(body.input, body.image, body.images)
    model = body.model or body.model_id or settings.default_model
    prompt = normalize_task_to_prompt(body.task, body.prompt, body.text)
    response, headers = await _run_many(
        images=images,
        prompt=prompt,
        model=model,
        max_new_tokens=(
            body.max_new_tokens
            or (body.parameters or {}).get("max_new_tokens")
            or settings.default_max_new_tokens
        ),
        include_raw_response=body.include_raw_response,
    )
    response["task"] = body.task or body.prompt or settings.default_prompt
    response["x_livepeer"] = {
        "capability": settings.capability_name,
        "task_prompt": prompt,
        "frame_metadata": body.frame_metadata,
    }
    return JSONResponse(response, headers=headers)


@app.post("/infer/lmm")
async def infer_lmm(body: LMMInferenceRequest = Body(...)) -> JSONResponse:
    return await _infer_lmm(body)


@app.post("/infer/lmm/{model_id:path}")
async def infer_lmm_with_model_id(model_id: str, body: LMMInferenceRequest = Body(...)) -> JSONResponse:
    if body.model_id is not None and body.model_id != model_id:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": (
                        f"Model ID mismatch: path specifies '{model_id}' "
                        f"but request body specifies '{body.model_id}'"
                    ),
                    "type": "invalid_request_error",
                }
            },
        )
    body.model_id = model_id
    return await _infer_lmm(body)


async def _infer_lmm(body: LMMInferenceRequest) -> JSONResponse:
    images = normalize_image_references(body.image)
    response, headers = await _run_many(
        images=images,
        prompt=body.prompt or settings.default_prompt,
        model=body.model_id or body.model or settings.default_model,
        max_new_tokens=body.max_new_tokens or settings.default_max_new_tokens,
        include_raw_response=False,
    )
    payloads = [
        {
            "response": result["response"],
            "model_id": result["model"],
            "prompt": result["prompt"],
        }
        for result in response["results"]
    ]
    payload: Dict[str, Any] | List[Dict[str, Any]]
    payload = payloads[0] if len(payloads) == 1 else payloads
    return JSONResponse(payload, headers=headers)


async def _run_many(
    *,
    images: List[Any],
    prompt: str,
    model: str,
    max_new_tokens: int,
    include_raw_response: bool,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    if startup_error:
        raise HTTPException(
            status_code=503,
            detail={"error": {"message": startup_error, "type": "server_error"}},
        )
    acquired = await _try_acquire_slot()
    if not acquired:
        raise HTTPException(
            status_code=429,
            detail={"error": {"message": "runner queue full", "type": "queue_full"}},
        )

    try:
        results = []
        started = time.monotonic()
        for image in images:
            request = FlorenceAnalysisRequest(
                image=image,
                prompt=prompt,
                model=model,
                max_new_tokens=max_new_tokens,
                include_raw_response=include_raw_response,
            )
            results.append(await run_in_threadpool(run_florence_analysis, request, settings))
        elapsed = time.monotonic() - started
        work_units = max(1, len(results))
        _record_success(len(results), work_units)
        headers = {
            WORK_UNITS_HEADER: str(work_units),
            "X-Livepeer-Runner-Elapsed-Seconds": f"{elapsed:.3f}",
        }
        response = {
            "id": results[0]["id"] if len(results) == 1 else f"florence-2_batch_{int(time.time())}",
            "status": "success",
            "capability": settings.capability_name,
            "mode": "local-direct",
            "model": model,
            "prompt": prompt,
            "response": _combined_response_text({"results": results}),
            "results": results,
            "usage": {
                "images": len(results),
                "work_units": work_units,
                "elapsed_seconds": round(elapsed, 3),
            },
        }
        return response, headers
    except CudaOutOfMemoryError as error:
        _record_failure()
        raise HTTPException(status_code=507, detail={"error": {"message": str(error), "type": error.error_type}})
    except UnsupportedParameterError as error:
        _record_failure()
        raise HTTPException(status_code=error.status_code, detail={"error": {"message": str(error), "type": error.error_type}})
    except RunnerInputError as error:
        _record_failure()
        raise HTTPException(status_code=error.status_code, detail={"error": {"message": str(error), "type": error.error_type}})
    except Exception as error:
        _record_failure()
        raise HTTPException(status_code=500, detail={"error": {"message": str(error), "type": "server_error"}})
    finally:
        await _release_slot()


def _extract_openai_vision_inputs(messages: List[Dict[str, Any]]) -> Tuple[str, List[Any]]:
    text_parts: List[str] = []
    images: List[Any] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            text_parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                text_parts.append(str(part.get("text") or ""))
            elif part.get("type") == "image_url":
                image_url = part.get("image_url")
                if isinstance(image_url, dict):
                    url = image_url.get("url")
                else:
                    url = image_url
                if url:
                    images.append(str(url))
    if not images:
        raise RunnerInputError("OpenAI vision requests must include at least one image_url content item")
    prompt = "\n".join(part.strip() for part in text_parts if part.strip()) or settings.default_prompt
    return prompt, images


async def _single_chunk_chat_stream(response: Dict[str, Any], *, model: str):
    text = _combined_response_text(response)
    chunk = {
        "id": response["id"],
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }
    yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"


def _combined_response_text(response: Dict[str, Any]) -> str:
    results = response.get("results")
    if isinstance(results, list):
        return "\n".join(
            str(result.get("response") or "").strip()
            for result in results
            if isinstance(result, dict) and str(result.get("response") or "").strip()
        )
    return str(response.get("response") or "").strip()


async def _try_acquire_slot() -> bool:
    global _inflight
    async with _queue_lock:
        if _inflight >= settings.max_queue_size:
            return False
        _inflight += 1
        return True


async def _release_slot() -> None:
    global _inflight
    async with _queue_lock:
        _inflight = max(0, _inflight - 1)


def _record_success(images: int, work_units: int) -> None:
    metrics["requests_total"] += 1
    metrics["images_total"] += images
    metrics["work_units_total"] += work_units


def _record_failure() -> None:
    metrics["requests_total"] += 1
    metrics["requests_failed_total"] += 1


def _error_response(message: str, status_code: int, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type}},
    )
