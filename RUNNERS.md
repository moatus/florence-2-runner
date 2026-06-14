# Runner Reference

## `florence-2-runner`

Serves the Livepeer `florence-2` capability over HTTP. The runner
accepts one or more image references, resolves them from URL, data URL, base64,
local path, or structured frame batch input, and runs Florence-2 through
Hugging Face `transformers`.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Runtime readiness and CUDA facts |
| `GET` | `/v1/models` | OpenAI-compatible model discovery |
| `GET` | `/openai:vision/options` | Capability defaults and limits |
| `POST` | `/v1/chat/completions` | OpenAI-compatible vision chat request |
| `POST` | `/v1/vision/analyze` | Direct Livepeer vision analysis request |
| `POST` | `/infer/lmm` | Roboflow LMM-compatible request |
| `POST` | `/infer/lmm/{model_id}` | Roboflow LMM-compatible request with path-selected model |
| `GET` | `/metrics` | Prometheus text metrics when `METRICS_ENABLED=true` |

### Request

`POST /v1/vision/analyze` accepts JSON:

| Field | Required | Default | Notes |
|---|---:|---|---|
| `image` | no |  | One image reference as URL, data URL, base64 string, local path, or structured image object. |
| `images` | no |  | Array of image references. |
| `input` | no |  | Structured input object, including `image_url`, `image_base64`, or `frame_batch`. |
| `model` / `model_id` | no | `florence-2-large` | Logical or fully qualified Florence-compatible model id. |
| `task` | no |  | Named task such as `caption`, `detailed_caption`, `ocr`, `object_detection`, or `custom`. |
| `prompt` / `text` | no | `<CAPTION>` | Florence prompt token or custom task text. |
| `max_new_tokens` | no | `512` | Maximum generated tokens. |
| `parameters.max_new_tokens` | no | `512` | Alternate max-token location for compatibility callers. |
| `include_raw_response` | no | `false` | Include raw model response in direct analysis output. |
| `frame_metadata` | no |  | Echoed in the Livepeer extension object. |

At least one image reference is required. Oversized images return `400`.
Unsupported tasks and invalid generation limits return structured `422`.
A full local queue returns `429`. CUDA OOM returns `507`.

### OpenAI-Compatible Vision Chat

`POST /v1/chat/completions` accepts OpenAI-style chat-completion JSON with image
content parts:

| Field | Required | Default | Notes |
|---|---:|---|---|
| `model` | no | `florence-2-large` | Logical or fully qualified Florence-compatible model id. |
| `messages` | yes |  | Chat messages with text and `image_url` content parts. |
| `max_tokens` | no | `512` | Maximum generated tokens. |
| `max_completion_tokens` | no | `512` | Preferred max-token field when present. |
| `stream` | no | `false` | Returns a single server-sent chat completion chunk when true. |

The response follows the normal chat-completion envelope and includes additive
Livepeer fields:

- `capability`
- `analysis`
- `x_livepeer`
- `usage.work_units`

### Roboflow LMM Compatibility

`POST /infer/lmm` and `POST /infer/lmm/{model_id}` accept Roboflow-style
payloads with `image`, `prompt`, `model_id`, and optional `max_new_tokens`.
The path-selected `model_id` must match the body model id when both are present.

### Environment

| Variable | Default | Purpose |
|---|---|---|
| `RUNNER_PORT` | `8080` | HTTP listen port |
| `DEVICE` | `cuda` | `cuda` or `cpu`; CUDA is expected for production |
| `METRICS_ENABLED` | `false` | Expose `/metrics` |
| `MAX_QUEUE_SIZE` | `1` | Concurrent in-process request slots |
| `MAX_IMAGE_MB` | `20` | Decoded image byte limit |
| `REQUEST_TIMEOUT_SECONDS` | `20` | Timeout for fetching image URLs |
| `MODEL_CACHE_DIR` | `/models` | Hugging Face, transformers, and torch cache root |
| `WORK_DIR` | `/tmp/florence-2-runner` | Runtime work directory |
| `PRELOAD_MODEL_ON_STARTUP` | `true` | Download and load the fixed default model during startup before health is ready |

The runner identity is fixed in code, not by env: capability `florence-2`,
default model `florence-2-large`, Hugging Face model
`microsoft/Florence-2-large`, default prompt `<CAPTION>`, and default max new
tokens `512`.

The image sets `HF_HOME=/models/huggingface`,
`TRANSFORMERS_CACHE=/models/huggingface/transformers`, and
`TORCH_HOME=/models/torch`. The compose file mounts `florence-2-models` at
`/models` and `florence-2-work` at `/tmp/florence-2-runner`.

With the default preload setting, `/healthz` returns ready only after the model
is loaded. The first deployment may spend several minutes downloading model
weights into `/models`; subsequent restarts should reuse the persisted cache.
The image health check includes a 10-minute cold-start grace period.

### Runtime Model

Supported short model IDs are:

- `florence-2-large` -> `microsoft/Florence-2-large`
- `florence-2-base` -> `microsoft/Florence-2-base`

Fully qualified Hugging Face model IDs beginning with `microsoft/` or
`florence-community/` are passed through.

Supported task aliases:

- `caption` -> `<CAPTION>`
- `detailed_caption` -> `<DETAILED_CAPTION>`
- `more_detailed_caption` -> `<MORE_DETAILED_CAPTION>`
- `ocr` -> `<OCR>`
- `ocr_with_region` -> `<OCR_WITH_REGION>`
- `object_detection` -> `<OD>`
- `dense_region_caption` -> `<DENSE_REGION_CAPTION>`
- `region_proposal` -> `<REGION_PROPOSAL>`
- `phrase_grounding` -> `<CAPTION_TO_PHRASE_GROUNDING>`
- `open_vocabulary_detection` -> `<OPEN_VOCABULARY_DETECTION>`
- `region_to_description` -> `<REGION_TO_DESCRIPTION>`
- `region_to_ocr` -> `<REGION_TO_OCR>`
- `custom` -> caller-provided `prompt` or `text`

### Response Shape

Direct analysis JSON responses include:

- `id`, `status`, `capability`, and `mode`
- `model`, `prompt`, and normalized `response`
- image facts such as source, dimensions, and bytes
- `usage.images`, `usage.work_units`, and elapsed seconds
- batch-level `results` when multiple images are requested
- `x_livepeer` with capability, task prompt, and optional frame metadata

All successful inference routes set `X-Livepeer-Work-Units`.
