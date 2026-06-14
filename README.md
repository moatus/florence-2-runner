# florence-2-runner

Workload binary that serves the Livepeer `florence-2` capability over
HTTP. It exposes:

- an OpenAI-compatible vision chat route at `POST /v1/chat/completions`
- a direct vision analysis route at `POST /v1/vision/analyze`
- Roboflow LMM-compatible routes at `POST /infer/lmm` and
  `POST /infer/lmm/{model_id}`

The runner is backed by Florence-2 through Hugging Face `transformers`. One
Docker image per capability; one process per broker-dispatched container.

> **For agents:** start at [`AGENTS.md`](./AGENTS.md).

## What this repo ships

| Image | Language | Capability |
|---|---|---|
| `florence-2-runner` | Python | `florence-2` backed by Florence-2 |

The intended integration path for general-purpose clients is
`POST /v1/chat/completions` with OpenAI-style `image_url` message parts. Direct
module callers can use `POST /v1/vision/analyze`, and Roboflow-compatible
clients can use `/infer/lmm`. Model weights and Hugging Face / transformers /
torch caches live under `MODEL_CACHE_DIR`.

The Docker image is based on `nvcr.io/nvidia/pytorch:25.09-py3` and installs
the Florence runtime dependencies during build.

Runtime validation artifacts and local benchmark captures should stay out of
git. Treat [`README.md`](./README.md), [`RUNNERS.md`](./RUNNERS.md), and the
runner options endpoint as the current contract documentation.

## Orchestrator deployment

For Livepeer orchestrators, this runner is a single standalone container. Do
not run `livepeer-roboflow` or its Compose stack to operate this model service.

Start with [`ORCHESTRATOR.md`](./ORCHESTRATOR.md). The minimal handoff is:

```bash
docker run --rm --name florence-2-runner \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 8080:8080 \
  -v florence-2-models:/models \
  -v florence-2-work:/tmp/florence-2-runner \
  moatus/florence-2-runner:v0.1.0
```

Then give the workflow operator the runner base URL, for example
`FLORENCE2_RUNNER_URL=http://orch-host:8080`.

By default the container downloads and loads the fixed Florence model before
`/healthz` reports ready.
Persist `/models` so subsequent restarts do not re-download weights. The image
health check includes a 10-minute cold-start grace period.

## API surfaces

| Surface | Path | Use when | Transport |
|---|---|---|---|
| OpenAI-compatible vision chat | `POST /v1/chat/completions` | Your app already knows how to call OpenAI chat completions with image content | JSON HTTP |
| Direct vision analysis | `POST /v1/vision/analyze` | You want the native runner request/response shape | JSON HTTP |
| Roboflow LMM compatibility | `POST /infer/lmm` | Your caller uses Roboflow Inference LMM payloads | JSON HTTP |
| Roboflow LMM path routing | `POST /infer/lmm/{model_id}` | Your Roboflow-style caller selects the model in the path | JSON HTTP |

Supporting routes:

- `GET /healthz`
- `GET /v1/models`
- `GET /openai:vision/options`
- `GET /metrics` when `METRICS_ENABLED=true`

Inference responses emit `X-Livepeer-Work-Units`, currently one work unit per
image processed.

## Direct vision request

```bash
curl -s http://localhost:8080/v1/vision/analyze \
  -H 'content-type: application/json' \
  -d '{
    "image": "https://media.roboflow.com/dog.jpeg",
    "prompt": "<CAPTION>",
    "model": "florence-2-large"
  }' | jq
```

## OpenAI-compatible request

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "florence-2-large",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "<CAPTION>"},
        {"type": "image_url", "image_url": {"url": "https://media.roboflow.com/dog.jpeg"}}
      ]
    }]
  }' | jq
```

## Roboflow LMM-compatible request

```bash
curl -s http://localhost:8080/infer/lmm \
  -H 'content-type: application/json' \
  -d '{
    "image": {"type": "url", "value": "https://media.roboflow.com/dog.jpeg"},
    "prompt": "<CAPTION>",
    "model_id": "florence-2-large"
  }' | jq
```

## Build

Every normal operator gesture is Docker-first:

```bash
./build-images.sh build                         # build all images
./build-images.sh build florence-2-runner        # build the runner
./build-images.sh validate                      # validate compose overlays
./build-images.sh push                          # push to ${REGISTRY}
./build-images.sh clean                         # remove locally-built images
./build-images.sh help                          # show subcommands
```

No host Python is required for Docker build/run.

## Quick start

```bash
# 1. Build the runner.
./build-images.sh build

# 2. Run the runner. The first real request may download Florence-2 weights.
docker compose -f infra/compose/docker-compose.florence-2-runner.yml up

# 3. Analyze an image through the direct API.
python scripts/florence_2_smoke.py
```

For offline / no-egress hosts, pre-stage Hugging Face, transformers, and torch
caches into the `florence-2-models` volume before starting the runner. See
[`RUNNERS.md`](./RUNNERS.md) for environment variables and request details.

## Repo layout

```text
.
|-- AGENTS.md, README.md, RUNNERS.md
|-- LICENSE, NOTICE
|-- build-images.sh
|-- infra/
|   |-- compose/        # docker-compose overlay
|   |-- dockerfiles/    # runner Dockerfile
|   |-- env/            # .env.example template
|   `-- offerings/      # Livepeer offering manifest
|-- florence-2-runner/
|   |-- pyproject.toml
|   `-- src/florence_2_runner/
|       |-- app.py
|       |-- pipeline.py
|       |-- schemas.py
|       `-- settings.py
|-- scripts/
|   `-- florence_2_smoke.py
`-- tests/
```

## Configuration

Operational env vars:

- `RUNNER_PORT` default `8080`
- `DEVICE` default `cuda`
- `MODEL_CACHE_DIR` default `/models`
- `WORK_DIR` default `/tmp/florence-2-runner`
- `MAX_QUEUE_SIZE` default `1`
- `MAX_IMAGE_MB` default `20`
- `REQUEST_TIMEOUT_SECONDS` default `20`
- `METRICS_ENABLED` default `false`
- `PRELOAD_MODEL_ON_STARTUP` default `true`

Fixed runner constants:

- capability `florence-2`
- default model `florence-2-large`
- Hugging Face model `microsoft/Florence-2-large`
- default prompt `<CAPTION>`
- default max new tokens `512`

Supported short model IDs are:

- `florence-2-large` -> `microsoft/Florence-2-large`
- `florence-2-base` -> `microsoft/Florence-2-base`

Fully qualified Hugging Face model IDs beginning with `microsoft/` or
`florence-community/` are passed through.

## Validation

Fast host checks that avoid model downloads:

```bash
PYTHONPATH=florence-2-runner/src pytest -q
./build-images.sh validate
```

Full runtime validation requires a CUDA-capable Docker host and enough disk for
Florence-2 model caches:

```bash
./build-images.sh build
docker compose -f infra/compose/docker-compose.florence-2-runner.yml up
python scripts/florence_2_smoke.py
```

## License

**Apache-2.0** - see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE).

This repo's runner code is Apache-2.0. The image installs Hugging Face
transformers, PyTorch, and uses an NVIDIA NGC base image; Florence-2 model
artifacts are downloaded from Hugging Face at runtime unless pre-staged. Review
those upstream licenses, model terms, and NGC container terms before
redistributing images.
