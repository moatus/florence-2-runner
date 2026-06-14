# Florence-2 Runner Orchestrator Contract

This repo builds one standalone Livepeer runner container for the `florence-2`
capability. It does not require `livepeer-roboflow`, Docker Compose, or any
local workflow repo to run.

An orchestrator only needs to run the image, provide GPU access, persist
`/models`, expose port `8080`, and report the base URL back to the workflow
client or gateway. The normal deployment path does not require an env file.

## Container Contract

Image:

```text
moatus/florence-2-runner:v0.1.0
```

Container port:

```text
8080
```

Required GPU/runtime settings:

```text
--gpus all
--ipc=host
--ulimit memlock=-1
--ulimit stack=67108864
```

Persistent paths:

```text
/models                    Hugging Face, torch, and model cache
/tmp/florence-2-runner     scratch work directory
```

Image defaults:

```text
RUNNER_PORT=8080
DEVICE=cuda
MODEL_CACHE_DIR=/models
WORK_DIR=/tmp/florence-2-runner
PRELOAD_MODEL_ON_STARTUP=true
```

The Florence profile itself is fixed in the image:

```text
capability=florence-2
model=florence-2-large
hf_model=microsoft/Florence-2-large
default_prompt=<CAPTION>
default_max_new_tokens=512
```

## Minimal Docker Run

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

Equivalent helper:

```bash
infra/deploy/run-orchestrator-container.sh
```

Override image or host port:

```bash
IMAGE=registry.example/florence-2-runner:v0.1.0 PORT=8081 \
  infra/deploy/run-orchestrator-container.sh
```

## Health and Discovery

After startup:

```bash
curl http://HOST:PORT/healthz
curl http://HOST:PORT/v1/models
curl http://HOST:PORT/openai:vision/options
```

On normal deployment, startup downloads and loads the fixed default model before
the service becomes healthy. `/healthz` should include:

```json
{"status":"ok","model_loaded":true,"model":"florence-2-large"}
```

The first deployment may spend several minutes downloading model weights into
`/models`. Later restarts should reuse the persisted model cache. The image
health check includes a 10-minute start period for this cold-start download and
load step.

## Work APIs

Primary direct API:

```bash
curl -s http://HOST:PORT/v1/vision/analyze \
  -H 'content-type: application/json' \
  -d '{
    "model": "florence-2-large",
    "image": "https://media.roboflow.com/dog.jpeg",
    "task": "caption"
  }'
```

OpenAI-compatible API:

```bash
curl -s http://HOST:PORT/v1/chat/completions \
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
  }'
```

Roboflow-compatible LMM adapter:

```bash
curl -s http://HOST:PORT/infer/lmm \
  -H 'content-type: application/json' \
  -d '{
    "image": {"type": "url", "value": "https://media.roboflow.com/dog.jpeg"},
    "prompt": "<CAPTION>",
    "model_id": "florence-2-large"
  }'
```

## What To Give The Workflow Operator

Give the workflow operator:

```text
FLORENCE2_RUNNER_URL=http://HOST:PORT
LIVEPEER_VISION_BACKEND=remote
LIVEPEER_VISION_CAPABILITY=florence-2
LIVEPEER_VISION_OFFERING=florence-2-large
```

The workflow client should call this runner by URL. It should not require the
orchestrator to run `livepeer-roboflow` or its Compose stack.
