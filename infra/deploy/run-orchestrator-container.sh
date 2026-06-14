#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-${REGISTRY:-moatus}/florence-2-runner:${TAG:-v0.1.0}}"
NAME="${NAME:-florence-2-runner}"
PORT="${PORT:-8080}"
MODELS_VOLUME="${MODELS_VOLUME:-florence-2-models}"
WORK_VOLUME="${WORK_VOLUME:-florence-2-work}"

docker_args=(
  run --rm --name "${NAME}"
  --gpus all
  --ipc=host
  --ulimit memlock=-1
  --ulimit stack=67108864
  -p "${PORT}:8080"
  -v "${MODELS_VOLUME}:/models"
  -v "${WORK_VOLUME}:/tmp/florence-2-runner"
)

if [[ -n "${ENV_FILE:-}" ]]; then
  docker_args+=(--env-file "${ENV_FILE}")
fi

exec docker "${docker_args[@]}" "${IMAGE}"
