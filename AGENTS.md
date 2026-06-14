# Agent Notes

This repo contains the standalone Florence-2 runner for Livepeer vision
workloads.

- Start with `ORCHESTRATOR.md` when the task is about deploying this container
  on a Livepeer orchestrator.
- Keep the HTTP contract additive and OpenAI-compatible where possible.
- Do not introduce dependencies on `livepeer-roboflow`; this repo must build as
  a standalone runner image.
- Use `florence-2-runner/src/florence_2_runner` for runtime code.
- Use `tests/` for route and helper coverage.
- Keep runtime model loading lazy so unit tests do not download weights.
