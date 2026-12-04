# Zero-shot Qwen best-of-N driving critic

## Install

```bash
uv sync --locked
```

## Prompt format 1: `scene_criteria_v2`

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_bon.py \
  --model Qwen/Qwen3.8-27B --port 18765 \
  --prompt-profile scene_criteria_v2 --image-size 512 \
  --action-representation native_delta_xy_t_delta_xy_space \
  --no-include-current-speed --context-prefix '' --no-torch-compile \
  --risk-threshold 1.01 --risk-weight 1 \
  --crash-weight 1 --offroad-weight 0.5 --traffic-weight 0.5 \
  --goal-weight 0.5 --progress-weight 1 --correctness-weight 0.5 \
  --crash-threshold 0.8 --offroad-threshold 0.8 --traffic-threshold 0.8
```

## Prompt format 2: two-stage collision prompt

Prompts: [`prompts/wall_transfer_20260922.json`](prompts/wall_transfer_20260922.json).

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_wall_transfer_bon.py \
  --model Qwen/Qwen3.8-27B --port 18765 \
  --prompt-profile scene_criteria_v2 --image-size 512 \
  --action-representation native_delta_xy_t_delta_xy_space \
  --no-include-current-speed --context-prefix '' --no-torch-compile \
  --risk-weight 1 \
  --crash-weight 8 --offroad-weight 0.5 --traffic-weight 0.5 \
  --goal-weight 0.5 --progress-weight 1 --correctness-weight 0.5 \
  --crash-threshold 0.8 --offroad-threshold 0.8 --traffic-threshold 0.8
```

## Query the critic

```bash
curl -fsS http://127.0.0.1:18765/health
```

`POST /score` with JSON `{"image_jpeg": <base64 JPEG>, "actions": [[40 floats], ...],
"subtasks": [str, ...], "routing_command": str, "route": str}` returns the selected
`choice`, per-candidate `scores`, `accepted`, `utility` and the `scene_description`.
Optionally, `POST /prepare_scene` with `image_jpeg` and `route` first, then pass the
returned `scene_token` to `/score` to reuse the scene description.
