#!/usr/bin/env python3
"""HTTP best-of-N critic service backed by a frozen, zero-shot Qwen model."""
from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

from vlcritic.prepared_scenes import PreparedScenes
from vlcritic.bon import choose
from vlcritic.inference_compile import configure_inference_compile
from vlcritic.inference_kernels import configure_inference_kernels
from vlcritic.zero_shot import ZeroShotQwenCritic
from vlcritic.inputs import candidate_sample
from vlcritic.native_action import ACTION_REPRESENTATION
from vlcritic.prompt_profiles import PROFILES

SCENE_PROFILES = ("scene_categories_v1", "scene_criteria_v2")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--include-current-speed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--context-prefix", default="")
    parser.add_argument("--prompt-profile", choices=PROFILES, default="scene_criteria_v2")
    parser.add_argument("--action-representation", choices=[ACTION_REPRESENTATION], default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--capture-requests", type=Path, default=None,
                        help="Optional local directory for exact score requests.")
    parser.add_argument("--risk-threshold", type=float, default=0.70)
    parser.add_argument("--crash-threshold", type=float, default=None,
                        help="Optional crash acceptance threshold; defaults to --risk-threshold.")
    parser.add_argument("--offroad-threshold", type=float, default=None,
                        help="Optional off-road acceptance threshold; defaults to --risk-threshold.")
    parser.add_argument("--traffic-threshold", type=float, default=None,
                        help="Optional traffic-violation acceptance threshold; defaults to --risk-threshold.")
    parser.add_argument("--goal-weight", type=float, default=1.0)
    parser.add_argument("--progress-weight", type=float, default=5.0)
    parser.add_argument("--correctness-weight", type=float, default=0.0)
    parser.add_argument("--risk-weight", type=float, default=2.0)
    parser.add_argument("--crash-weight", type=float, default=1.0)
    parser.add_argument("--offroad-weight", type=float, default=1.0)
    parser.add_argument("--traffic-weight", type=float, default=1.0)
    parser.add_argument("--gpu-memory-gib", type=int, default=None,
                        help="GPU weight budget; offload remaining weights to CPU.")
    parser.add_argument("--gpu-memory-fraction", type=float, default=None)
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=False,
                        help="Opt in to compiling Qwen forward calls; first-call compilation adds latency.")
    args = parser.parse_args()

    placement = {"device_map": "auto"}
    if args.gpu_memory_gib is not None:
        if args.gpu_memory_gib <= 0:
            parser.error("GPU weight budget must be positive")
        placement["max_memory"] = {0: f"{args.gpu_memory_gib}GiB", "cpu": "128GiB"}
    if args.gpu_memory_fraction is not None:
        if not 0 < args.gpu_memory_fraction <= 1:
            parser.error("GPU memory fraction must be in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    if args.prompt_profile == "category_crash_compliance_horizon" and args.action_representation is None:
        parser.error("Horizon profile requires native action representation")

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    processor.image_processor.size = {
        "shortest_edge": 224 * 224,
        "longest_edge": args.image_size**2,
    }
    model_config = AutoConfig.from_pretrained(args.model)
    configure_inference_kernels(model_config, "torch")
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True, config=model_config, **placement
    )
    model.requires_grad_(False)
    model.eval()
    compile_status = configure_inference_compile(model, enabled=args.torch_compile)
    print("[QWEN-COMPILE] " + json.dumps(compile_status), flush=True)
    device = model.get_input_embeddings().weight.device
    action_representation = args.action_representation
    critic = ZeroShotQwenCritic(
        model, processor, device, include_current_speed=args.include_current_speed,
        context_prefix=args.context_prefix, prompt_profile=args.prompt_profile,
    )
    model_lock = threading.Lock()
    prepared_scenes = PreparedScenes()
    decision = {
        "risk_threshold": args.risk_threshold,
        "crash_threshold": args.crash_threshold,
        "offroad_threshold": args.offroad_threshold,
        "traffic_threshold": args.traffic_threshold,
        "goal_weight": args.goal_weight,
        "progress_weight": args.progress_weight,
        "correctness_weight": args.correctness_weight,
        "risk_weight": args.risk_weight,
        "crash_weight": args.crash_weight,
        "offroad_weight": args.offroad_weight,
        "traffic_weight": args.traffic_weight,
    }

    def describe(frame):
        from vlcritic.scene_format import describe_frames
        return describe_frames(model, processor, [frame], use_adapter=True,
                               prompt_profile=critic.prompt_profile)[0]

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status: int, body: dict):
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_json(200, {
                "ok": True, "model": args.model, "adapter": None,
                "torch_compile": compile_status,
                "include_current_speed": critic.include_current_speed,
                "context_prefix": critic.context_prefix,
                "prompt_profile": critic.prompt_profile,
                "traffic_rule_context": "original" if critic.prompt_profile == "scene_criteria_v2" else None,
                "action_representation": action_representation,
                "gpu_memory_gib": args.gpu_memory_gib,
                "gpu_memory_fraction": args.gpu_memory_fraction,
                "prepare_scene": critic.prompt_profile in SCENE_PROFILES,
                "decision": decision,
            })

        def do_POST(self):
            if self.path not in {"/score", "/prepare_scene"}:
                self.send_error(404)
                return
            try:
                request_started = time.perf_counter()
                length = int(self.headers["Content-Length"])
                request = json.loads(self.rfile.read(length))
                frame = Image.open(io.BytesIO(base64.b64decode(request["image_jpeg"]))).convert("RGB")
                decode_done = time.perf_counter()
                route = str(request.get("route") or "online")
                if self.path == "/prepare_scene":
                    if critic.prompt_profile not in SCENE_PROFILES:
                        raise ValueError("Scene preparation requires a scene prompt profile")
                    with model_lock:
                        lock_acquired = time.perf_counter()
                        description = describe(frame)
                    token = prepared_scenes.put(request["image_jpeg"], route, description)
                    self.send_json(200, {"scene_token": token, "timings": {
                        "prepare_wait_s": lock_acquired - decode_done,
                        "prepare_description_s": time.perf_counter() - lock_acquired,
                        "prepare_total_s": time.perf_counter() - request_started,
                    }})
                    return
                actions = request["actions"]
                subtasks = request["subtasks"]
                routing_command = str(request.get("routing_command") or "follow the route")
                speed = float(request.get("speed", 0.0))
                if len(actions) != len(subtasks) or not actions:
                    raise ValueError("actions and subtasks must have the same nonzero length")
                if args.capture_requests is not None:
                    args.capture_requests.mkdir(parents=True, exist_ok=True)
                    # Preserve the original JPEG and full chunks for offline replay.
                    capture_path = args.capture_requests / f"request-{time.time_ns()}.json"
                    with capture_path.open("x") as capture_file:
                        # Tokens are single-use; captured requests must remain replayable.
                        json.dump({k: v for k, v in request.items() if k != "scene_token"}, capture_file)
                prepared_description = None
                if request.get("scene_token"):
                    prepared_description = prepared_scenes.take(
                        request["scene_token"], request["image_jpeg"], route)
                render_started = time.perf_counter()
                with model_lock:
                    lock_acquired = time.perf_counter()
                    samples = [
                        candidate_sample(frame, action, subtask, routing_command,
                                         speed, action_representation)
                        for action, subtask in zip(actions, subtasks)
                    ]
                    overlays_done = time.perf_counter()
                    description = prepared_description
                    if critic.prompt_profile in SCENE_PROFILES:
                        if description is None:
                            description = describe(frame)
                        for sample in samples:
                            sample["scene_observation"] = description["text"]
                    render_done = time.perf_counter()
                    use_prefix_cache = bool(request.get("prefix_cache", True))
                    score_fn = critic.score_batch_cached if use_prefix_cache else critic.score_batch
                    outputs = score_fn(samples, style="evidence")
                    scores = [output.scores for output in outputs]
                best, accepted, utility = choose(
                    scores,
                    args.risk_threshold,
                    goal_weight=args.goal_weight,
                    progress_weight=args.progress_weight,
                    correctness_weight=args.correctness_weight,
                    risk_weight=args.risk_weight,
                    crash_weight=args.crash_weight,
                    offroad_weight=args.offroad_weight,
                    traffic_weight=args.traffic_weight,
                    crash_threshold=args.crash_threshold,
                    offroad_threshold=args.offroad_threshold,
                    traffic_threshold=args.traffic_threshold,
                )
                response = {
                    "choice": best,
                    "accepted": accepted,
                    "utility": utility,
                    "scores": scores,
                    "scene_description": description,
                    "decision": decision,
                    "timings": {
                        "request_decode_s": decode_done - request_started,
                        "render_s": render_done - render_started,
                        "lock_wait_s": lock_acquired - render_started,
                        "overlay_s": overlays_done - lock_acquired,
                        "description_s": render_done - overlays_done,
                        "description_prepared": prepared_description is not None,
                        "prefix_cache": use_prefix_cache,
                        **critic.last_batch_timings,
                    },
                }
                response["timings"]["server_total_s"] = time.perf_counter() - request_started
                self.send_json(200, response)
            except Exception as exc:  # noqa: BLE001
                print(f"[bon-server] request failed: {exc!r}", flush=True)
                self.send_json(500, {"error": repr(exc)})

        def log_message(self, format, *values):
            print(f"[bon-server] {self.address_string()} {format % values}", flush=True)

    print(f"serving {args.model} zero-shot on {args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
