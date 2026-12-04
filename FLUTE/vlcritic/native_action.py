"""Explicit decoding of SteerVLA delta_xy_t_delta_xy_space actions.

Spatial waypoints have no timestamps; neither channel is a simulated closed-loop rollout.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from vlcritic.overlay import project_ground

ACTION_REPRESENTATION = "native_delta_xy_t_delta_xy_space"


def decode_native_action(action: list[float] | np.ndarray) -> dict[str, np.ndarray | float]:
    chunks = np.asarray(action, dtype=np.float64)
    if chunks.size != 40 or not np.isfinite(chunks).all():
        raise ValueError("Expected one finite, complete 10x4 native action chunk")
    chunks = chunks.reshape(10, 4)
    timed_deltas = chunks[:, :2] * 7.0
    timed_positions = np.cumsum(timed_deltas, axis=0)
    spatial_positions = np.cumsum(chunks[:, 2:], axis=0)
    return {
        "time_seconds": np.arange(1, 11) * 0.25,
        "timed_positions_m": timed_positions,
        "timed_interval_speed_mps": np.linalg.norm(timed_deltas, axis=1) / 0.25,
        "spatial_positions_m": spatial_positions,
        # Match the current 20Hz, data_save_freq=5, wp_dilation=1 PID.
        "controller_desired_speed_mps": float(np.linalg.norm(timed_positions[2] - timed_positions[0]) * 2.0),
    }


def native_action_text(action: list[float] | np.ndarray) -> str:
    decoded = decode_native_action(action)
    timed = decoded["timed_positions_m"]
    spatial = decoded["spatial_positions_m"]
    times = decoded["time_seconds"]
    speeds = decoded["timed_interval_speed_mps"]
    lines = [
        "Coordinates are ego-relative meters: x forward, y right.",
        "Timed waypoints specify planned motion at 0.25-second intervals; "
        "spatial waypoints specify the steering path and are not timestamps.",
        "Timed waypoints (position; preceding interval average speed):",
    ]
    lines.extend(f"{t:.2f}s: x={p[0]:+.3f}, y={p[1]:+.3f}; {v:.3f} m/s"
                 for t, p, v in zip(times, timed, speeds))
    lines.append("Spatial steering waypoints (ordered positions):")
    lines.extend(f"{i+1}: x={p[0]:+.3f}, y={p[1]:+.3f}" for i, p in enumerate(spatial))
    return "\n".join(lines)


def render_native_paths(image: Image.Image, action: list[float] | np.ndarray) -> Image.Image:
    """Diagnostic projection of both channels, without inventing a fused rollout.

    Uses the same level-ground/camera assumptions as the dataset renderer.
    T labels are seconds; S labels are spatial waypoint indices.
    """
    decoded = decode_native_action(action)
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    for positions, color, prefix in (
        (decoded["spatial_positions_m"], (255, 170, 30), "S"),
        (decoded["timed_positions_m"], (30, 230, 255), "T"),
    ):
        pixels = project_ground(np.vstack([np.zeros(2), positions]), *result.size)
        for a, b in zip(pixels[:-1], pixels[1:]):
            if np.isfinite(a).all() and np.isfinite(b).all():
                draw.line([tuple(a), tuple(b)], fill=color, width=3)
        for i, point in enumerate(pixels[1:]):
            if np.isfinite(point).all() and 0 <= point[0] < result.width and 0 <= point[1] < result.height:
                x, y = map(float, point)
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
                label = f"T{(i+1)*.25:.2f}s" if prefix == "T" else f"S{i+1}"
                draw.text((x+4, y), label, fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
    draw.rectangle((0, 0, result.width, 23), fill=(0, 0, 0))
    draw.text((5, 5), "Cyan T: timed waypoints | Orange S: spatial steering path", fill=(255,255,255))
    return result
