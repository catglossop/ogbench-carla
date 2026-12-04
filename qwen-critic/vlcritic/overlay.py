from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def action_centers(action: list[float] | np.ndarray) -> np.ndarray:
    """Convert Hx4 [scaled dx/dy, physical dx/dy] chunks to future ego positions."""
    chunks = np.asarray(action, dtype=np.float32).reshape(-1, 4)
    return np.cumsum(chunks[:, 2:4], axis=0)


def footprint_corners(
    center: np.ndarray, heading: float, length_m: float = 4.5, width_m: float = 1.9
) -> np.ndarray:
    local = np.asarray([
        [length_m / 2, width_m / 2], [length_m / 2, -width_m / 2],
        [-length_m / 2, -width_m / 2], [-length_m / 2, width_m / 2],
    ])
    c, s = math.cos(heading), math.sin(heading)
    rotation = np.asarray([[c, -s], [s, c]])
    return local @ rotation.T + center


def project_ground(
    points: np.ndarray, width: int, height: int, fov_deg: float = 110.0,
    camera_height_m: float = 2.0, camera_rear_offset_m: float = 1.5,
) -> np.ndarray:
    """Project ego-frame [forward, right] ground points into the SimLingo camera."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    focal = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    depth = points[:, 0] + camera_rear_offset_m
    pixels = np.full((len(points), 2), np.nan, dtype=np.float32)
    valid = depth > 0.1
    pixels[valid, 0] = width / 2.0 + focal * points[valid, 1] / depth[valid]
    pixels[valid, 1] = height / 2.0 + focal * camera_height_m / depth[valid]
    return pixels


def render_future_occupancy(
    image: Image.Image, action: list[float] | np.ndarray, *, fov_deg: float = 110.0,
    vehicle_length_m: float = 4.5, vehicle_width_m: float = 1.9,
) -> Image.Image:
    """Overlay future vehicle footprints and a time-direction center ribbon.

    Cyan is the earliest footprint and magenta is the latest. Each polygon depicts
    physical vehicle occupancy, and its numeral is the future chunk index.
    """
    base = image.convert("RGB")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    centers = action_centers(action)
    if not len(centers):
        return base
    directions = np.diff(np.vstack([np.zeros((1, 2), dtype=np.float32), centers]), axis=0)
    headings = np.arctan2(directions[:, 1], directions[:, 0])
    center_pixels = project_ground(centers, *base.size)
    valid_centers = [tuple(p) for p in center_pixels if np.isfinite(p).all()]
    if len(valid_centers) >= 2:
        draw.line(valid_centers, fill=(255, 255, 255, 210), width=max(2, base.width // 160))
    font = ImageFont.load_default()
    for i in range(len(centers) - 1, -1, -1):
        ratio = i / max(len(centers) - 1, 1)
        color = (int(30 + 225 * ratio), int(220 - 120 * ratio), int(255 - 40 * ratio))
        corners = footprint_corners(centers[i], float(headings[i]), vehicle_length_m, vehicle_width_m)
        polygon = project_ground(corners, *base.size)
        if not np.isfinite(polygon).all():
            continue
        points = [tuple(map(float, point)) for point in polygon]
        draw.polygon(points, fill=(*color, 60), outline=(*color, 235), width=max(1, base.width // 320))
        center = center_pixels[i]
        if np.isfinite(center).all() and -20 <= center[0] <= base.width + 20 and -20 <= center[1] <= base.height + 20:
            text = str(i + 1)
            box = draw.textbbox((0, 0), text, font=font, stroke_width=1)
            tw, th = box[2] - box[0], box[3] - box[1]
            draw.text((center[0] - tw / 2, center[1] - th / 2), text, font=font, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 230))
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
