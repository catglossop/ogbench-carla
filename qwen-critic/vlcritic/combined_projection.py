"""Single planned occupancy ribbon from native spatial geometry and timing."""
import numpy as np
from PIL import Image, ImageDraw

from vlcritic.native_action import decode_native_action
from vlcritic.overlay import footprint_corners, project_ground


def combined_trajectory(action):
    decoded = decode_native_action(action)
    distance = np.cumsum(decoded["timed_interval_speed_mps"] * .25)
    path = np.vstack([np.zeros(2), decoded["spatial_positions_m"]])
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    keep = np.r_[True, lengths > 1e-10]
    arc, path = arc[keep], path[keep]
    supported = distance <= arc[-1] + 1e-8
    positions = np.full((10, 2), np.nan)
    heading = np.zeros(10)
    if len(path) > 1:
        for axis in range(2):
            positions[supported, axis] = np.interp(distance[supported], arc, path[:, axis])
        segment = np.clip(np.searchsorted(arc, distance, side="right") - 1, 0, len(path)-2)
        tangent = path[segment+1] - path[segment]
        heading = np.arctan2(tangent[:, 1], tangent[:, 0])
    else:
        positions[supported] = 0
    # No planned travel means the ego stays in its current pose.
    heading[distance <= 1e-10] = 0
    return dict(time_seconds=decoded["time_seconds"], distance_m=distance,
                positions_m=positions, heading_rad=heading, supported=supported,
                spatial_horizon_m=float(arc[-1]))


def combined_action_text(action):
    result = combined_trajectory(action)
    items = []
    for t, d, p, valid in zip(result['time_seconds'], result['distance_m'], result['positions_m'], result['supported']):
        position = f"({p[0]:.2f},{p[1]:.2f})m" if valid else "position unknown beyond supplied path"
        items.append(f"{t:.2f}s: {position}, travel={d:.2f}m")
    return '; '.join(items)


def combined_trajectory_context(subtask, action, speed, routing_command=None,
                                include_current_speed=False):
    """Candidate context used by the frozen combined screen."""
    speed_line = f"Current speed: {speed:.2f} m/s\n" if include_current_speed else ""
    return (
        'The image shows the current driving scene. Colored numbered footprints show one combined planned trajectory: spatial waypoints determine path shape and temporal waypoints determine distance traveled at each time. '
        'Footprints are spaced by 0.25 seconds. Positions beyond the supplied spatial path are unknown, not stationary or safe. '
        'Coordinates in meters: x forward, y right.\nRouting command: '
        + str(routing_command or subtask) + '\nCandidate intent: ' + subtask
        + '\n' + speed_line + 'Combined trajectory: ' + combined_action_text(action)
    )


def clip_footprint_near_plane(corners, *, camera_rear_offset_m=1.5):
    """Keep the visible ground polygon instead of dropping straddling footprints.

    Match project_ground's camera and stay just inside its strict depth > .1
    test, including after its float32 conversion. Image bounds are clipped by PIL.
    """
    minimum_x = .10001 - camera_rear_offset_m
    points = np.asarray(corners, dtype=float).reshape(-1, 2)
    output = []
    if not len(points):
        return points
    previous = points[-1]
    for current in points:
        inside = current[0] >= minimum_x
        previous_inside = previous[0] >= minimum_x
        if inside != previous_inside:
            fraction = (minimum_x - previous[0]) / (current[0] - previous[0])
            output.append(previous + fraction * (current - previous))
        if inside:
            output.append(current)
        previous = current
    return np.asarray(output, dtype=float).reshape(-1, 2)


def render_combined_occupancy(image, action, *, clip_near_plane=False):
    result = combined_trajectory(action)
    base = image.convert('RGB'); layer = Image.new('RGBA', base.size, (0,0,0,0)); draw = ImageDraw.Draw(layer)
    pixels = project_ground(result['positions_m'], *base.size)
    for a,b in zip(pixels[:-1],pixels[1:]):
        if np.isfinite(a).all() and np.isfinite(b).all():
            draw.line([tuple(a),tuple(b)],fill=(255,255,255,210),width=max(2,base.width//160))
    for i in range(9,-1,-1):
        if not result['supported'][i]:continue
        corners = footprint_corners(result['positions_m'][i],result['heading_rad'][i])
        if clip_near_plane:
            corners = clip_footprint_near_plane(corners)
            if len(corners) < 3:
                continue
        polygon = project_ground(corners,*base.size)
        if not np.isfinite(polygon).all():continue
        ratio=i/9; color=(int(30+225*ratio),int(220-120*ratio),int(255-40*ratio))
        draw.polygon([tuple(p) for p in polygon],fill=(*color,60),outline=(*color,235),width=max(1,base.width//320))
        x,y=pixels[i]
        if np.isfinite([x,y]).all() and 0<=x<base.width and 0<=y<base.height:
            draw.text((float(x),float(y)),str(i+1),fill=(255,255,255,255),stroke_width=1,stroke_fill=(0,0,0,255))
    return Image.alpha_composite(base.convert('RGBA'),layer).convert('RGB')
