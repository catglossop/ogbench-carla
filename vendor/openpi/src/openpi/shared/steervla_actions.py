import numpy as np


def denormalize_actions(
    actions: np.ndarray,
    action_dim: int,
    output_action_format: str | None = None,
) -> np.ndarray:
    """Reverse the normalization applied in steervla_rlds_dataset.py."""
    actions = actions[..., :action_dim]

    if output_action_format in (
        "delta_speed_t_delta_course_t_delta_course_space",
        "DELTA_SPEED_T_DELTA_COURSE_T_DELTA_COURSE_SPACE",
    ):
        out = np.empty_like(actions)
        out[..., 0] = actions[..., 0] * 10.0
        out[..., 1] = actions[..., 1] * 180.0
        out[..., 2] = actions[..., 2] * 180.0
        return out

    if output_action_format in (
        "delta_xy_t_delta_xy_space",
        "DELTA_XY_T_DELTA_XY_SPACE",
    ):
        out = np.empty_like(actions)
        out[..., :2] = actions[..., :2] * 7.0
        out[..., 2:] = actions[..., 2:]
        return out

    if output_action_format in (
        "delta_xy_t_delta_course_space",
        "DELTA_XY_T_DELTA_COURSE_SPACE",
    ):
        out = np.empty_like(actions)
        out[..., :2] = actions[..., :2] * 7.0
        out[..., 2] = actions[..., 2] * 180.0
        return out

    # Default nuScenes format: [delta_speed/10, course/180, ...]
    out = np.empty_like(actions)
    out[..., 0] = actions[..., 0] * 10.0
    out[..., 1] = actions[..., 1] * 180.0
    if action_dim > 2:
        out[..., 2:] = actions[..., 2:] * 15.0
    return out
