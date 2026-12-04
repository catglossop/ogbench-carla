"""Shared rendering contract for raw, unaugmented driving camera images."""
from vlcritic.native_action import ACTION_REPRESENTATION
from vlcritic.combined_projection import render_combined_occupancy
from vlcritic.overlay import render_future_occupancy


def candidate_sample(frame, action, subtask, routing_command, speed,
                     action_representation=None):
    if action_representation not in (None, ACTION_REPRESENTATION):
        raise ValueError(f"Unknown action representation: {action_representation}")
    render = render_combined_occupancy if action_representation else render_future_occupancy
    sample = dict(image=render(frame, action), action=action,
                  subtask=subtask or "follow the driving route safely",
                  routing_command=routing_command, speed=speed)
    if action_representation:
        sample.update(action_representation=action_representation,
                      image_representation='combined_native_occupancy_v1')
    return sample
