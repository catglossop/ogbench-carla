"""Frozen InternVL2 planner with a pi0.5 action expert."""
import os
import sys
from configs.steervla_rollout_base import rollout_only_config


def get_config():
    config = rollout_only_config(
        gpu_rank=0,
        checkpoint=os.environ.get("OPENPI_CHECKPOINT", ""),
        actor_config=os.environ.get(
            "OPENPI_ACTOR_CONFIG", "pi05_steervla_cot_simplified_reasoning_no_ego_history"
        ),
        include_ego_history=False,
    )
    config.steervla.hl_provider = 'internvl2'
    config.steervla.hl_checkpoint = os.environ.get("STEERVLA_HL_CHECKPOINT", "")
    config.steervla.hl_python = os.environ.get("STEERVLA_HL_PYTHON", sys.executable)
    config.steervla.actions_per_model_query = 3
    config.steervla.debug_noise = False
    return config
