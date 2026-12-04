"""Frozen InternVL2 hierarchical planner + pi05 6000 backbone/action expert."""
import os
import sys
from configs.steervla_rollout_job2_eaf004_no_ego_history import get_config as base_config


def get_config():
    config = base_config()
    config.steervla.hl_provider = 'internvl2'
    config.steervla.hl_checkpoint = os.environ.get("STEERVLA_HL_CHECKPOINT", "")
    config.steervla.simlingo_source_root = os.environ.get("SIMLINGO_SOURCE_ROOT", "")
    config.steervla.hl_python = os.environ.get("STEERVLA_HL_PYTHON", sys.executable)
    config.steervla.actions_per_model_query = 3
    config.steervla.debug_noise = False
    return config
