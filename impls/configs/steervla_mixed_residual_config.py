"""Residual SAC over frozen InternVL2 HL + Pi05 action expert."""
from __future__ import annotations

import os
import sys

from configs.steervla_residual_config import get_config as get_residual_config


def get_config():
    config = get_residual_config()
    actor = config.steervla
    actor.checkpoint = os.environ.get("OPENPI_CHECKPOINT", "")
    actor.hl_provider = "internvl2"
    actor.hl_checkpoint = os.environ.get("STEERVLA_HL_CHECKPOINT", "")
    actor.simlingo_source_root = os.environ.get("SIMLINGO_SOURCE_ROOT", "")
    actor.hl_python = os.environ.get("STEERVLA_HL_PYTHON", sys.executable)
    return config
