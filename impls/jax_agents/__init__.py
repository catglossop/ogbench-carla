"""JAX agents used by CARLA policy training and evaluation."""

from .dsrl import DSRLAgent
from .sac_residual import SACResidualAgent

agents = {
    "dsrl": DSRLAgent,
    "sac_residual": SACResidualAgent,
}
