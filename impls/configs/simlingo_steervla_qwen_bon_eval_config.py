"""Frozen InternVL2 policy with FLUTE best-of-N candidate selection."""

from ml_collections import ConfigDict

from configs.simlingo_steervla_cast_relabel_train_config import apply_simlingo_steervla


def get_config():
    config = ConfigDict(
        dict(
            agent_name="flute",
            online_training_mode="rl",
            observation_mode="state",
            enable_updates=False,
            training_gpu_rank=0,
            warmup_steps=0,
            noise_scale=1.0,
            action_horizon=10,
            actor_action_dim=32,
            vla_action_horizon=10,
            vla_action_dim=4,
            steervla=dict(
                enabled=True,
                action_horizon=10,
                action_dim=4,
                use_pi_action_chunk_for_env=True,
                output_action_format="DELTA_XY_T_DELTA_XY_SPACE",
                actions_per_cot=5,
                proprio_norm=False,
            ),
        )
    )
    actor = apply_simlingo_steervla(config.steervla)
    actor.cot_temperature = 1.0
    return config
