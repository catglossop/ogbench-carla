"""Collect relabeled high-level examples from a frozen driving policy."""

import os

from configs.steervla_cast_relabel_config import get_config as get_cast_relabel_config


def get_config():
    config = get_cast_relabel_config()

    # ── (1) Pure rollout: no gradients, anywhere, ever. ──────────────────────────────────
    # The master switch alone is enough (each per-kind switch is ANDed with it), but the
    # per-kind ones are set too so a later edit to the master can't silently enable training.
    config.enable_updates = False
    config.enable_updates_rl = False
    config.enable_updates_bc = False
    config.enable_updates_bc_hl = False
    # Never leave the rollout policy: with updates off this only controls the warmup print,
    # but a huge value also guards against any future path that gates on it.
    config.warmup_steps = 10**9

    # Inference-only SteerVLA: no OpenPI TrainState, no optimizer state, no HL gradient buffers.
    # This is what frees the HL GPU during collection.
    config.steervla.load_trainable_params = False
    config.steervla.hl_training_gpu_rank = -1
    # HL replay pools are a *training*-time mixture knob; collection reads no replay data.
    config.steervla.hl_replay_pools = []
    config.steervla.hl_replay_root = ""
    config.steervla.hl_checkpoint_dir = ""

    # ── (2) Write everything the offline converter needs. ────────────────────────────────
    config.cast_relabel.store_hl_dataset = True
    # Keep GOOD/unlabeled chunks too: offline training wants both the corrective (BAD ->
    # replacement subtask) and the reinforcing (GOOD -> original subtask) halves, and the
    # BAD/GOOD balance is chosen at *training* time by the RLDS mixture weights rather than
    # being baked into what we bothered to save.
    config.cast_relabel.store_good_chunks = True
    config.cast_relabel.hl_action_dim = config.steervla.action_dim
    # Per-step [speed_mps, yaw_deg] history stored with each sample. 4 matches the SimLingo RLDS
    # ``observation/ego_hist`` length, so one corpus can feed either the ego-history or the
    # no-ego-history OpenPI config without recollecting.
    config.cast_relabel.ego_history_len = 4
    # Shared corpus root: <root>/<exp_name>/<window tag>/{sample_*.npz, hl_samples.json}.
    # Point every collection run at the same root and convert them together.
    config.cast_relabel.hl_dataset_root = os.environ.get("STEERVLA_HL_DATASET_ROOT", "")
    # Debug videos cost a wandb upload per window; keep them on for a collection run since the
    # annotated GOOD/BAD overlays are the only cheap way to audit label quality at scale.
    config.cast_relabel.debug = True
    config.cast_relabel.debug_task = False
    # Review one window per this many env steps. Windows are the unit of VLM cost: at 150 steps
    # a 20k-step budget is ~133 window reviews (~15 chunks each).
    config.cast_relabel.query_every_n_episode_steps = 150
    config.cast_relabel.query_on_episode_end = True

    return config
