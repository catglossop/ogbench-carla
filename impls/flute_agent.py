"""Inference-only best-of-N agent for FLUTE."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from qwen_bon_selector import QwenActionSelector
from subtask_diversity import DIVERSITY_JACCARD_THRESHOLD, diversity_score, subtask_categories
from vlas.batched_candidates import candidate_labels


@dataclasses.dataclass
class FluteDecision:
    frame: np.ndarray
    chunks: np.ndarray
    subtasks: list[str]
    routing_command: str
    speed: float
    result: dict


class FluteAgent:
    def __init__(
        self,
        config,
        actor,
        sample_fn,
        *,
        url,
        num_candidates,
        cadence,
        label_source,
        max_attempts,
        batch_candidates,
        include_brake,
    ):
        self.actor = actor
        self.vla_sample_fn = sample_fn
        self.selector = QwenActionSelector(url)
        self.num_candidates = max(1, int(num_candidates))
        self.cadence = max(1, int(cadence))
        self.label_source = label_source
        self.max_attempts = max(1, int(max_attempts))
        self.batch_candidates = batch_candidates
        self.include_brake = include_brake
        self.action_horizon = int(config.get('vla_action_horizon', config.get('action_horizon', 10)))
        self.action_dim = int(config.get('vla_action_dim', 4))
        self.noise_horizon = int(config.get('action_horizon', self.action_horizon))
        self.noise_dim = int(config.get('actor_action_dim', 32))
        self.noise_scale = float(config.get('noise_scale', 1.0))
        self.reset()

    def reset(self):
        self._chunk = None
        self._query_pose = None
        self._step = 0

    def _action_layout(self, actions):
        x = jnp.asarray(actions, dtype=jnp.float32)
        ah = self.action_horizon
        ad = self.action_dim
        flat_env = ah * ad

        if x.ndim == 3:
            return x[:, :ah, :ad].reshape(x.shape[0], flat_env)
        if x.ndim == 2:
            if x.shape[-1] == flat_env:
                return x
            model_flat = self.noise_horizon * self.noise_dim
            if x.shape[-1] == model_flat:
                chunk = x.reshape(x.shape[0], self.noise_horizon, self.noise_dim)
                return chunk[:, :ah, :ad].reshape(x.shape[0], flat_env)
            if x.shape[-1] == ah * self.noise_dim:
                chunk = x.reshape(x.shape[0], ah, self.noise_dim)
                return chunk[:, :, :ad].reshape(x.shape[0], flat_env)

        raise ValueError(
            f'Cannot clip actions shape {tuple(x.shape)} to env flat dim {flat_env} '
            f'(vla_action_horizon={ah}, vla_action_dim={ad}).'
        )

    def _sample_candidates(self, subkey, obs, obs_raw, *, episode_count, episode_steps):
        n = self.num_candidates
        max_attempts = max(1, self.max_attempts)
        label_source = self.label_source
        if self.batch_candidates and max_attempts == 1:
            from vlas.batched_candidates import (
                BatchedCandidateValidationError,
                sample_batched_policy_candidates,
            )

            try:
                return sample_batched_policy_candidates(
                    actor=self.actor,
                    raw=obs_raw,
                    rng=subkey,
                    num_candidates=n,
                    model_noise_dim=self.noise_horizon * self.noise_dim,
                    env_action_dim=self.action_horizon * self.action_dim,
                    noise_scale=self.noise_scale,
                    label_source=label_source,
                    episode_index=episode_count,
                    episode_step=episode_steps,
                )
            except BatchedCandidateValidationError as exc:
                # An overflowed/empty CoT or unit/shape mismatch is recoverable by
                # drawing the candidates through the existing checked batch-1 path.
                # Runtime/JAX failures intentionally propagate instead of masking an
                # unhealthy backend and pretending the optimization was successful.
                print(
                    f'[best-of-N] batched policy candidates invalid ({exc}); '
                    'falling back to sequential sampling for this decision.',
                    flush=True,
                )
        reset_cache = getattr(self.vla_sample_fn, 'reset_action_cache', None)
        reset_cache = getattr(self.actor, 'reset_candidate_cache', reset_cache)
        chunks: list[np.ndarray] = []
        subtasks: list[str] = []
        accepted_cats: list[frozenset] = []
        rng_local = subkey
        for slot in range(n):
            best = None
            best_score = -1.0
            attempts = 1 if slot == 0 else max_attempts
            for _attempt in range(attempts):
                rng_local, sub = jax.random.split(rng_local)
                if reset_cache is not None:
                    # Force a fresh CoT + action sample per draw; the actor otherwise
                    # caches one action chunk per env-step cadence, which would make
                    # every draw identical.
                    reset_cache()
                noise = jax.random.normal(sub, (1, self.noise_horizon * self.noise_dim))
                noise = jax.numpy.tanh(noise) * self.noise_scale
                chunk_jax = self._action_layout(jax.numpy.asarray(self.vla_sample_fn(obs[None], noise)))
                chunk_np = np.asarray(jax.device_get(chunk_jax[0]), dtype=np.float32)
                decode = (
                    self.actor.decode_last_batch_reasoning
                    if label_source == 'commentary'
                    else self.actor.decode_last_batch_subtasks
                )
                subtask = candidate_labels(decode(), 1, label_source)[0]
                cats = subtask_categories(subtask)
                score = diversity_score(cats, accepted_cats)
                if score > best_score:
                    best, best_score = (chunk_np, subtask, cats), score
                if score >= (1.0 - DIVERSITY_JACCARD_THRESHOLD):
                    break
            chunk_np, subtask, cats = best
            chunks.append(chunk_np)
            subtasks.append(subtask)
            accepted_cats.append(cats)
        return np.stack(chunks, axis=0), subtasks

    def act(self, subkey, obs, obs_raw, *, get_frame, route, episode_count, episode_steps):
        """Replay a held chunk or score a fresh batch and return the chosen chunk."""
        if self._chunk is not None and self._step < self.cadence:
            action = self.actor.replay_action_chunk_from_pose(self._chunk, self._query_pose, self._step)
            self._step += 1
            return np.asarray(action, dtype=np.float32), None

        chunks, subtasks = self._sample_candidates(
            subkey, obs, obs_raw, episode_count=episode_count, episode_steps=episode_steps
        )
        if self.include_brake:
            chunks = np.concatenate([chunks, np.zeros_like(chunks[:1])])
            subtasks.append(
                'The vehicle smoothly decelerates to a stop, normally following the route.'
                if self.label_source == 'subtask'
                else 'Follow the route. Remain stopped to stay behind the black car that is to the front.'
            )
        frame = get_frame(obs_raw)
        direction = str(obs_raw.get('routing_command') or 'follow the route')
        state = np.asarray(obs_raw.get('state', []), dtype=np.float32).reshape(-1)
        speed = float(state[15]) if state.size > 15 else 0.0
        result = self.selector.select_candidate(
            frame,
            chunks,
            subtasks,
            direction,
            speed,
            route,
            fallback_index=len(subtasks) - 1 if self.include_brake else None,
        )
        self._chunk = chunks[int(result['choice'])]
        self._query_pose = self.actor._current_ego_pose()
        self._step = 1
        return self._chunk, FluteDecision(frame, chunks, subtasks, direction, speed, result)
