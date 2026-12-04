"""Test the FLUTE query and replay boundaries with a stub policy and scorer."""

from types import SimpleNamespace

import flute_agent
import jax
import numpy as np


def test_flute_queries_at_cadence_and_replays_the_selected_chunk(monkeypatch):
    queries = []
    draws = iter(range(1, 5))

    def score(_frame, chunks, _labels, _direction, _speed, _route, **kwargs):
        queries.append(chunks.copy())
        return {'choice': 1}

    monkeypatch.setattr(flute_agent, 'QwenActionSelector', lambda _url: SimpleNamespace(select_candidate=score))
    actor = SimpleNamespace(
        decode_last_batch_subtasks=lambda: ['keep driving'],
        _current_ego_pose=lambda: np.array([1, 2, 3]),
        replay_action_chunk_from_pose=lambda chunk, pose, tick: chunk + pose[0] + tick,
    )
    agent = flute_agent.FluteAgent(
        {'action_horizon': 1, 'actor_action_dim': 4, 'vla_action_dim': 4},
        actor,
        lambda _obs, _noise: np.full((1, 4), next(draws)),
        url='unused',
        num_candidates=2,
        cadence=2,
        label_source='subtask',
        max_attempts=1,
        batch_candidates=False,
        include_brake=False,
    )
    actions = [
        agent.act(
            jax.random.PRNGKey(tick),
            np.zeros(1),
            {},
            get_frame=lambda _raw: np.zeros((1, 1, 3)),
            route='test-route',
            episode_count=0,
            episode_steps=tick,
        )
        for tick in range(3)
    ]
    assert len(queries) == 2
    assert [action[1] is not None for action in actions] == [True, False, True]
    np.testing.assert_array_equal(actions[0][0], queries[0][1])
    np.testing.assert_array_equal(actions[1][0], queries[0][1] + 2)
    np.testing.assert_array_equal(actions[2][0], queries[1][1])
