"""Basic tests for the minimal 3v3 tactics environment."""

from __future__ import annotations

import numpy as np

from core.config import EnvironmentConfig
from envs.tactical_3v3_aec import Tactical3v3AECEnv
from envs.tactical_3v3_parallel import Tactical3v3ParallelEnv


def test_reset_observation_shapes() -> None:
    env = Tactical3v3AECEnv()
    env.reset(seed=7)

    observation = env.observe(env.agent_selection)
    assert observation["observation"]["self"].shape == (8,)
    assert observation["observation"]["allies"].shape == (2, 6)
    assert observation["observation"]["enemies"].shape == (3, 6)
    assert observation["action_mask"].shape == (11,)
    assert observation["action_mask"][0] == 1


def test_seeded_reset_is_reproducible() -> None:
    env_a = Tactical3v3AECEnv()
    env_b = Tactical3v3AECEnv()
    env_a.reset(seed=123)
    env_b.reset(seed=123)

    obs_a = env_a.observe("blue_0")
    obs_b = env_b.observe("blue_0")
    np.testing.assert_array_equal(obs_a["observation"]["self"], obs_b["observation"]["self"])
    np.testing.assert_array_equal(
        obs_a["observation"]["local_map"], obs_b["observation"]["local_map"]
    )
    np.testing.assert_array_equal(obs_a["action_mask"], obs_b["action_mask"])


def test_random_rollout_finishes() -> None:
    env = Tactical3v3AECEnv()
    rng = np.random.default_rng(5)
    env.reset(seed=5)

    safety_steps = 500
    for _ in range(safety_steps):
        if not env.agents:
            break
        agent = env.agent_selection
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue

        legal_actions = np.flatnonzero(env.action_mask(agent))
        env.step(int(rng.choice(legal_actions)))
    else:
        raise AssertionError("Episode did not finish within the safety step budget.")

    assert env.state is not None
    assert env.state.winner in {"blue", "red", None}


def test_aec_keeps_killed_agent_for_dead_step() -> None:
    config = EnvironmentConfig(
        base_hp=1,
        attack_damage=1,
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (0, 0),
            "blue_2": (0, 2),
            "red_0": (2, 1),
            "red_1": (6, 6),
            "red_2": (6, 4),
        },
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=3)

    red_0_attack_index = 5 + env.possible_agents.index("red_0")
    env.step(red_0_attack_index)

    assert env.terminations["red_0"] is True
    assert "red_0" in env.agents
    assert env.agent_selection == "red_0"

    dead_obs = env.observe("red_0")
    assert not np.any(dead_obs["action_mask"])

    env.step(None)

    assert "red_0" not in env.agents
    assert env.agent_selection == "blue_1"


def test_parallel_wrapper_steps() -> None:
    env = Tactical3v3ParallelEnv()
    rng = np.random.default_rng(9)
    observations, infos = env.reset(seed=9)

    assert set(observations) == set(env.agents)
    assert set(infos) == set(env.agents)

    for _ in range(10):
        if not env.agents:
            break
        actions = {
            agent: int(rng.choice(np.flatnonzero(observations[agent]["action_mask"])))
            for agent in env.agents
        }
        observations, rewards, terminations, truncations, infos = env.step(actions)
        assert set(rewards) == set(env.possible_agents)
        assert set(terminations) == set(env.possible_agents)
        assert set(truncations) == set(env.possible_agents)
        assert set(infos) == set(env.possible_agents)


def test_parallel_env_exposes_only_current_actor() -> None:
    env = Tactical3v3ParallelEnv()
    observations, infos = env.reset(seed=13)

    assert env.state is not None
    assert env.agents == [env.state.current_agent]
    assert set(observations) == {env.state.current_agent}
    assert set(infos) == {env.state.current_agent}
    assert np.any(observations[env.state.current_agent]["action_mask"])


def test_parallel_rollout_finishes() -> None:
    env = Tactical3v3ParallelEnv()
    rng = np.random.default_rng(11)
    observations, _ = env.reset(seed=11)

    for _ in range(100):
        if not env.agents:
            break
        actions = {
            agent: int(rng.choice(np.flatnonzero(observations[agent]["action_mask"])))
            for agent in env.agents
        }
        observations, term_rewards, terminations, truncations, _ = env.step(actions)
        assert set(term_rewards) == set(env.possible_agents)
        if all(terminations.values()) or all(truncations.values()):
            break
    else:
        raise AssertionError("Parallel rollout did not finish within the safety step budget.")

    assert env.state is not None
