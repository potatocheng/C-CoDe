"""High-value correctness and reproducibility tests for the 3v3 tactics env."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from pettingzoo.test import api_test, parallel_api_test

from core.config import EnvironmentConfig
from core.engine import blank_observation
from envs.tactical_3v3_aec import Tactical3v3AECEnv
from envs.tactical_3v3_parallel import Tactical3v3ParallelEnv

ATTACK_OFFSET = 5
MOVE_ACTIONS = {"up": 1, "down": 2, "left": 3, "right": 4}


def move_action(direction: str) -> int:
    return MOVE_ACTIONS[direction]


def attack_action(env: Tactical3v3AECEnv, target_id: str) -> int:
    return ATTACK_OFFSET + env.possible_agents.index(target_id)


def state_snapshot(env: Tactical3v3AECEnv) -> dict[str, object]:
    assert env.state is not None
    return {
        "agents": tuple(env.agents),
        "agent_selection": env.agent_selection,
        "current_agent": env.state.current_agent,
        "turn_count": env.state.turn_count,
        "step_count": env.state.step_count,
        "winner": env.state.winner,
        "outcome": env.state.outcome,
        "blocked_tiles": tuple(sorted(env.state.map_state.blocked_tiles)),
        "units": {
            unit_id: {
                "position": unit.position,
                "hp": unit.hp,
                "alive": unit.alive,
                "camp": unit.camp,
            }
            for unit_id, unit in env.state.units.items()
        },
        "terminations": tuple(sorted(env.terminations.items())),
        "truncations": tuple(sorted(env.truncations.items())),
    }


def rollout_snapshot(
    env: Tactical3v3AECEnv, action_sequence: list[int | None]
) -> dict[str, object]:
    for action in action_sequence:
        if not env.agents:
            break
        env.step(action)
    return state_snapshot(env)


def collect_deterministic_action_sequence(
    env: Tactical3v3AECEnv, max_steps: int = 24
) -> list[int | None]:
    actions: list[int | None] = []
    for _ in range(max_steps):
        if not env.agents:
            break
        agent = env.agent_selection
        assert agent is not None
        if env.terminations.get(agent, False) or env.truncations.get(agent, False):
            action = None
        else:
            legal_actions = np.flatnonzero(env.action_mask(agent))
            action = int(legal_actions[-1])
        actions.append(action)
        env.step(action)
    return actions


def make_mask_test_env(config: EnvironmentConfig) -> Tactical3v3AECEnv:
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)
    return env


def test_reset_is_reproducible_for_same_seed() -> None:
    env_a = Tactical3v3AECEnv()
    env_b = Tactical3v3AECEnv()

    env_a.reset(seed=123)
    env_b.reset(seed=123)

    assert state_snapshot(env_a) == state_snapshot(env_b)
    np.testing.assert_array_equal(
        env_a.observe(env_a.agent_selection)["action_mask"],
        env_b.observe(env_b.agent_selection)["action_mask"],
    )


def test_reset_with_different_seeds_keeps_structure_legal() -> None:
    env = Tactical3v3AECEnv()

    env.reset(seed=1)
    snapshot_a = state_snapshot(env)
    env.reset(seed=999)
    snapshot_b = state_snapshot(env)

    for snapshot in (snapshot_a, snapshot_b):
        assert snapshot["agent_selection"] == "blue_0"
        assert snapshot["turn_count"] == 0
        assert snapshot["step_count"] == 0
        assert snapshot["outcome"] == "ongoing"
        assert len(snapshot["units"]) == 6

    observation = env.observe(env.agent_selection)
    assert observation["observation"]["self"].shape == (8,)
    assert observation["observation"]["allies"].shape == (2, 6)
    assert observation["observation"]["enemies"].shape == (3, 6)
    assert observation["action_mask"].shape == (11,)


def test_spawn_positions_are_in_bounds_not_blocked_and_non_overlapping() -> None:
    config = EnvironmentConfig()
    occupied_positions: set[tuple[int, int]] = set()

    for unit_id, position in config.initial_positions.items():
        x, y = position
        assert 0 <= x < config.map_width, unit_id
        assert 0 <= y < config.map_height, unit_id
        assert position not in config.blocked_tiles, unit_id
        assert position not in occupied_positions, unit_id
        occupied_positions.add(position)


def test_turn_order_rotates_in_fixed_sequence() -> None:
    env = Tactical3v3AECEnv()
    env.reset(seed=7)

    observed_order = []
    for _ in range(len(env.possible_agents) + 2):
        observed_order.append(env.agent_selection)
        env.step(0)

    assert observed_order == [
        "blue_0",
        "blue_1",
        "blue_2",
        "red_0",
        "red_1",
        "red_2",
        "blue_0",
        "blue_1",
    ]


def test_dead_agent_gets_single_dead_step_then_is_skipped() -> None:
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

    env.step(attack_action(env, "red_0"))

    assert env.terminations["red_0"] is True
    assert env.agent_selection == "red_0"
    assert env.state is not None
    assert env.state.current_agent == "red_0"

    dead_observation = env.observe("red_0")
    blank = blank_observation(env.config, len(env.possible_agents))
    assert not np.any(dead_observation["action_mask"])
    np.testing.assert_array_equal(dead_observation["observation"]["self"], blank["self"])

    env.step(None)

    assert "red_0" not in env.agents
    assert env.agent_selection == "blue_1"

    future_order = []
    for _ in range(4):
        future_order.append(env.agent_selection)
        env.step(0)
    assert future_order == ["blue_1", "blue_2", "red_1", "red_2"]


def test_move_out_of_bounds_is_illegal() -> None:
    config = EnvironmentConfig(
        initial_positions={
            "blue_0": (0, 0),
            "blue_1": (1, 3),
            "blue_2": (1, 5),
            "red_0": (5, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        }
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)

    start_position = env.state.units["blue_0"].position
    env.step(move_action("up"))

    assert env.last_action_result is not None
    assert env.last_action_result.legal is False
    assert env.last_action_result.invalid_reason == "out_of_bounds"
    assert env.state.units["blue_0"].position == start_position


def test_move_into_blocked_tile_is_illegal() -> None:
    config = EnvironmentConfig(
        blocked_tiles=((2, 1),),
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (1, 3),
            "blue_2": (1, 5),
            "red_0": (5, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        },
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)

    env.step(move_action("right"))

    assert env.last_action_result is not None
    assert env.last_action_result.legal is False
    assert env.last_action_result.invalid_reason == "blocked_tile"
    assert env.state.units["blue_0"].position == (1, 1)


def test_move_into_occupied_tile_is_illegal() -> None:
    config = EnvironmentConfig(
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (1, 2),
            "blue_2": (1, 5),
            "red_0": (5, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        }
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)

    env.step(move_action("down"))

    assert env.last_action_result is not None
    assert env.last_action_result.legal is False
    assert env.last_action_result.invalid_reason == "occupied_tile"
    assert env.state.units["blue_0"].position == (1, 1)


def test_legal_move_updates_position() -> None:
    config = EnvironmentConfig(
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (1, 3),
            "blue_2": (1, 5),
            "red_0": (5, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        }
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)

    env.step(move_action("right"))

    assert env.last_action_result is not None
    assert env.last_action_result.legal is True
    assert env.state.units["blue_0"].position == (2, 1)
    assert env.state.units["blue_1"].position == (1, 3)


def test_attacking_friendly_target_is_illegal() -> None:
    env = Tactical3v3AECEnv()
    env.reset(seed=0)

    blue_1_hp = env.state.units["blue_1"].hp
    env.step(attack_action(env, "blue_1"))

    assert env.last_action_result is not None
    assert env.last_action_result.legal is False
    assert env.last_action_result.invalid_reason == "friendly_target"
    assert env.state.units["blue_1"].hp == blue_1_hp


def test_out_of_range_attack_is_illegal() -> None:
    config = EnvironmentConfig(
        attack_range=1,
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (1, 3),
            "blue_2": (1, 5),
            "red_0": (5, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        },
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)

    env.step(attack_action(env, "red_0"))

    assert env.last_action_result is not None
    assert env.last_action_result.legal is False
    assert env.last_action_result.invalid_reason == "out_of_range"
    assert env.state.units["red_0"].hp == env.config.base_hp


def test_dead_target_cannot_be_attacked() -> None:
    config = EnvironmentConfig(
        base_hp=1,
        attack_damage=1,
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (1, 2),
            "blue_2": (0, 5),
            "red_0": (2, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        },
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)

    env.step(attack_action(env, "red_0"))
    env.step(None)
    env.step(attack_action(env, "red_0"))

    assert env.last_action_result is not None
    assert env.last_action_result.legal is False
    assert env.last_action_result.invalid_reason == "dead_target"


def test_legal_attack_reduces_hp() -> None:
    config = EnvironmentConfig(
        base_hp=5,
        attack_damage=2,
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (0, 3),
            "blue_2": (0, 5),
            "red_0": (2, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        },
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)

    env.step(attack_action(env, "red_0"))

    assert env.last_action_result is not None
    assert env.last_action_result.legal is True
    assert env.state.units["red_0"].hp == 3
    assert env.state.units["red_0"].alive is True


def test_killing_last_enemy_ends_episode() -> None:
    config = EnvironmentConfig(
        base_hp=1,
        attack_damage=1,
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (0, 3),
            "blue_2": (0, 5),
            "red_0": (2, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        },
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)
    env.state.units["red_1"] = replace(env.state.units["red_1"], hp=0, alive=False)
    env.state.units["red_2"] = replace(env.state.units["red_2"], hp=0, alive=False)

    env.step(attack_action(env, "red_0"))

    assert env.state.winner == "blue"
    assert env.state.outcome == "blue_win"
    assert env.terminations["blue_0"] is True
    assert env.terminations["red_0"] is True


def test_max_turns_truncates_without_extra_step() -> None:
    env = Tactical3v3AECEnv(config=EnvironmentConfig(max_turns=1))
    env.reset(seed=0)

    for _ in range(len(env.possible_agents)):
        env.step(0)

    assert env.state is not None
    assert env.state.turn_count == 1
    assert env.state.step_count == len(env.possible_agents)
    assert env.state.outcome == "draw"
    assert all(env.truncations.values())
    assert not any(env.terminations.values())


def test_action_mask_marks_only_stay_legal_when_all_other_actions_invalid() -> None:
    config = EnvironmentConfig(
        attack_range=1,
        blocked_tiles=((1, 0),),
        initial_positions={
            "blue_0": (0, 0),
            "blue_1": (0, 1),
            "blue_2": (0, 5),
            "red_0": (2, 0),
            "red_1": (5, 3),
            "red_2": (5, 5),
        },
    )
    env = make_mask_test_env(config)

    mask = env.action_mask("blue_0")
    assert mask.tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert not np.any(env.action_mask("blue_1"))


def test_dead_agent_prune_keeps_public_dict_keys_aligned_with_agents() -> None:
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
    env.reset(seed=0)

    env.step(attack_action(env, "red_0"))
    env.step(None)
    env.step(0)

    assert set(env.agents) == set(env.rewards)
    assert set(env.agents) == set(env.terminations)
    assert set(env.agents) == set(env.truncations)
    assert set(env.agents) == set(env.infos)
    assert "red_0" not in env.terminations


def test_terminal_kill_applies_rewards_without_crashing_after_prior_prune() -> None:
    config = EnvironmentConfig(
        base_hp=1,
        attack_damage=1,
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (1, 3),
            "blue_2": (0, 5),
            "red_0": (2, 1),
            "red_1": (5, 3),
            "red_2": (2, 3),
        },
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)
    env.state.units["red_1"] = replace(env.state.units["red_1"], hp=0, alive=False)

    env.step(attack_action(env, "red_0"))
    env.step(None)
    env.step(None)
    env.step(attack_action(env, "red_2"))

    assert env.state is not None
    assert env.state.outcome == "blue_win"
    assert env.rewards["blue_1"] >= env.config.kill_reward + env.config.win_reward


def test_action_mask_matches_handcrafted_mixed_state() -> None:
    config = EnvironmentConfig(
        blocked_tiles=((1, 0),),
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (0, 1),
            "blue_2": (0, 5),
            "red_0": (2, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        },
    )
    env = make_mask_test_env(config)

    mask = env.action_mask("blue_0")
    expected = np.zeros(11, dtype=np.int8)
    expected[0] = 1
    expected[2] = 1
    expected[ATTACK_OFFSET + env.possible_agents.index("red_0")] = 1
    np.testing.assert_array_equal(mask, expected)


def test_dead_agent_observation_and_mask_are_blank() -> None:
    config = EnvironmentConfig(
        base_hp=1,
        attack_damage=1,
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (0, 3),
            "blue_2": (0, 5),
            "red_0": (2, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        },
    )
    env = Tactical3v3AECEnv(config=config)
    env.reset(seed=0)

    env.step(attack_action(env, "red_0"))

    observation = env.observe("red_0")
    blank = blank_observation(env.config, len(env.possible_agents))
    assert not np.any(observation["action_mask"])
    for key, value in blank.items():
        np.testing.assert_array_equal(observation["observation"][key], value)


def test_same_seed_and_action_sequence_produce_identical_rollout() -> None:
    env_a = Tactical3v3AECEnv()
    env_b = Tactical3v3AECEnv()

    env_a.reset(seed=42)
    actions = collect_deterministic_action_sequence(env_a)

    env_b.reset(seed=42)
    snapshot_b = rollout_snapshot(env_b, actions)

    assert state_snapshot(env_a) == snapshot_b


def test_parallel_env_returns_all_live_agents_but_only_current_actor_has_actions() -> None:
    env = Tactical3v3ParallelEnv()
    observations, infos = env.reset(seed=5)

    assert set(env.agents) == set(env.possible_agents)
    assert set(observations) == set(env.agents)
    assert set(infos) == set(env.agents)

    non_zero_masks = [agent for agent, obs in observations.items() if np.any(obs["action_mask"])]
    assert non_zero_masks == ["blue_0"]


def test_parallel_terminal_step_preserves_prior_dead_agent_termination() -> None:
    config = EnvironmentConfig(
        base_hp=1,
        attack_damage=1,
        initial_positions={
            "blue_0": (1, 1),
            "blue_1": (0, 3),
            "blue_2": (0, 5),
            "red_0": (2, 1),
            "red_1": (1, 3),
            "red_2": (5, 5),
        },
    )
    env = Tactical3v3ParallelEnv(config=config)
    env.reset(seed=0)
    assert env.state is not None
    env.state.units["red_2"] = replace(env.state.units["red_2"], hp=0, alive=False)

    env.step({"blue_0": attack_action(env, "red_0")})
    assert env.terminations["red_0"] is True

    env.step({"blue_1": attack_action(env, "red_1")})

    assert env.state is not None
    assert env.state.outcome == "blue_win"
    assert env.terminations["red_0"] is True
    assert env.terminations["red_1"] is True


def test_random_parallel_rollout_finishes_within_turn_budget() -> None:
    env = Tactical3v3ParallelEnv()
    rng = np.random.default_rng(11)
    observations, _ = env.reset(seed=11)

    for _ in range(env.config.max_turns * len(env.possible_agents) + 10):
        if not env.agents:
            break
        actions = {}
        for agent, observation in observations.items():
            legal_actions = np.flatnonzero(observation["action_mask"])
            actions[agent] = 0 if legal_actions.size == 0 else int(rng.choice(legal_actions))
        observations, rewards, terminations, truncations, infos = env.step(actions)
        assert set(rewards).issubset(set(env.possible_agents))
        assert set(terminations).issubset(set(env.possible_agents))
        assert set(truncations).issubset(set(env.possible_agents))
        assert set(infos).issubset(set(env.possible_agents))
    else:
        raise AssertionError("Parallel rollout did not finish within the expected budget.")

    assert env.state is not None
    assert env.state.outcome in {"draw", "blue_win", "red_win"}


def test_aec_passes_pettingzoo_api_test() -> None:
    api_test(Tactical3v3AECEnv(), num_cycles=50, verbose_progress=False)


def test_parallel_passes_pettingzoo_parallel_api_test() -> None:
    parallel_api_test(Tactical3v3ParallelEnv(), num_cycles=50)
