"""Shared helpers for Milestone 1 acceptance scripts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import EnvironmentConfig, load_config
from envs.tactical_3v3_aec import Tactical3v3AECEnv


def load_env_config(path: Path | None) -> EnvironmentConfig:
    return load_config(path or PROJECT_ROOT / "configs" / "minimal_3v3.json")


def attack_action(env: Tactical3v3AECEnv, target_id: str) -> int:
    return 5 + env.possible_agents.index(target_id)


def state_snapshot(env: Tactical3v3AECEnv) -> dict[str, Any]:
    if env.state is None:
        raise RuntimeError("Environment must be reset before taking a snapshot.")

    return {
        "agents": tuple(env.agents),
        "agent_selection": env.agent_selection,
        "turn_count": env.state.turn_count,
        "step_count": env.state.step_count,
        "winner": env.state.winner,
        "outcome": env.state.outcome,
        "last_actor": env.state.last_actor,
        "last_action": None if env.state.last_action is None else env.state.last_action.action_type.value,
        "units": {
            unit_id: {
                "position": unit.position,
                "hp": unit.hp,
                "alive": unit.alive,
                "camp": unit.camp,
            }
            for unit_id, unit in env.state.units.items()
        },
        "terminations": dict(env.terminations),
        "truncations": dict(env.truncations),
    }


def run_masked_random_episode(
    config: EnvironmentConfig,
    episode_seed: int,
    policy_rng: np.random.Generator,
    verbose: bool = False,
) -> dict[str, Any]:
    env = Tactical3v3AECEnv(config=config, verbose=verbose)
    env.reset(seed=episode_seed)
    illegal_actions = 0

    while env.agents:
        agent = env.agent_selection
        if agent is None:
            break
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue

        legal_actions = np.flatnonzero(env.action_mask(agent))
        sampled_action = int(policy_rng.choice(legal_actions))
        env.step(sampled_action)
        illegal_actions += int(
            env.last_action_result is not None and not env.last_action_result.legal
        )

    if env.state is None:
        raise RuntimeError("Episode ended without state.")

    return {
        "outcome": env.state.outcome,
        "winner": env.state.winner,
        "turn_count": env.state.turn_count,
        "step_count": env.state.step_count,
        "illegal_actions": illegal_actions,
        "snapshot": state_snapshot(env),
    }
