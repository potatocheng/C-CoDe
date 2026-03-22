"""Minimal training stub for wiring future MARL code into the environment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import load_config
from envs.tactical_3v3_aec import Tactical3v3AECEnv
from envs.tactical_3v3_parallel import Tactical3v3ParallelEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal MARL training stub.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "minimal_3v3.json",
        help="Path to the JSON config file.",
    )
    parser.add_argument(
        "--env-mode",
        choices=("aec", "parallel"),
        default="aec",
        help="Which env API to drive in the stub.",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=123, help="Base RNG seed.")
    return parser.parse_args()


def sample_masked_random_action(mask: np.ndarray, rng: np.random.Generator) -> int:
    legal_actions = np.flatnonzero(mask)
    return int(rng.choice(legal_actions))


def run_aec_rollout(env: Tactical3v3AECEnv, seed: int, rng: np.random.Generator) -> dict:
    env.reset(seed=seed)
    returns = {agent: 0.0 for agent in env.possible_agents}
    steps = 0

    while env.agents:
        agent = env.agent_selection
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue

        observation = env.observe(agent)
        action = sample_masked_random_action(observation["action_mask"], rng)
        env.step(action)
        steps += 1

        for unit_id, reward in env.rewards.items():
            returns[unit_id] += reward

    return {
        "winner": None if env.state is None else env.state.winner,
        "turns": None if env.state is None else env.state.turn_count,
        "steps": steps,
        "returns": returns,
    }


def run_parallel_rollout(
    env: Tactical3v3ParallelEnv, seed: int, rng: np.random.Generator
) -> dict:
    observations, _ = env.reset(seed=seed)
    returns = {agent: 0.0 for agent in env.possible_agents}
    joint_steps = 0

    while env.agents:
        actions = {
            agent: sample_masked_random_action(observations[agent]["action_mask"], rng)
            for agent in env.agents
        }
        observations, rewards, terminations, truncations, _ = env.step(actions)
        joint_steps += 1

        for unit_id, reward in rewards.items():
            returns[unit_id] += reward

        if all(terminations.values()) or all(truncations.values()):
            break

    state = env.state
    return {
        "winner": None if state is None else state.winner,
        "turns": None if state is None else state.turn_count,
        "steps": joint_steps,
        "returns": returns,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    rng = np.random.default_rng(args.seed)

    if args.env_mode == "aec":
        env = Tactical3v3AECEnv(config=config)
        runner = run_aec_rollout
    else:
        env = Tactical3v3ParallelEnv(config=config)
        runner = run_parallel_rollout

    print(f"Running {args.episodes} episodes with env_mode={args.env_mode}")
    for episode in range(args.episodes):
        summary = runner(env, args.seed + episode, rng)
        print(
            f"Episode {episode + 1}: winner={summary['winner']}, "
            f"turns={summary['turns']}, steps={summary['steps']}, "
            f"blue_return={sum(v for k, v in summary['returns'].items() if k.startswith('blue')):.2f}, "
            f"red_return={sum(v for k, v in summary['returns'].items() if k.startswith('red')):.2f}"
        )


if __name__ == "__main__":
    main()
