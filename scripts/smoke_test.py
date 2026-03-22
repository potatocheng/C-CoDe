"""Run a few random episodes to verify the minimal env wiring."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Random smoke test for the 3v3 tactics env.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "minimal_3v3.json",
        help="Path to the JSON config file.",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    env = Tactical3v3AECEnv(config=config)
    policy_rng = np.random.default_rng(args.seed)

    for episode in range(args.episodes):
        env.reset(seed=args.seed + episode)
        action_count = 0

        while env.agents:
            agent = env.agent_selection
            if env.terminations[agent] or env.truncations[agent]:
                env.step(None)
                continue

            legal_actions = np.flatnonzero(env.action_mask(agent))
            sampled_action = int(policy_rng.choice(legal_actions))
            env.step(sampled_action)
            action_count += 1

        winner = env.state.winner if env.state is not None else None
        outcome = winner if winner is not None else "draw/max_turns"
        print(
            f"Episode {episode + 1}: outcome={outcome}, "
            f"turns={env.state.turn_count if env.state else 'n/a'}, "
            f"actions={action_count}"
        )


if __name__ == "__main__":
    main()
