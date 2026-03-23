"""Bulk masked-random smoke test for Milestone 1 acceptance."""

from __future__ import annotations

import argparse
import statistics
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from acceptance_utils import load_env_config, run_masked_random_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run many masked-random 3v3 episodes.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config path. Defaults to configs/minimal_3v3.json.",
    )
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument(
        "--avg-turn-threshold-ratio",
        type=float,
        default=0.9,
        help="Fail if avg_turns is greater than or equal to ratio * max_turns.",
    )
    parser.add_argument(
        "--max-turn-rate-threshold",
        type=float,
        default=0.8,
        help="Fail if the fraction of episodes ending at max_turns reaches this threshold.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable per-step environment logging. Useful only for small episode counts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_env_config(args.config)
    policy_rng = np.random.default_rng(args.seed)

    outcomes: Counter[str] = Counter()
    winners: Counter[str] = Counter()
    turn_counts: list[int] = []
    step_counts: list[int] = []
    illegal_actions = 0
    crashes: list[dict[str, str | int]] = []

    for episode in range(args.episodes):
        episode_seed = args.seed + episode
        try:
            result = run_masked_random_episode(
                config=config,
                episode_seed=episode_seed,
                policy_rng=policy_rng,
                verbose=args.verbose,
            )
        except Exception as exc:  # pragma: no cover - exercised in manual acceptance
            crashes.append(
                {
                    "episode": episode + 1,
                    "seed": episode_seed,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=3).strip(),
                }
            )
            continue

        outcomes[result["outcome"]] += 1
        winners[str(result["winner"])] += 1
        turn_counts.append(int(result["turn_count"]))
        step_counts.append(int(result["step_count"]))
        illegal_actions += int(result["illegal_actions"])

    completed = len(turn_counts)
    avg_turns = statistics.fmean(turn_counts) if turn_counts else 0.0
    avg_steps = statistics.fmean(step_counts) if step_counts else 0.0
    max_turn_episodes = sum(turn == config.max_turns for turn in turn_counts)
    max_turn_rate = (max_turn_episodes / completed) if completed else 1.0

    passed = (
        not crashes
        and completed == args.episodes
        and avg_turns < args.avg_turn_threshold_ratio * config.max_turns
        and max_turn_rate < args.max_turn_rate_threshold
    )

    print("=== Bulk Smoke Test Report ===")
    print(f"episodes_total      : {args.episodes}")
    print(f"episodes_completed  : {completed}")
    print(f"episodes_crashed    : {len(crashes)}")
    print(f"avg_turns           : {avg_turns:.2f}")
    print(f"min_turns           : {min(turn_counts) if turn_counts else 'n/a'}")
    print(f"max_turns_observed  : {max(turn_counts) if turn_counts else 'n/a'}")
    print(f"avg_steps           : {avg_steps:.2f}")
    print(f"outcomes            : {dict(sorted(outcomes.items()))}")
    print(f"winners             : {dict(sorted(winners.items()))}")
    print(f"illegal_actions     : {illegal_actions}")
    print(f"max_turn_rate       : {max_turn_rate:.3f}")
    print(f"acceptance_status   : {'PASS' if passed else 'FAIL'}")

    if crashes:
        print("crash_samples       :")
        for crash in crashes[:5]:
            print(
                f"  episode={crash['episode']} seed={crash['seed']} "
                f"error={crash['error']}"
            )
            print(f"  traceback={crash['traceback']}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
