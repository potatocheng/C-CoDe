"""Deterministic replay check for Milestone 1 acceptance."""

from __future__ import annotations

import argparse
from pathlib import Path

from acceptance_utils import load_env_config, state_snapshot
from envs.tactical_3v3_aec import Tactical3v3AECEnv

FIXED_ACTION_SEQUENCE = [3, 0, 3, 4, 0, 4]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay a fixed action sequence twice and compare the final state."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config path. Defaults to configs/minimal_3v3.json.",
    )
    parser.add_argument("--seed", type=int, default=123, help="Reset seed for both runs.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable per-step environment logging for both replay runs.",
    )
    return parser.parse_args()


def run_replay(config_path: Path | None, seed: int, verbose: bool) -> dict[str, object]:
    config = load_env_config(config_path)
    env = Tactical3v3AECEnv(config=config, verbose=verbose)
    env.reset(seed=seed)

    for index, action in enumerate(FIXED_ACTION_SEQUENCE, start=1):
        if not env.agents or env.agent_selection is None:
            break
        if env.terminations[env.agent_selection] or env.truncations[env.agent_selection]:
            raise RuntimeError(
                f"Replay reached a dead-step before sequence end at action #{index}."
            )
        env.step(action)

    return state_snapshot(env)


def main() -> None:
    args = parse_args()
    first = run_replay(args.config, args.seed, args.verbose)
    second = run_replay(args.config, args.seed, args.verbose)

    print("=== Replay Consistency Check ===")
    print(f"seed               : {args.seed}")
    print(f"action_sequence    : {FIXED_ACTION_SEQUENCE}")

    if first != second:
        print("replay_consistent  : FAIL")
        print("first_snapshot     :", first)
        print("second_snapshot    :", second)
        raise SystemExit(1)

    print("replay_consistent  : PASS")
    print(f"final_outcome      : {first['outcome']}")
    print(f"final_turn_count   : {first['turn_count']}")
    print(f"final_step_count   : {first['step_count']}")


if __name__ == "__main__":
    main()
