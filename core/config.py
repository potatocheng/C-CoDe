"""Configuration helpers for the minimal 3v3 tactics environment."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EnvironmentConfig:
    """Small, explicit config surface for Milestone 1.

    The config is intentionally narrow so later experiments can extend it without
    rewriting the env API. We keep deterministic default spawns in phase 1 to make
    smoke tests and reproducibility straightforward.
    """

    map_width: int = 7
    map_height: int = 7
    max_turns: int = 30
    vision_range: int = 2
    units_per_camp: int = 3
    camps: tuple[str, str] = ("blue", "red")
    base_hp: int = 10
    attack_range: int = 1
    attack_damage: int = 3
    move_range: int = 1
    invalid_action_penalty: float = -0.1
    kill_reward: float = 1.0
    win_reward: float = 5.0
    step_penalty: float = 0.0
    blocked_tiles: tuple[tuple[int, int], ...] = ((3, 2), (3, 3), (3, 4))
    initial_positions: dict[str, tuple[int, int]] = field(
        default_factory=lambda: {
            "blue_0": (1, 1),
            "blue_1": (1, 3),
            "blue_2": (1, 5),
            "red_0": (5, 1),
            "red_1": (5, 3),
            "red_2": (5, 5),
        }
    )


def load_config(path: str | Path | None = None) -> EnvironmentConfig:
    """Load config from JSON, or return the default config when path is omitted."""

    if path is None:
        return EnvironmentConfig()

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "blocked_tiles" in raw:
        raw["blocked_tiles"] = tuple(tuple(tile) for tile in raw["blocked_tiles"])
    if "initial_positions" in raw:
        raw["initial_positions"] = {
            unit_id: tuple(position) for unit_id, position in raw["initial_positions"].items()
        }
    if "camps" in raw:
        raw["camps"] = tuple(raw["camps"])
    return EnvironmentConfig(**raw)
