"""Core dataclasses for the minimal 3v3 tactics environment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TerrainType(str, Enum):
    NORMAL = "normal"
    BLOCKED = "blocked"


class ActionType(str, Enum):
    STAY = "stay"
    MOVE = "move"
    ATTACK = "attack"
    SKILL = "skill"


class Direction(str, Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class Action:
    """Semantic action used by the pure game logic layer.

    We reserve the `SKILL` branch now so later milestones can add skill logic
    without changing env-engine interfaces. Milestone 1 only exposes stay/move/attack.
    """

    action_type: ActionType
    direction: Direction | None = None
    target_id: str | None = None
    skill_id: str | None = None


@dataclass
class ActionResult:
    """Result of applying one attempted action to the game state.

    The result captures legality, immediate rewards, and any kills so the env layer
    does not need to re-derive combat events from mutated state.
    """

    action: Action
    legal: bool
    rewards: dict[str, float]
    killed_units: tuple[str, ...] = ()
    invalid_reason: str | None = None


@dataclass
class UnitState:
    camp: str
    unit_id: str
    hp: int
    max_hp: int
    attack_range: int
    attack_damage: int
    move_range: int
    alive: bool
    position: tuple[int, int]


@dataclass(frozen=True)
class MapState:
    width: int
    height: int
    blocked_tiles: frozenset[tuple[int, int]]


@dataclass
class GameState:
    units: dict[str, UnitState]
    map_state: MapState
    turn_order: tuple[str, ...]
    current_agent: str | None
    turn_count: int
    step_count: int
    max_turns: int
    winner: str | None = None
    outcome: str = "ongoing"
    last_actor: str | None = None
    last_action: Action | None = None
