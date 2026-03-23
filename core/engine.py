"""Pure game logic for the minimal 3v3 tactics environment."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import EnvironmentConfig
from .models import Action, ActionResult, ActionType, Direction, GameState, MapState, UnitState

MOVE_DIRECTIONS = (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
MOVE_DELTAS = {
    Direction.UP: (0, -1),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.RIGHT: (1, 0),
}
MOVE_ACTION_COUNT = 1 + len(MOVE_DIRECTIONS)
ATTACK_ACTION_OFFSET = MOVE_ACTION_COUNT
MISSING_ENTITY_VECTOR = np.asarray([0.0, 0.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)


def ordered_unit_ids(config: EnvironmentConfig) -> list[str]:
    """Return the fixed global action order used by both camps."""

    return [f"{camp}_{idx}" for camp in config.camps for idx in range(config.units_per_camp)]


def build_game_state(config: EnvironmentConfig) -> GameState:
    """Create a deterministic initial state from the environment config."""

    turn_order = tuple(ordered_unit_ids(config))
    units: dict[str, UnitState] = {}
    for unit_id in turn_order:
        if unit_id not in config.initial_positions:
            raise ValueError(f"Missing initial position for unit '{unit_id}'.")
        camp = unit_id.split("_", 1)[0]
        units[unit_id] = UnitState(
            camp=camp,
            unit_id=unit_id,
            hp=config.base_hp,
            max_hp=config.base_hp,
            attack_range=config.attack_range,
            attack_damage=config.attack_damage,
            move_range=config.move_range,
            alive=True,
            position=config.initial_positions[unit_id],
        )

    state = GameState(
        units=units,
        map_state=MapState(
            width=config.map_width,
            height=config.map_height,
            blocked_tiles=frozenset(config.blocked_tiles),
        ),
        turn_order=turn_order,
        current_agent=None,
        turn_count=0,
        step_count=0,
        max_turns=config.max_turns,
    )
    state.current_agent = _first_live_agent(state)
    return state


def decode_discrete_action(action_index: int, unit_ids: list[str]) -> Action:
    """Convert a small discrete action index into its semantic action form."""

    if action_index == 0:
        return Action(action_type=ActionType.STAY)
    if 1 <= action_index <= 4:
        return Action(action_type=ActionType.MOVE, direction=MOVE_DIRECTIONS[action_index - 1])

    target_index = action_index - ATTACK_ACTION_OFFSET
    if 0 <= target_index < len(unit_ids):
        return Action(action_type=ActionType.ATTACK, target_id=unit_ids[target_index])
    raise ValueError(f"Unknown action index: {action_index}")


def is_unit_alive(state: GameState, unit_id: str) -> bool:
    """Return whether a unit exists and is currently alive."""

    return unit_id in state.units and state.units[unit_id].alive


def is_in_bounds(map_state: MapState, position: tuple[int, int]) -> bool:
    """Return whether a position lies inside the map rectangle."""

    x, y = position
    return 0 <= x < map_state.width and 0 <= y < map_state.height


def is_blocked(map_state: MapState, position: tuple[int, int]) -> bool:
    """Return whether the target tile is blocked terrain."""

    return position in map_state.blocked_tiles


def is_occupied(
    state: GameState, position: tuple[int, int], ignore_unit_id: str | None = None
) -> bool:
    """Return whether a living unit currently occupies the position."""

    return any(
        unit.alive and unit.position == position and unit_id != ignore_unit_id
        for unit_id, unit in state.units.items()
    )


def next_position(position: tuple[int, int], direction: Direction) -> tuple[int, int]:
    """Return the adjacent grid position reached by the direction."""

    dx, dy = MOVE_DELTAS[direction]
    return position[0] + dx, position[1] + dy


def is_move_legal(state: GameState, unit_id: str, direction: Direction | None) -> bool:
    """Check whether a move action obeys map bounds, terrain, and occupancy rules."""

    if direction is None or not is_unit_alive(state, unit_id):
        return False

    unit = state.units[unit_id]
    if unit.move_range < 1:
        return False

    destination = next_position(unit.position, direction)
    return (
        is_in_bounds(state.map_state, destination)
        and not is_blocked(state.map_state, destination)
        and not is_occupied(state, destination, ignore_unit_id=unit_id)
    )


def is_attack_legal(state: GameState, attacker_id: str, target_id: str | None) -> bool:
    """Check whether a basic attack targets a living enemy within attack range."""

    if target_id is None or not is_unit_alive(state, attacker_id) or not is_unit_alive(state, target_id):
        return False

    attacker = state.units[attacker_id]
    target = state.units[target_id]
    if attacker.camp == target.camp:
        return False
    return manhattan_distance(attacker.position, target.position) <= attacker.attack_range


def is_action_legal(state: GameState, unit_id: str, action: Action) -> bool:
    """Check whether the attempted action is legal under the current state."""

    if not is_unit_alive(state, unit_id):
        return False
    if action.action_type == ActionType.STAY:
        return True
    if action.action_type == ActionType.MOVE:
        return is_move_legal(state, unit_id, action.direction)
    if action.action_type == ActionType.ATTACK:
        return is_attack_legal(state, unit_id, action.target_id)
    return False


def advance_to_next_live_agent(
    state: GameState, turn_order: tuple[str, ...] | None = None
) -> str | None:
    """Advance the turn cursor to the next living unit in the fixed action order.

    The function also increments `turn_count` when the cursor wraps from the end
    of the order back to the front.
    """

    order = turn_order or state.turn_order
    if not order:
        state.current_agent = None
        return None

    if not any(is_unit_alive(state, unit_id) for unit_id in order):
        state.current_agent = None
        return None

    current_index = order.index(state.current_agent) if state.current_agent in order else -1
    for offset in range(1, len(order) + 1):
        candidate_index = (current_index + offset) % len(order)
        candidate_id = order[candidate_index]
        if not is_unit_alive(state, candidate_id):
            continue
        if current_index >= 0 and candidate_index <= current_index:
            state.turn_count += 1
        state.current_agent = candidate_id
        return candidate_id

    state.current_agent = None
    return None


def is_terminal(state: GameState, config: EnvironmentConfig) -> bool:
    """Return whether the state has reached a terminal or truncated outcome."""

    terminated, truncated = resolve_outcome(state, config)
    return terminated or truncated


def resolve_outcome(state: GameState, config: EnvironmentConfig) -> tuple[bool, bool]:
    """Resolve victory or draw conditions and update winner/outcome fields."""

    alive_camps = [camp for camp in config.camps if camp_alive(state, camp)]
    if len(alive_camps) == 1:
        state.winner = alive_camps[0]
        state.outcome = f"{alive_camps[0]}_win"
        return True, False
    if len(alive_camps) == 0:
        state.winner = None
        state.outcome = "draw"
        return True, False
    if state.turn_count >= state.max_turns:
        state.winner = None
        state.outcome = "draw"
        return False, True

    state.winner = None
    state.outcome = "ongoing"
    return False, False


def build_current_actor_one_hot(state: GameState) -> np.ndarray:
    """Encode the current acting unit as a one-hot vector over the fixed turn order."""

    current_actor = np.zeros(len(state.turn_order), dtype=np.float32)
    if state.current_agent in state.turn_order:
        current_actor[state.turn_order.index(state.current_agent)] = 1.0
    return current_actor


def compute_action_mask(
    state: GameState, unit_id: str, unit_ids: list[str], config: EnvironmentConfig
) -> np.ndarray:
    """Build a legal-action mask for one agent.

    Only the current living actor receives a non-zero mask. This keeps the env API
    consistent across AEC and Parallel interfaces and prevents out-of-turn actions
    from looking trainable.
    """

    del config
    action_mask = np.zeros(ATTACK_ACTION_OFFSET + len(unit_ids), dtype=np.int8)
    if state.outcome != "ongoing" or state.current_agent != unit_id or not is_unit_alive(state, unit_id):
        return action_mask

    action_mask[0] = 1

    for offset, direction in enumerate(MOVE_DIRECTIONS, start=1):
        if is_move_legal(state, unit_id, direction):
            action_mask[offset] = 1

    for target_offset, target_id in enumerate(unit_ids, start=ATTACK_ACTION_OFFSET):
        if is_attack_legal(state, unit_id, target_id):
            action_mask[target_offset] = 1

    return action_mask


def build_observation(
    state: GameState, unit_id: str, config: EnvironmentConfig
) -> dict[str, np.ndarray]:
    """Build a fixed-shape local observation for one agent."""

    unit = state.units[unit_id]
    if not unit.alive:
        return blank_observation(config, len(state.turn_order))

    visible_units = _visible_unit_ids(state, unit_id, config.vision_range)
    ally_ids = [
        other_id
        for other_id in state.turn_order
        if other_id != unit_id and state.units[other_id].camp == unit.camp
    ]
    enemy_ids = [
        other_id for other_id in state.turn_order if state.units[other_id].camp != unit.camp
    ]

    allies = [
        _encode_other_unit(state, unit_id, ally_id, visible_units, config) for ally_id in ally_ids
    ]
    enemies = [
        _encode_other_unit(state, unit_id, enemy_id, visible_units, config)
        for enemy_id in enemy_ids
    ]

    return {
        "self": _encode_self(unit, state, config),
        "allies": np.asarray(allies, dtype=np.float32),
        "enemies": np.asarray(enemies, dtype=np.float32),
        "local_map": _build_local_map(state, unit_id, config),
        "current_actor": build_current_actor_one_hot(state),
    }


def blank_observation(config: EnvironmentConfig, unit_count: int) -> dict[str, np.ndarray]:
    """Return the zeroed observation used for dead or inactive agents."""

    window_size = 2 * config.vision_range + 1
    return {
        "self": np.zeros(8, dtype=np.float32),
        "allies": np.tile(MISSING_ENTITY_VECTOR, (config.units_per_camp - 1, 1)).astype(np.float32),
        "enemies": np.tile(MISSING_ENTITY_VECTOR, (config.units_per_camp, 1)).astype(np.float32),
        "local_map": np.full((window_size, window_size), -1, dtype=np.int8),
        "current_actor": np.zeros(unit_count, dtype=np.float32),
    }


def apply_action(
    state: GameState,
    unit_id: str,
    action: Action,
    config: EnvironmentConfig,
) -> ActionResult:
    """Apply one attempted action.

    Illegal actions consume the acting unit's turn, leave the board unchanged, and
    only grant configured penalties. Legal actions can move, stay, or attack.
    """

    rewards = {agent_id: 0.0 for agent_id in state.turn_order}
    killed_units: list[str] = []
    state.last_actor = unit_id
    state.last_action = action
    state.step_count += 1
    rewards[unit_id] += config.step_penalty

    if not is_action_legal(state, unit_id, action):
        rewards[unit_id] += config.invalid_action_penalty
        return ActionResult(
            action=action,
            legal=False,
            rewards=rewards,
            invalid_reason=_invalid_reason(state, unit_id, action),
        )

    actor = state.units[unit_id]
    if action.action_type == ActionType.STAY:
        return ActionResult(action=action, legal=True, rewards=rewards)

    if action.action_type == ActionType.MOVE and action.direction is not None:
        destination = next_position(actor.position, action.direction)
        state.units[unit_id] = replace(actor, position=destination)
        return ActionResult(action=action, legal=True, rewards=rewards)

    if action.action_type == ActionType.ATTACK and action.target_id is not None:
        target = state.units[action.target_id]
        next_hp = max(0, target.hp - actor.attack_damage)
        target_alive = next_hp > 0
        state.units[action.target_id] = replace(target, hp=next_hp, alive=target_alive)
        if not target_alive:
            rewards[unit_id] += config.kill_reward
            killed_units.append(action.target_id)
        return ActionResult(
            action=action,
            legal=True,
            rewards=rewards,
            killed_units=tuple(killed_units),
        )

    rewards[unit_id] += config.invalid_action_penalty
    return ActionResult(
        action=action,
        legal=False,
        rewards=rewards,
        invalid_reason="unsupported_action_type",
    )


def apply_terminal_rewards(
    rewards: dict[str, float], state: GameState, config: EnvironmentConfig
) -> dict[str, float]:
    """Apply winner rewards after terminal resolution."""

    if state.winner is None:
        return rewards

    for unit_id, unit in state.units.items():
        if unit_id in rewards and unit.camp == state.winner:
            rewards[unit_id] += config.win_reward
    return rewards


def camp_alive(state: GameState, camp: str) -> bool:
    """Return whether the camp still has at least one living unit."""

    return any(unit.alive for unit in state.units.values() if unit.camp == camp)


def manhattan_distance(left: tuple[int, int], right: tuple[int, int]) -> int:
    """Return the Manhattan distance between two grid positions."""

    return abs(left[0] - right[0]) + abs(left[1] - right[1])


def _encode_self(unit: UnitState, state: GameState, config: EnvironmentConfig) -> np.ndarray:
    map_x_scale = max(1, config.map_width - 1)
    map_y_scale = max(1, config.map_height - 1)
    attack_scale = max(config.map_width, config.map_height)
    return np.asarray(
        [
            1.0 if unit.alive else 0.0,
            unit.hp / max(1, unit.max_hp),
            unit.position[0] / map_x_scale,
            unit.position[1] / map_y_scale,
            unit.attack_range / max(1, attack_scale),
            unit.attack_damage / max(1, config.base_hp),
            unit.move_range / 1.0,
            state.turn_count / max(1, config.max_turns),
        ],
        dtype=np.float32,
    )


def _encode_other_unit(
    state: GameState,
    observer_id: str,
    target_id: str,
    visible_units: set[str],
    config: EnvironmentConfig,
) -> np.ndarray:
    target = state.units[target_id]
    if not target.alive or target_id not in visible_units:
        return MISSING_ENTITY_VECTOR.copy()

    observer = state.units[observer_id]
    vision_scale = max(1, config.vision_range)
    map_scale = max(1, config.map_width + config.map_height)
    rel_x = np.clip((target.position[0] - observer.position[0]) / vision_scale, -1.0, 1.0)
    rel_y = np.clip((target.position[1] - observer.position[1]) / vision_scale, -1.0, 1.0)
    return np.asarray(
        [
            1.0,
            1.0,
            target.hp / max(1, target.max_hp),
            rel_x,
            rel_y,
            manhattan_distance(observer.position, target.position) / map_scale,
        ],
        dtype=np.float32,
    )


def _build_local_map(state: GameState, unit_id: str, config: EnvironmentConfig) -> np.ndarray:
    unit = state.units[unit_id]
    radius = config.vision_range
    window_size = 2 * radius + 1
    local_map = np.full((window_size, window_size), -1, dtype=np.int8)

    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            x = unit.position[0] + dx
            y = unit.position[1] + dy
            row = dy + radius
            col = dx + radius
            if not is_in_bounds(state.map_state, (x, y)):
                continue
            if is_blocked(state.map_state, (x, y)):
                local_map[row, col] = 1
            else:
                local_map[row, col] = 0

    for other in state.units.values():
        if not other.alive or manhattan_distance(unit.position, other.position) > radius:
            continue
        dx = other.position[0] - unit.position[0]
        dy = other.position[1] - unit.position[1]
        row = dy + radius
        col = dx + radius
        if other.unit_id == unit_id:
            local_map[row, col] = 4
        elif other.camp == unit.camp:
            local_map[row, col] = 2
        else:
            local_map[row, col] = 3

    return local_map


def _visible_unit_ids(state: GameState, observer_id: str, radius: int) -> set[str]:
    observer = state.units[observer_id]
    visible = {observer_id}
    for unit_id, other in state.units.items():
        if not other.alive:
            continue
        if manhattan_distance(observer.position, other.position) <= radius:
            visible.add(unit_id)
    return visible


def _first_live_agent(state: GameState) -> str | None:
    for unit_id in state.turn_order:
        if is_unit_alive(state, unit_id):
            return unit_id
    return None


def _invalid_reason(state: GameState, unit_id: str, action: Action) -> str:
    if not is_unit_alive(state, unit_id):
        return "dead_unit"
    if action.action_type == ActionType.STAY:
        return "unknown"
    if action.action_type == ActionType.MOVE:
        if action.direction is None:
            return "missing_direction"
        destination = next_position(state.units[unit_id].position, action.direction)
        if not is_in_bounds(state.map_state, destination):
            return "out_of_bounds"
        if is_blocked(state.map_state, destination):
            return "blocked_tile"
        if is_occupied(state, destination, ignore_unit_id=unit_id):
            return "occupied_tile"
        return "illegal_move"
    if action.action_type == ActionType.ATTACK:
        if action.target_id is None:
            return "missing_target"
        if action.target_id not in state.units:
            return "unknown_target"
        if not is_unit_alive(state, action.target_id):
            return "dead_target"
        if state.units[action.target_id].camp == state.units[unit_id].camp:
            return "friendly_target"
        return "out_of_range"
    return "unsupported_action_type"
