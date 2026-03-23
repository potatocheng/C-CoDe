"""Rule-correct AECEnv implementation for the 3v3 turn-based tactics prototype."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import AECEnv

from core.config import EnvironmentConfig
from core.engine import (
    advance_to_next_live_agent,
    apply_action,
    apply_terminal_rewards,
    blank_observation,
    build_game_state,
    build_observation,
    compute_action_mask,
    decode_discrete_action,
    is_unit_alive,
    ordered_unit_ids,
    resolve_outcome,
)


def env(
    config: EnvironmentConfig | None = None,
    render_mode: str | None = None,
    verbose: bool = False,
) -> "Tactical3v3AECEnv":
    return Tactical3v3AECEnv(config=config, render_mode=render_mode, verbose=verbose)


class Tactical3v3AECEnv(AECEnv):
    """Primary PettingZoo AEC environment for the minimal 3v3 combat prototype.

    The environment delegates rules to `core.engine` and only owns PettingZoo-facing
    state such as spaces, infos, and reward bookkeeping.
    """

    metadata = {
        "name": "minimal_tactical_3v3_v0",
        "render_modes": ["human", "ansi"],
        "is_parallelizable": False,
    }

    def __init__(
        self,
        config: EnvironmentConfig | None = None,
        render_mode: str | None = None,
        verbose: bool = False,
    ):
        super().__init__()
        self.config = config or EnvironmentConfig()
        self.render_mode = render_mode
        self.verbose = verbose
        self.possible_agents = ordered_unit_ids(self.config)
        self.agents: list[str] = []
        self.state = None
        self.np_random = None
        self.last_action_result = None

        window_size = 2 * self.config.vision_range + 1
        self._num_actions = 5 + len(self.possible_agents)
        inner_observation_space = spaces.Dict(
            {
                "self": spaces.Box(low=0.0, high=1.0, shape=(8,), dtype=np.float32),
                "allies": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.config.units_per_camp - 1, 6),
                    dtype=np.float32,
                ),
                "enemies": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.config.units_per_camp, 6),
                    dtype=np.float32,
                ),
                "local_map": spaces.Box(
                    low=-1,
                    high=4,
                    shape=(window_size, window_size),
                    dtype=np.int8,
                ),
                "current_actor": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(len(self.possible_agents),),
                    dtype=np.float32,
                ),
            }
        )
        observation_space = spaces.Dict(
            {
                "observation": inner_observation_space,
                "action_mask": spaces.Box(
                    low=0,
                    high=1,
                    shape=(self._num_actions,),
                    dtype=np.int8,
                ),
            }
        )
        action_space = spaces.Discrete(self._num_actions)
        self._observation_spaces = {
            agent: observation_space for agent in self.possible_agents
        }
        self._action_spaces = {agent: action_space for agent in self.possible_agents}

    @lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Space:
        return self._observation_spaces[agent]

    @lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Space:
        return self._action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        """Reset the game to its deterministic starting layout."""

        del options
        self.np_random, _ = seeding.np_random(seed)
        self.state = build_game_state(self.config)
        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0.0 for agent in self.possible_agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.possible_agents}
        self.terminations = {agent: False for agent in self.possible_agents}
        self.truncations = {agent: False for agent in self.possible_agents}
        self.last_action_result = None
        self.agent_selection = self.state.current_agent
        self._sync_visible_current_agent()
        self._refresh_infos()

    def observe(self, agent: str) -> dict[str, dict[str, np.ndarray] | np.ndarray]:
        """Return local observation plus action mask for the requested agent."""

        if self.state is None:
            raise RuntimeError("Environment must be reset before observe().")

        if (
            agent not in self.state.units
            or self.terminations.get(agent, False)
            or self.truncations.get(agent, False)
            or not is_unit_alive(self.state, agent)
        ):
            observation = blank_observation(self.config, len(self.possible_agents))
            action_mask = np.zeros(self._num_actions, dtype=np.int8)
            return {"observation": observation, "action_mask": action_mask}

        observation = build_observation(self.state, agent, self.config)
        action_mask = self.action_mask(agent)
        return {"observation": observation, "action_mask": action_mask}

    def action_mask(self, agent: str) -> np.ndarray:
        """Return the per-agent action mask with out-of-turn masks forced to zero."""

        if self.state is None:
            raise RuntimeError("Environment must be reset before action_mask().")
        return compute_action_mask(self.state, agent, self.possible_agents, self.config)

    def step(self, action: int | None) -> None:
        """Apply one action for the current actor and advance the turn cursor."""

        if self.state is None:
            raise RuntimeError("Environment must be reset before step().")
        if not self.agents:
            return
        if self.terminations.get(self.agent_selection, False) or self.truncations.get(
            self.agent_selection, False
        ):
            self._was_dead_step(action)
            if not self.agents:
                self.agent_selection = None
            self._sync_visible_current_agent()
            self._refresh_infos()
            return
        if self.agent_selection is None:
            return

        agent = self.agent_selection
        self.agent_selection = agent
        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()
        previous_hp = {unit_id: unit.hp for unit_id, unit in self.state.units.items()}

        if action is None:
            action = 0
        semantic_action = decode_discrete_action(action, self.possible_agents)
        result = apply_action(self.state, agent, semantic_action, self.config)
        self.last_action_result = result
        for unit_id, reward in result.rewards.items():
            if unit_id in self.rewards:
                self.rewards[unit_id] += reward

        self._sync_dead_units()
        next_agent = advance_to_next_live_agent(self.state)
        self.agent_selection = next_agent
        self._sync_visible_current_agent()
        terminated, truncated = resolve_outcome(self.state, self.config)
        if terminated:
            apply_terminal_rewards(self.rewards, self.state, self.config)
            for unit_id in self.agents:
                self.terminations[unit_id] = True
            self._deads_step_first()
        elif truncated:
            for unit_id in self.agents:
                self.truncations[unit_id] = True
            self._deads_step_first()
        else:
            self._deads_step_first()

        self._sync_visible_current_agent()
        self._refresh_infos()
        self._accumulate_rewards()
        if self.verbose:
            self._log_step(agent, action, previous_hp, terminated, truncated)

    def render(self) -> str | None:
        """Render a small ASCII board with blocked tiles and living units."""

        if self.state is None:
            return None

        grid = [["." for _ in range(self.config.map_width)] for _ in range(self.config.map_height)]
        for blocked_x, blocked_y in self.state.map_state.blocked_tiles:
            grid[blocked_y][blocked_x] = "#"

        for unit in self.state.units.values():
            if not unit.alive:
                continue
            x, y = unit.position
            grid[y][x] = "B" if unit.camp == self.config.camps[0] else "R"

        text = "\n".join(" ".join(row) for row in grid)
        if self.render_mode == "human":
            print(text)
            return None
        return text

    def close(self) -> None:
        return None

    def _sync_dead_units(self) -> None:
        for unit_id, unit in self.state.units.items():
            if not unit.alive and unit_id in self.terminations:
                self.terminations[unit_id] = True

    def _sync_visible_current_agent(self) -> None:
        if self.state is None:
            return
        self.state.current_agent = self.agent_selection

    def _refresh_infos(self) -> None:
        self.infos = {}
        for agent in self.agents:
            mask = np.zeros(self._num_actions, dtype=np.int8)
            if self.state is not None:
                mask = self.action_mask(agent)
            self.infos[agent] = {
                "action_mask": mask,
                "winner": None if self.state is None else self.state.winner,
                "outcome": None if self.state is None else self.state.outcome,
                "turn_count": None if self.state is None else self.state.turn_count,
                "step_count": None if self.state is None else self.state.step_count,
                "current_agent": self.agent_selection,
            }

    def _log_step(
        self,
        agent: str,
        action_index: int,
        previous_hp: dict[str, int],
        terminated: bool,
        truncated: bool,
    ) -> None:
        if self.state is None or self.last_action_result is None:
            return

        hp_changes = []
        for unit_id, previous_value in previous_hp.items():
            current_value = self.state.units[unit_id].hp
            if previous_value != current_value:
                hp_changes.append(f"{unit_id}:{previous_value}->{current_value}")
        hp_summary = ", ".join(hp_changes) if hp_changes else "-"
        kills = ",".join(self.last_action_result.killed_units) or "-"
        terminal_reason = self._terminal_reason(terminated, truncated)
        print(
            "[turn={turn} step={step}] actor={actor} action={action} "
            "legal={legal} invalid_reason={invalid} hp_changes={hp_changes} "
            "kills={kills} next={next_agent} terminal={terminal}".format(
                turn=self.state.turn_count,
                step=self.state.step_count,
                actor=agent,
                action=self._describe_action(action_index),
                legal=self.last_action_result.legal,
                invalid=self.last_action_result.invalid_reason or "-",
                hp_changes=hp_summary,
                kills=kills,
                next_agent=self.agent_selection or "-",
                terminal=terminal_reason,
            )
        )

    def _describe_action(self, action_index: int) -> str:
        semantic_action = decode_discrete_action(action_index, self.possible_agents)
        if semantic_action.action_type.value == "stay":
            return f"{action_index}:stay"
        if semantic_action.direction is not None:
            return f"{action_index}:move_{semantic_action.direction.value}"
        if semantic_action.target_id is not None:
            return f"{action_index}:attack_{semantic_action.target_id}"
        return str(action_index)

    def _terminal_reason(self, terminated: bool, truncated: bool) -> str:
        if self.state is None:
            return "-"
        if terminated:
            return self.state.outcome
        if truncated:
            return "max_turns"
        return "-"
