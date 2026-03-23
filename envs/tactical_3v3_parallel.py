"""Lightweight ParallelEnv synchronized with the core rule-correct combat logic."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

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


def parallel_env(
    config: EnvironmentConfig | None = None,
    render_mode: str | None = None,
    verbose: bool = False,
) -> "Tactical3v3ParallelEnv":
    return Tactical3v3ParallelEnv(config=config, render_mode=render_mode, verbose=verbose)


class Tactical3v3ParallelEnv(ParallelEnv):
    """A thin ParallelEnv facade over the same per-action combat rules as the AEC env.

    The game remains strictly turn-based. `step(actions)` consumes only the current
    actor's action from the input dict and ignores out-of-turn entries.
    """

    metadata = {
        "name": "minimal_tactical_3v3_parallel_v0",
        "render_modes": ["human", "ansi"],
        "is_parallelizable": False,
    }

    def __init__(
        self,
        config: EnvironmentConfig | None = None,
        render_mode: str | None = None,
        verbose: bool = False,
    ):
        self.config = config or EnvironmentConfig()
        self.render_mode = render_mode
        self.verbose = verbose
        self.possible_agents = ordered_unit_ids(self.config)
        self.agents: list[str] = []
        self.state = None
        self.np_random = None
        self.last_action_result = None
        self._num_actions = 5 + len(self.possible_agents)

        window_size = 2 * self.config.vision_range + 1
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
        self.rewards = {}
        self.terminations = {}
        self.truncations = {}
        self.infos = {}

    @lru_cache(maxsize=None)
    def observation_space(self, agent: str):
        return self._observation_spaces[agent]

    @lru_cache(maxsize=None)
    def action_space(self, agent: str):
        return self._action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Reset the combat state and return observations for all living agents."""

        del options
        self.np_random, _ = seeding.np_random(seed)
        self.state = build_game_state(self.config)
        self.rewards = {agent: 0.0 for agent in self.possible_agents}
        self.terminations = {agent: False for agent in self.possible_agents}
        self.truncations = {agent: False for agent in self.possible_agents}
        self.last_action_result = None
        self._sync_live_agents()
        self._refresh_infos()
        observations = {agent: self.observe(agent) for agent in self.agents}
        infos = {agent: self.infos[agent] for agent in self.agents}
        return observations, infos

    def observe(self, agent: str) -> dict[str, dict[str, np.ndarray] | np.ndarray]:
        """Return the local observation and out-of-turn aware action mask."""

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
        action_mask = compute_action_mask(self.state, agent, self.possible_agents, self.config)
        return {"observation": observation, "action_mask": action_mask}

    def step(self, actions: dict[str, int]):
        """Apply only the current actor's action from the joint-action dict."""

        if self.state is None:
            raise RuntimeError("Environment must be reset before step().")
        if not self.agents or self.state.current_agent is None:
            return {}, self.rewards, self.terminations, self.truncations, self.infos

        active_agents = self.agents[:]
        actor = self.state.current_agent
        action_index = actions.get(actor, 0)
        previous_hp = {unit_id: unit.hp for unit_id, unit in self.state.units.items()}
        semantic_action = decode_discrete_action(action_index, self.possible_agents)
        result = apply_action(self.state, actor, semantic_action, self.config)
        self.last_action_result = result
        self.rewards = {agent: 0.0 for agent in self.possible_agents}
        for unit_id, reward in result.rewards.items():
            self.rewards[unit_id] += reward

        self._sync_dead_units()
        advance_to_next_live_agent(self.state)
        terminated, truncated = resolve_outcome(self.state, self.config)
        if terminated:
            apply_terminal_rewards(self.rewards, self.state, self.config)
            self.terminations = {
                agent: self.terminations.get(agent, False) or (agent in active_agents)
                for agent in self.possible_agents
            }
            self.state.current_agent = None
            self.agents = []
        elif truncated:
            self.truncations = {
                agent: (agent in active_agents) for agent in self.possible_agents
            }
            self.state.current_agent = None
            self.agents = []
        else:
            self._sync_live_agents()

        self._refresh_infos()
        observations = {agent: self.observe(agent) for agent in active_agents}
        rewards = {agent: self.rewards[agent] for agent in active_agents}
        terminations = {agent: self.terminations[agent] for agent in active_agents}
        truncations = {agent: self.truncations[agent] for agent in active_agents}
        infos = {agent: self.infos[agent] for agent in active_agents}
        if self.verbose:
            self._log_step(actor, action_index, previous_hp, terminated, truncated)
        return observations, rewards, terminations, truncations, infos

    def render(self):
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
            if not unit.alive:
                self.terminations[unit_id] = True

    def _sync_live_agents(self) -> None:
        if self.state is None:
            self.agents = []
            return

        self.agents = [
            agent
            for agent in self.possible_agents
            if is_unit_alive(self.state, agent)
            and not self.terminations.get(agent, False)
            and not self.truncations.get(agent, False)
        ]

    def _refresh_infos(self) -> None:
        self.infos = {}
        for agent in self.possible_agents:
            mask = np.zeros(self._num_actions, dtype=np.int8)
            if self.state is not None:
                mask = compute_action_mask(self.state, agent, self.possible_agents, self.config)
            self.infos[agent] = {
                "action_mask": mask,
                "winner": None if self.state is None else self.state.winner,
                "outcome": None if self.state is None else self.state.outcome,
                "turn_count": None if self.state is None else self.state.turn_count,
                "step_count": None if self.state is None else self.state.step_count,
                "current_agent": None if self.state is None else self.state.current_agent,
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
                next_agent=self.state.current_agent or "-",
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
