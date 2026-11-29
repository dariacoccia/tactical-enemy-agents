from __future__ import annotations

import random
from math import isfinite
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from classes.battle.Action import Action, HP_THRESHOLD_NO_TARGETS, execute_action
from classes.battle.Attack_Evaluation import DIFFICULTY_TEMPERATURES
from classes.battle.Movement import attack_approach_costs
from classes.battle.Turn import (
    alive_units_for_team,
    apply_terrain_heal,
    check_battle_over,
    execute_phase,
    sort_units_by_priority,
)
from classes.grid.Map import DB_Maps
from training.environment.grid_setup import TacticalGridEnv
from training.environment.reward_system import RewardCalculator
from classes.units.Combat import can_attack, can_heal
from classes.units.Job import DB_Jobs

PROFILE_ENCODING = {
    "default": 0.0,
    "tactical": 0.5,
    "aggressive": 1.0,
}


class BattleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        grid_size: int = 8,
        map_id: int | tuple[int, ...] | None = None,
        agent_team: str = "ally",
        reward_profile: str = "default",
        max_turns: int = 30,
        invalid_action_penalty: float = -0.2,
        vs_baseline: bool = True,
        self_play_prob: float = 0.0,
        opponent_model_path: str | Path | None = None,
        opponent_algo: str = "PPO",
        opponent_reward_profile: str = "default",
        profile_pool: tuple[str, ...] | None = None,
        opponent_profile_pool: tuple[str, ...] | None = None,
        approach_reward_weight: float = 0.0,
        mix_profiles_in_team: bool = True,
        return_mask_in_info: bool = False,
        baseline_difficulty: str = "medium",
    ):
        super().__init__()
        if agent_team not in ("ally", "enemy"):
            raise ValueError("agent_team deve essere 'ally' oppure 'enemy'")
        if baseline_difficulty not in DIFFICULTY_TEMPERATURES:
            raise ValueError(f"Difficoltà baseline sconosciuta: {baseline_difficulty}")
        if max_turns < 1:
            raise ValueError("max_turns deve essere positivo")
        if not isfinite(approach_reward_weight) or approach_reward_weight < 0:
            raise ValueError("approach_reward_weight deve essere finito e non negativo")

        self.setup = TacticalGridEnv(grid_size=grid_size, map_id=map_id)
        self.grid_size = grid_size
        self._initial_agent_team = agent_team
        self.agent_team = agent_team
        self.opponent_team = "enemy" if agent_team == "ally" else "ally"
        self.max_turns = max_turns
        self.approach_reward_weight = approach_reward_weight
        self._last_damage_turn = None
        self.invalid_action_penalty = invalid_action_penalty
        self.vs_baseline = vs_baseline
        self.self_play_prob = float(self_play_prob)
        self.opponent_algo = opponent_algo.upper()
        self.opponent_model = None
        self._use_self_play = False

        self.rewards = RewardCalculator(agent_team=agent_team, profile=reward_profile)
        if reward_profile not in self.rewards.profiles:
            raise ValueError(f"Profilo reward sconosciuto: {reward_profile}")
        if opponent_reward_profile not in self.rewards.profiles:
            raise ValueError(f"Profilo avversario sconosciuto: {opponent_reward_profile}")
        self.reward_profile = reward_profile
        self.opponent_reward_profile = opponent_reward_profile
        for pool in (profile_pool, opponent_profile_pool):
            if pool is not None:
                names = set(pool)
                if not names or len(names) != len(pool) or names - PROFILE_ENCODING.keys():
                    raise ValueError(f"Pool di profili non valido: {pool}")
        self.profile_pool = profile_pool
        self.opponent_profile_pool = opponent_profile_pool
        self.mix_profiles_in_team = mix_profiles_in_team
        self.return_mask_in_info = return_mask_in_info
        self.baseline_difficulty = baseline_difficulty

        maps = self.setup.map_pool
        self.max_units = max(
            len(DB_Maps[grid_size][map_key][f"spawn_{team}"])
            for map_key in maps
            for team in ("ally", "enemy")
        )
        self._job_indices = {
            getattr(job, "name", key): index
            for index, (key, job) in enumerate(DB_Jobs.items())
        }
        self._job_scale = max(1, len(self._job_indices) - 1)
        self.variants_per_tile = 2 + 2 * self.max_units
        self.action_space = gym.spaces.Discrete(
            1 + grid_size * grid_size * self.variants_per_tile
        )
        terrain_features = grid_size * grid_size * 7
        self._terrain_features = terrain_features
        # Per-slot profile features for the active team are spaced by 9
        self.profile_observation_index = terrain_features + 8
        observation_length = terrain_features + 2 * self.max_units * 9 + 4
        self._obs_buffer = np.zeros(observation_length, dtype=np.float32)
        self._terrain_template = np.zeros((grid_size, grid_size, 7), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(observation_length,), dtype=np.float32
        )

        if self.vs_baseline and self.self_play_prob > 0.0 and opponent_model_path is not None:
            self.opponent_model = self._load_opponent_model(
                Path(opponent_model_path), self.opponent_algo
            )

        self.grid = None
        self.units = None
        self.turn_number = 0
        self._order = []
        self._order_index = 0
        self._rng = random.Random()
        self._pending_reward = 0.0
        self._pending_terminal = False
        self._terminated = False
        self._winner = None
        self._cached_legal_actions = None

    def _load_opponent_model(self, model_path: Path, algo: str):
        if algo == "PPO":
            from training.PPO.PPO_agent import load_checkpoint
            return load_checkpoint(model_path, env=self)
        from training.DQN.DQN_agent import MaskedDQNAgent
        return MaskedDQNAgent.load(str(model_path), env=self, device="cpu")

    def set_profile(self, profile: str) -> None:
        if profile not in self.rewards.profiles:
            raise ValueError(f"Profilo reward sconosciuto: {profile}")
        self.reward_profile = profile
        self.rewards.profile = profile
        if self.units is not None:
            for team, members in self.units.items():
                if self.vs_baseline and team != self.agent_team:
                    continue
                for unit in members:
                    unit.profile = profile

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        options = options or {}
        agent_team = options.get("agent_team", self._initial_agent_team)
        if agent_team not in ("ally", "enemy"):
            raise ValueError("agent_team deve essere 'ally' oppure 'enemy'")

        super().reset(seed=seed)
        self._cached_legal_actions = None
        self._order = []
        self._order_index = 0
        self._opening_team = self.agent_team = agent_team
        self.opponent_team = "enemy" if self.agent_team == "ally" else "ally"
        self.rewards.agent_team = self.agent_team
        self.rewards.opponent_team = self.opponent_team

        self._rng = random.Random(int(self.np_random.integers(0, 2**31 - 1)))
        self._use_self_play = (
            self.opponent_model is not None and self._rng.random() < self.self_play_prob
        )
        try:
            self.grid, info = self.setup.reset(seed=seed, include_approach=False)
        except TypeError:
            self.grid, info = self.setup.reset(seed=seed)
        self.units = info["units"]
        self._cache_static_terrain()
        # Separate RNG stream from TacticalGridEnv map/job sampling for paired cross-profile evaluation
        profile_seed = seed if seed is not None else self.np_random.integers(0, 2**63 - 1)
        profile_rng = random.Random(f"unit_profiles:{profile_seed}")
        for team, members in self.units.items():
            if team == self.agent_team or not self.vs_baseline:
                pool, default = self.profile_pool, self.reward_profile
            elif self._use_self_play:
                pool, default = self.opponent_profile_pool, self.opponent_reward_profile
            else:
                pool, default = None, "default"
            if pool:
                if self.mix_profiles_in_team:
                    profiles = list(pool) * (len(members) // len(pool))
                    profiles += profile_rng.sample(pool, len(members) % len(pool))
                    profile_rng.shuffle(profiles)
                else:
                    chosen = profile_rng.choice(pool)
                    profiles = [chosen] * len(members)
            else:
                profiles = [default] * len(members)
            for unit, profile in zip(members, profiles):
                unit.profile = profile

        overrides = options.get("unit_profiles")
        if overrides:
            units_by_id = {unit.id: unit for members in self.units.values() for unit in members}
            for unit_id, profile in overrides.items():
                if unit_id not in units_by_id or profile not in PROFILE_ENCODING:
                    raise ValueError(f"Assegnazione del profilo non valida: {unit_id}={profile}")
                units_by_id[unit_id].profile = profile

        self.turn_number = 1
        self._last_damage_turn = None
        self._pending_reward = 0.0
        self._pending_terminal = False
        self._terminated = False
        self._winner = None

        if self.vs_baseline and self.agent_team == "enemy":
            self._pending_reward += self._run_baseline_phase()
            self._update_battle_state()
            if self._terminated:
                self._pending_terminal = True
                self._terminated = False

        if not self._pending_terminal:
            self._start_agent_phase()
        return self._observation(), self._info(map_id=info["map_id"])

    def step(self, action: int):
        if self.units is None:
            raise RuntimeError("Chiamare reset() prima di step()")
        if self._pending_terminal:
            self._pending_terminal = False
            self._terminated = True
            reward = self._pending_reward
            self._pending_reward = 0.0
            return self._observation(), reward, True, False, self._info()
        if self._terminated:
            raise RuntimeError("Episodio concluso: chiamare reset()")

        actor = self.current_actor
        if actor is None:
            self._update_battle_state()
            self._terminated = True
            reward = self._pending_reward
            self._pending_reward = 0.0
            return self._observation(), reward, True, False, self._info()

        legal_actions = self._legal_actions()
        self._cached_legal_actions = None
        selected = legal_actions.get(int(action))
        invalid = selected is None
        if invalid:
            selected = legal_actions[0]

        spatial_shaping = self.rewards.compute_spatial_shaping(
            actor, selected, self.grid, self.units
        )
        approach_reward = self._approach_reward(actor, selected, legal_actions)
        outcome = execute_action(selected, actor, self.grid, rng=self._rng)
        self._record_damage(outcome)
        dest_r, dest_c = selected.destination
        reward = self._pending_reward + self.rewards.compute_step_reward(
            actor,
            selected,
            outcome,
            self.units,
            spatial_shaping=spatial_shaping,
            destination_terrain=self.grid[dest_r][dest_c].terrain,
        )
        reward += approach_reward
        self._pending_reward = 0.0
        if invalid:
            reward += self.invalid_action_penalty
        self._order_index += 1
        self._update_battle_state()
        turn_limit_reached = False

        if not self._terminated:
            if self.current_actor is not None:
                self._prepare_current_actor()
            else:
                if self.vs_baseline:
                    if self.agent_team == "ally":
                        reward += self._run_baseline_phase()
                        self._update_battle_state()
                    if not self._terminated and self.turn_number >= self.max_turns:
                        self._terminated = True
                        self._winner = "draw"
                        turn_limit_reached = True
                        reward += self.rewards.terminal_reward("draw", self.agent_team)
                    elif not self._terminated:
                        self.turn_number += 1
                        self._reset_acted_flags()
                        if self.agent_team == "enemy":
                            reward += self._run_baseline_phase()
                            self._update_battle_state()
                        if not self._terminated:
                            self._start_agent_phase()
                else:
                    # In arena mode, a full turn ends after the second team's phase
                    if self.agent_team != self._opening_team:
                        if self.turn_number >= self.max_turns:
                            self._terminated = True
                            self._winner = "draw"
                            turn_limit_reached = True
                            reward += self.rewards.terminal_reward("draw", self.agent_team)
                        else:
                            self.turn_number += 1
                            self._reset_acted_flags()

                    if not self._terminated:
                        self.agent_team, self.opponent_team = (
                            self.opponent_team,
                            self.agent_team,
                        )
                        self._start_agent_phase()

        extra_info = {}
        if self.return_mask_in_info and not self._terminated:
            extra_info["action_masks"] = self.action_masks()

        return (
            self._observation(),
            float(reward),
            self._terminated,
            False,  # The turn limit is a battle-rule termination, not a time-limit truncation
            self._info(
                actor_id=actor.id,
                action_type=selected.action_type,
                turn_limit_reached=turn_limit_reached,
                invalid_action=invalid,
                actor_profile=actor.profile,
                approach_reward=approach_reward,
                outcome=outcome,
                **extra_info,
            ),
        )

    def _record_damage(self, outcome):
        if outcome["damage_dealt"] or outcome["damage_received"]:
            self._last_damage_turn = self.turn_number

    def _approach_reward(self, actor, action, legal_actions):
        # Disabled in self-play and after first damage to prevent reward farming
        if (
            not self.approach_reward_weight
            or self._use_self_play
            or self._last_damage_turn is not None
            or self.turn_number <= 3
            or action.action_type != "move_only"
            or not can_attack(actor.job)
            or actor.hp < actor.job.base_stats.max_hp * HP_THRESHOLD_NO_TARGETS
            or any(option.action_type == "attack" for option in legal_actions.values())
        ):
            return 0.0
        costs = attack_approach_costs(actor, self.grid, self.units)
        if actor.position not in costs or action.destination not in costs:
            return 0.0
        progress = (costs[actor.position] - costs[action.destination]) / actor.job.base_stats.mov
        return self.approach_reward_weight * max(-1.0, min(1.0, progress))

    @property
    def current_actor(self):
        while self._order_index < len(self._order):
            unit = self._order[self._order_index]
            if unit.alive and not unit.acted:
                return unit
            self._order_index += 1
        return None

    def _prepare_current_actor(self):
        actor = self.current_actor
        if actor is not None:
            apply_terrain_heal(actor, self.grid)

    def action_masks(self):
        mask = np.zeros(self.action_space.n, dtype=bool)
        mask[list(self._legal_actions())] = True
        return mask

    def _start_agent_phase(self):
        for unit in self.units[self.agent_team]:
            unit.acted = False
        self._order = sort_units_by_priority(
            alive_units_for_team(self.units, self.agent_team)
        )
        self._order_index = 0
        self._prepare_current_actor()

    def _reset_acted_flags(self):
        for members in self.units.values():
            for unit in members:
                unit.acted = False

    def _execute_model_opponent_phase(self):
        orig_agent, orig_opp = self.agent_team, self.opponent_team
        orig_order, orig_idx = self._order, self._order_index
        actions = []
        try:
            self.agent_team, self.opponent_team = orig_opp, orig_agent
            for unit in self.units[self.agent_team]:
                unit.acted = False
            opp_order = sort_units_by_priority(
                alive_units_for_team(self.units, self.agent_team)
            )
            for unit in opp_order:
                over, _ = check_battle_over(self.units)
                if over:
                    break
                if not unit.alive or unit.acted:
                    continue
                self._order = [unit]
                self._order_index = 0
                self._cached_legal_actions = None
                apply_terrain_heal(unit, self.grid)
                if not unit.alive:
                    continue
                obs = self._observation()
                mask = self.action_masks()
                with torch.inference_mode():
                    action_idx, _ = self.opponent_model.predict(
                        obs, action_masks=mask, deterministic=True
                    )
                legal_actions = self._legal_actions()
                selected = legal_actions.get(int(action_idx), legal_actions[0])
                outcome = execute_action(selected, unit, self.grid, rng=self._rng)
                actions.append({"unit": unit, "action": selected, "outcome": outcome})
                unit.acted = True
        finally:
            self._cached_legal_actions = None
            self.agent_team, self.opponent_team = orig_agent, orig_opp
            self._order, self._order_index = orig_order, orig_idx
        return actions

    def _run_baseline_phase(self):
        if self._use_self_play and self.opponent_model is not None:
            phase_actions = self._execute_model_opponent_phase()
        else:
            phase = execute_phase(
                self.opponent_team,
                self.grid,
                self.units,
                rng=self._rng,
                difficulty=self.baseline_difficulty,
            )
            phase_actions = phase["actions"]
        for entry in phase_actions:
            self._record_damage(entry["outcome"])
        reward = self.rewards.compute_opponent_phase_reward(phase_actions)
        over, winner = check_battle_over(self.units)
        if over:
            reward += self.rewards.terminal_reward(winner, self.agent_team)
        return reward

    def _update_battle_state(self):
        self._terminated, winner = check_battle_over(self.units)
        if self._terminated:
            self._winner = winner

    def _action_index(self, position, variant):
        row, col = position
        return 1 + (row * self.grid_size + col) * self.variants_per_tile + variant

    def _legal_actions(self):
        if self._cached_legal_actions is not None:
            return self._cached_legal_actions

        actor = self.current_actor
        actions = {0: Action("wait", actor.position if actor else (0, 0))}
        if actor is None or self._pending_terminal or self._terminated:
            return actions

        actor.search(self.grid, self.units, include_approach=False)
        low, high = actor.act_range
        enemies = self.units[self.opponent_team]
        allies = self.units[self.agent_team]
        for position in actor.walkable:
            if position != actor.position:
                actions[self._action_index(position, 0)] = Action("move_only", position)
            if actor.heal_uses > 0 and actor.hp < actor.job.base_stats.max_hp:
                actions[self._action_index(position, 1)] = Action("heal_item", position)
            if can_attack(actor.job):
                for slot, target in enumerate(enemies):
                    distance = sum(
                        abs(a - b) for a, b in zip(position, target.position)
                    )
                    if target.alive and low <= distance <= high:
                        actions[self._action_index(position, 2 + slot)] = Action(
                            "attack", position, target=target
                        )
            if can_heal(actor):
                for slot, target in enumerate(allies):
                    distance = sum(
                        abs(a - b) for a, b in zip(position, target.position)
                    )
                    if (
                        target is not actor
                        and target.alive
                        and target.hp < target.job.base_stats.max_hp
                        and low <= distance <= high
                    ):
                        actions[
                            self._action_index(position, 2 + self.max_units + slot)
                        ] = Action("heal_staff", position, target=target)
        self._cached_legal_actions = actions
        return actions

    def _cache_static_terrain(self):
        template = self._terrain_template
        template.fill(0.0)
        for r, row in enumerate(self.grid):
            for c, tile in enumerate(row):
                terrain = tile.terrain
                template[r, c, 0] = 1.0 if terrain.walkable else 0.0
                template[r, c, 1] = terrain.mov_cost / 5.0
                template[r, c, 2] = terrain.defense / 2.0
                template[r, c, 3] = terrain.avo / 20.0
                template[r, c, 4] = terrain.heal / 20.0

    def _observation(self):
        buf = self._obs_buffer
        grid_view = buf[: self._terrain_features].reshape(self.grid_size, self.grid_size, 7)
        np.copyto(grid_view, self._terrain_template)

        for team, members in self.units.items():
            side = 1.0 if team == self.agent_team else -1.0
            for unit in members:
                if not unit.alive:
                    continue
                r, c = unit.position
                if self.grid[r][c].unit_id == unit.id:
                    grid_view[r, c, 5] = side
                    grid_view[r, c, 6] = unit.hp / unit.job.base_stats.max_hp

        offset = self._terrain_features
        grid_denom = self.grid_size - 1
        job_scale = self._job_scale
        default_profile = self.reward_profile
        for team in (self.agent_team, self.opponent_team):
            members = self.units[team]
            for slot in range(self.max_units):
                if slot >= len(members):
                    buf[offset : offset + 9] = 0.0
                else:
                    unit = members[slot]
                    buf[offset] = 1.0 if unit.alive else 0.0
                    buf[offset + 1] = unit.position[0] / grid_denom
                    buf[offset + 2] = unit.position[1] / grid_denom
                    buf[offset + 3] = max(0, unit.hp) / unit.job.base_stats.max_hp
                    buf[offset + 4] = self._job_indices[unit.job_ID] / job_scale
                    buf[offset + 5] = min(1.0, unit.heal_uses / 2.0)
                    buf[offset + 6] = 1.0 if unit.acted else 0.0
                    buf[offset + 7] = unit.act_range[1] / 2.0
                    buf[offset + 8] = PROFILE_ENCODING.get(
                        getattr(unit, "profile", default_profile), 0.0
                    )
                offset += 9

        actor = self.current_actor
        slot = self.units[self.agent_team].index(actor) if actor is not None else 0
        buf[offset] = slot / max(1, self.max_units - 1)
        buf[offset + 1] = self.turn_number / self.max_turns
        buf[offset + 2] = len(alive_units_for_team(self.units, self.agent_team)) / self.max_units
        buf[offset + 3] = len(alive_units_for_team(self.units, self.opponent_team)) / self.max_units
        return buf.copy()

    def _info(self, **extra):
        return {
            "turn": self.turn_number,
            "actor_id": getattr(self.current_actor, "id", None),
            "winner": self._winner,
            **extra,
        }