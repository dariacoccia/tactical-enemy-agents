import sys
from pathlib import Path

_CLASSES_DIR = Path(__file__).resolve().parents[2] / "classes"
if str(_CLASSES_DIR) not in sys.path:
    sys.path.insert(0, str(_CLASSES_DIR))

from classes.units.Combat import can_heal
from classes.battle.Movement import get_tile_safety_score
from classes.battle.Turn import check_battle_over


class RewardCalculator:
    TERMINAL_REWARDS = {"win": 12.0, "loss": -12.0, "draw": -12.0}

    def __init__(self, agent_team="enemy", profile="default"):
        self.agent_team = agent_team
        self.opponent_team = "ally" if agent_team == "enemy" else "enemy"
        self.profile = profile

        self.profiles = {
            "default": {
                "dmg_dealt": 2.0, "dmg_received": 2.0,
                "kill": 2.5, "death": -2.5,
                "heal": 1.5, "step_penalty": -0.015,
                "use_spatial_shaping": False,
            },
            "tactical": {
                "dmg_dealt": 1.5, "dmg_received": 2.6,
                "kill": 2.0, "death": -3.5,
                "heal": 3.2, "step_penalty": -0.008,
                "use_spatial_shaping": True,
            },
            "aggressive": {
                "dmg_dealt": 3.2, "dmg_received": 0.7,
                "kill": 3.5, "death": -1.5,
                "heal": -0.6, "step_penalty": -0.04,
                "use_spatial_shaping": False,
            },
        }

    # Computes the per-step reward for a unit action based on its behavioral profile
    def compute_step_reward(
        self, unit, action, outcome, units, *, spatial_shaping=0.0, destination_terrain=None
    ):
        w = self.profiles[unit.profile]

        reward = w["step_penalty"]
        unit_max_hp = unit.job.base_stats.max_hp

        if outcome["damage_dealt"] > 0 and action.target is not None:
            target_max_hp = action.target.job.base_stats.max_hp
            reward += w["dmg_dealt"] * (outcome["damage_dealt"] / target_max_hp)

        if outcome["damage_received"] > 0:
            reward -= w["dmg_received"] * (outcome["damage_received"] / unit_max_hp)

        if outcome.get("target_defeated", False):
            reward += w["kill"]

        if outcome.get("actor_defeated", False):
            reward += w["death"]

        if outcome["healed"] > 0:
            healed_target = action.target if action.action_type == "heal_staff" else unit
            ref_max_hp = healed_target.job.base_stats.max_hp
            reward += w["heal"] * (outcome["healed"] / ref_max_hp)

        if w["use_spatial_shaping"] and unit.alive:
            reward += spatial_shaping
            if (
                destination_terrain is not None
                and destination_terrain.defense >= 2
                and action.action_type == "heal_staff"
            ):
                reward += 0.12

        # Terminal reward follows the acting unit's team (needed for Arena/self-play)
        battle_over, winner = check_battle_over(units)
        if battle_over:
            reward += self.terminal_reward(winner, unit.team)

        return reward

    # Potential-based spatial shaping comparing start and destination tiles
    def compute_spatial_shaping(self, unit, action, grid, units):
        start, destination = unit.position, action.destination
        if start == destination or not self.profiles[unit.profile]["use_spatial_shaping"]:
            return 0.0

        enemies = [
            enemy
            for team, members in units.items()
            if team != unit.team
            for enemy in members
            if enemy.alive
        ]
        uses_safety = can_heal(unit) or unit.job.fight_stats.max_range > 1
        max_hp = unit.job.base_stats.max_hp
        missing_hp_ratio = max(0, max_hp - unit.hp) / max_hp

        def position_value(position):
            row, col = position
            terrain = grid[row][col].terrain
            heal_bonus = 0.4 * (terrain.heal / 100.0) * missing_hp_ratio
            terrain_bonus = 0.32 * terrain.defense + 0.01 * terrain.avo
            if uses_safety:
                margin, _ = get_tile_safety_score(position, enemies)
                if margin > 0:
                    safety_bonus = 0.12
                elif terrain.defense >= 2:
                    safety_bonus = 0.06
                elif terrain.defense > 0:
                    safety_bonus = 0.0
                else:
                    safety_bonus = -0.06 * min(3, 1 - margin)
                return heal_bonus + terrain_bonus + safety_bonus

            return heal_bonus + terrain_bonus

        return position_value(destination) - position_value(start)

    def terminal_reward(self, winner, team):
        outcome = "draw" if winner == "draw" else "win" if winner == team else "loss"
        return self.TERMINAL_REWARDS[outcome]

    def compute_opponent_phase_reward(self, phase_actions):
        reward = 0.0
        for entry in phase_actions:
            action = entry["action"]
            if action.action_type != "attack":
                continue
            defender = action.target
            w = self.profiles[defender.profile]
            outcome = entry["outcome"]
            opponent_max_hp = entry["unit"].job.base_stats.max_hp
            reward -= w["dmg_received"] * outcome["damage_dealt"] / defender.job.base_stats.max_hp
            reward += w["dmg_dealt"] * outcome["damage_received"] / opponent_max_hp
            if outcome.get("target_defeated", False):
                reward += w["death"]
            if outcome.get("actor_defeated", False):
                reward += w["kill"]
        return reward