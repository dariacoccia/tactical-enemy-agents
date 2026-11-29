import sys, random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_CLASSES_DIR = Path(__file__).resolve().parents[1]
if str(_CLASSES_DIR) not in sys.path:
    sys.path.insert(0, str(_CLASSES_DIR))

from battle.Action import Action, take_action
from units.Combat import can_heal
from units.Unit import Unit


# Orders units: ranged attackers, melee by ascending MOV, support, then unit ID
def action_priority_key(unit: Unit) -> Tuple[int, int, int, float]:
    is_support = 1 if can_heal(unit) else 0
    max_range = getattr(unit.job.fight_stats, "max_range", 1)
    is_melee = 0 if max_range > 1 else 1
    mov = getattr(unit.job.base_stats, "mov", 0)
    unit_id = unit.id if unit.id is not None else float("inf")

    return (is_support, is_melee, mov, unit_id)


def sort_units_by_priority(units: List[Unit]) -> List[Unit]:
    return sorted(units, key=action_priority_key)


def alive_units_for_team(units: Dict[str, List[Unit]], team: str) -> List[Unit]:
    return [u for u in units.get(team, []) if u.alive]


def is_only_priest(alive_units: List[Unit]) -> bool:
    return len(alive_units) == 1 and can_heal(alive_units[0])


def is_team_defeated(units: Dict[str, List[Unit]], team: str) -> bool:
    alive = alive_units_for_team(units, team)
    return len(alive) == 0 or is_only_priest(alive)


# Checks for total elimination or an un-winnable solo-priest endgame
def check_battle_over(units: Dict[str, List[Unit]]) -> Tuple[bool, Optional[str]]:
    ally_alive = alive_units_for_team(units, "ally")
    enemy_alive = alive_units_for_team(units, "enemy")

    if len(ally_alive) > 0 and len(enemy_alive) == 0:
        return True, "ally"
    elif len(enemy_alive) > 0 and len(ally_alive) == 0:
        return True, "enemy"
    elif len(ally_alive) == 0 and len(enemy_alive) == 0:
        return True, "draw"

    ally_only_priest = is_only_priest(ally_alive)
    enemy_only_priest = is_only_priest(enemy_alive)

    if enemy_only_priest and not ally_only_priest:
        return True, "ally"
    elif ally_only_priest and not enemy_only_priest:
        return True, "enemy"
    elif ally_only_priest and enemy_only_priest:
        return True, "draw"

    return False, None


# Applies start-of-turn terrain HP regeneration if standing on a healing tile
def apply_terrain_heal(unit: Unit, grid) -> int:
    if not unit.alive:
        return 0
    r, c = unit.position
    terrain_heal_pct = getattr(grid[r][c].terrain, "heal", 0)
    if terrain_heal_pct <= 0:
        return 0
    max_hp = unit.job.base_stats.max_hp
    if unit.hp >= max_hp:
        return 0
    heal_value = int(max_hp * (terrain_heal_pct / 100.0))
    before_hp = unit.hp
    unit.hp = min(max_hp, unit.hp + heal_value)
    return unit.hp - before_hp


def execute_unit_turn(unit: Unit, grid, units: Dict[str, List[Unit]], rng=None, difficulty="medium") -> Tuple[Action, dict]:
    apply_terrain_heal(unit, grid)
    unit.search(grid, units, include_approach=False)
    action, outcome = take_action(unit, grid, units, rng=rng, difficulty=difficulty)
    return action, outcome


# Executes one team's full action phase in priority order
def execute_phase(team: str, grid, units: Dict[str, List[Unit]], rng = None, difficulty = "medium") -> dict:
    if rng is None:
        rng = random

    active_units = alive_units_for_team(units, team)
    sorted_units = sort_units_by_priority(active_units)

    phase_actions = []

    for unit in sorted_units:
        if not unit.alive:
            continue

        battle_over, winner = check_battle_over(units)
        if battle_over:
            break

        action, outcome = execute_unit_turn(unit, grid, units, rng = rng, difficulty = difficulty)
        phase_actions.append({
            "unit": unit,
            "action": action,
            "outcome": outcome,
        })

    battle_over, winner = check_battle_over(units)

    return {
        "team": team,
        "actions": phase_actions,
        "order": [u.id for u in sorted_units],
        "battle_over": battle_over,
        "winner": winner,
    }


# Executes a full turn across all teams, resetting acted flags first
def execute_turn(turn_number: int, grid, units: Dict[str, List[Unit]],
                 teams: Tuple[str, ...] = ("ally", "enemy"), rng = None, difficulty = "medium") -> dict:
    for team_members in units.values():
        for u in team_members:
            u.acted = False

    turn_log = {
        "turn": turn_number,
        "phases": {},
        "battle_over": False,
        "winner": None,
    }

    for team in teams:
        battle_over, winner = check_battle_over(units)
        if battle_over:
            turn_log["battle_over"] = True
            turn_log["winner"] = winner
            break

        team_difficulty = difficulty.get(team, "medium") if isinstance(difficulty, dict) else difficulty
        phase_result = execute_phase(team, grid, units, rng = rng, difficulty = team_difficulty)
        turn_log["phases"][team] = phase_result

        if phase_result["battle_over"]:
            turn_log["battle_over"] = True
            turn_log["winner"] = phase_result["winner"]
            break

    battle_over, winner = check_battle_over(units)
    turn_log["battle_over"] = battle_over
    turn_log["winner"] = winner

    return turn_log


# Simulates a complete battle up to victory or max_turns draw
def run_battle(grid, units: Dict[str, List[Unit]], max_turns: int = 30,
               teams: Tuple[str, ...] = ("ally", "enemy"), rng=None, difficulty="medium") -> dict:
    history = []
    winner = None

    for turn_num in range(1, max_turns + 1):
        turn_result = execute_turn(turn_num, grid, units, teams=teams, rng = rng, difficulty = difficulty)
        history.append(turn_result)

        if turn_result["battle_over"]:
            winner = turn_result["winner"]
            break

    if winner is None:
        battle_over, winner = check_battle_over(units)
        if not battle_over:
            winner = "draw"

    return {
        "winner": winner,
        "total_turns": len(history),
        "history": history,
        "surviving_allies": alive_units_for_team(units, "ally"),
        "surviving_enemies": alive_units_for_team(units, "enemy"),
    }


class TurnManager:

    def __init__(self, grid, units: Dict[str, List[Unit]],
                 teams: Tuple[str, ...] = ("ally", "enemy"), rng = None):
        self.grid = grid
        self.units = units
        self.teams = list(teams)
        self.rng = rng or random
        self.turn_number = 0
        self.history: List[dict] = []

    def get_action_order(self, team: str) -> List[Unit]:
        active = alive_units_for_team(self.units, team)
        return sort_units_by_priority(active)

    def step_phase(self, team: str) -> dict:
        return execute_phase(team, self.grid, self.units, rng = self.rng)

    def step_turn(self) -> dict:
        self.turn_number += 1
        turn_res = execute_turn(
            self.turn_number, self.grid, self.units,
            teams = tuple(self.teams), rng=self.rng)
        self.history.append(turn_res)
        return turn_res

    def is_over(self) -> bool:
        over, _ = check_battle_over(self.units)
        return over

    def winner(self) -> Optional[str]:
        _, win = check_battle_over(self.units)
        return win

    def run(self, max_turns: int = 30) -> dict:
        return run_battle(
            self.grid, self.units, max_turns = max_turns,
            teams = tuple(self.teams), rng = self.rng
        )