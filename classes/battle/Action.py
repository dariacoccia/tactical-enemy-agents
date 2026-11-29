import sys, random
from pathlib import Path

_CLASSES_DIR = Path(__file__).resolve().parents[1]
if str(_CLASSES_DIR) not in sys.path:
    sys.path.insert(0, str(_CLASSES_DIR))

from units.Unit import Unit, use_healing_item, remove_unit_from_grid
from battle.Movement import (
    move_unit,
    find_attack_approach_tile,
    find_best_defense_tile,
    find_safe_heal_tile,
)
from units.Combat import can_attack, can_heal, resolve_combat, heal_amount
from battle.Attack_Evaluation import evaluate_enemy_attack, choose_target_softmax
from battle.Support_Evaluation import find_ally_heal_tile


HP_THRESHOLD_NO_TARGETS = 0.50
HP_THRESHOLD_DANGER = 0.25
HP_THRESHOLD_ALLY_HEAL = 0.50


class Action:

    def __init__(self, action_type, destination, target = None, extra = None):
        self.action_type = action_type
        self.destination: tuple = tuple(destination)
        self.target = target
        self.extra = extra or {}

    def __repr__(self):
        target_id = getattr(self.target, "id", None)
        return (
            f"Action(type={self.action_type!r}, dest={self.destination}, "
            f"target_id={target_id}, extra={self.extra})"
        )


# Selects a tactical action for the unit using the priority decision tree
def decide_action(unit, grid, units, rng = None, difficulty = "medium"):
    if not unit.walkable:
        unit.search(grid, units)

    enemies_in_range = list(unit.enemies_in_range)
    allies_in_range = list(unit.allies_in_range)
    all_enemies = [
        target for team, members in units.items()
        if team != unit.team for target in members if target.alive
    ]

    # Top priority: guaranteed lethal strike
    evals = []
    if can_attack(unit.job) and len(enemies_in_range) > 0:
        evals = [
            evaluate_enemy_attack(unit, enemy, grid, enemies = all_enemies)
            for enemy in enemies_in_range
        ]
        killable = [e for e in evals if e["can_kill"]]
        if killable:
            chosen = max(
                killable,
                key=lambda e: (
                    e.get("min_margin", 1) > 0,
                    e.get("min_margin", 0),
                    e["gain"],
                    -e["enemy"].hp,
                ),
            )
            return Action(
                action_type = "attack",
                destination = chosen["position"],
                target = chosen["enemy"],
                extra = {"eval": chosen, "reason": "lethal_damage_dealable", "all_killable": killable},
            )

    # Emergency heal (< 25% HP): retreat to a safe tile before using the healing item
    if unit.hp < unit.job.base_stats.max_hp * HP_THRESHOLD_DANGER and getattr(unit, "heal_uses", 0) > 0:
        if (can_attack(unit.job) and len(enemies_in_range) > 0) or (can_heal(unit) and len(allies_in_range) > 0):
            safe_dest = find_safe_heal_tile(unit, grid, all_enemies)
            return Action(
                action_type = "heal_item",
                destination = safe_dest,
                target = None,
                extra = {"reason": "emergency_heal_below_25_percent"},
            )

    if can_attack(unit.job):
        if len(enemies_in_range) == 0:
            use_item = (
                unit.hp < unit.job.base_stats.max_hp * HP_THRESHOLD_NO_TARGETS
                and getattr(unit, "heal_uses", 0) > 0
            )
            if use_item:
                safe_dest = find_safe_heal_tile(unit, grid, all_enemies)
                return Action(
                    action_type = "heal_item",
                    destination = safe_dest,
                    target = None,
                    extra = {"reason": "safe_heal_no_targets_below_50_percent"},
                )

            destination = find_attack_approach_tile(unit, grid, units)
            return Action(
                action_type = "move_only",
                destination = tuple(destination),
                target = None,
                extra = {
                    "use_heal_item_after_move": False,
                    "approach_tile": getattr(unit, "approach_tile", None),
                    "closest_enemy": getattr(unit, "closest_enemy", None),
                },
            )

        elif len(enemies_in_range) == 1:
            enemy_eval = evals[0]
            return Action(
                action_type = "attack",
                destination = enemy_eval["position"],
                target = enemy_eval["enemy"],
                extra = {"eval": enemy_eval, "reason": "single_enemy_in_range"},
            )

        else:
            chosen, sorted_evals = choose_target_softmax(evals, difficulty, rng=rng)
            return Action(
                action_type = "attack",
                destination = chosen["position"],
                target = chosen["enemy"],
                extra = {
                    "eval": chosen,
                    "reason": "weighted_gain_selection",
                    "candidates": sorted_evals,
                },
            )

    elif can_heal(unit):
        if len(allies_in_range) > 0:
            target_ally = min(allies_in_range, key=lambda a: a.hp)

            if target_ally.hp < target_ally.job.base_stats.max_hp * HP_THRESHOLD_ALLY_HEAL:
                heal_dest = find_ally_heal_tile(unit, target_ally, grid, all_enemies)
                return Action(
                    action_type = "heal_staff",
                    destination = heal_dest,
                    target = target_ally,
                    extra = {
                        "ally_hp": target_ally.hp,
                        "ally_max_hp": target_ally.job.base_stats.max_hp,
                    },
                )

        use_item = (
            unit.hp < unit.job.base_stats.max_hp * HP_THRESHOLD_NO_TARGETS
            and getattr(unit, "heal_uses", 0) > 0
        )
        
        if use_item:
            safe_dest = find_safe_heal_tile(unit, grid, all_enemies)
            return Action(
                action_type = "heal_item",
                destination = safe_dest,
                target = None,
                extra = {"reason": "support_safe_self_heal"},
            )

        destination = find_best_defense_tile(unit, grid, enemies = all_enemies, units = units)
        return Action(
            action_type = "move_only",
            destination = destination,
            target = None,
            extra = {"use_heal_item_after_move": False},
        )

    return Action(action_type = "wait", destination = tuple(unit.position), target = None)


# Moves the unit, resolves the action effect, and returns an outcome summary
def execute_action(action, unit, grid, rng = None):
    if rng is None:
        rng = random

    start_pos = tuple(unit.position)
    dest_pos = tuple(action.destination)

    move_unit(unit, dest_pos, grid)

    outcome = {
        "unit_id": unit.id,
        "action_type": action.action_type,
        "from": start_pos,
        "to": dest_pos,
        "healed": 0,
        "damage_dealt": 0,
        "damage_received": 0,
        "target_id": getattr(action.target, "id", None),
    }

    if action.action_type == "heal_item":
        healed = use_healing_item(unit)
        outcome["healed"] = healed

    elif action.action_type == "attack" and action.target is not None:
        target = action.target
        dist = abs(unit.position[0] - target.position[0]) + abs(unit.position[1] - target.position[1])
        attacker_tile = grid[unit.position[0]][unit.position[1]]
        defender_tile = grid[target.position[0]][target.position[1]]
        dealt_att, dealt_def = resolve_combat(dist, unit, target, attacker_tile, defender_tile, rng=rng)
        outcome["damage_dealt"] = dealt_att
        outcome["damage_received"] = dealt_def

        if not target.alive:
            remove_unit_from_grid(target, grid)
            outcome["target_defeated"] = True

        if not unit.alive:
            remove_unit_from_grid(unit, grid)
            outcome["actor_defeated"] = True

    elif action.action_type == "heal_staff" and action.target is not None:
        target = action.target
        amount = heal_amount(unit)
        before_hp = target.hp
        target.hp = min(target.job.base_stats.max_hp, target.hp + amount)
        outcome["healed"] = target.hp - before_hp

    elif action.action_type == "move_only":
        if action.extra.get("use_heal_item_after_move"):
            healed = use_healing_item(unit)
            outcome["healed"] = healed

    unit.acted = True
    return outcome


# Decides and executes a single action for the active unit
def take_action(unit, grid, units, rng = None, difficulty = "medium"):
    action = decide_action(unit, grid, units, rng = rng, difficulty = difficulty)
    outcome = execute_action(action, unit, grid, rng = rng)
    return action, outcome