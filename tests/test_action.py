import random, sys, unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "classes"))

from battle.Action import (take_action, evaluate_enemy_attack)
from grid.Tile import Tile
from units.Unit import Unit


def make_unit(job, position, unit_id, team, heal_uses=1, hp=None):
    act_range = (1, 2) if job == "Mage" else (1, 1)
    unit = Unit(job, position, act_range, heal_uses)
    unit.id = unit_id
    unit.team = team
    if hp is not None:
        unit.hp = hp
    return unit


def place(grid, *units):
    for unit in units:
        r, c = unit.position
        grid[r][c].unit_id = unit.id


class ActionTests(unittest.TestCase):

    def setUp(self):
        self.grid = [[Tile("None", None) for _ in range(6)] for _ in range(6)]

    # Attack unit with no enemies in range moves toward the closest enemy
    def test_no_targets_attack_unit_approaches_enemy(self):
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 5), 100, "enemy")
        place(self.grid, actor, enemy)
        units = {"ally": [actor], "enemy": [enemy]}

        actor.search(self.grid, units)
        self.assertEqual(actor.enemies_in_range, [])
        self.assertEqual(actor.allies_in_range, [])
        self.assertEqual(actor.approach_tile, (0, 2))

        action, outcome = take_action(actor, self.grid, units)
        self.assertEqual(action.action_type, "move_only")
        self.assertEqual(actor.position, (0, 2))
        self.assertTrue(actor.acted)

    # Support unit with no targets moves to the reachable tile with highest defense
    def test_no_targets_support_unit_seeks_max_defense_tile(self):
        priest = make_unit("Priest", (0, 0), 1, "ally")
        # Forest at (1,0) costs 2; Fort at (0,2) via plain costs 1+2 = 3 (both within MOV 3)
        self.grid[1][0] = Tile("Forest", None)
        self.grid[0][2] = Tile("Fort", None)
        place(self.grid, priest)
        units = {"ally": [priest], "enemy": []}

        priest.search(self.grid, units)
        self.assertIn((1, 0), priest.walkable)
        self.assertIn((0, 2), priest.walkable)
        action, outcome = take_action(priest, self.grid, units)

        self.assertEqual(action.destination, (0, 2))
        self.assertEqual(priest.position, (0, 2))
        self.assertTrue(priest.acted)

    # When no enemies are in range and HP < 50%, uses the healing item
    def test_no_targets_heals_with_item_after_move_if_hp_below_50_percent(self):
        barbarian = make_unit("Barbarian", (0, 0), 1, "ally", heal_uses=1, hp=10)
        enemy = make_unit("Knight", (0, 5), 100, "enemy")
        place(self.grid, barbarian, enemy)
        units = {"ally": [barbarian], "enemy": [enemy]}

        barbarian.search(self.grid, units)
        action, outcome = take_action(barbarian, self.grid, units)

        self.assertEqual(action.action_type, "heal_item")
        self.assertEqual(outcome["healed"], 10)
        self.assertEqual(barbarian.hp, 20)
        self.assertEqual(barbarian.heal_uses, 0)
        self.assertTrue(barbarian.acted)

    # When no enemies are in range and HP >= 50%, moves without using the healing item
    def test_no_targets_does_not_heal_if_hp_at_or_above_50_percent(self):
        barbarian = make_unit("Barbarian", (0, 0), 1, "ally", heal_uses=1, hp=11)
        enemy = make_unit("Knight", (0, 5), 100, "enemy")
        place(self.grid, barbarian, enemy)
        units = {"ally": [barbarian], "enemy": [enemy]}

        barbarian.search(self.grid, units)
        action, outcome = take_action(barbarian, self.grid, units)

        self.assertEqual(action.action_type, "move_only")
        self.assertEqual(outcome["healed"], 0)
        self.assertEqual(barbarian.hp, 11)
        self.assertEqual(barbarian.heal_uses, 1)

    # When targets are in range but HP < 25% and heal_uses > 0, uses the healing item
    def test_targets_in_range_emergency_heal_below_25_percent(self):
        actor = make_unit("Knight", (0, 0), 1, "ally", heal_uses=1, hp=4)
        enemy = make_unit("Knight", (0, 1), 100, "enemy")
        place(self.grid, actor, enemy)
        units = {"ally": [actor], "enemy": [enemy]}

        actor.search(self.grid, units)
        self.assertEqual(len(actor.enemies_in_range), 1)

        action, outcome = take_action(actor, self.grid, units)
        self.assertEqual(action.action_type, "heal_item")
        self.assertEqual(actor.hp, 14)
        self.assertEqual(actor.heal_uses, 0)
        self.assertTrue(actor.acted)

    # When HP < 25% without healing items (heal_uses=0), proceeds to attack
    def test_targets_in_range_no_heal_item_available_attacks_instead(self):
        actor = make_unit("Knight", (0, 0), 1, "ally", heal_uses=0, hp=4)
        enemy = make_unit("Knight", (0, 1), 100, "enemy")
        place(self.grid, actor, enemy)
        units = {"ally": [actor], "enemy": [enemy]}

        actor.search(self.grid, units)
        action, outcome = take_action(actor, self.grid, units)

        self.assertEqual(action.action_type, "attack")
        self.assertEqual(action.target, enemy)
        self.assertTrue(actor.acted)

    def test_lethal_priority_accounts_for_the_counterattack_before_second_strike(self):
        for actor_hp, enemy_hp, expected_action, expected_actor_hp in (
            (1, 18, "heal_item", 11),
            (1, 9, "attack", 1),
            (14, 18, "attack", 1),
        ):
            with self.subTest(actor_hp=actor_hp, enemy_hp=enemy_hp):
                grid = [[Tile("None", None) for _ in range(6)] for _ in range(6)]
                actor = make_unit("Barbarian", (0, 0), 1, "ally", hp=actor_hp)
                enemy = make_unit("Knight", (0, 1), 100, "enemy", hp=enemy_hp)
                place(grid, actor, enemy)
                units = {"ally": [actor], "enemy": [enemy]}
                actor.search(grid, units)
                rng = random.Random(1)

                with patch.object(rng, "randrange", return_value=40):
                    action, outcome = take_action(actor, grid, units, rng=rng)

                self.assertEqual(action.action_type, expected_action)
                self.assertEqual(actor.hp, expected_actor_hp)
                if expected_action == "attack":
                    self.assertEqual(action.extra["reason"], "lethal_damage_dealable")
                    self.assertTrue(outcome["target_defeated"])
                else:
                    self.assertEqual(outcome["healed"], 10)
                    self.assertEqual(enemy.hp, enemy_hp)

    # With exactly one enemy in range, attacks it directly
    def test_attack_unit_cardinality_1_attacks(self):
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 2), 100, "enemy")
        place(self.grid, actor, enemy)
        units = {"ally": [actor], "enemy": [enemy]}

        actor.search(self.grid, units)
        self.assertEqual(len(actor.enemies_in_range), 1)

        action, outcome = take_action(actor, self.grid, units, rng=random.Random(1))
        self.assertEqual(action.action_type, "attack")
        self.assertEqual(action.target, enemy)
        self.assertGreater(outcome["damage_dealt"], 0)
        self.assertTrue(actor.acted)

    # With multiple enemies in range and a killable target, prioritizes the lethal strike
    def test_attack_unit_cardinality_greater_than_1_killable_enemy(self):
        actor = make_unit("Barbarian", (0, 0), 1, "ally")
        healthy_enemy = make_unit("Knight", (0, 1), 100, "enemy", hp=18)
        weak_enemy = make_unit("Knight", (1, 0), 101, "enemy", hp=4)
        place(self.grid, actor, healthy_enemy, weak_enemy)
        units = {"ally": [actor], "enemy": [healthy_enemy, weak_enemy]}

        actor.search(self.grid, units)
        self.assertEqual(len(actor.enemies_in_range), 2)

        action, outcome = take_action(actor, self.grid, units)
        self.assertEqual(action.action_type, "attack")
        self.assertEqual(action.target, weak_enemy)
        self.assertEqual(action.extra["reason"], "lethal_damage_dealable")

    # With multiple non-killable enemies in range, ranks by gain and samples via softmax
    def test_attack_unit_cardinality_greater_than_1_weighted_gain_selection(self):
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy_a = make_unit("Knight", (0, 1), 100, "enemy", hp=18)
        enemy_b = make_unit("Barbarian", (1, 0), 101, "enemy", hp=22)
        place(self.grid, actor, enemy_a, enemy_b)
        units = {"ally": [actor], "enemy": [enemy_a, enemy_b]}

        actor.search(self.grid, units)
        self.assertEqual(len(actor.enemies_in_range), 2)

        eval_a = evaluate_enemy_attack(actor, enemy_a, self.grid)
        eval_b = evaluate_enemy_attack(actor, enemy_b, self.grid)
        self.assertFalse(eval_a["can_kill"])
        self.assertFalse(eval_b["can_kill"])

        rng = random.Random(42)
        action, outcome = take_action(actor, self.grid, units, rng=rng)

        self.assertEqual(action.action_type, "attack")
        self.assertEqual(action.extra["reason"], "weighted_gain_selection")
        candidates = action.extra["candidates"]
        self.assertEqual(len(candidates), 2)
        self.assertGreaterEqual(candidates[0]["gain"], candidates[1]["gain"])
        total_pct = sum(c["percentage"] for c in candidates)
        self.assertAlmostEqual(total_pct, 100.0, places=1)
        self.assertIn(action.target, [enemy_a, enemy_b])

    # Support unit heals the lowest-HP ally in range when HP < 50%
    def test_support_unit_heals_lowest_hp_ally_if_below_50_percent(self):
        priest = make_unit("Priest", (0, 0), 1, "ally")
        injured_cavalier = make_unit("Cavalier", (0, 1), 2, "ally", hp=6)
        healthy_knight = make_unit("Knight", (1, 0), 3, "ally", hp=15)
        place(self.grid, priest, injured_cavalier, healthy_knight)
        units = {"ally": [priest, injured_cavalier, healthy_knight], "enemy": []}

        priest.search(self.grid, units)
        self.assertEqual(len(priest.allies_in_range), 2)

        action, outcome = take_action(priest, self.grid, units)
        self.assertEqual(action.action_type, "heal_staff")
        self.assertEqual(action.target, injured_cavalier)
        self.assertGreater(outcome["healed"], 0)
        self.assertGreater(injured_cavalier.hp, 6)
        self.assertTrue(priest.acted)

    # Support unit skips staff heal if the lowest-HP ally has HP >= 50%
    def test_support_unit_confirms_position_if_lowest_hp_ally_at_least_50_percent(self):
        priest = make_unit("Priest", (0, 0), 1, "ally")
        cavalier = make_unit("Cavalier", (0, 1), 2, "ally", hp=12)
        place(self.grid, priest, cavalier)
        units = {"ally": [priest, cavalier], "enemy": []}

        priest.search(self.grid, units)
        self.assertEqual(len(priest.allies_in_range), 1)

        action, outcome = take_action(priest, self.grid, units)
        self.assertEqual(action.action_type, "move_only")
        self.assertEqual(priest.position, (0, 0))
        self.assertEqual(outcome["healed"], 0)
        self.assertTrue(priest.acted)

    # Defeated unit is removed from the map, freeing its tile
    def test_dead_unit_is_removed_and_tile_is_freed(self):
        barbarian = make_unit("Barbarian", (0, 0), 1, "ally")
        weak_enemy = make_unit("Knight", (0, 1), 100, "enemy", hp=1)
        place(self.grid, barbarian, weak_enemy)
        units = {"ally": [barbarian], "enemy": [weak_enemy]}

        self.assertEqual(self.grid[0][1].unit_id, 100)

        action, outcome = take_action(barbarian, self.grid, units, rng=random.Random(1))

        self.assertEqual(action.action_type, "attack")
        self.assertFalse(weak_enemy.alive)
        self.assertEqual(weak_enemy.hp, 0)
        self.assertIsNone(self.grid[0][1].unit_id)


if __name__ == "__main__":
    unittest.main()
