import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "classes"))

from grid.Tile import Tile
from units.Unit import Unit
from battle.Turn import (sort_units_by_priority, execute_phase, execute_turn, TurnManager)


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


class TurnTests(unittest.TestCase):

    def setUp(self):
        self.grid = [[Tile("None", None) for _ in range(6)] for _ in range(6)]

    # Verifies action order: Mage > Knight > Barbarian > Cavalier > Priest
    def test_generic_order_across_all_classes(self):
        mage = make_unit("Mage", (0, 0), 10, "ally")
        knight = make_unit("Knight", (0, 1), 20, "ally")
        barbarian = make_unit("Barbarian", (0, 2), 30, "ally")
        cavalier = make_unit("Cavalier", (0, 3), 40, "ally")
        priest = make_unit("Priest", (0, 4), 50, "ally")

        shuffled = [cavalier, priest, barbarian, mage, knight]
        sorted_units = sort_units_by_priority(shuffled)

        expected = [mage, knight, barbarian, cavalier, priest]
        self.assertEqual(sorted_units, expected)

    # Verifies two units of the same class tie-break by lowest unit ID
    def test_same_class_tie_breaking_by_id(self):
        k3 = make_unit("Knight", (0, 0), 15, "ally")
        k1 = make_unit("Knight", (0, 1), 3, "ally")
        k2 = make_unit("Knight", (0, 2), 8, "ally")

        sorted_units = sort_units_by_priority([k3, k1, k2])
        self.assertEqual([u.id for u in sorted_units], [3, 8, 15])

    # Verifies each unit acts against the updated grid state left by earlier actors
    def test_units_act_sequentially_and_see_updated_grid_state(self):
        cav1 = make_unit("Cavalier", (0, 0), 1, "ally")
        cav2 = make_unit("Cavalier", (1, 0), 2, "ally")
        enemy = make_unit("Knight", (0, 5), 100, "enemy")

        place(self.grid, cav1, cav2, enemy)
        units = {"ally": [cav1, cav2], "enemy": [enemy]}

        phase_res = execute_phase("ally", self.grid, units)

        self.assertEqual(phase_res["order"], [1, 2])
        self.assertTrue(cav1.acted)
        self.assertTrue(cav2.acted)

        self.assertNotEqual(cav1.position, (0, 0))

    # Verifies phase alternation across a complete turn
    def test_phase_execution_and_counter_turn(self):
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 5), 100, "enemy")
        place(self.grid, actor, enemy)
        units = {"ally": [actor], "enemy": [enemy]}

        turn_log = execute_turn(1, self.grid, units)
        self.assertEqual(turn_log["turn"], 1)
        self.assertIn("ally", turn_log["phases"])
        self.assertIn("enemy", turn_log["phases"])
        self.assertTrue(actor.acted)
        self.assertTrue(enemy.acted)

    # Verifies TurnManager runs a battle to completion
    def test_turn_manager_runs_battle_to_victory(self):
        ally_barbarian = make_unit("Barbarian", (0, 0), 1, "ally")
        weak_enemy = make_unit("Knight", (0, 1), 100, "enemy", hp=1)

        place(self.grid, ally_barbarian, weak_enemy)
        units = {"ally": [ally_barbarian], "enemy": [weak_enemy]}

        manager = TurnManager(self.grid, units)
        self.assertFalse(manager.is_over())

        result = manager.run(max_turns=5)
        self.assertEqual(result["winner"], "ally")
        self.assertTrue(manager.is_over())
        self.assertFalse(weak_enemy.alive)
        self.assertTrue(ally_barbarian.alive)


if __name__ == "__main__":
    unittest.main()
