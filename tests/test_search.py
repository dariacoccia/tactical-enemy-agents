import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "classes"))

from units.Unit import Unit
from units.Job import DB_Jobs, random_jobs
from grid.Map import load_map
from grid.Tile import Tile


def make_unit(job, position, unit_id, team):
    unit = Unit(job, position, (1, 2) if job == "Mage" else (1, 1), 1)
    unit.id = unit_id
    unit.team = team
    return unit


def place(grid, unit):
    row, col = unit.position
    grid[row][col].unit_id = unit.id


class SearchTests(unittest.TestCase):
    def test_random_jobs_is_repeatable_and_limits_priest(self):
        for seed in range(20):
            jobs = random_jobs(12, random.Random(seed))
            self.assertEqual(jobs, random_jobs(12, random.Random(seed)))
            self.assertEqual(len(jobs), 12)
            self.assertLessEqual(
                sum(DB_Jobs[name].weapon == "Staff" for name in jobs), 1
            )

    def test_movement_and_targets_after_movement(self):
        grid = [[Tile("None", None) for _ in range(5)] for _ in range(5)]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        ally = make_unit("Knight", (2, 1), 2, "ally")
        enemy = make_unit("Knight", (0, 3), 100, "enemy")
        for unit in (actor, ally, enemy):
            place(grid, unit)

        walkable, enemies, allies = actor.search(grid, {"ally": [actor, ally], "enemy": [enemy]})

        self.assertIn((0, 0), walkable)
        self.assertIn((0, 2), walkable)
        self.assertNotIn(ally.position, walkable)
        self.assertNotIn(enemy.position, walkable)
        self.assertEqual(enemies, [enemy])  # mov 2 + range 1
        self.assertEqual(allies, [ally])

    def test_cliff_blocks_movement_but_mage_can_reach_target(self):
        grid = [[Tile("None", None) for _ in range(5)]]
        grid[0][1] = Tile("Cliff", None)
        actor = make_unit("Mage", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 2), 100, "enemy")
        place(grid, actor)
        place(grid, enemy)

        walkable, enemies, _ = actor.search(grid, {"ally": [actor], "enemy": [enemy]})

        self.assertEqual(walkable, [(0, 0)])
        self.assertEqual(enemies, [enemy])

    def test_entry_cost_limits_movement_and_target_range(self):
        grid = [[Tile("None", None), Tile("Forest", None),
                 Tile("None", None), Tile("None", None)]]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 3), 100, "enemy")
        place(grid, actor)
        place(grid, enemy)

        walkable, enemies, _ = actor.search(grid, {"ally": [actor], "enemy": [enemy]})

        self.assertEqual(set(walkable), {(0, 0), (0, 1)})
        self.assertEqual(enemies, [])

    def test_river_cost_uses_a_barbarians_full_move_and_is_paid_on_entry(self):
        grid = [[Tile(terrain, None) for terrain in ("None", "River", "None", "None")]]
        actor = make_unit("Barbarian", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 2), 100, "enemy")
        place(grid, actor)
        place(grid, enemy)
        units = {"ally": [actor], "enemy": [enemy]}

        self.assertEqual(grid[0][1].terrain.mov_cost, actor.job.base_stats.mov)
        walkable, enemies, _ = actor.search(grid, units)
        self.assertEqual(set(walkable), {(0, 0), (0, 1)})
        self.assertEqual(enemies, [enemy])

        grid[0][0].unit_id = None
        grid[0][2].unit_id = None
        enemy.position = (0, 3)
        actor.position = (0, 1)
        place(grid, enemy)
        place(grid, actor)
        walkable, _, _ = actor.search(grid, units)
        self.assertIn((0, 2), walkable)

    def test_start_tile_is_free_and_cheaper_path_wins(self):
        grid = [[Tile("Forest", None), Tile("None", None), Tile("None", None)]]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        place(grid, actor)

        walkable, _, _ = actor.search(grid, {"ally": [actor], "enemy": []})
        self.assertEqual(set(walkable), {(0, 0), (0, 1), (0, 2)})

        grid = [[Tile("None", None), Tile("None", None)],
                [Tile("Forest", None), Tile("None", None)]]
        actor.position = (0, 0)
        place(grid, actor)
        walkable, _, _ = actor.search(grid, {"ally": [actor], "enemy": []})
        self.assertEqual(set(walkable), {(0, 0), (0, 1), (1, 0), (1, 1)})

    def test_can_cross_ally_but_cannot_stop_on_ally(self):
        grid = [[Tile("None", None), Tile("Forest", None),
                 Tile("None", None), Tile("None", None)]]
        actor = make_unit("Mage", (0, 0), 1, "ally")
        ally = make_unit("Knight", (0, 1), 2, "ally")
        enemy = make_unit("Knight", (0, 3), 100, "enemy")
        for unit in (actor, ally, enemy):
            place(grid, unit)

        walkable, enemies, allies = actor.search(
            grid, {"ally": [actor, ally], "enemy": [enemy]}
        )

        self.assertEqual(set(walkable), {(0, 0), (0, 2)})
        self.assertEqual(enemies, [enemy])
        self.assertEqual(allies, [ally])

    def test_crossing_ally_still_pays_entry_cost(self):
        grid = [[Tile("None", None), Tile("Forest", None),
                 Tile("None", None), Tile("None", None)]]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        ally = make_unit("Knight", (0, 1), 2, "ally")
        enemy = make_unit("Knight", (0, 3), 100, "enemy")
        for unit in (actor, ally, enemy):
            place(grid, unit)

        walkable, enemies, _ = actor.search(
            grid, {"ally": [actor, ally], "enemy": [enemy]}
        )

        self.assertEqual(walkable, [(0, 0)])
        self.assertEqual(enemies, [])

        grid[0][1] = Tile("None", ally.id)
        walkable, enemies, _ = actor.search(
            grid, {"ally": [actor, ally], "enemy": [enemy]}
        )
        self.assertEqual(set(walkable), {(0, 0), (0, 2)})
        self.assertEqual(enemies, [enemy])

    def test_ally_tile_is_not_an_attack_origin(self):
        grid = [[Tile("None", None) for _ in range(3)]]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        ally = make_unit("Knight", (0, 1), 2, "ally")
        enemy = make_unit("Knight", (0, 2), 100, "enemy")
        for unit in (actor, ally, enemy):
            place(grid, unit)

        walkable, enemies, allies = actor.search(
            grid, {"ally": [actor, ally], "enemy": [enemy]}
        )
        self.assertEqual(walkable, [(0, 0)])
        self.assertEqual(enemies, [])
        self.assertEqual(allies, [ally])

    def test_enemy_blocks_passage(self):
        grid = [[Tile("None", None) for _ in range(3)]]
        actor = make_unit("Cavalier", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 1), 100, "enemy")
        place(grid, actor)
        place(grid, enemy)

        walkable, enemies, _ = actor.search(grid, {"ally": [actor], "enemy": [enemy]})
        self.assertEqual(walkable, [(0, 0)])
        self.assertEqual(enemies, [enemy])

    def test_melee_approaches_distant_enemy(self):
        grid = [[Tile("None", None) for _ in range(6)]]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 5), 100, "enemy")
        place(grid, actor)
        place(grid, enemy)

        units = {"ally": [actor], "enemy": [enemy]}
        full_search = actor.search(grid, units)
        self.assertEqual(full_search[1], [])
        self.assertIs(actor.closest_enemy, enemy)
        self.assertEqual(actor.approach_tile, (0, 2))
        self.assertIn(actor.approach_tile, actor.walkable)

        self.assertEqual(actor.search(grid, units, include_approach=False), full_search)
        self.assertIsNone(actor.closest_enemy)
        self.assertIsNone(actor.approach_tile)

        grid[0][5].unit_id = None
        enemy.position = (0, 3)
        place(grid, enemy)
        actor.search(grid, units)
        self.assertEqual(actor.enemies_in_range, [enemy])
        self.assertIsNone(actor.closest_enemy)
        self.assertIsNone(actor.approach_tile)

    def test_approach_stays_put_when_first_entry_exceeds_movement(self):
        grid = [[Tile("None", None), Tile("River", None),
                 Tile("None", None), Tile("None", None)]]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 3), 100, "enemy")
        place(grid, actor)
        place(grid, enemy)

        actor.search(grid, {"ally": [actor], "enemy": [enemy]})
        self.assertIsNone(actor.closest_enemy)
        self.assertIsNone(actor.approach_tile)

    def test_approach_routes_a_slow_unit_around_expensive_water(self):
        grid = [
            [Tile("River" if col == 2 and row < 7 else "None", None) for col in range(8)]
            for row in range(8)
        ]
        actor = make_unit("Knight", (1, 1), 1, "ally")
        enemy = make_unit("Knight", (1, 4), 100, "enemy")
        place(grid, actor)
        place(grid, enemy)

        actor.search(grid, {"ally": [actor], "enemy": [enemy]})

        self.assertIs(actor.closest_enemy, enemy)
        self.assertEqual(actor.approach_tile, (3, 1))
        self.assertIn(actor.approach_tile, actor.walkable)

    def test_melee_chooses_lowest_cost_route_and_closest_enemy(self):
        grid = [[Tile("None", None) for _ in range(6)] for _ in range(3)]
        grid[0][1] = Tile("River", None)
        actor = make_unit("Knight", (0, 0), 1, "ally")
        distant_enemy = make_unit("Knight", (0, 4), 100, "enemy")
        near_enemy = make_unit("Knight", (2, 3), 101, "enemy")
        for unit in (actor, distant_enemy, near_enemy):
            place(grid, unit)

        actor.search(grid, {"ally": [actor], "enemy": [distant_enemy, near_enemy]})
        self.assertEqual(actor.enemies_in_range, [])
        self.assertIs(actor.closest_enemy, near_enemy)
        self.assertEqual(actor.approach_tile, (1, 1))

    def test_melee_approach_crosses_ally_but_not_enemy_or_cliff(self):
        grid = [[Tile("None", None) for _ in range(6)]]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        ally = make_unit("Knight", (0, 1), 2, "ally")
        enemy = make_unit("Knight", (0, 5), 100, "enemy")
        for unit in (actor, ally, enemy):
            place(grid, unit)

        actor.search(grid, {"ally": [actor, ally], "enemy": [enemy]})
        self.assertEqual(actor.approach_tile, (0, 2))

        grid[0][2] = Tile("Cliff", None)
        actor.search(grid, {"ally": [actor, ally], "enemy": [enemy]})
        self.assertIsNone(actor.closest_enemy)
        self.assertIsNone(actor.approach_tile)

    def test_approach_only_for_melee_without_attackable_enemy(self):
        grid = [[Tile("None", None) for _ in range(7)]]
        actor = make_unit("Mage", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 6), 100, "enemy")
        place(grid, actor)
        place(grid, enemy)
        actor.search(grid, {"ally": [actor], "enemy": [enemy]})
        self.assertIs(actor.closest_enemy, enemy)
        self.assertEqual(actor.approach_tile, (0, 3))

        actor = make_unit("Knight", (0, 3), 2, "ally")
        place(grid, actor)
        actor.search(grid, {"ally": [actor], "enemy": [enemy]})
        self.assertEqual(actor.enemies_in_range, [enemy])
        self.assertIsNone(actor.closest_enemy)
        self.assertIsNone(actor.approach_tile)

    def test_dead_units_are_excluded(self):
        grid = [[Tile("None", None) for _ in range(2)]]
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 1), 100, "enemy")
        for unit in (actor, enemy):
            place(grid, unit)
        units = {"ally": [actor], "enemy": [enemy]}

        self.assertEqual(actor.search(grid, units)[1], [enemy])
        enemy.hp = 0
        self.assertEqual(actor.search(grid, units)[1], [])
        actor.hp = 0
        self.assertEqual(actor.search(grid, units), ([], [], []))

    def test_map_load_and_reset_populate_all_searches(self):
        grid, _, _ = load_map(1, 8)
        self.assertEqual(len(grid), 8)

        from training.environment.grid_setup import TacticalGridEnv

        env = TacticalGridEnv(grid_size=8, map_id=1)
        _, info = env.reset(seed=42)

        self.assertEqual(info["map_id"], 1)
        self.assertEqual(len(info["units"]["ally"]), 3)
        self.assertEqual(len(info["units"]["enemy"]), 3)
        for team, members in info["units"].items():
            for unit in members:
                self.assertEqual(unit.team, team)
                self.assertIn(unit.position, unit.walkable)
                self.assertEqual(env.grid[unit.position[0]][unit.position[1]].unit_id, unit.id)

    def test_cumulative_map_pool_restricts_sampled_maps(self):
        from training.environment.grid_setup import TacticalGridEnv

        env = TacticalGridEnv(grid_size=8, map_id=(1, 2))
        seen = {env.reset(seed=s)[1]["map_id"] for s in range(40)}
        self.assertEqual(seen, {1, 2})


if __name__ == "__main__":
    unittest.main()
