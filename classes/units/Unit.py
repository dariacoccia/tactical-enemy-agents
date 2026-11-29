from heapq import heappop, heappush

from .Job import Job, DB_Jobs
from battle.Movement import movement_neighbors, find_attack_approach_tile

ATTACK_WEAPONS = {"axe", "sword", "spear", "tome"}
OBJECT_HEAL = 10


class Unit:
    def __init__(self, job, position, act_range = None, heal_uses = 0, profile = "default"):
        self.job_ID = job
        self.job: Job = DB_Jobs[job]
        self.position: tuple = tuple(position)
        self.act_range = act_range or (
            self.job.fight_stats.min_range,
            self.job.fight_stats.max_range,
        )
        self.heal_uses = heal_uses
        self.profile = profile

        self.id = None
        self.team = None
        self.hp = self.job.base_stats.max_hp
        self.acted = False

        self.walkable = []
        self.enemies_in_range = []
        self.allies_in_range = []
        self.closest_enemy = None
        self.approach_tile = None

    @property
    def alive(self):
        return self.hp > 0

    # Computes reachable tiles plus enemies and allies within action range
    def search(self, grid, units, *, include_approach=True):
        if not self.alive:
            self.walkable = []
            self.enemies_in_range = []
            self.allies_in_range = []
            self.closest_enemy = None
            self.approach_tile = None
            return self.walkable, self.enemies_in_range, self.allies_in_range

        start = tuple(self.position)
        movement = self.job.base_stats.mov
        min_range, max_range = self.act_range
        allied_ids = {
            unit.id for unit in units.get(self.team, [])
            if unit is not self and unit.id is not None
        }
        queue = [(0, *start)]
        best_cost = {start: 0}
        reachable = []

        while queue:
            cost, row, col = heappop(queue)
            if cost != best_cost[(row, col)]:
                continue
            if (row, col) == start or grid[row][col].unit_id is None:
                reachable.append((row, col))

            for position, entry_cost in movement_neighbors(grid, row, col, allied_ids):
                next_cost = cost + entry_cost
                if next_cost > movement or next_cost >= best_cost.get(position, float("inf")):
                    continue
                best_cost[position] = next_cost
                heappush(queue, (next_cost, *position))

        def in_range(target):
            if target is self or not target.alive:
                return False
            target_row, target_col = target.position
            return any(
                min_range <= abs(row - target_row) + abs(col - target_col) <= max_range
                for row, col in reachable
            )

        self.walkable = reachable
        self.enemies_in_range = [
            target for team, members in units.items()
            if team != self.team for target in members if in_range(target)
        ]
        self.allies_in_range = [
            target for target in units.get(self.team, [])
            if in_range(target)
        ]
        self.closest_enemy = None
        self.approach_tile = None

        # find_attack_approach_tile populates self.closest_enemy and self.approach_tile
        if (
            include_approach
            and self.job.weapon.lower() in ATTACK_WEAPONS
            and not self.enemies_in_range
        ):
            find_attack_approach_tile(self, grid, units)

        return self.walkable, self.enemies_in_range, self.allies_in_range


def remove_unit_from_grid(unit, grid):
    if unit is not None and getattr(unit, "position", None) is not None:
        r, c = unit.position
        if 0 <= r < len(grid) and 0 <= c < len(grid[r]):
            if grid[r][c].unit_id == unit.id:
                grid[r][c].unit_id = None


def use_healing_item(unit, heal_power = OBJECT_HEAL):
    if getattr(unit, "heal_uses", 0) <= 0:
        return 0
    max_hp = unit.job.base_stats.max_hp
    amount = min(heal_power, max_hp - unit.hp)
    unit.hp += amount
    unit.heal_uses -= 1
    return amount
