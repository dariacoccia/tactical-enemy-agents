import sys, random
from pathlib import Path
import gymnasium as gym

_CLASSES_DIR = Path(__file__).resolve().parents[2] / "classes"
if str(_CLASSES_DIR) not in sys.path:
    sys.path.insert(0, str(_CLASSES_DIR))

from units.Unit import Unit
from units.Job import DB_Jobs, random_jobs
from grid.Map import DB_Maps, load_map

TEAMS = ("ally", "enemy")
UNIT_ID_OFFSET = {"ally": 1, "enemy": 100}  # unit_id = offset + slot


class TacticalGridEnv(gym.Env):

    def __init__(self, grid_size, map_id = None):
        super().__init__()
        if grid_size not in DB_Maps:
            raise ValueError(f"Dimensione griglia non supportata: {grid_size}. Disponibili: {list(DB_Maps)}")

        self.grid_size = grid_size

        if map_id is None:
            self.map_pool = list(DB_Maps[grid_size].keys())
        elif isinstance(map_id, int):
            if map_id not in DB_Maps[grid_size]:
                raise ValueError(f"map_id {map_id!r} non presente per griglia {grid_size}x{grid_size}.")
            self.map_pool = [map_id]
        else:
            pool = list(dict.fromkeys(map_id))
            invalid = [m for m in pool if m not in DB_Maps[grid_size]]
            if not pool or invalid:
                raise ValueError(f"map_id {map_id!r} non valido per griglia {grid_size}x{grid_size}.")
            self.map_pool = pool

        self.map_id = None
        self.grid = None
        self.units = {}

    def reset(self, seed = None, *, include_approach: bool = True):
        super().reset(seed = seed)

        map_idx = int(self.np_random.integers(0, len(self.map_pool)))
        self.map_id = self.map_pool[map_idx]
        self.grid, spawn_enemy, spawn_ally = load_map(self.map_id, self.grid_size)
        spawns = {"ally": spawn_ally, "enemy": spawn_enemy}

        self.units = {}
        for team in TEAMS:
            self.units[team] = []
            for i, (job, (row, col)) in enumerate(zip(self._random_jobs(len(spawns[team])), spawns[team])):
                stats = DB_Jobs[job].fight_stats
                unit = Unit(
                    job = job,
                    position = (row, col),
                    act_range = (stats.min_range, stats.max_range),
                    heal_uses = 1,
                )
                unit.id = UNIT_ID_OFFSET[team] + i
                unit.team = team
                tile = self.grid[row][col]
                tile.unit_id = unit.id
                self.units[team].append(unit)

        self.refresh_searches(include_approach=include_approach)
        return self.grid, {"map_id": self.map_id, "units": self.units}

    def refresh_searches(self, *, include_approach: bool = True):
        for members in self.units.values():
            for unit in members:
                unit.search(self.grid, self.units, include_approach=include_approach)

    def _random_jobs(self, num):
        job_seed = int(self.np_random.integers(0, 2**31 - 1))
        return random_jobs(num, rng=random.Random(job_seed))
