import sys
from pathlib import Path

_CLASSES_DIR = Path(__file__).resolve().parents[1]
if str(_CLASSES_DIR) not in sys.path:
    sys.path.insert(0, str(_CLASSES_DIR))

from battle.Movement import get_tile_safety_score


# Finds the safest reachable tile within staff range of the target ally
def find_ally_heal_tile(healer, ally, grid, enemies):
    min_r, max_r = healer.act_range
    ar, ac = ally.position
    valid_positions = []

    for r, c in healer.walkable:
        dist = abs(r - ar) + abs(c - ac)
        if min_r <= dist <= max_r:
            valid_positions.append((r, c))

    if not valid_positions:
        return healer.position

    curr_r, curr_c = healer.position
    best_tile = max(
        valid_positions,
        key=lambda pos: (
            *get_tile_safety_score(pos, enemies),
            grid[pos[0]][pos[1]].terrain.defense,
            grid[pos[0]][pos[1]].terrain.avo,
            pos == (curr_r, curr_c),
        ),
    )
    return best_tile
