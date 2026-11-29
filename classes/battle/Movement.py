from heapq import heappop, heappush

# Yields traversable orthogonal neighbor coordinates and their entry movement cost
def movement_neighbors(grid, row, col, allied_ids):
    for next_row, next_col in ((row - 1, col), (row + 1, col),
                               (row, col - 1), (row, col + 1)):
        if not (0 <= next_row < len(grid) and
                0 <= next_col < len(grid[next_row])):
            continue
        tile = grid[next_row][next_col]
        if tile.terrain.walkable and (tile.unit_id is None or
                                      tile.unit_id in allied_ids):
            yield (next_row, next_col), tile.terrain.mov_cost


# Moves the unit to new_position and updates grid tile occupancy
def move_unit(unit, new_position, grid):
    if new_position == unit.position:
        return
    old_row, old_col = unit.position
    new_row, new_col = new_position
    if grid[old_row][old_col].unit_id == unit.id:
        grid[old_row][old_col].unit_id = None
    grid[new_row][new_col].unit_id = unit.id
    unit.position = (new_row, new_col)


# Returns (min_margin, sum_margin) relative to each live enemy's max threat range
def get_tile_safety_score(pos, enemies, excluded_enemy = None):
    r, c = pos
    alive_enemies = [
        e for e in (enemies or [])
        if e is not excluded_enemy and getattr(e, "alive", True)
    ]
    if not alive_enemies:
        return (999, 999)

    margins = []
    for enemy in alive_enemies:
        er, ec = enemy.position
        _, e_max = getattr(enemy, "act_range", (1, 1))
        base_stats = getattr(getattr(enemy, "job", None), "base_stats", None)
        e_mov = getattr(base_stats, "mov", 0)
        dist = abs(r - er) + abs(c - ec)
        margins.append(dist - (e_mov + e_max))

    return (min(margins), sum(margins))


# Finds the safest reachable tile for self-healing away from enemy threat ranges
def find_safe_heal_tile(unit, grid, enemies):
    curr_pos = tuple(unit.position)
    candidates = list(unit.walkable) if unit.walkable else [curr_pos]
    if curr_pos not in candidates:
        candidates.append(curr_pos)

    needs_heal = unit.hp < unit.job.base_stats.max_hp

    def safety_key(pos):
        min_margin, sum_margin = get_tile_safety_score(pos, enemies)
        tile = grid[pos[0]][pos[1]]
        heal_bonus = getattr(tile.terrain, "heal", 0) if needs_heal else 0
        return (
            min_margin,
            sum_margin,
            heal_bonus,
            tile.terrain.defense,
            tile.terrain.avo,
            pos == curr_pos,
        )

    return max(candidates, key=safety_key)


# Finds the safest reachable defensive tile, staying near the lowest-HP ally if provided
def find_best_defense_tile(unit, grid, enemies = None, units = None):
    if not unit.walkable:
        return unit.position

    curr_r, curr_c = unit.position
    curr_pos = (curr_r, curr_c)
    _, max_range = getattr(unit, "act_range", (1, 1))
    needs_heal = unit.hp < unit.job.base_stats.max_hp

    target_ally = None
    if units is not None:
        allies = [
            ally for ally in units.get(unit.team, [])
            if ally is not unit and getattr(ally, "alive", True)
        ]
        if allies:
            target_ally = min(
                allies,
                key=lambda a: (a.hp, abs(a.position[0] - curr_r) + abs(a.position[1] - curr_c)),
            )

    def defense_key(pos):
        min_margin, sum_margin = get_tile_safety_score(pos, enemies)
        tile = grid[pos[0]][pos[1]]
        heal_bonus = getattr(tile.terrain, "heal", 0) if needs_heal else 0

        dist_outside_range = 0
        if target_ally is not None:
            ar, ac = target_ally.position
            dist = abs(pos[0] - ar) + abs(pos[1] - ac)
            dist_outside_range = max(0, dist - max_range)

        return (
            min_margin > 0,
            -dist_outside_range,
            min_margin,
            heal_bonus,
            tile.terrain.defense,
            tile.terrain.avo,
            sum_margin,
            -(abs(pos[0] - curr_r) + abs(pos[1] - curr_c)),
        )

    best_tile = max(unit.walkable, key = defense_key)
    if defense_key(curr_pos) == defense_key(best_tile):
        return unit.position
    return best_tile


# Uses Dijkstra to find the nearest engagement tile and returns the farthest reachable step
def find_attack_approach_tile(unit, grid, units):
    enemies = [
        target for team, members in units.items()
        if team != unit.team for target in members if getattr(target, "alive", True)
    ]
    if not enemies:
        return tuple(unit.position)

    allied_ids = {
        u.id for u in units.get(unit.team, [])
        if u is not unit and getattr(u, "id", None) is not None
    }

    movement = unit.job.base_stats.mov
    min_range, max_range = getattr(unit, "act_range", (1, 1))

    start = tuple(unit.position)
    queue = [(0, *start)]
    best_cost = {start: 0}
    previous = {}

    while queue:
        cost, row, col = heappop(queue)
        pos = (row, col)

        if cost != best_cost[pos]:
            continue

        if pos == start or grid[row][col].unit_id is None:
            for enemy in enemies:
                er, ec = enemy.position
                dist = abs(row - er) + abs(col - ec)

                if min_range <= dist <= max_range:
                    path = []
                    curr = pos
                    while curr != start:
                        path.append(curr)
                        curr = previous[curr]

                    approach = start
                    for step in reversed(path):
                        sr, sc = step
                        if best_cost[step] <= movement and grid[sr][sc].unit_id is None:
                            approach = step

                    unit.closest_enemy = enemy
                    unit.approach_tile = approach
                    return approach

        for neighbor, entry_cost in movement_neighbors(grid, row, col, allied_ids):
            if entry_cost > movement:
                continue
            next_cost = cost + entry_cost
            if next_cost >= best_cost.get(neighbor, float("inf")):
                continue
            best_cost[neighbor] = next_cost
            previous[neighbor] = pos
            heappush(queue, (next_cost, *neighbor))

    return start


# Minimum remaining movement cost from each grid tile to any valid attack tile
def attack_approach_costs(unit, grid, units):
    enemies = [
        target.position for team, members in units.items()
        if team != unit.team for target in members if target.alive
    ]
    passable_units = {ally.id for ally in units[unit.team] if ally.id is not None}
    movement = unit.job.base_stats.mov
    low, high = unit.act_range
    costs = {}
    queue = []
    for row, tiles in enumerate(grid):
        for col, tile in enumerate(tiles):
            if not tile.terrain.walkable or (tile.unit_id is not None and (row, col) != unit.position):
                continue
            if any(low <= abs(row - er) + abs(col - ec) <= high for er, ec in enemies):
                costs[row, col] = 0
                heappush(queue, (0, row, col))

    # Reverse Dijkstra: stepping from a predecessor pays the entry cost of the current tile
    while queue:
        cost, row, col = heappop(queue)
        entry_cost = grid[row][col].terrain.mov_cost
        if cost != costs[row, col] or entry_cost > movement:
            continue
        for predecessor, predecessor_cost in movement_neighbors(grid, row, col, passable_units):
            if predecessor_cost > movement and predecessor != unit.position:
                continue
            new_cost = cost + entry_cost
            if new_cost < costs.get(predecessor, float("inf")):
                costs[predecessor] = new_cost
                heappush(queue, (new_cost, *predecessor))
    return costs
