from .Tile import Tile

N: str = "None"
R: str = "River"
V: str = "Village"
W: str = "Forest"
F: str = "Fort"
C: str = "Cliff"


def load_map(map_id: int, map_size: int):
    map_db = DB_Maps[map_size]
    map_data = map_db[map_id]
    layout = map_data["layout"]

    grid = []
    for row in layout:
        row_tiles = [Tile(terrain=terrain, unit_id=None) for terrain in row]
        grid.append(row_tiles)

    return grid, map_data["spawn_enemy"], map_data["spawn_ally"]


DB_Maps_8 = {
    1: {
        "layout": (
            (N, N, N, N, N, N, N, N),
            (N, N, N, N, N, N, N, N),
            (N, N, R, N, R, F, W, N),
            (N, N, R, N, R, W, W, W),
            (R, R, R, F, R, N, W, N),
            (W, V, W, N, R, R, N, R),
            (N, W, N, N, N, N, N, N),
            (N, N, N, N, N, N, N, N)
        ),
        "spawn_enemy": [(0,3), (0, 4), (0, 5)],
        "spawn_ally": [(7, 3), (7,4), (7, 5)]
    },
    
    2: {
        "layout": (
            (N, N, C, C, C, C, C, V),
            (N, N, C, C, W, W, N, N),
            (N, N, N, N, W, N, N, N),
            (N, N, N, N, F, C, C, N),
            (N, C, C, N, N, C, C, N),
            (N, N, C, C, N, C, N, N),
            (N, N, C, C, N, N, N, N),
            (N, N, N, N, N, N, N, N)
        ),
        "spawn_enemy": [(1, 0), (1, 1), (2, 0)],
        "spawn_ally": [(7, 6), (7, 7), (6, 7)]
    },
    
    3: {
        "layout": (
            (R, R, R, W, N, N, N, N),
            (R, R, R, W, W, N, N, N),
            (N, N, N, N, N, N, N, N),
            (W, F, R, R, N, W, W, N),
            (W, W, V, R, W, N, N, N),
            (N, N, N, R, N, F, N, N),
            (N, N, N, R, R, R, N, R),
            (N, N, N, N, N, N, N, N)
        ),
        "spawn_enemy": [(6, 0), (7, 0), (7, 1)],
        "spawn_ally": [(0, 5), (1, 6), (1, 7)]
    }
}

DB_Maps_10 = {
    1: {
        "layout": (
            (N, N, N, N, W, W, W, R, N, V),
            (N, N, N, N, N, N, N, N, N, N),
            (W, N, N, N, N, W, R, R, N, N),
            (W, W, N, N, W, R, R, R, N, N),
            (W, R, R, N, R, R, N, N, F, W),
            (W, R, N, N, F, R, N, W, W, W),
            (R, R, N, N, N, R, R, R, W, W),
            (W, W, V, N, N, N, N, R, N, R),
            (W, W, W, N, N, N, N, N, N, N),
            (W, W, W, W, N, N, N, N, N, N)
        ),
        "spawn_enemy": [(0, 0), (0, 1), (0, 2), (0, 3)],
        "spawn_ally": [(9, 5), (9, 6), (9, 7), (9, 8)]
    },

    2: {
        "layout": (
            (C, N, N, V, N, N, N, N, N, N),
            (C, C, C, N, N, N, C, N, N, N),
            (N, N, N, N, N, C, C, N, N, N),
            (N, N, C, N, F, C, N, N, N, N),
            (F, N, C, W, N, C, N, N, N, N),
            (N, N, N, W, N, C, N, W, N, N),
            (N, N, C, W, N, N, N, W, N, N),
            (N, N, C, C, N, C, C, W, N, N),
            (N, N, N, N, N, N, C, N, N, F),
            (N, N, N, C, N, V, N, N, N, N)
        ),
        "spawn_enemy": [(8, 0), (9, 0), (9, 1), (9, 2)],
        "spawn_ally": [(0, 7), (0, 8), (0, 9), (1, 9)]
    },

    3: {
        "layout": (
            (R, W, W, V, C, F, W, W, R, N),
            (R, W, N, N, N, W, W, R, R, N),
            (R, R, N, N, C, N, N, R, N, N),
            (W, R, N, N, C, N, N, N, N, N),
            (W, N, N, N, C, C, N, R, R, N),
            (N, R, R, N, N, N, N, N, R, N),
            (N, N, N, N, N, C, N, N, N, N),
            (N, N, R, N, N, C, N, N, R, N),
            (N, N, R, N, N, N, N, N, R, N),
            (N, N, R, N, F, C, V, N, R, R)
        ),
        "spawn_enemy": [(7, 0), (8, 0), (9, 0), (9, 1)],
        "spawn_ally": [(1, 9), (2, 9), (3, 9), (4, 9)]
    }
}


DB_Maps = {
    8: DB_Maps_8,
    10: DB_Maps_10
}
