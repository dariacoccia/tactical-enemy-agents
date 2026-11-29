class Terrain_Stats:
    def __init__(self, avo, defense, heal, mov_cost, walkable: bool):
        self.avo = avo
        self.defense = defense
        self.heal = heal
        self.mov_cost = mov_cost
        self.walkable = walkable

DB_Terrains_Stats: dict[str, Terrain_Stats] = {
    "None": Terrain_Stats(0, 0, 0, 1, True),
    "River": Terrain_Stats(0, 0, 0, 3, True),
    "Village": Terrain_Stats(10, 0, 0, 1, True),
    "Forest": Terrain_Stats(20, 1, 0, 2, True),
    "Fort": Terrain_Stats(20, 2, 20, 2, True),
    "Cliff": Terrain_Stats(0, 0, 0, 0, False)
}

class Tile:
    def __init__(self, terrain, unit_id):
        self.terrain: Terrain_Stats = DB_Terrains_Stats[terrain]
        self.unit_id = unit_id
