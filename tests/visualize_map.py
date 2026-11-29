# -*- coding: utf-8 -*-
# Terminal map visualizer with ANSI colors
#
# Loads maps from DB_Maps, spawns randomized teams (at most one Priest per team),
# runs search() for every unit, and prints reachable tiles and targets in range
#
# Usage:
#     python -B tests/visualize_map.py
#     python -B tests/visualize_map.py --size 8 --map 2
#     python -B tests/visualize_map.py --size 8 --map 1 --no-pause
#     python -B tests/visualize_map.py --size 8 --map 1 --seed 42

import argparse
import io
import sys
import os
import random


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "classes"))

from units.Unit import Unit
from units.Job  import DB_Jobs, random_jobs
from grid.Map  import DB_Maps, load_map
from grid.Tile import DB_Terrains_Stats
from units.Unit import Unit, ATTACK_WEAPONS

_TERRAIN_NAME = {v: k for k, v in DB_Terrains_Stats.items()}

def terrain_name(tile) -> str:
    return _TERRAIN_NAME.get(tile.terrain, "None")

def job_name(unit) -> str:
    return unit.job_name

ALLY_ID_OFFSET  = 1
ENEMY_ID_OFFSET = 100


# Places units on spawn tiles with random jobs (at most one Priest per team)
def _build_teams(grid, spawn_ally, spawn_enemy, rng=None):
    if rng is None:
        rng = random.Random()

    def make_team(spawns, offset, team_name):
        members = []
        for slot, (job, (row, col)) in enumerate(zip(random_jobs(len(spawns), rng), spawns)):
            stats = DB_Jobs[job].fight_stats
            u = Unit(job=job, position=(row, col),
                     act_range=(stats.min_range, stats.max_range),
                     heal_uses=1)
            u.id       = offset + slot
            u.team     = team_name
            u.job_name = job
            grid[row][col].unit_id = u.id
            members.append(u)
        return members

    allies  = make_team(spawn_ally,  ALLY_ID_OFFSET,  "ally")
    enemies = make_team(spawn_enemy, ENEMY_ID_OFFSET, "enemy")
    return {"ally": allies, "enemy": enemies}


RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"

BG = {
    "None":    "\033[48;5;234m",
    "River":   "\033[48;5;24m",
    "Village": "\033[48;5;136m",
    "Forest":  "\033[48;5;22m",
    "Fort":    "\033[48;5;240m",
    "Cliff":   "\033[48;5;237m",
}
BG_ACTOR     = "\033[48;5;130m"
BG_REACHABLE = "\033[48;5;17m"
BG_ENEMY_HIT = "\033[48;5;52m"
BG_ALLY_HIT  = "\033[48;5;28m"
BG_APPROACH  = "\033[48;5;90m"
BG_CLOSEST   = "\033[48;5;166m"

FG_ACTOR = "\033[38;5;226m"
FG_ALLY  = "\033[38;5;46m"
FG_ENEMY = "\033[38;5;196m"
FG_CLIFF = "\033[38;5;245m"
FG_DIM   = "\033[38;5;248m"
FG_APPROACH = "\033[38;5;231m"

SYM = {
    "None":    " .  ",
    "River":   "~~~ ",
    "Village": "[V] ",
    "Forest":  "^^^ ",
    "Fort":    "[W] ",
    "Cliff":   "### ",
}


def _build_unit_map(units):
    return {tuple(u.position): u
            for members in units.values() for u in members}


def _cell(row, col, tile, unit_map,
          actor=None, reachable=None,
          enemies_in_range=None, allies_in_range=None,
          closest_enemy=None, approach_tile=None):
    pos   = (row, col)
    tname = terrain_name(tile)
    unit  = unit_map.get(pos)

    if reachable is not None:
        if unit is not None and unit is actor:
            bg = BG_ACTOR
        elif unit is not None and enemies_in_range and unit in enemies_in_range:
            bg = BG_ENEMY_HIT
        elif unit is not None and allies_in_range and unit in allies_in_range:
            bg = BG_ALLY_HIT
        elif pos == approach_tile:
            bg = BG_APPROACH
        elif unit is not None and unit is closest_enemy:
            bg = BG_CLOSEST
        elif pos in reachable:
            bg = BG_REACHABLE
        else:
            bg = BG.get(tname, BG["None"])
    else:
        bg = BG.get(tname, BG["None"])

    if unit is not None:
        if reachable is not None and unit is actor:
            fg  = FG_ACTOR + BOLD
            sym = f"{job_name(unit)[0]}*  "
        elif unit.team == "ally":
            fg  = FG_ALLY + BOLD
            sym = f"A{unit.id:<3}"
        else:
            fg  = FG_ENEMY + BOLD
            sym = f"N{unit.id - ENEMY_ID_OFFSET + 1:<3}"
    elif not tile.terrain.walkable:
        fg  = FG_CLIFF
        sym = SYM["Cliff"]
    elif pos == approach_tile:
        fg  = FG_APPROACH + BOLD
        sym = " >> "
    else:
        fg  = FG_DIM + DIM
        sym = SYM.get(tname, " .  ")

    return f"{bg}{fg}{sym[:4]}{RESET}"


def print_grid(grid, unit_map, title="",
               actor=None, reachable=None,
               enemies_in_range=None, allies_in_range=None,
               closest_enemy=None, approach_tile=None):
    cols   = len(grid[0])
    header = "     " + "".join(f"{c:^4}" for c in range(cols))
    sep    = "     " + "-" * (cols * 4)
    print()
    if title:
        print(f"  {BOLD}{title}{RESET}")
    print(header)
    print(sep)
    for r, row_tiles in enumerate(grid):
        line = f" {r:2d} |"
        for c, tile in enumerate(row_tiles):
            line += _cell(r, c, tile, unit_map, actor,
                          reachable, enemies_in_range, allies_in_range,
                          closest_enemy, approach_tile)
        print(line)
    print(sep)


def _legend():
    items = [
        (BG["None"],    FG_DIM,   " .  ", "Campo"),
        (BG["River"],   FG_DIM,   "~~~ ", "Fiume"),
        (BG["Village"], FG_DIM,   "[V] ", "Villaggio"),
        (BG["Forest"],  FG_DIM,   "^^^ ", "Bosco"),
        (BG["Fort"],    FG_DIM,   "[W] ", "Forte"),
        (BG["Cliff"],   FG_CLIFF, "### ", "Scogliera"),
        (BG_ACTOR,      FG_ACTOR, "U*  ", "Unita' attiva"),
        (BG_REACHABLE,  FG_ALLY,  " *  ", "Raggiungibile"),
        (BG_ENEMY_HIT,  FG_ENEMY, "Nxx ", "Nemico in range"),
        (BG_ALLY_HIT,   FG_ALLY,  "Axx ", "Alleato in range"),
        (BG_CLOSEST,    FG_ENEMY, "Nxx ", "Nemico da raggiungere"),
        (BG_APPROACH,   FG_APPROACH, " >> ", "Casella di avvicinamento"),
    ]
    line = "  Legenda: "
    for bg, fg, sym, label in items:
        line += f"{bg}{fg}{sym[:4]}{RESET} {label}  "
    print(line)


def print_unit_header(unit, walkable, enemies, allies):
    team_label = "ALLEATO" if unit.team == "ally" else "NEMICO"
    team_col   = FG_ALLY  if unit.team == "ally" else FG_ENEMY
    role_map   = {"Staff": "Supporto", "Tome": "Mago"}
    role       = role_map.get(unit.job.weapon, "Combattente")
    mhp        = unit.job.base_stats.max_hp

    print(f"\n  {BOLD}{team_col}--- {team_label} | {job_name(unit)} #{unit.id}{RESET}"
          f"  hp={unit.hp}/{mhp}"
          f"  mov={unit.job.base_stats.mov}"
          f"  range={unit.act_range}"
          f"  arma={unit.job.weapon}"
          f"  ruolo={role}")
    print(f"     Caselle raggiungibili : {len(walkable)}")
    if enemies:
        ids = ", ".join(f"#{e.id}({job_name(e)})" for e in enemies)
        print(f"     {FG_ENEMY}Nemici in range{RESET}       : {ids}")
    else:
        print("     Nemici in range       : nessuno")
    if allies:
        ids = ", ".join(f"#{a.id}({job_name(a)})" for a in allies)
        print(f"     {FG_ALLY}Alleati in range{RESET}      : {ids}")
    else:
        print("     Alleati in range      : nessuno")
    if unit.closest_enemy is not None:
        target = unit.closest_enemy
        print(f"     {FG_ENEMY}Nemico più vicino{RESET}     : "
              f"#{target.id}({job_name(target)}) in {target.position}")
        note = " (resta fermo)" if unit.approach_tile == unit.position else ""
        print(f"     {FG_APPROACH}Casella avvicinamento{RESET}: {unit.approach_tile}{note}")
    elif unit.job.weapon.lower() in ATTACK_WEAPONS and not enemies:
        print("     Percorso verso nemici : nessuno")


def show_map(size, map_id, pause=True, rng=None):
    grid, spawn_enemy, spawn_ally = load_map(map_id, size)
    units    = _build_teams(grid, spawn_ally, spawn_enemy, rng)
    unit_map = _build_unit_map(units)

    print(f"\n{BOLD}{'='*62}{RESET}")
    print(f"  MAPPA {size}x{size}  |  ID: {map_id}")
    print(f"{'='*62}{RESET}")
    _legend()
    print_grid(grid, unit_map,
               title=(f"Vista generale  "
                      f"({len(units['ally'])} alleati, "
                      f"{len(units['enemy'])} nemici)"))

    print(f"\n  {BOLD}Squadre:{RESET}")
    for team in ("ally", "enemy"):
        label = "Alleati" if team == "ally" else "Nemici"
        col   = FG_ALLY  if team == "ally" else FG_ENEMY
        print(f"  {col}{label}{RESET}:")
        for u in units[team]:
            print(f"    #{u.id:3d}  {job_name(u):<10}  pos={u.position}"
                  f"  hp={u.hp}/{u.job.base_stats.max_hp}"
                  f"  mov={u.job.base_stats.mov}"
                  f"  range={u.act_range}")

    print(f"\n{BOLD}{'='*62}{RESET}")
    print(f"  RICERCA - intorno di ogni unita'")
    print(f"{'='*62}{RESET}")

    all_units = units["ally"] + units["enemy"]
    for i, unit in enumerate(all_units):
        walkable, enemies, allies = unit.search(grid, units)
        print_unit_header(unit, walkable, enemies, allies)
        print_grid(
            grid, unit_map,
            title=(f"{'Alleato' if unit.team == 'ally' else 'Nemico'} "
                   f"#{unit.id} - {job_name(unit)}"),
            actor=unit,
            reachable=set(walkable),
            enemies_in_range=enemies,
            allies_in_range=allies,
            closest_enemy=unit.closest_enemy,
            approach_tile=unit.approach_tile,
        )
        if pause and i < len(all_units) - 1:
            try:
                input(f"  {DIM}[ Invio = prossima unita' | Ctrl+C = salta mappa ]{RESET}")
            except (EOFError, KeyboardInterrupt):
                print()
                return


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Visualizza le mappe del database con i risultati di search().")
    parser.add_argument("--size", type=int, default=8, choices=tuple(DB_Maps),
                        help="Dimensione griglia (default: 8)")
    parser.add_argument("--map", type=int, default=None, dest="map_id",
                        choices=[1, 2, 3],
                        help="ID mappa specifica (1, 2, 3). Default: tutte.")
    parser.add_argument("--no-pause", action="store_true",
                        help="Stampa tutte le unità senza attendere Invio.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seme per ripetere la stessa assegnazione casuale dei job.")
    args = parser.parse_args()

    map_dict = DB_Maps[args.size]
    ids_to_show = [args.map_id] if args.map_id else list(map_dict.keys())
    rng = random.Random(args.seed)

    for mid in ids_to_show:
        try:
            show_map(args.size, mid, pause=not args.no_pause, rng=rng)
            if not args.no_pause and mid != ids_to_show[-1]:
                try:
                    input(f"\n  {BOLD}[ Invio = prossima mappa | Ctrl+C = esci ]{RESET}\n")
                except (EOFError, KeyboardInterrupt):
                    break
        except KeyboardInterrupt:
            print(f"\n  {DIM}Mappa saltata.{RESET}")
            continue

    print(f"\n{BOLD}  Fine visualizzazione.{RESET}\n")


if __name__ == "__main__":
    main()
