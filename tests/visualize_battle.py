# -*- coding: utf-8 -*-
# Full battle simulator and visualizer for tactical_enemy_agents
#
# Simulates a full turn-based battle via Turn.py and Action.py, prints each step
# with ANSI colors, and generates a standalone HTML viewer (tests/battle_visualization.html)
#
# Usage:
#     python -B tests/visualize_battle.py
#     python -B tests/visualize_battle.py --size 8 --map 1
#     python -B tests/visualize_battle.py --seed 42
#     python -B tests/visualize_battle.py --no-pause
#     python -B tests/visualize_battle.py --html-only
#     python -B tests/visualize_battle.py --open

import argparse
import io
import json
from pathlib import Path
import random
import sys
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "classes"))

from battle.Action import decide_action, execute_action
from battle.Turn import (
    alive_units_for_team,
    apply_terrain_heal,
    check_battle_over,
    sort_units_by_priority,
)
from grid.Map import DB_Maps, load_map
from grid.Tile import DB_Terrains_Stats
from units.Unit import Unit
from units.Job import DB_Jobs, random_jobs

_TERRAIN_NAME = {v: k for k, v in DB_Terrains_Stats.items()}

def terrain_name(tile) -> str:
    return _TERRAIN_NAME.get(tile.terrain, "None")

def job_name(unit) -> str:
    return getattr(unit, "job_name", unit.job.weapon)

ALLY_ID_OFFSET = 1
ENEMY_ID_OFFSET = 100


RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

BG = {
    "None": "\033[48;5;234m",
    "River": "\033[48;5;24m",
    "Village": "\033[48;5;136m",
    "Forest": "\033[48;5;22m",
    "Fort": "\033[48;5;240m",
    "Cliff": "\033[48;5;237m",
}
BG_ACTOR = "\033[48;5;130m"
BG_REACHABLE = "\033[48;5;17m"
BG_TARGET = "\033[48;5;52m"
BG_DEST = "\033[48;5;90m"

FG_ACTOR = "\033[38;5;226m"
FG_ALLY = "\033[38;5;46m"
FG_ENEMY = "\033[38;5;196m"
FG_CLIFF = "\033[38;5;245m"
FG_DIM = "\033[38;5;248m"
FG_HEAL = "\033[38;5;51m"

SYM = {
    "None": " .  ",
    "River": "~~~ ",
    "Village": "[V] ",
    "Forest": "^^^ ",
    "Fort": "[W] ",
    "Cliff": "### ",
}


# Places units on spawn tiles with random jobs (at most one Priest per team)
def build_teams(grid, spawn_ally, spawn_enemy, rng=None):
    if rng is None:
        rng = random.Random()

    def make_team(spawns, offset, team_name):
        members = []
        for slot, (job, (row, col)) in enumerate(zip(random_jobs(len(spawns), rng), spawns)):
            stats = DB_Jobs[job].fight_stats
            u = Unit(job=job, position=(row, col),
                     act_range=(stats.min_range, stats.max_range),
                     heal_uses=1)
            u.id = offset + slot
            u.team = team_name
            u.job_name = job
            grid[row][col].unit_id = u.id
            members.append(u)
        return members

    allies = make_team(spawn_ally, ALLY_ID_OFFSET, "ally")
    enemies = make_team(spawn_enemy, ENEMY_ID_OFFSET, "enemy")
    return {"ally": allies, "enemy": enemies}


def print_terminal_grid(grid, units_snap, actor_id=None, destination=None,
                         target_id=None, reachable=None, title=""):
    unit_map = {tuple(u["pos"]): u for u in units_snap if u["alive"]}
    cols = len(grid[0])
    header = "     " + "".join(f"{c:^4}" for c in range(cols))
    sep = "     " + "-" * (cols * 4)

    print()
    if title:
        print(f"  {BOLD}{title}{RESET}")
    print(header)
    print(sep)

    for r, row_tiles in enumerate(grid):
        line = f" {r:2d} |"
        for c, tile in enumerate(row_tiles):
            pos = (r, c)
            tname = terrain_name(tile)
            u = unit_map.get(pos)

            if destination and pos == tuple(destination):
                bg = BG_DEST
            elif u is not None and u["id"] == actor_id:
                bg = BG_ACTOR
            elif u is not None and u["id"] == target_id:
                bg = BG_TARGET
            elif reachable and pos in reachable:
                bg = BG_REACHABLE
            else:
                bg = BG.get(tname, BG["None"])

            if u is not None:
                if u["id"] == actor_id:
                    fg = FG_ACTOR + BOLD
                    sym = f"{u['job'][0]}*  "
                elif u["team"] == "ally":
                    fg = FG_ALLY + BOLD
                    sym = f"A{u['id']:<3}"
                else:
                    fg = FG_ENEMY + BOLD
                    sym = f"N{u['id'] - ENEMY_ID_OFFSET + 1:<3}"
            elif not tile.terrain.walkable:
                fg = FG_CLIFF
                sym = SYM["Cliff"]
            elif destination and pos == tuple(destination):
                fg = FG_ACTOR + BOLD
                sym = " >> "
            else:
                fg = FG_DIM + DIM
                sym = SYM.get(tname, " .  ")

            line += f"{bg}{fg}{sym[:4]}{RESET}"
        print(line)
    print(sep)


# Runs the full battle and records a snapshot for every step/action
def record_full_battle(grid_size: int = 8, map_id: int = 1,
                       seed: int = None, max_turns: int = 30) -> dict:
    rng = random.Random(seed)
    grid, spawn_enemy, spawn_ally = load_map(map_id, grid_size)
    units = build_teams(grid, spawn_ally, spawn_enemy, rng)

    def snapshot_units():
        snap = []
        for team, members in units.items():
            for u in members:
                snap.append({
                    "id": u.id,
                    "team": u.team,
                    "job": job_name(u),
                    "weapon": u.job.weapon,
                    "pos": list(u.position),
                    "hp": u.hp,
                    "max_hp": u.job.base_stats.max_hp,
                    "alive": u.alive,
                    "heal_uses": u.heal_uses,
                    "mov": u.job.base_stats.mov,
                    "range": list(u.act_range),
                })
        return snap

    steps = []
    steps.append({
        "step_num": 0,
        "turn": 0,
        "phase": "init",
        "actor_id": None,
        "actor_job": None,
        "action_type": "setup",
        "start_pos": None,
        "dest_pos": None,
        "walkable": [],
        "target_id": None,
        "target_pos": None,
        "outcome": {},
        "extra": {},
        "log_text": "Inizio battaglia: unità schierate sulle caselle di partenza.",
        "units": snapshot_units(),
        "battle_over": False,
        "winner": None,
    })

    battle_over = False
    winner = None
    step_count = 0

    for turn_num in range(1, max_turns + 1):
        if battle_over:
            break

        for members in units.values():
            for u in members:
                u.acted = False

        for team in ("ally", "enemy"):
            if battle_over:
                break

            active_units = alive_units_for_team(units, team)
            sorted_units = sort_units_by_priority(active_units)

            for unit in sorted_units:
                if not unit.alive:
                    continue

                battle_over, winner = check_battle_over(units)
                if battle_over:
                    break

                step_count += 1
                start_pos = tuple(unit.position)
                terrain_healed = apply_terrain_heal(unit, grid)
                hp_before = unit.hp

                unit.search(grid, units)
                walkable = list(unit.walkable)

                action = decide_action(unit, grid, units, rng = rng)
                target_unit = action.target
                target_id = getattr(target_unit, "id", None)
                target_pos = tuple(target_unit.position) if target_unit else None
                target_hp_before = target_unit.hp if target_unit else None

                outcome = execute_action(action, unit, grid, rng = rng)

                target_hp_after = target_unit.hp if target_unit else None
                hp_after = unit.hp

                battle_over, winner = check_battle_over(units)

                team_it = "Alleati" if team == "ally" else "Nemici"
                j_name = job_name(unit)

                if action.action_type == "attack" and target_unit:
                    t_job = job_name(target_unit)
                    lethal = " [COLPO LETALE]" if not target_unit.alive else ""
                    log_msg = (f"Turno {turn_num} ({team_it}) | #{unit.id} {j_name} in {unit.position} "
                               f"attacca #{target_id} {t_job}: infligge {outcome['damage_dealt']} dmg, "
                               f"subisce {outcome['damage_received']} dmg.{lethal}")
                elif action.action_type == "heal_staff" and target_unit:
                    t_job = job_name(target_unit)
                    log_msg = (f"Turno {turn_num} ({team_it}) | #{unit.id} {j_name} si sposta in {unit.position} "
                               f"e cura #{target_id} {t_job} con la Staffa (+{outcome['healed']} HP).")
                elif action.action_type == "heal_item":
                    log_msg = (f"Turno {turn_num} ({team_it}) | #{unit.id} {j_name} usa un Unguento "
                               f"curativo (+{outcome['healed']} HP, rimanenti: {unit.heal_uses}).")
                elif action.action_type == "move_only":
                    healed_note = f" e usa Unguento (+{outcome['healed']} HP)" if outcome.get("healed", 0) > 0 else ""
                    if tuple(unit.position) != start_pos:
                        log_msg = f"Turno {turn_num} ({team_it}) | #{unit.id} {j_name} si sposta in {unit.position}{healed_note}."
                    else:
                        log_msg = f"Turno {turn_num} ({team_it}) | #{unit.id} {j_name} mantiene la posizione {unit.position}{healed_note}."
                else:
                    log_msg = f"Turno {turn_num} ({team_it}) | #{unit.id} {j_name} conferma la posizione {unit.position}."

                if terrain_healed:
                    log_msg += f" Cura del terreno prima dell'azione: +{terrain_healed} HP."

                extra_data = {
                    "reason": action.extra.get("reason"),
                    "approach_tile": action.extra.get("approach_tile"),
                    "candidates": [
                        {
                            "id": c["enemy"].id,
                            "job": job_name(c["enemy"]),
                            "gain": c.get("gain", 0),
                            "damage_dealt": c.get("damage_dealt", 0),
                            "damage_received": c.get("damage_received", 0),
                            "percentage": c.get("percentage", 0),
                            "can_kill": c.get("can_kill", False),
                        }
                        for c in action.extra.get("candidates", [])
                    ] if "candidates" in action.extra else []
                }

                steps.append({
                    "step_num": step_count,
                    "turn": turn_num,
                    "phase": team,
                    "actor_id": unit.id,
                    "actor_job": j_name,
                    "actor_hp_before": hp_before,
                    "actor_hp_after": hp_after,
                    "start_pos": list(start_pos),
                    "dest_pos": list(unit.position),
                    "walkable": [list(p) for p in walkable],
                    "action_type": action.action_type,
                    "target_id": target_id,
                    "target_pos": list(target_pos) if target_pos else None,
                    "target_hp_before": target_hp_before,
                    "target_hp_after": target_hp_after,
                    "outcome": outcome,
                    "extra": extra_data,
                    "log_text": log_msg,
                    "units": snapshot_units(),
                    "battle_over": battle_over,
                    "winner": winner,
                })

    if not battle_over:
        battle_over, winner = check_battle_over(units)
        if not battle_over:
            winner = "draw"

    terrain_matrix = [[terrain_name(t) for t in row] for row in grid]

    return {
        "grid_size": grid_size,
        "map_id": map_id,
        "seed": seed,
        "max_turns": max_turns,
        "total_steps": len(steps) - 1,
        "total_turns": steps[-1]["turn"] if steps else 0,
        "winner": winner,
        "terrain": terrain_matrix,
        "steps": steps,
    }


# Generates a standalone interactive HTML replay page with playback controls
def generate_html_viewer(battle_data: dict, output_path: Path):
    json_data = json.dumps(battle_data, indent=None)

    html_content = f"""<!doctype html>
<html lang="it">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Fire Emblem IA — Visualizzatore Battaglia</title>
  <style>
    :root {{
      --bg: #0f172a;
      --card-bg: #1e293b;
      --card-border: #334155;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --ally: #38bdf8;
      --ally-dark: #0284c7;
      --enemy: #f87171;
      --enemy-dark: #dc2626;
      --accent: #f59e0b;
      --fort: #64748b;
      --forest: #15803d;
      --river: #0284c7;
      --village: #b45309;
      --cliff: #334155;
      --plain: #1e293b;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 20px;
      min-height: 100vh;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--card-border);
      margin-bottom: 24px;
    }}
    h1 {{ font-size: 1.6rem; font-weight: 800; display: flex; align-items: center; gap: 10px; }}
    .badge {{
      font-size: 0.85rem;
      padding: 6px 14px;
      border-radius: 20px;
      font-weight: 700;
      background: #334155;
      color: white;
    }}
    .badge-ally {{ background: #0369a1; color: #bae6fd; }}
    .badge-enemy {{ background: #991b1b; color: #fecaca; }}
    .badge-draw {{ background: #854d0e; color: #fef08a; }}

    /* Layout Principale */
    .battle-container {{
      display: grid;
      grid-template-columns: auto 380px;
      gap: 24px;
      align-items: start;
    }}
    @media (max-width: 1100px) {{
      .battle-container {{ grid-template-columns: 1fr; }}
    }}

    /* Card */
    .card {{
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 20px;
      box-shadow: 0 4px 14px #00000040;
    }}

    /* Pannello Controlli */
    .controls-panel {{
      display: flex;
      flex-direction: column;
      gap: 14px;
      margin-bottom: 20px;
    }}
    .buttons-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }}
    button {{
      background: #334155;
      color: white;
      border: none;
      border-radius: 8px;
      padding: 9px 16px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.15s ease;
    }}
    button:hover:not(:disabled) {{ background: #475569; transform: translateY(-1px); }}
    button:active:not(:disabled) {{ transform: translateY(0); }}
    button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
    button.btn-primary {{ background: #2563eb; }}
    button.btn-primary:hover:not(:disabled) {{ background: #1d4ed8; }}
    .speed-select {{
      background: #334155;
      color: white;
      border: 1px solid var(--card-border);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 0.9rem;
    }}
    .timeline-slider {{
      width: 100%;
      height: 8px;
      border-radius: 4px;
      background: #334155;
      outline: none;
      cursor: pointer;
      accent-color: #38bdf8;
    }}
    .step-info {{
      display: flex;
      justify-content: space-between;
      font-size: 0.9rem;
      color: var(--text-muted);
      font-weight: 500;
    }}

    /* Griglia Battaglia */
    .grid-wrapper {{
      display: inline-block;
      overflow: auto;
      padding: 6px;
      border-radius: 14px;
      background: #090d16;
    }}
    .grid {{
      display: grid;
      gap: 3px;
      user-select: none;
    }}
    .tile {{
      width: 62px;
      height: 62px;
      position: relative;
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      transition: all 0.2s ease;
      border: 1px solid rgba(255, 255, 255, 0.05);
    }}
    .tile-coord {{
      position: absolute;
      top: 2px;
      left: 3px;
      font-size: 8px;
      color: rgba(255, 255, 255, 0.4);
      font-family: monospace;
    }}
    .tile-terrain-icon {{
      position: absolute;
      bottom: 2px;
      right: 3px;
      font-size: 10px;
      opacity: 0.6;
    }}

    /* Colori Terreno */
    .terrain-None {{ background: #1e293b; }}
    .terrain-River {{ background: #0369a1; }}
    .terrain-Village {{ background: #92400e; }}
    .terrain-Forest {{ background: #166534; }}
    .terrain-Fort {{ background: #475569; }}
    .terrain-Cliff {{ background: #334155; color: #64748b; }}

    /* Evidenziazioni */
    .tile.is-reachable {{
      background: #0284c755 !important;
      border: 1.5px solid #38bdf8;
      box-shadow: inset 0 0 10px #38bdf844;
    }}
    .tile.is-actor-pos {{
      outline: 3px solid #fbbf24;
      outline-offset: -3px;
      box-shadow: 0 0 14px #fbbf2488;
      z-index: 2;
    }}
    .tile.is-target-pos {{
      outline: 3px solid #ef4444;
      outline-offset: -3px;
      box-shadow: 0 0 14px #ef444488;
      z-index: 2;
    }}
    .tile.is-dest-pos {{
      outline: 2px dashed #a855f7;
      outline-offset: -3px;
    }}

    /* Unità Grafica */
    .unit-token {{
      display: flex;
      flex-direction: column;
      align-items: center;
      width: 100%;
      height: 100%;
      justify-content: center;
      position: relative;
      z-index: 1;
    }}
    .unit-circle {{
      width: 34px;
      height: 34px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 13px;
      color: white;
      border: 2px solid white;
      box-shadow: 0 2px 6px #00000088;
      position: relative;
    }}
    .unit-ally .unit-circle {{ background: linear-gradient(135deg, #0284c7, #0369a1); border-color: #7dd3fc; }}
    .unit-enemy .unit-circle {{ background: linear-gradient(135deg, #dc2626, #991b1b); border-color: #fca5a5; }}
    .unit-actor .unit-circle {{
      transform: scale(1.1);
      box-shadow: 0 0 12px #facc15;
      border-color: #facc15;
    }}
    .hp-bar-wrap {{
      width: 44px;
      height: 5px;
      background: #0f172a;
      border-radius: 3px;
      margin-top: 3px;
      overflow: hidden;
      border: 1px solid #00000066;
    }}
    .hp-bar-fill {{
      height: 100%;
      background: #22c55e;
      transition: width 0.3s ease;
    }}
    .hp-bar-fill.mid {{ background: #eab308; }}
    .hp-bar-fill.low {{ background: #ef4444; }}
    .unit-subtext {{
      font-size: 8px;
      font-weight: 700;
      margin-top: 1px;
      color: #e2e8f0;
      text-shadow: 0 1px 2px black;
    }}

    /* Floating numbers */
    .combat-bubble {{
      position: absolute;
      top: -10px;
      font-size: 11px;
      font-weight: 900;
      padding: 2px 5px;
      border-radius: 4px;
      animation: floatUp 0.6s ease-out;
      pointer-events: none;
      z-index: 10;
    }}
    .combat-bubble.dmg {{ background: #dc2626; color: white; }}
    .combat-bubble.heal {{ background: #16a34a; color: white; }}
    @keyframes floatUp {{
      from {{ transform: translateY(6px); opacity: 0; }}
      to {{ transform: translateY(-4px); opacity: 1; }}
    }}

    /* Sidebar info */
    .sidebar {{
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .action-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--card-border);
      padding-bottom: 10px;
      margin-bottom: 10px;
    }}
    .action-header h2 {{ font-size: 1.15rem; font-weight: 700; }}
    .action-summary-box {{
      font-size: 0.95rem;
      line-height: 1.5;
      background: #0f172a;
      border-radius: 10px;
      padding: 12px;
      border-left: 4px solid #38bdf8;
      margin-bottom: 12px;
    }}
    .breakdown-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
      margin-top: 10px;
    }}
    .breakdown-table th, .breakdown-table td {{
      padding: 6px 8px;
      text-align: left;
      border-bottom: 1px solid #334155;
    }}
    .breakdown-table th {{ color: var(--text-muted); font-size: 0.8rem; }}
    .breakdown-table tr.chosen {{
      background: #0284c733;
      font-weight: 700;
    }}

    /* Roster table */
    .roster-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
    }}
    .roster-table th, .roster-table td {{
      padding: 6px 8px;
      border-bottom: 1px solid #334155;
    }}
    .roster-table th {{ color: var(--text-muted); font-size: 0.75rem; text-transform: uppercase; }}
    .unit-dead-row {{ opacity: 0.35; text-decoration: line-through; }}

    /* History Log */
    .history-log {{
      max-height: 200px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 0.82rem;
      padding-right: 4px;
    }}
    .log-item {{
      padding: 6px 10px;
      border-radius: 6px;
      background: #0f172a;
      cursor: pointer;
      transition: background 0.15s;
    }}
    .log-item:hover {{ background: #334155; }}
    .log-item.active {{
      background: #0369a1;
      font-weight: 600;
    }}
  </style>
</head>
<body>

  <header>
    <h1>⚔️ Fire Emblem IA <span>— Visualizzatore di Battaglia</span></h1>
    <div style="display: flex; gap: 10px; align-items: center;">
      <span class="badge">Griglia: {battle_data['grid_size']}x{battle_data['grid_size']} | Mappa: {battle_data['map_id']}</span>
      <span class="badge">Seed: {battle_data['seed']}</span>
      <span class="badge badge-{battle_data['winner']}">Esito: {battle_data['winner'].upper()}</span>
    </div>
  </header>

  <div class="battle-container">

    <!-- Sezione Sinistra: Griglia e Controlli -->
    <div style="display: flex; flex-direction: column;">
      
      <div class="card controls-panel">
        <div class="buttons-row">
          <button id="btnFirst" title="Inizio">|&lt;&lt;</button>
          <button id="btnPrev" title="Passo Precedente">&lt; Prec</button>
          <button id="btnPlay" class="btn-primary" title="Avvia/Ferma">▶ Riproduci</button>
          <button id="btnNext" title="Passo Successivo">Succ &gt;</button>
          <button id="btnLast" title="Fine">&gt;&gt;|</button>
          
          <div style="margin-left: auto; display: flex; align-items: center; gap: 8px;">
            <label for="speedSelect" style="font-size: 0.85rem; color: var(--text-muted);">Velocità:</label>
            <select id="speedSelect" class="speed-select">
              <option value="1500">0.5x</option>
              <option value="800" selected>1.0x</option>
              <option value="400">2.0x</option>
              <option value="150">4.0x</option>
            </select>
          </div>
        </div>

        <input type="range" id="timelineSlider" class="timeline-slider" min="0" max="{battle_data['total_steps']}" value="0">
        
        <div class="step-info">
          <span id="stepCounter">Passo 0 / {battle_data['total_steps']}</span>
          <span id="turnPhaseText">Schieramento iniziale</span>
        </div>
      </div>

      <div class="card" style="display: flex; justify-content: center; align-items: center;">
        <div class="grid-wrapper">
          <div id="gridElement" class="grid" style="--rows: {battle_data['grid_size']}; --cols: {battle_data['grid_size']}; grid-template-columns: repeat({battle_data['grid_size']}, 62px);"></div>
        </div>
      </div>

    </div>

    <!-- Sezione Destra: Scheda Azione, Registro e Roster -->
    <div class="sidebar">

      <!-- Dettaglio Passo Corrente -->
      <div class="card">
        <div class="action-header">
          <h2 id="actionTitle">Azione Corrente</h2>
          <span id="actionTypeBadge" class="badge">SETUP</span>
        </div>
        <div id="actionSummaryText" class="action-summary-box">
          Inizio battaglia: le unità sono pronte sulle posizioni di partenza.
        </div>
        <div id="decisionDetailsBox" style="display: none;">
          <h3 style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 4px;">Valutazione Decisionale</h3>
          <div id="decisionContent"></div>
        </div>
      </div>

      <!-- Registro Eventi -->
      <div class="card">
        <h3 style="font-size: 0.95rem; font-weight: 700; margin-bottom: 10px;">Registro degli Eventi</h3>
        <div id="historyLog" class="history-log"></div>
      </div>

      <!-- Roster Squadre -->
      <div class="card">
        <h3 style="font-size: 0.95rem; font-weight: 700; margin-bottom: 10px;">Stato Unità</h3>
        <table class="roster-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Classe</th>
              <th>Pos</th>
              <th>HP</th>
              <th>Item</th>
            </tr>
          </thead>
          <tbody id="rosterTableBody"></tbody>
        </table>
      </div>

    </div>

  </div>

  <script>
    const battleData = {json_data};
    let currentStep = 0;
    let isPlaying = false;
    let playTimer = null;

    const terrainIcons = {{
      "None": "",
      "River": "🌊",
      "Village": "🏘️",
      "Forest": "🌲",
      "Fort": "🏰",
      "Cliff": "⛰️"
    }};

    // Inizializzazione Griglia
    function initGrid() {{
      const gridEl = document.getElementById("gridElement");
      gridEl.innerHTML = "";
      const size = battleData.grid_size;

      for (let r = 0; r < size; r++) {{
        for (let c = 0; c < size; c++) {{
          const tile = document.createElement("div");
          tile.id = `tile_${{r}}_${{c}}`;
          tile.className = `tile terrain-${{battleData.terrain[r][c]}}`;
          
          const coord = document.createElement("span");
          coord.className = "tile-coord";
          coord.textContent = `${{r}},${{c}}`;
          tile.appendChild(coord);

          const icon = document.createElement("span");
          icon.className = "tile-terrain-icon";
          icon.textContent = terrainIcons[battleData.terrain[r][c]] || "";
          tile.appendChild(icon);

          const content = document.createElement("div");
          content.id = `unit_slot_${{r}}_${{c}}`;
          content.style.width = "100%";
          content.style.height = "100%";
          tile.appendChild(content);

          gridEl.appendChild(tile);
        }}
      }}
    }}

    // Inizializzazione Registro Eventi
    function initHistoryLog() {{
      const logEl = document.getElementById("historyLog");
      logEl.innerHTML = "";
      battleData.steps.forEach((step, idx) => {{
        const item = document.createElement("div");
        item.className = `log-item ${{idx === 0 ? "active" : ""}}`;
        item.id = `log_item_${{idx}}`;
        item.textContent = `[P${{idx}}] ${{step.log_text}}`;
        item.onclick = () => renderStep(idx);
        logEl.appendChild(item);
      }});
    }}

    // Render del Passo
    function renderStep(idx) {{
      if (idx < 0) idx = 0;
      if (idx >= battleData.steps.length) idx = battleData.steps.length - 1;
      currentStep = idx;

      const step = battleData.steps[idx];

      // Aggiorna controlli
      document.getElementById("timelineSlider").value = idx;
      document.getElementById("stepCounter").textContent = `Passo ${{idx}} / ${{battleData.total_steps}}`;
      
      const teamLabel = step.phase === "ally" ? "Fase Alleati" : (step.phase === "enemy" ? "Fase Nemici" : "Preparazione");
      document.getElementById("turnPhaseText").textContent = `Turno ${{step.turn}} — ${{teamLabel}}`;

      document.getElementById("btnPrev").disabled = (idx === 0);
      document.getElementById("btnFirst").disabled = (idx === 0);
      document.getElementById("btnNext").disabled = (idx === battleData.total_steps);
      document.getElementById("btnLast").disabled = (idx === battleData.total_steps);

      // Aggiorna Registro
      document.querySelectorAll(".log-item").forEach(el => el.classList.remove("active"));
      const activeLog = document.getElementById(`log_item_${{idx}}`);
      if (activeLog) {{
        activeLog.classList.add("active");
        activeLog.scrollIntoView({{ block: "nearest", behavior: "smooth" }});
      }}

      // Reset evidenziazioni griglia
      const size = battleData.grid_size;
      for (let r = 0; r < size; r++) {{
        for (let c = 0; c < size; c++) {{
          const tile = document.getElementById(`tile_${{r}}_${{c}}`);
          tile.className = `tile terrain-${{battleData.terrain[r][c]}}`;
          const slot = document.getElementById(`unit_slot_${{r}}_${{c}}`);
          slot.innerHTML = "";
        }}
      }}

      // Evidenzia caselle raggiungibili
      if (step.walkable) {{
        step.walkable.forEach(([r, c]) => {{
          const t = document.getElementById(`tile_${{r}}_${{c}}`);
          if (t) t.classList.add("is-reachable");
        }});
      }}

      // Evidenzia destinazione
      if (step.dest_pos) {{
        const [dr, dc] = step.dest_pos;
        const dt = document.getElementById(`tile_${{dr}}_${{dc}}`);
        if (dt) dt.classList.add("is-dest-pos");
      }}

      // Evidenzia bersaglio
      if (step.target_pos) {{
        const [tr, tc] = step.target_pos;
        const tt = document.getElementById(`tile_${{tr}}_${{tc}}`);
        if (tt) tt.classList.add("is-target-pos");
      }}

      // Disegna Unità
      step.units.forEach(u => {{
        const isActor = (u.id === step.actor_id);
        const isTarget = (u.id === step.target_id);

        // Se l'unità è morta, viene rimossa dalla mappa liberando la casella
        if (!u.alive) {{
          // Se è stata appena sconfitta in questo passo, mostra la bolla K.O. sulla casella
          if (isTarget && step.outcome && step.outcome.damage_dealt > 0) {{
            const [r, c] = u.pos;
            const slot = document.getElementById(`unit_slot_${{r}}_${{c}}`);
            if (slot) {{
              const bubble = document.createElement("div");
              bubble.className = "combat-bubble dmg";
              bubble.textContent = "💀 K.O.";
              slot.appendChild(bubble);
            }}
          }}
          return;
        }}

        const [r, c] = u.pos;
        const slot = document.getElementById(`unit_slot_${{r}}_${{c}}`);
        if (!slot) return;

        const token = document.createElement("div");
        token.className = `unit-token unit-${{u.team}} ${{isActor ? "unit-actor" : ""}}`;

        const hpPct = Math.max(0, Math.min(100, (u.hp / u.max_hp) * 100));
        const hpClass = hpPct > 50 ? "" : (hpPct > 25 ? "mid" : "low");
        const jobLetter = u.job.charAt(0);

        token.innerHTML = `
          <div class="unit-circle">${{jobLetter}}</div>
          <div class="hp-bar-wrap">
            <div class="hp-bar-fill ${{hpClass}}" style="width: ${{hpPct}}%;"></div>
          </div>
          <span class="unit-subtext">${{u.hp}}/${{u.max_hp}}</span>
        `;

        // Bolle di combattimento animate
        if (isTarget && step.outcome) {{
          if (step.outcome.damage_dealt > 0) {{
            const bubble = document.createElement("div");
            bubble.className = "combat-bubble dmg";
            bubble.textContent = `-${{step.outcome.damage_dealt}}`;
            token.appendChild(bubble);
          }} else if (step.outcome.healed > 0) {{
            const bubble = document.createElement("div");
            bubble.className = "combat-bubble heal";
            bubble.textContent = `+${{step.outcome.healed}} HP`;
            token.appendChild(bubble);
          }}
        }}

        if (isActor && step.outcome && step.outcome.damage_received > 0) {{
          const bubble = document.createElement("div");
          bubble.className = "combat-bubble dmg";
          bubble.textContent = `-${{step.outcome.damage_received}}`;
          bubble.style.left = "4px";
          token.appendChild(bubble);
        }}

        slot.appendChild(token);
      }});

      // Aggiorna Scheda Dettaglio Azione
      document.getElementById("actionSummaryText").textContent = step.log_text;
      const typeBadge = document.getElementById("actionTypeBadge");
      typeBadge.textContent = (step.action_type || "WAIT").toUpperCase();
      typeBadge.className = `badge ${{step.action_type === 'attack' ? 'badge-enemy' : (step.action_type === 'heal_staff' || step.action_type === 'heal_item' ? 'badge-ally' : '')}}`;

      // Dettagli decisionali
      const decisionBox = document.getElementById("decisionDetailsBox");
      const decisionContent = document.getElementById("decisionContent");
      if (step.extra && step.extra.candidates && step.extra.candidates.length > 0) {{
        decisionBox.style.display = "block";
        let tableHtml = `<table class="breakdown-table">
          <thead>
            <tr><th>Nemico</th><th>Gain</th><th>Danno</th><th>Subito</th><th>Peso %</th></tr>
          </thead><tbody>`;
        step.extra.candidates.forEach(c => {{
          const isChosen = (c.id === step.target_id);
          tableHtml += `<tr class="${{isChosen ? 'chosen' : ''}}">
            <td>#${{c.id}} (${{c.job}})</td>
            <td>${{c.gain > 0 ? '+' + c.gain : c.gain}}</td>
            <td>${{c.damage_dealt}}</td>
            <td>${{c.damage_received}}</td>
            <td>${{c.percentage}}%</td>
          </tr>`;
        }});
        tableHtml += `</tbody></table>`;
        decisionContent.innerHTML = tableHtml;
      }} else if (step.extra && step.extra.reason) {{
        decisionBox.style.display = "block";
        decisionContent.innerHTML = `<p style="font-size:0.85rem; color:#bae6fd; margin-top:4px;">Motivazione: <strong>${{step.extra.reason}}</strong></p>`;
      }} else {{
        decisionBox.style.display = "none";
      }}

      // Roster Table
      const rosterBody = document.getElementById("rosterTableBody");
      rosterBody.innerHTML = "";
      step.units.forEach(u => {{
        const tr = document.createElement("tr");
        if (!u.alive) tr.className = "unit-dead-row";
        const teamColor = u.team === "ally" ? "var(--ally)" : "var(--enemy)";
        tr.innerHTML = `
          <td style="color:${{teamColor}}; font-weight:700;">#${{u.id}}</td>
          <td>${{u.job}}</td>
          <td>(${{u.pos[0]}}, ${{u.pos[1]}})</td>
          <td>${{u.hp}}/${{u.max_hp}}</td>
          <td>${{u.heal_uses > 0 ? '🧪 Unguento' : '-'}}</td>
        `;
        rosterBody.appendChild(tr);
      }});
    }}

    // Controllo Riproduzione
    function togglePlay() {{
      isPlaying = !isPlaying;
      const btn = document.getElementById("btnPlay");
      if (isPlaying) {{
        btn.textContent = "⏸ Pausa";
        btn.style.background = "#eab308";
        playTimer = setInterval(() => {{
          if (currentStep < battleData.total_steps) {{
            renderStep(currentStep + 1);
          }} else {{
            togglePlay();
          }}
        }}, parseInt(document.getElementById("speedSelect").value));
      }} else {{
        btn.textContent = "▶ Riproduci";
        btn.style.background = "#2563eb";
        clearInterval(playTimer);
      }}
    }}

    // Event Listeners
    document.getElementById("btnFirst").onclick = () => renderStep(0);
    document.getElementById("btnPrev").onclick = () => renderStep(currentStep - 1);
    document.getElementById("btnNext").onclick = () => renderStep(currentStep + 1);
    document.getElementById("btnLast").onclick = () => renderStep(battleData.total_steps);
    document.getElementById("btnPlay").onclick = togglePlay;

    document.getElementById("timelineSlider").oninput = (e) => {{
      renderStep(parseInt(e.target.value));
    }};

    document.getElementById("speedSelect").onchange = () => {{
      if (isPlaying) {{
        togglePlay();
        togglePlay();
      }}
    }};

    // Navigazione da tastiera
    window.addEventListener("keydown", (e) => {{
      if (e.key === "ArrowLeft") renderStep(currentStep - 1);
      else if (e.key === "ArrowRight") renderStep(currentStep + 1);
      else if (e.key === " ") {{
        e.preventDefault();
        togglePlay();
      }}
    }});

    // Avvio iniziale
    initGrid();
    initHistoryLog();
    renderStep(0);
  </script>
</body>
</html>
"""
    output_path.write_text(html_content, encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
      sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Visualizzatore per l'intera battaglia tattica.")
    parser.add_argument("--size", type=int, default=8, choices=tuple(DB_Maps),
                        help="Dimensione della mappa. Default: 8.")
    parser.add_argument("--map", type=int, default=1, choices=[1, 2, 3], dest="map_id",
                        help="ID della mappa da caricare (1, 2, 3). Default: 1.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seme casuale per rendere la battaglia ripetibile. Default: casuale.")
    parser.add_argument("--max-turns", type=int, default=30,
                        help="Numero massimo di turni. Default: 30.")
    parser.add_argument("--no-pause", action="store_true",
                        help="Esegue la simulazione nel terminale senza attendere Invio tra le azioni.")
    parser.add_argument("--grid", action="store_true",
                        help="Stampa la griglia colorata ANSI nel terminale ad ogni passo.")
    parser.add_argument("--html-only", action="store_true",
                        help="Genera solo la visualizzazione HTML senza output passo-passo nel terminale.")
    parser.add_argument("--open", action="store_true",
                        help="Apre automaticamente la visualizzazione HTML nel browser predefinito.")
    args = parser.parse_args()

    print(f"\n{BOLD}{'='*64}{RESET}")
    print(f"{BOLD}  SIMULATORE E VISUALIZZATORE BATTAGLIA FIRE EMBLEM IA{RESET}")
    print(f"{BOLD}{'='*64}{RESET}")
    print(f"  Mappa: {args.size}x{args.size} (ID: {args.map_id}) | Seed: {args.seed} | Max Turni: {args.max_turns}")

    battle_data = record_full_battle(
        grid_size=args.size,
        map_id=args.map_id,
        seed=args.seed,
        max_turns=args.max_turns,
    )

    html_file = Path(__file__).with_name("battle_visualization.html")
    generate_html_viewer(battle_data, html_file)
    print(f"\n  {BOLD}[✓] Visualizzatore HTML generato con successo:{RESET} {html_file}")

    if not args.html_only:
        grid, _, _ = load_map(args.map_id, args.size)
        steps = battle_data["steps"]

        for idx, step in enumerate(steps):
            if idx == 0:
                print(f"\n  {BOLD}--- SCHIERAMENTO INIZIALE ---{RESET}")
                if args.grid or not args.no_pause:
                    print_terminal_grid(grid, step["units"], title="Schieramento iniziale")
            else:
                team_col = FG_ALLY if step["phase"] == "ally" else FG_ENEMY
                print(f"\n  {BOLD}{team_col}[PASSO {step['step_num']} | Turno {step['turn']} - Fase {step['phase'].upper()}]{RESET}")
                print(f"  {step['log_text']}")
                if args.grid or not args.no_pause:
                    print_terminal_grid(
                        grid, step["units"],
                        actor_id=step.get("actor_id"),
                        destination=step.get("dest_pos"),
                        target_id=step.get("target_id"),
                        reachable=[tuple(p) for p in step.get("walkable", [])],
                        title=f"Azione: {step['action_type'].upper()}"
                    )

            if not args.no_pause and idx < len(steps) - 1:
                try:
                    res = input(f"  {DIM}[ Invio = prossimo passo | 'c' = esegui fino alla fine | Ctrl+C = interrompi ]{RESET}")
                    if res.strip().lower() == 'c':
                        args.no_pause = True
                except (EOFError, KeyboardInterrupt):
                    print("\n  Simulazione interrotta dall'utente.")
                    break

    winner = battle_data["winner"]
    win_color = FG_ALLY if winner == "ally" else (FG_ENEMY if winner == "enemy" else FG_DIM)
    print(f"\n{BOLD}{'='*64}{RESET}")
    print(f"  {BOLD}FINE DELLA BATTAGLIA:{RESET} Vincitore: {win_color}{winner.upper()}{RESET} in {battle_data['total_turns']} turni ({battle_data['total_steps']} azioni complessive).")
    print(f"{BOLD}{'='*64}{RESET}\n")

    if args.open:
        webbrowser.open(html_file.as_uri())


if __name__ == "__main__":
    main()
