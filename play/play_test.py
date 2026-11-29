# -*- coding: utf-8 -*-
# Interactive Tkinter GUI for playing against Baseline, PPO, or DQN opponents
#
# Features:
# - Dynamic map loading from DB_Maps with randomized unit rosters
# - Opponent selection (Baseline, PPO, DQN on 8x8 and 10x10) and AI profile selection
# - Distinct terrain coloring and modifier legend
# - Free unit activation order per player turn with step-by-step path animation
# - Two-phase player control (move, then action with undo) and combat/heal forecast
# - Sequential turn-by-turn opponent execution
#
# Run from the project root:
#     python -B play/play_test.py

from __future__ import annotations

from heapq import heappop, heappush
from pathlib import Path
import random
import sys
import tkinter as tk
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CLASSES_DIR = ROOT / "classes"
if str(CLASSES_DIR) not in sys.path:
    sys.path.insert(0, str(CLASSES_DIR))

from battle.Action import Action, execute_action
from battle.Movement import movement_neighbors, move_unit
from battle.Turn import (
    alive_units_for_team,
    apply_terrain_heal,
    check_battle_over,
    sort_units_by_priority,
)
from grid.Map import DB_Maps
from grid.Tile import DB_Terrains_Stats
from play.ai_opponent import (
    OPPONENT_CHOICES,
    PROFILE_LABELS_IT,
    ModelOpponentManager,
    assign_team_profiles,
    resolve_model_path,
    supported_sizes_for,
)
from units.Combat import (
    can_attack,
    can_counter,
    can_heal,
    get_weapon_triangle_bonuses,
    heal_amount,
    strike_sequence,
    strike_stats,
)
from units.Unit import OBJECT_HEAL
from training.environment.grid_setup import TacticalGridEnv


_TERRAIN_NAME = {stats: name for name, stats in DB_Terrains_Stats.items()}
_TERRAIN_BY_SIGNATURE = {
    (stats.avo, stats.defense, stats.heal, stats.mov_cost, stats.walkable): name
    for name, stats in DB_Terrains_Stats.items()
}

TERRAIN_ORDER = ("None", "Forest", "Fort", "Village", "River", "Cliff")

TERRAIN_LABELS_IT = {
    "None": "Pianura",
    "River": "Fiume",
    "Village": "Villaggio",
    "Forest": "Foresta",
    "Fort": "Forte",
    "Cliff": "Rupe",
}

TERRAIN_BADGES = {
    "None": "",
    "River": "~",
    "Village": "V",
    "Forest": "^",
    "Fort": "F",
    "Cliff": "X",
}

TERRAIN_COLORS = {
    "None": "#435340",
    "Forest": "#166534",
    "Fort": "#64748b",
    "Village": "#b45309",
    "River": "#0369a1",
    "Cliff": "#18181b",
}

WEAPON_LABELS_IT = {
    "Sword": "Spada",
    "Axe": "Ascia",
    "Spear": "Lancia",
    "Tome": "Tomo",
    "Staff": "Staffa",
}

JOB_SHORT = {
    "Barbarian": "BAR",
    "Knight": "KNI",
    "Cavalier": "CAV",
    "Mage": "MAG",
    "Priest": "PRI",
}

SPEED_PRESETS = {
    "Lenta": (240, 850),
    "Normale": (140, 500),
    "Veloce": (65, 220),
    "Passo-Passo": (130, None),
}

COLORS = {
    "bg": "#0f172a",
    "panel": "#1e293b",
    "panel_alt": "#162032",
    "border": "#334155",
    "text": "#f8fafc",
    "muted": "#94a3b8",
    "ally_fill": "#0284c7",
    "ally_light": "#38bdf8",
    "enemy_fill": "#dc2626",
    "enemy_light": "#f87171",
    "gold": "#facc15",
    "cyan": "#22d3ee",
    "green": "#22c55e",
    "amber": "#f59e0b",
    "red": "#ef4444",
    "btn": "#334155",
    "btn_hover": "#475569",
    "btn_primary": "#0369a1",
    "btn_danger": "#b91c1c",
    "btn_heal": "#15803d",
}


def terrain_key(tile) -> str:
    t = tile.terrain
    name = _TERRAIN_NAME.get(t)
    if name is not None:
        return name
    sig = (t.avo, t.defense, t.heal, t.mov_cost, t.walkable)
    return _TERRAIN_BY_SIGNATURE.get(sig, "None")


def unit_label(unit) -> str:
    return f"#{unit.id} {unit.job_ID}"


def team_label_it(team: str) -> str:
    return "Alleati" if team == "ally" else "Nemici"


def format_terrain_modifiers(tkey: str) -> str:
    ts = DB_Terrains_Stats[tkey]
    if not ts.walkable:
        return "Bloccata (non attraversabile)"
    parts = [f"Mov {ts.mov_cost}"]
    if ts.defense:
        parts.append(f"Def +{ts.defense}")
    if ts.avo:
        parts.append(f"Avo +{ts.avo}")
    if ts.heal:
        parts.append(f"Cura +{ts.heal}%")
    return " | ".join(parts)


# Returns (db_key, actual_size, map_id) for each map in DB_Maps
def available_maps_from_db() -> list[tuple[int, int, int]]:
    entries = []
    for db_key in sorted(DB_Maps.keys()):
        for map_id in sorted(DB_Maps[db_key].keys()):
            actual_size = len(DB_Maps[db_key][map_id]["layout"])
            entries.append((db_key, actual_size, map_id))
    return entries


# Reconstructs the shortest Dijkstra path from the unit's current position to dest
def find_movement_path(unit, dest: tuple[int, int], grid, units) -> list[tuple[int, int]]:
    start = tuple(unit.position)
    dest = tuple(dest)
    if start == dest:
        return [start]

    movement = unit.job.base_stats.mov
    allied_ids = {
        u.id for u in units.get(unit.team, [])
        if u is not unit and u.id is not None
    }
    queue = [(0, *start)]
    best_cost = {start: 0}
    previous: dict[tuple[int, int], tuple[int, int]] = {}

    while queue:
        cost, r, c = heappop(queue)
        pos = (r, c)
        if cost != best_cost[pos]:
            continue
        if pos == dest:
            path = []
            curr = dest
            while curr != start:
                path.append(curr)
                curr = previous[curr]
            path.append(start)
            path.reverse()
            return path

        for neighbor, entry_cost in movement_neighbors(grid, r, c, allied_ids):
            next_cost = cost + entry_cost
            if next_cost > movement or next_cost >= best_cost.get(neighbor, float("inf")):
                continue
            best_cost[neighbor] = next_cost
            previous[neighbor] = pos
            heappush(queue, (next_cost, *neighbor))

    return [start, dest]


# Computes the full combat forecast from attacker_pos
def compute_combat_forecast(attacker, defender, attacker_pos: tuple[int, int], grid) -> dict:
    att_r, att_c = attacker_pos
    def_r, def_c = defender.position
    dist = abs(att_r - def_r) + abs(att_c - def_c)

    att_tile = grid[att_r][att_c]
    def_tile = grid[def_r][def_c]

    att_dmg, att_hit, att_crit = strike_stats(attacker, defender, def_tile)
    sequence = strike_sequence(attacker, defender, dist)
    att_strikes = sum(1 for side in sequence if side == "att")
    def_strikes = sum(1 for side in sequence if side == "def")

    counter = can_counter(defender, dist)
    if counter:
        def_dmg, def_hit, def_crit = strike_stats(defender, attacker, att_tile)
    else:
        def_dmg, def_hit, def_crit = 0, 0, 0

    atk_bonus, hit_bonus = get_weapon_triangle_bonuses(
        getattr(attacker.job, "weapon", None),
        getattr(defender.job, "weapon", None),
    )

    est_att_hp = attacker.hp
    est_def_hp = defender.hp
    for side in sequence:
        if side == "att":
            if att_hit > 0:
                est_def_hp = max(0, est_def_hp - att_dmg)
            if est_def_hp == 0:
                break
        else:
            if def_hit > 0:
                est_att_hp = max(0, est_att_hp - def_dmg)
            if est_att_hp == 0:
                break

    return {
        "distance": dist,
        "att_dmg": att_dmg,
        "att_hit": att_hit,
        "att_crit": att_crit,
        "att_strikes": att_strikes,
        "counter": counter,
        "def_dmg": def_dmg,
        "def_hit": def_hit,
        "def_crit": def_crit,
        "def_strikes": def_strikes,
        "triangle_atk": atk_bonus,
        "triangle_hit": hit_bonus,
        "est_att_hp": est_att_hp,
        "est_def_hp": est_def_hp,
        "att_terrain": terrain_key(att_tile),
        "def_terrain": terrain_key(def_tile),
        "att_tstats": att_tile.terrain,
        "def_tstats": def_tile.terrain,
    }


class FireEmblemPlayGUI:
    BOARD_PIXELS = 496
    AXIS_MARGIN = 22

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Fire Emblem IA — Play Test (Baseline / PPO / DQN)")
        self.root.configure(bg=COLORS["bg"])
        self.root.minsize(1120, 740)

        self.db_entries = available_maps_from_db()
        if not self.db_entries:
            raise RuntimeError("Nessuna mappa trovata in DB_Maps.")

        self.map_label_to_spec: dict[str, tuple[int, int, int] | None] = {
            "Casuale (DB)": None,
            "Casuale (8x8)": None,
            "Casuale (10x10)": None,
        }
        for db_key, actual_size, mid in self.db_entries:
            suffix = f" [db:{db_key}]" if db_key != actual_size else ""
            self.map_label_to_spec[f"{actual_size}x{actual_size} - Mappa {mid}{suffix}"] = (
                db_key, actual_size, mid
            )

        self.ai_manager = ModelOpponentManager()
        self.active_opponent = "Baseline"
        self.active_profile_label = "Default"
        self._profile_label_to_key = {label: key for key, label in PROFILE_LABELS_IT.items()}

        self.setup_env: TacticalGridEnv | None = None
        self.grid = None
        self.db_key = self.db_entries[0][0]
        self.grid_size = self.db_entries[0][1]
        self.current_map_id = self.db_entries[0][2]
        self.tile_size = max(34, self.BOARD_PIXELS // self.grid_size)
        self.units: dict[str, list] = {}
        self.rng = random.Random()

        self.player_team = "ally"
        self.opponent_team = "enemy"
        self.opening_team = "ally"
        self.turn_number = 1
        self.max_turns = 30
        self.winner: str | None = None

        self.phase_state = "player_select_unit"
        self.active_unit = None
        self.move_origin: tuple[int, int] | None = None
        self.move_path: list[tuple[int, int]] = []
        self.pending_attack_target = None
        self.pending_heal_target = None

        self._after_ids: list[str] = []
        self._anim_unit_pos: tuple[int, tuple[int, int]] | None = None
        self._popups: list[tuple[tuple[int, int], str, str]] = []
        self._enemy_queue: list = []

        self.hovered_pos: tuple[int, int] | None = None
        self.status_hint: str = ""

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.start_new_game()

    # Safe timer management
    def _schedule(self, ms: int, callback) -> str:
        after_id = self.root.after(ms, lambda: self._run_scheduled(callback))
        self._after_ids.append(after_id)
        return after_id

    def _run_scheduled(self, callback):
        callback()

    def _cancel_all_scheduled(self):
        for after_id in self._after_ids:
            try:
                self.root.after_cancel(after_id)
            except tk.TclError:
                pass
        self._after_ids.clear()

    def _on_close(self):
        self._cancel_all_scheduled()
        self.root.destroy()

    def _get_speed_delays(self) -> tuple[int, int | None]:
        return SPEED_PRESETS.get(self.speed_var.get(), SPEED_PRESETS["Normale"])

    # UI layout construction
    def _build_ui(self):
        # Two-row header to fit opponent and AI profile selectors
        top = tk.Frame(
            self.root, bg=COLORS["panel"], pady=7, padx=12,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        top.pack(fill=tk.X, padx=12, pady=(10, 6))

        top_row1 = tk.Frame(top, bg=COLORS["panel"])
        top_row1.pack(fill=tk.X)
        top_row2 = tk.Frame(top, bg=COLORS["panel"])
        top_row2.pack(fill=tk.X, pady=(6, 0))

        tk.Label(
            top_row1, text="Fire Emblem IA", bg=COLORS["panel"], fg=COLORS["gold"],
            font=("Segoe UI", 13, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(top_row1, text="Mappa:", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.map_var = tk.StringVar(value="Casuale (DB)")
        ttk.Combobox(
            top_row1, textvariable=self.map_var,
            values=list(self.map_label_to_spec.keys()), state="readonly", width=16,
        ).pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(top_row1, text="Squadra:", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.team_var = tk.StringVar(value="Alleati (1°)")
        ttk.Combobox(
            top_row1, textvariable=self.team_var,
            values=["Alleati (1°)", "Nemici (2°)"], state="readonly", width=11,
        ).pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(top_row1, text="Avversario:", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.opponent_var = tk.StringVar(value="PPO")
        opponent_box = ttk.Combobox(
            top_row1, textvariable=self.opponent_var,
            values=list(OPPONENT_CHOICES), state="readonly", width=9,
        )
        opponent_box.pack(side=tk.LEFT, padx=(4, 10))
        opponent_box.bind("<<ComboboxSelected>>", self._on_opponent_changed)

        tk.Label(top_row1, text="Profilo IA:", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.profile_var = tk.StringVar(value=PROFILE_LABELS_IT["default"])
        self.profile_box = ttk.Combobox(
            top_row1, textvariable=self.profile_var,
            values=list(PROFILE_LABELS_IT.values()), state="readonly", width=15,
        )
        self.profile_box.pack(side=tk.LEFT, padx=(4, 10))

        self.banner_label = tk.Label(
            top_row1, text="", bg=COLORS["panel"], fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
        )
        self.banner_label.pack(side=tk.RIGHT, padx=(10, 0))

        tk.Label(top_row2, text="Seed:", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.seed_var = tk.StringVar(value="")
        tk.Entry(
            top_row2, textvariable=self.seed_var, width=8,
            bg=COLORS["panel_alt"], fg=COLORS["text"], insertbackground=COLORS["text"],
            relief=tk.FLAT, highlightthickness=1, highlightbackground=COLORS["border"],
        ).pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(top_row2, text="Turni:", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.max_turns_var = tk.StringVar(value="30")
        tk.Spinbox(
            top_row2, from_=5, to=100, textvariable=self.max_turns_var, width=4,
            bg=COLORS["panel_alt"], fg=COLORS["text"], buttonbackground=COLORS["btn"],
            relief=tk.FLAT, highlightthickness=1, highlightbackground=COLORS["border"],
        ).pack(side=tk.LEFT, padx=(4, 10))

        tk.Label(top_row2, text="Velocità IA:", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.speed_var = tk.StringVar(value="Normale")
        ttk.Combobox(
            top_row2, textvariable=self.speed_var,
            values=list(SPEED_PRESETS.keys()), state="readonly", width=11,
        ).pack(side=tk.LEFT, padx=(4, 12))

        tk.Button(
            top_row2, text="Nuova Partita", command=self.start_new_game,
            bg=COLORS["btn_primary"], fg=COLORS["text"], activebackground="#0284c7",
            activeforeground=COLORS["text"], relief=tk.FLAT, padx=10, pady=3,
            font=("Segoe UI", 9, "bold"), cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            top_row2, text="Rimescola Unità", command=self.reroll_units_on_current_map,
            bg=COLORS["btn"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
            activeforeground=COLORS["text"], relief=tk.FLAT, padx=9, pady=3,
            font=("Segoe UI", 9), cursor="hand2",
        ).pack(side=tk.LEFT)

        self.opponent_info_label = tk.Label(
            top_row2, text="", bg=COLORS["panel"], fg=COLORS["muted"],
            font=("Segoe UI", 8),
        )
        self.opponent_info_label.pack(side=tk.RIGHT, padx=(10, 0))
        self._sync_opponent_controls()

        body = tk.Frame(self.root, bg=COLORS["bg"])
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 10))

        left = tk.Frame(body, bg=COLORS["bg"])
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        canvas_dim = self.AXIS_MARGIN + self.BOARD_PIXELS + 6
        self.canvas = tk.Canvas(
            left, width=canvas_dim, height=canvas_dim,
            bg=COLORS["panel_alt"], highlightthickness=1, highlightbackground=COLORS["border"],
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Button-3>", self._on_canvas_right_click)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)

        self.unit_bar = tk.Frame(
            left, bg=COLORS["panel"], pady=5, padx=8,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        self.unit_bar.pack(fill=tk.X, pady=(6, 0))

        # Terrain legend built dynamically from DB_Terrains_Stats
        terrain_card = tk.Frame(
            left, bg=COLORS["panel"], pady=6, padx=8,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        terrain_card.pack(fill=tk.X, pady=(6, 0))
        tk.Label(
            terrain_card, text="Terreni & Modificatori",
            bg=COLORS["panel"], fg=COLORS["text"], font=("Segoe UI", 8, "bold"), anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        terrain_grid = tk.Frame(terrain_card, bg=COLORS["panel"])
        terrain_grid.pack(fill=tk.X)
        for col_idx in range(2):
            terrain_grid.columnconfigure(col_idx, weight=1)

        for idx, tkey in enumerate(TERRAIN_ORDER):
            row_idx = idx // 2
            col_idx = idx % 2
            cell = tk.Frame(terrain_grid, bg=COLORS["panel"])
            cell.grid(row=row_idx, column=col_idx, sticky="w", padx=(0, 8), pady=1)

            swatch = tk.Canvas(
                cell, width=16, height=16, bg=TERRAIN_COLORS[tkey],
                highlightthickness=1, highlightbackground="#94a3b8",
            )
            swatch.pack(side=tk.LEFT, padx=(0, 5))
            badge = TERRAIN_BADGES.get(tkey, "")
            if badge:
                swatch.create_text(8, 8, text=badge, fill="#e2e8f0", font=("Consolas", 8, "bold"))

            name_it = TERRAIN_LABELS_IT.get(tkey, tkey)
            mods = format_terrain_modifiers(tkey)
            tk.Label(
                cell, text=f"{name_it}:", bg=COLORS["panel"], fg=COLORS["text"],
                font=("Segoe UI", 8, "bold"),
            ).pack(side=tk.LEFT, padx=(0, 4))
            tk.Label(
                cell, text=mods, bg=COLORS["panel"], fg=COLORS["muted"],
                font=("Consolas", 8),
            ).pack(side=tk.LEFT)

        legend = tk.Frame(
            left, bg=COLORS["panel"], pady=4, padx=8,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        legend.pack(fill=tk.X, pady=(5, 0))
        legend_items = [
            ("Attiva", COLORS["gold"]),
            ("Raggiungibile", COLORS["ally_light"]),
            ("Percorso", COLORS["cyan"]),
            ("Attaccabile", COLORS["red"]),
            ("Curabile", COLORS["green"]),
        ]
        for label, color in legend_items:
            item = tk.Frame(legend, bg=COLORS["panel"])
            item.pack(side=tk.LEFT, padx=(0, 10))
            tk.Canvas(item, width=10, height=10, bg=color, highlightthickness=0).pack(side=tk.LEFT, padx=(0, 4))
            tk.Label(item, text=label, bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 8)).pack(side=tk.LEFT)

        self.hint_label = tk.Label(
            left, text="", bg=COLORS["bg"], fg=COLORS["amber"],
            font=("Segoe UI", 9), anchor="w", justify=tk.LEFT, wraplength=canvas_dim,
        )
        self.hint_label.pack(fill=tk.X, pady=(5, 0))

        right = tk.Frame(body, bg=COLORS["bg"])
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        info_card = tk.Frame(
            right, bg=COLORS["panel"], padx=10, pady=8,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        info_card.pack(fill=tk.X, pady=(0, 8))

        self.actor_title = tk.Label(
            info_card, text="Fase Giocatore", bg=COLORS["panel"], fg=COLORS["gold"],
            font=("Segoe UI", 10, "bold"), anchor="w",
        )
        self.actor_title.pack(fill=tk.X)
        self.actor_stats_label = tk.Label(
            info_card, text="", bg=COLORS["panel"], fg=COLORS["text"],
            font=("Consolas", 9), anchor="w", justify=tk.LEFT,
        )
        self.actor_stats_label.pack(fill=tk.X, pady=(2, 6))

        tk.Frame(info_card, height=1, bg=COLORS["border"]).pack(fill=tk.X, pady=2)
        self.hover_label = tk.Label(
            info_card, text="Passa il mouse su una casella o unità per ispezionarla.",
            bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 9),
            anchor="w", justify=tk.LEFT,
        )
        self.hover_label.pack(fill=tk.X, pady=(4, 0))

        action_card = tk.Frame(
            right, bg=COLORS["panel"], padx=10, pady=8,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        action_card.pack(fill=tk.X, pady=(0, 8))

        self.action_header = tk.Label(
            action_card, text="Azioni", bg=COLORS["panel"], fg=COLORS["cyan"],
            font=("Segoe UI", 10, "bold"), anchor="w",
        )
        self.action_header.pack(fill=tk.X)

        self.prospect_frame = tk.Frame(
            action_card, bg=COLORS["panel_alt"], padx=8, pady=6,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        self.prospect_frame.pack(fill=tk.X, pady=(6, 6))

        self.actions_container = tk.Frame(action_card, bg=COLORS["panel"])
        self.actions_container.pack(fill=tk.X)

        roster_card = tk.Frame(
            right, bg=COLORS["panel"], padx=10, pady=6,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        roster_card.pack(fill=tk.X, pady=(0, 8))
        self.roster_label = tk.Label(
            roster_card, text="", bg=COLORS["panel"], fg=COLORS["text"],
            font=("Consolas", 8), anchor="w", justify=tk.LEFT,
        )
        self.roster_label.pack(fill=tk.X)

        log_card = tk.Frame(
            right, bg=COLORS["panel"], padx=10, pady=8,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        log_card.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            log_card, text="Registro Battaglia", bg=COLORS["panel"], fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"), anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        log_wrap = tk.Frame(log_card, bg=COLORS["panel"])
        log_wrap.pack(fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(
            log_wrap, height=10, wrap=tk.WORD, state=tk.DISABLED,
            bg=COLORS["panel_alt"], fg=COLORS["text"], relief=tk.FLAT,
            font=("Consolas", 9), padx=6, pady=6,
            highlightthickness=1, highlightbackground=COLORS["border"],
        )
        scroll = ttk.Scrollbar(log_wrap, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.log_text.tag_configure("ally", foreground=COLORS["ally_light"])
        self.log_text.tag_configure("enemy", foreground=COLORS["enemy_light"])
        self.log_text.tag_configure("system", foreground=COLORS["muted"])
        self.log_text.tag_configure("heal", foreground=COLORS["green"])
        self.log_text.tag_configure("win", foreground=COLORS["gold"], font=("Consolas", 9, "bold"))
        self.log_text.tag_configure("lose", foreground=COLORS["red"], font=("Consolas", 9, "bold"))

        self.root.bind("<Escape>", self._shortcut_cancel)
        self.root.bind("<w>", self._shortcut_wait)
        self.root.bind("<W>", self._shortcut_wait)
        self.root.bind("<Return>", self._shortcut_confirm)
        self.root.bind("<space>", self._shortcut_next_enemy)

    def _on_opponent_changed(self, _event=None):
        self._sync_opponent_controls()

    def _sync_opponent_controls(self):
        opp = self.opponent_var.get()
        if opp == "Baseline":
            self.profile_box.configure(state=tk.DISABLED)
            self.opponent_info_label.config(text="Avversario: Euristica Baseline (tutte le mappe)")
        else:
            self.profile_box.configure(state="readonly")
            sizes = supported_sizes_for(opp)
            sizes_txt = ", ".join(f"{s}x{s}" for s in sizes) if sizes else "nessuna"
            self.opponent_info_label.config(text=f"Modello {opp} attivo | Griglie supportate: {sizes_txt}")

    # Match startup and reset
    def start_new_game(self, *, force_spec: tuple[int, int, int] | None = None, force_random_units: bool = False):
        self._cancel_all_scheduled()

        requested_opp = self.opponent_var.get()
        map_choice = self.map_var.get()
        spec = force_spec if force_spec is not None else self.map_label_to_spec.get(map_choice)
        if spec is None:
            if map_choice == "Casuale (8x8)":
                pool = [entry for entry in self.db_entries if entry[1] == 8]
            elif map_choice == "Casuale (10x10)":
                pool = [entry for entry in self.db_entries if entry[1] == 10]
            elif requested_opp != "Baseline" and supported_sizes_for(requested_opp):
                allowed = set(supported_sizes_for(requested_opp))
                pool = [entry for entry in self.db_entries if entry[1] in allowed]
            else:
                pool = self.db_entries
            db_key, actual_size, map_id = random.SystemRandom().choice(pool or self.db_entries)
        else:
            db_key, actual_size, map_id = spec

        fallback_note = None
        if requested_opp != "Baseline":
            if resolve_model_path(requested_opp, actual_size) is None:
                sizes = supported_sizes_for(requested_opp)
                sizes_txt = ", ".join(f"{s}x{s}" for s in sizes) if sizes else "nessuna"
                fallback_note = (
                    f"Modello {requested_opp} disponibile su {sizes_txt} "
                    f"(mappa scelta: {actual_size}x{actual_size}): uso Baseline per questa partita."
                )
                self.active_opponent = "Baseline"
            else:
                try:
                    self.ai_manager.get_model(requested_opp, actual_size)
                    self.active_opponent = requested_opp
                except Exception as exc:
                    fallback_note = f"Errore nel caricamento di {requested_opp} ({exc}): uso Baseline."
                    self.active_opponent = "Baseline"
        else:
            self.active_opponent = "Baseline"

        self.player_team = "ally" if self.team_var.get().startswith("Alleati") else "enemy"
        self.opponent_team = "enemy" if self.player_team == "ally" else "ally"
        self.opening_team = "ally"

        seed_raw = self.seed_var.get().strip()
        if force_random_units or seed_raw == "":
            seed = random.SystemRandom().randint(0, 2**31 - 1)
            seed_display = f"casuale ({seed})"
        else:
            try:
                seed = int(seed_raw)
                seed_display = str(seed)
            except ValueError:
                messagebox.showerror("Seed non valido", "Inserisci un numero intero oppure lascia vuoto.")
                return

        try:
            self.max_turns = max(5, min(100, int(self.max_turns_var.get())))
        except ValueError:
            self.max_turns = 30
            self.max_turns_var.set("30")

        self.db_key = db_key
        self.rng = random.Random(seed)
        self.setup_env = TacticalGridEnv(grid_size=db_key, map_id=map_id)
        self.grid, info = self.setup_env.reset(seed=seed, include_approach=False)
        self.grid_size = len(self.grid)
        self.tile_size = max(34, self.BOARD_PIXELS // self.grid_size)
        canvas_dim = self.AXIS_MARGIN + self.grid_size * self.tile_size + 6
        self.canvas.config(width=canvas_dim, height=canvas_dim)
        self.current_map_id = info["map_id"]
        self.units = info["units"]

        self.active_profile_label = self.profile_var.get()
        profile_key = self._profile_label_to_key.get(self.active_profile_label, "default")
        if self.active_opponent != "Baseline":
            assign_team_profiles(self.units[self.opponent_team], profile_key, self.rng)
        else:
            assign_team_profiles(self.units[self.opponent_team], "default", self.rng)

        self.turn_number = 1
        self.winner = None

        self.active_unit = None
        self.move_origin = None
        self.move_path = []
        self.pending_attack_target = None
        self.pending_heal_target = None
        self._anim_unit_pos = None
        self._popups = []
        self._enemy_queue = []
        self.status_hint = fallback_note or ""

        self._clear_log()
        opp_desc = (
            f"{self.active_opponent} ({self.active_profile_label})"
            if self.active_opponent != "Baseline"
            else "Baseline"
        )
        self._append_log(
            f"Nuova battaglia — {self.grid_size}x{self.grid_size} Mappa {self.current_map_id} (seed {seed_display}). "
            f"Tu: {team_label_it(self.player_team)} | Avversario: {opp_desc} ({team_label_it(self.opponent_team)}).",
            "system",
        )
        if fallback_note:
            self._append_log(f"[Avviso] {fallback_note}", "system")

        if self.player_team == "enemy":
            self._start_enemy_phase()
        else:
            self._start_player_phase()

    # Rerolls random units while keeping the current map
    def reroll_units_on_current_map(self):
        self.start_new_game(
            force_spec=(self.db_key, self.grid_size, self.current_map_id),
            force_random_units=True,
        )

    # Phase & turn flow
    def _reset_acted_flags(self):
        for members in self.units.values():
            for u in members:
                u.acted = False

    def _start_player_phase(self):
        for u in self.units[self.player_team]:
            u.acted = False

        self._popups = []
        for u in alive_units_for_team(self.units, self.player_team):
            healed = apply_terrain_heal(u, self.grid)
            if healed > 0:
                self._append_log(f"  + {unit_label(u)} recupera +{healed} HP dal Forte.", "heal")
                self._popups.append((tuple(u.position), f"+{healed}", COLORS["green"]))

        self.active_unit = None
        self.move_origin = None
        self.move_path = []
        self.pending_attack_target = None
        self.pending_heal_target = None
        self.phase_state = "player_select_unit"
        self.status_hint = "Scegli una delle tue unità da muovere (nell'ordine che preferisci)."
        self.refresh_all()

    def _select_player_unit(self, unit):
        if not unit.alive or unit.acted or unit.team != self.player_team:
            return
        self.active_unit = unit
        self.move_origin = tuple(unit.position)
        self.move_path = [self.move_origin]
        self.pending_attack_target = None
        self.pending_heal_target = None
        unit.search(self.grid, self.units, include_approach=False)
        self.phase_state = "player_select_move"
        self.status_hint = (
            f"{unit_label(unit)} selezionata: clicca una casella evidenziata per spostarti "
            f"(oppure clicca sulla sua stessa casella per agire sul posto)."
        )
        self.refresh_all()

    def _begin_player_move(self, dest: tuple[int, int]):
        unit = self.active_unit
        if unit is None:
            return
        origin = tuple(unit.position)
        self.move_origin = origin
        path = find_movement_path(unit, dest, self.grid, self.units)
        self.move_path = path
        self.pending_attack_target = None
        self.pending_heal_target = None
        self._popups = []

        if len(path) <= 1:
            self._finish_player_move(dest)
            return

        self.phase_state = "animating"
        self.status_hint = f"Spostamento di {unit_label(unit)}: {origin} -> {dest}..."
        step_ms, _ = self._get_speed_delays()
        step_ms = min(130, step_ms)
        self._animate_path(unit, path, step_idx=1, step_ms=step_ms, on_done=lambda: self._finish_player_move(dest))

    def _finish_player_move(self, dest: tuple[int, int]):
        unit = self.active_unit
        if unit is None:
            return
        self._anim_unit_pos = None
        move_unit(unit, dest, self.grid)
        self.phase_state = "player_choose_action"

        attack_targets = self._attackable_enemies_from(unit, dest)
        heal_targets = self._healable_allies_from(unit, dest)
        if attack_targets:
            self.status_hint = (
                f"{unit_label(unit)} in {dest}: scegli un'azione a destra oppure clicca un nemico rosso per il prospetto."
            )
        elif heal_targets:
            self.status_hint = (
                f"{unit_label(unit)} in {dest}: scegli un alleato verde da curare, Usa Unguento, o Attendi."
            )
        else:
            self.status_hint = f"{unit_label(unit)} in {dest}: scegli un'azione (Attendi / Unguento / Annulla)."
        self.refresh_all()

    def _cancel_player_move(self):
        if self.phase_state != "player_choose_action" or self.active_unit is None or self.move_origin is None:
            return
        move_unit(self.active_unit, self.move_origin, self.grid)
        self.pending_attack_target = None
        self.pending_heal_target = None
        self.move_path = [self.move_origin]
        self.active_unit.search(self.grid, self.units, include_approach=False)
        self.phase_state = "player_select_move"
        self.status_hint = (
            f"Spostamento annullato: {unit_label(self.active_unit)} tornata in {self.move_origin}. "
            f"Scegli una nuova casella o un'altra unità."
        )
        self.refresh_all()

    def _attackable_enemies_from(self, unit, pos: tuple[int, int]) -> list:
        if not can_attack(unit.job):
            return []
        low, high = unit.act_range
        enemies = []
        for target in self.units[self.opponent_team]:
            if not target.alive:
                continue
            dist = abs(pos[0] - target.position[0]) + abs(pos[1] - target.position[1])
            if low <= dist <= high:
                enemies.append(target)
        return enemies

    def _healable_allies_from(self, unit, pos: tuple[int, int]) -> list:
        if not can_heal(unit):
            return []
        low, high = unit.act_range
        allies = []
        for target in self.units[self.player_team]:
            if target is unit or not target.alive or target.hp >= target.job.base_stats.max_hp:
                continue
            dist = abs(pos[0] - target.position[0]) + abs(pos[1] - target.position[1])
            if low <= dist <= high:
                allies.append(target)
        return allies

    def _commit_player_action(self, action_type: str, target=None):
        if self.phase_state != "player_choose_action" or self.active_unit is None:
            return
        unit = self.active_unit
        origin = self.move_origin or tuple(unit.position)
        dest = tuple(unit.position)
        action = Action(action_type, dest, target=target)

        target_id = getattr(target, "id", None)
        target_job = getattr(target, "job_ID", None)
        target_pos = tuple(target.position) if target else None

        outcome = execute_action(action, unit, self.grid, rng=self.rng)
        outcome["from"] = origin
        outcome["to"] = dest

        self._popups = self._build_action_popups(action, outcome, dest, target_pos)
        prefix = f"T{self.turn_number} [{team_label_it(self.player_team)} - TU] {unit_label(unit)}"
        self._append_log(
            self._format_action_message(prefix, action, outcome, target_id, target_job),
            self.player_team,
        )

        self.active_unit = None
        self.move_origin = None
        self.move_path = []
        self.pending_attack_target = None
        self.pending_heal_target = None

        over, winner = check_battle_over(self.units)
        if over:
            self._end_battle(winner, turn_limit=False)
            return

        remaining = [u for u in alive_units_for_team(self.units, self.player_team) if not u.acted]
        if remaining:
            self.phase_state = "player_select_unit"
            self.status_hint = f"Restano {len(remaining)} unità da muovere: scegli la prossima."
            self.refresh_all()
            return

        if self.player_team != self.opening_team:
            if self.turn_number >= self.max_turns:
                self._end_battle("draw", turn_limit=True)
                return
            self.turn_number += 1
            self._reset_acted_flags()

        self._start_enemy_phase()

    # Enemy phase (one unit at a time)
    def _opponent_tag(self) -> str:
        return "BASE" if self.active_opponent == "Baseline" else self.active_opponent

    def _start_enemy_phase(self):
        for u in self.units[self.opponent_team]:
            u.acted = False
        self._enemy_queue = sort_units_by_priority(
            alive_units_for_team(self.units, self.opponent_team)
        )
        self.active_unit = None
        self.move_origin = None
        self.move_path = []
        self.pending_attack_target = None
        self.pending_heal_target = None
        self.phase_state = "enemy_phase"
        self._append_log(
            f"--- Turno {self.turn_number}: Fase {team_label_it(self.opponent_team)} ({self.active_opponent}) ---",
            "system",
        )
        self.status_hint = f"Turno avversario ({self.active_opponent} - {team_label_it(self.opponent_team)})..."
        self.refresh_all()
        self._schedule(260, self._process_next_enemy)

    def _process_next_enemy(self):
        if self.phase_state not in ("enemy_phase", "enemy_wait_step"):
            return

        over, winner = check_battle_over(self.units)
        if over:
            self._end_battle(winner, turn_limit=False)
            return

        unit = None
        while self._enemy_queue:
            cand = self._enemy_queue.pop(0)
            if cand.alive and not cand.acted:
                unit = cand
                break

        if unit is None:
            self._finish_enemy_phase()
            return

        self.active_unit = unit
        self._popups = []
        healed = apply_terrain_heal(unit, self.grid)
        if healed > 0:
            self._append_log(f"  + {unit_label(unit)} recupera +{healed} HP dal Forte.", "heal")
            self._popups.append((tuple(unit.position), f"+{healed}", COLORS["green"]))

        action = self.ai_manager.choose_action(
            opponent=self.active_opponent,
            grid=self.grid,
            units=self.units,
            actor=unit,
            opponent_team=self.opponent_team,
            player_team=self.player_team,
            turn_number=self.turn_number,
            max_turns=self.max_turns,
            rng=self.rng,
        )
        origin = tuple(unit.position)
        dest = tuple(action.destination)
        path = find_movement_path(unit, dest, self.grid, self.units)
        self.move_origin = origin
        self.move_path = path

        self.status_hint = f"{self.active_opponent} muove {unit_label(unit)}..."
        self.refresh_all()

        step_ms, _ = self._get_speed_delays()
        if len(path) > 1:
            self._animate_path(
                unit, path, step_idx=1, step_ms=step_ms,
                on_done=lambda u=unit, a=action, o=origin: self._execute_single_enemy_action(u, a, o),
            )
        else:
            self._schedule(
                max(120, step_ms),
                lambda u=unit, a=action, o=origin: self._execute_single_enemy_action(u, a, o),
            )

    def _execute_single_enemy_action(self, unit, action: Action, origin: tuple[int, int]):
        self._anim_unit_pos = None
        target = action.target
        target_id = getattr(target, "id", None)
        target_job = getattr(target, "job_ID", None)
        target_pos = tuple(target.position) if target else None

        outcome = execute_action(action, unit, self.grid, rng=self.rng)
        outcome["from"] = origin
        outcome["to"] = tuple(action.destination)

        self._popups = self._build_action_popups(action, outcome, tuple(action.destination), target_pos)
        prefix = f"T{self.turn_number} [{team_label_it(self.opponent_team)} - {self._opponent_tag()}] {unit_label(unit)}"
        msg = self._format_action_message(prefix, action, outcome, target_id, target_job)
        self._append_log(msg, self.opponent_team)
        self.status_hint = msg

        over, winner = check_battle_over(self.units)
        if over:
            self._end_battle(winner, turn_limit=False)
            return

        _, pause_ms = self._get_speed_delays()
        if pause_ms is None:
            self.phase_state = "enemy_wait_step"
            self.refresh_all()
        else:
            self.phase_state = "enemy_phase"
            self.refresh_all()
            self._schedule(pause_ms, self._process_next_enemy)

    def _advance_enemy_step(self):
        if self.phase_state == "enemy_wait_step":
            self.phase_state = "enemy_phase"
            self._process_next_enemy()

    def _finish_enemy_phase(self):
        self.active_unit = None
        self.move_origin = None
        self.move_path = []
        self._popups = []

        over, winner = check_battle_over(self.units)
        if over:
            self._end_battle(winner, turn_limit=False)
            return

        if self.opponent_team != self.opening_team:
            if self.turn_number >= self.max_turns:
                self._end_battle("draw", turn_limit=True)
                return
            self.turn_number += 1
            self._reset_acted_flags()

        self._start_player_phase()

    def _end_battle(self, winner: str | None, turn_limit: bool):
        self._cancel_all_scheduled()
        self.phase_state = "battle_over"
        self.winner = winner
        self.active_unit = None
        self.pending_attack_target = None
        self.pending_heal_target = None
        self._anim_unit_pos = None

        if winner == self.player_team:
            self._append_log(
                f"=== VITTORIA! Hai sconfitto {self.active_opponent} in {self.turn_number} turni. ===", "win"
            )
            self.status_hint = "Vittoria! Premi 'Nuova Partita' per rigiocare."
        elif winner == self.opponent_team:
            self._append_log(
                f"=== SCONFITTA! {self.active_opponent} ha vinto al turno {self.turn_number}. ===", "lose"
            )
            self.status_hint = "Sconfitta! Premi 'Nuova Partita' per riprovare."
        else:
            reason = " (limite turni raggiunto)" if turn_limit else ""
            self._append_log(
                f"=== PAREGGIO{reason} al turno {self.turn_number}. ===", "system"
            )
            self.status_hint = "Pareggio! Premi 'Nuova Partita' per rigiocare."
        self.refresh_all()

    # Path animation
    def _animate_path(self, unit, path: list[tuple[int, int]], step_idx: int, step_ms: int, on_done):
        if step_idx >= len(path):
            on_done()
            return
        self._anim_unit_pos = (unit.id, path[step_idx])
        self._draw_board()
        self._schedule(
            step_ms,
            lambda: self._animate_path(unit, path, step_idx + 1, step_ms, on_done),
        )

    @staticmethod
    def _build_action_popups(action: Action, outcome: dict, dest: tuple[int, int], target_pos: tuple[int, int] | None):
        popups = []
        if action.action_type == "attack" and target_pos is not None:
            dealt = outcome.get("damage_dealt", 0)
            recv = outcome.get("damage_received", 0)
            if outcome.get("target_defeated"):
                popups.append((target_pos, f"-{dealt} KO!", COLORS["red"]))
            elif dealt > 0:
                popups.append((target_pos, f"-{dealt}", COLORS["red"]))
            else:
                popups.append((target_pos, "MISS/0", COLORS["muted"]))
            if recv > 0:
                popups.append((dest, f"-{recv}", COLORS["amber"]))
        elif action.action_type == "heal_staff" and target_pos is not None:
            popups.append((target_pos, f"+{outcome.get('healed', 0)}", COLORS["green"]))
        elif action.action_type == "heal_item":
            popups.append((dest, f"+{outcome.get('healed', 0)}", COLORS["green"]))
        return popups

    # Mouse & keyboard input
    def _event_to_cell(self, event) -> tuple[int, int] | None:
        c = (event.x - self.AXIS_MARGIN) // self.tile_size
        r = (event.y - self.AXIS_MARGIN) // self.tile_size
        if 0 <= r < self.grid_size and 0 <= c < self.grid_size:
            return (r, c)
        return None

    def _unit_at(self, pos: tuple[int, int]):
        for members in self.units.values():
            for u in members:
                if u.alive and tuple(u.position) == pos:
                    return u
        return None

    def _on_canvas_motion(self, event):
        pos = self._event_to_cell(event)
        if pos != self.hovered_pos:
            self.hovered_pos = pos
            self._refresh_hover_info()
            if self.phase_state == "player_select_move":
                self._draw_board()

    def _on_canvas_leave(self, _event):
        self.hovered_pos = None
        self._refresh_hover_info()
        if self.phase_state == "player_select_move":
            self._draw_board()

    def _on_canvas_right_click(self, _event):
        if self.phase_state == "player_choose_action":
            if self.pending_attack_target is not None or self.pending_heal_target is not None:
                self.pending_attack_target = None
                self.pending_heal_target = None
                self.refresh_all()
            else:
                self._cancel_player_move()
        elif self.phase_state == "player_select_move":
            self.active_unit = None
            self.move_origin = None
            self.move_path = []
            self.phase_state = "player_select_unit"
            self.status_hint = "Selezione annullata. Scegli un'unità da muovere."
            self.refresh_all()

    def _on_canvas_click(self, event):
        pos = self._event_to_cell(event)
        if pos is None:
            return

        if self.phase_state == "enemy_wait_step":
            self._advance_enemy_step()
            return

        if self.phase_state == "player_select_unit":
            clicked = self._unit_at(pos)
            if clicked is not None and clicked.team == self.player_team and not clicked.acted:
                self._select_player_unit(clicked)
            elif clicked is not None and clicked.team == self.player_team and clicked.acted:
                self.status_hint = f"{unit_label(clicked)} ha già agito in questo turno."
                self.refresh_all()
            else:
                self.status_hint = "Clicca su una delle tue unità disponibili (non ancora mossa)."
                self.refresh_all()
            return

        if self.phase_state == "player_select_move":
            unit = self.active_unit
            if unit is None:
                return
            clicked = self._unit_at(pos)
            if (
                clicked is not None
                and clicked is not unit
                and clicked.team == self.player_team
                and not clicked.acted
            ):
                self._select_player_unit(clicked)
                return

            if pos in unit.walkable:
                self._begin_player_move(pos)
            else:
                self.status_hint = "Casella fuori portata. Clicca una casella evidenziata in azzurro (o tasto destro per cambiare unità)."
                self.refresh_all()
            return

        if self.phase_state == "player_choose_action":
            unit = self.active_unit
            if unit is None:
                return
            dest = tuple(unit.position)
            clicked = self._unit_at(pos)

            if clicked is not None and clicked.team == self.opponent_team:
                if clicked in self._attackable_enemies_from(unit, dest):
                    self.pending_heal_target = None
                    self.pending_attack_target = clicked
                    self.status_hint = (
                        f"Prospetto vs {unit_label(clicked)} pronto a destra: clicca 'Conferma Attacco' per combattere."
                    )
                    self.refresh_all()
                else:
                    self.status_hint = f"{unit_label(clicked)} non è a portata da {dest}."
                    self.refresh_all()
                return

            if clicked is not None and clicked.team == self.player_team and clicked is not unit:
                if clicked in self._healable_allies_from(unit, dest):
                    self.pending_attack_target = None
                    self.pending_heal_target = clicked
                    self.status_hint = f"Prospetto cura per {unit_label(clicked)} pronto a destra."
                    self.refresh_all()
                    return

            if pos == dest:
                self._commit_player_action("wait")
            elif self.move_origin is not None and pos == self.move_origin:
                self._cancel_player_move()
            else:
                self.status_hint = "Scegli un'azione dal pannello a destra (o tasto destro per annullare lo spostamento)."
                self.refresh_all()

    def _shortcut_cancel(self, _event=None):
        self._on_canvas_right_click(None)

    def _shortcut_wait(self, _event=None):
        if isinstance(self.root.focus_get(), (tk.Entry, tk.Spinbox)):
            return
        if self.phase_state == "player_select_move" and self.active_unit is not None:
            self._begin_player_move(tuple(self.active_unit.position))
        elif self.phase_state == "player_choose_action":
            self._commit_player_action("wait")

    def _shortcut_confirm(self, _event=None):
        if isinstance(self.root.focus_get(), (tk.Entry, tk.Spinbox)):
            return
        if self.phase_state == "player_choose_action":
            if self.pending_attack_target is not None:
                self._commit_player_action("attack", target=self.pending_attack_target)
            elif self.pending_heal_target is not None:
                self._commit_player_action("heal_staff", target=self.pending_heal_target)
            else:
                self._commit_player_action("wait")
        elif self.phase_state == "enemy_wait_step":
            self._advance_enemy_step()

    def _shortcut_next_enemy(self, _event=None):
        if isinstance(self.root.focus_get(), (tk.Entry, tk.Spinbox)):
            return
        if self.phase_state == "enemy_wait_step":
            self._advance_enemy_step()

    # Board & panel rendering
    def refresh_all(self):
        self._refresh_banner()
        self._draw_board()
        self._refresh_unit_bar()
        self._refresh_actor_info()
        self._refresh_hover_info()
        self._refresh_actions_panel()
        self._refresh_roster()
        self.hint_label.config(text=self.status_hint)

    def _refresh_banner(self):
        if self.phase_state == "battle_over":
            if self.winner == self.player_team:
                txt = f"VITTORIA ({team_label_it(self.winner)}) al Turno {self.turn_number}"
                fg = COLORS["gold"]
            elif self.winner == self.opponent_team:
                txt = f"SCONFITTA — {self.active_opponent} ({team_label_it(self.winner)}) al Turno {self.turn_number}"
                fg = COLORS["red"]
            else:
                txt = f"PAREGGIO al Turno {self.turn_number}"
                fg = COLORS["amber"]
            self.banner_label.config(text=txt, fg=fg)
            return

        if self.phase_state in ("enemy_phase", "enemy_wait_step"):
            who = unit_label(self.active_unit) if self.active_unit else "..."
            self.banner_label.config(
                text=f"Mappa {self.current_map_id} | Turno {self.turn_number}/{self.max_turns} | Fase {self.active_opponent} ({who})",
                fg=COLORS["enemy_light"] if self.opponent_team == "enemy" else COLORS["ally_light"],
            )
            return

        ready_count = len([u for u in alive_units_for_team(self.units, self.player_team) if not u.acted])
        self.banner_label.config(
            text=f"Mappa {self.current_map_id} | Turno {self.turn_number}/{self.max_turns} | Tuo Turno ({ready_count} pronte)",
            fg=COLORS["ally_light"] if self.player_team == "ally" else COLORS["enemy_light"],
        )

    def _refresh_unit_bar(self):
        for child in self.unit_bar.winfo_children():
            child.destroy()

        tk.Label(
            self.unit_bar, text="Ordine unità:", bg=COLORS["panel"],
            fg=COLORS["muted"], font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        can_pick = self.phase_state in ("player_select_unit", "player_select_move")
        for u in self.units.get(self.player_team, []):
            short = JOB_SHORT.get(u.job_ID, u.job_ID[:3])
            if not u.alive:
                tk.Label(
                    self.unit_bar, text=f"#{u.id} {short} KO",
                    bg=COLORS["panel_alt"], fg=COLORS["muted"],
                    font=("Consolas", 8), padx=6, pady=2,
                ).pack(side=tk.LEFT, padx=3)
                continue

            is_active = self.active_unit is u
            if u.acted:
                bg = "#1e293b"
                fg = COLORS["muted"]
                state = tk.DISABLED
                label = f"✓ #{u.id} {short}"
            elif is_active:
                bg = COLORS["amber"]
                fg = "#0f172a"
                state = tk.NORMAL if can_pick else tk.DISABLED
                label = f"▶ #{u.id} {short}"
            else:
                bg = COLORS["btn_primary"]
                fg = COLORS["text"]
                state = tk.NORMAL if can_pick else tk.DISABLED
                label = f"#{u.id} {short} ({u.hp}HP)"

            tk.Button(
                self.unit_bar, text=label, state=state,
                command=lambda unit=u: self._select_player_unit(unit),
                bg=bg, fg=fg, disabledforeground=COLORS["muted"],
                activebackground=COLORS["btn_hover"], activeforeground=COLORS["text"],
                relief=tk.FLAT, padx=7, pady=2, font=("Consolas", 8, "bold"),
                cursor="hand2" if state == tk.NORMAL else "arrow",
            ).pack(side=tk.LEFT, padx=3)

    def _draw_board(self):
        self.canvas.delete("all")
        if self.grid is None:
            return

        margin = self.AXIS_MARGIN
        ts = self.tile_size
        n = self.grid_size

        for idx in range(n):
            cx = margin + idx * ts + ts // 2
            cy = margin + idx * ts + ts // 2
            self.canvas.create_text(cx, margin // 2, text=str(idx), fill=COLORS["muted"], font=("Consolas", 9, "bold"))
            self.canvas.create_text(margin // 2, cy, text=str(idx), fill=COLORS["muted"], font=("Consolas", 9, "bold"))

        walkable = set()
        if self.phase_state == "player_select_move" and self.active_unit is not None:
            walkable = set(self.active_unit.walkable)

        attackable_ids = set()
        healable_ids = set()
        if self.phase_state == "player_choose_action" and self.active_unit is not None:
            dest = tuple(self.active_unit.position)
            attackable_ids = {u.id for u in self._attackable_enemies_from(self.active_unit, dest)}
            healable_ids = {u.id for u in self._healable_allies_from(self.active_unit, dest)}

        # Terrain tiles and movement highlights (preserving base terrain color)
        for r in range(n):
            for c in range(n):
                x0 = margin + c * ts
                y0 = margin + r * ts
                x1 = x0 + ts
                y1 = y0 + ts
                tile = self.grid[r][c]
                tkey = terrain_key(tile)
                fill = TERRAIN_COLORS.get(tkey, TERRAIN_COLORS["None"])
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="#0f172a", width=1)

                if tkey == "Cliff":
                    self.canvas.create_line(x0 + 6, y0 + 6, x1 - 6, y1 - 6, fill="#3f3f46", width=2)
                    self.canvas.create_line(x1 - 6, y0 + 6, x0 + 6, y1 - 6, fill="#3f3f46", width=2)
                elif tkey == "River":
                    mid_y = (y0 + y1) // 2
                    self.canvas.create_line(x0 + 8, mid_y - 6, x1 - 8, mid_y - 6, fill="#38bdf8", width=1, dash=(3, 3))
                    self.canvas.create_line(x0 + 10, mid_y + 8, x1 - 10, mid_y + 8, fill="#38bdf8", width=1, dash=(3, 3))
                elif tkey == "Fort":
                    self.canvas.create_rectangle(x0 + 5, y0 + 5, x1 - 5, y1 - 5, outline="#cbd5e1", width=1, dash=(3, 2))

                badge = TERRAIN_BADGES.get(tkey, "")
                if badge:
                    self.canvas.create_text(
                        x0 + 9, y0 + 9, text=badge,
                        fill="#e2e8f0" if tkey != "Cliff" else "#71717a",
                        font=("Consolas", 8, "bold"),
                    )

                if (r, c) in walkable:
                    self.canvas.create_rectangle(
                        x0 + 3, y0 + 3, x1 - 3, y1 - 3,
                        fill="", outline="#7dd3fc", width=2,
                    )
                    self.canvas.create_oval(
                        x0 + ts // 2 - 4, y0 + ts // 2 - 4,
                        x0 + ts // 2 + 4, y0 + ts // 2 + 4,
                        fill="#bae6fd", outline="#0284c7", width=1,
                    )

        # Hover path preview or last completed move path
        preview_path: list[tuple[int, int]] = []
        if (
            self.phase_state == "player_select_move"
            and self.active_unit is not None
            and self.hovered_pos in walkable
        ):
            preview_path = find_movement_path(self.active_unit, self.hovered_pos, self.grid, self.units)
        elif len(self.move_path) > 1 and self.phase_state in ("player_choose_action", "animating", "enemy_phase", "enemy_wait_step"):
            preview_path = self.move_path

        if len(preview_path) > 1:
            sr, sc = preview_path[0]
            sx0, sy0 = margin + sc * ts + 6, margin + sr * ts + 6
            self.canvas.create_oval(
                sx0, sy0, sx0 + ts - 12, sy0 + ts - 12,
                outline=COLORS["cyan"], width=2, dash=(4, 2),
            )
            pts = []
            for pr, pc in preview_path:
                pts.extend([margin + pc * ts + ts // 2, margin + pr * ts + ts // 2])
            self.canvas.create_line(
                *pts, fill=COLORS["cyan"], width=4, arrow=tk.LAST, arrowshape=(10, 12, 5),
            )

        for team, members in self.units.items():
            for u in members:
                if not u.alive:
                    continue
                if self._anim_unit_pos is not None and self._anim_unit_pos[0] == u.id:
                    r, c = self._anim_unit_pos[1]
                else:
                    r, c = u.position

                x0 = margin + c * ts
                y0 = margin + r * ts
                x1 = x0 + ts
                y1 = y0 + ts

                is_active = self.active_unit is u and self.phase_state != "battle_over"
                is_ready_player = (
                    self.phase_state == "player_select_unit"
                    and u.team == self.player_team
                    and not u.acted
                )
                is_ally = team == "ally"
                unit_bg = COLORS["ally_fill"] if is_ally else COLORS["enemy_fill"]
                if u.acted and not is_active:
                    unit_bg = "#1e4b66" if is_ally else "#6b2121"

                if (
                    (self.pending_attack_target is not None and u.id == self.pending_attack_target.id)
                    or (self.pending_heal_target is not None and u.id == self.pending_heal_target.id)
                ):
                    self.canvas.create_rectangle(x0 + 2, y0 + 2, x1 - 2, y1 - 2, outline=COLORS["gold"], width=3)
                elif u.id in attackable_ids:
                    self.canvas.create_rectangle(x0 + 2, y0 + 2, x1 - 2, y1 - 2, outline=COLORS["red"], width=3)
                elif u.id in healable_ids:
                    self.canvas.create_rectangle(x0 + 2, y0 + 2, x1 - 2, y1 - 2, outline=COLORS["green"], width=3)
                elif is_ready_player:
                    self.canvas.create_rectangle(x0 + 2, y0 + 2, x1 - 2, y1 - 2, outline=COLORS["cyan"], width=2, dash=(3, 2))

                if is_active:
                    self.canvas.create_rectangle(x0 + 1, y0 + 1, x1 - 1, y1 - 1, outline=COLORS["gold"], width=3)

                pad = max(6, ts // 8)
                self.canvas.create_oval(
                    x0 + pad, y0 + 5, x1 - pad, y1 - 15,
                    fill=unit_bg,
                    outline=COLORS["gold"] if is_active else "#e2e8f0",
                    width=2 if is_active else 1,
                )

                short = JOB_SHORT.get(u.job_ID, u.job_ID[:3].upper())
                self.canvas.create_text(
                    x0 + ts // 2, y0 + max(14, ts // 3),
                    text=short, fill=COLORS["text"], font=("Consolas", 9 if ts < 55 else 10, "bold"),
                )
                self.canvas.create_text(
                    x0 + ts // 2, y0 + max(25, ts // 2 + 2),
                    text=f"#{u.id}", fill="#e2e8f0", font=("Consolas", 7 if ts < 55 else 8),
                )

                if getattr(u, "heal_uses", 0) > 0:
                    self.canvas.create_oval(
                        x1 - 12, y0 + 5, x1 - 4, y0 + 13,
                        fill=COLORS["green"], outline="#052e16", width=1,
                    )

                max_hp = u.job.base_stats.max_hp
                ratio = max(0.0, min(1.0, u.hp / max_hp))
                bar_x0, bar_y0 = x0 + 6, y1 - 12
                bar_x1, bar_y1 = x1 - 6, y1 - 6
                self.canvas.create_rectangle(bar_x0, bar_y0, bar_x1, bar_y1, fill="#0f172a", outline="#475569")
                hp_color = COLORS["green"] if ratio > 0.5 else (COLORS["amber"] if ratio > 0.25 else COLORS["red"])
                fill_x1 = bar_x0 + int((bar_x1 - bar_x0) * ratio)
                if fill_x1 > bar_x0:
                    self.canvas.create_rectangle(bar_x0, bar_y0, fill_x1, bar_y1, fill=hp_color, outline="")
                self.canvas.create_text(
                    x0 + ts // 2, y1 - 9,
                    text=f"{u.hp}/{max_hp}", fill="#ffffff", font=("Consolas", 7, "bold"),
                )

        for (pr, pc), txt, color in self._popups:
            px = margin + pc * ts + ts // 2
            py = margin + pr * ts + 14
            self.canvas.create_rectangle(px - 24, py - 9, px + 24, py + 9, fill="#0f172a", outline=color, width=2)
            self.canvas.create_text(px, py, text=txt, fill=color, font=("Consolas", 9, "bold"))

    def _refresh_actor_info(self):
        if self.phase_state == "battle_over":
            self.actor_title.config(text="Battaglia Terminata", fg=COLORS["gold"])
            self.actor_stats_label.config(text="Premi 'Nuova Partita' per avviare un nuovo scontro.")
            return

        u = self.active_unit
        if u is None:
            self.actor_title.config(text="Seleziona un'unità", fg=COLORS["cyan"])
            self.actor_stats_label.config(
                text="Clicca una tua unità sulla mappa (o nella barra sotto la griglia)\nper vedere le caselle raggiungibili e muoverla."
            )
            return

        bs = u.job.base_stats
        fs = u.job.fight_stats
        r, c = u.position
        tkey = terrain_key(self.grid[r][c])
        tstats = self.grid[r][c].terrain
        weapon_it = WEAPON_LABELS_IT.get(u.job.weapon, u.job.weapon)
        if u.team == self.player_team:
            side = "TU"
        elif self.active_opponent != "Baseline":
            side = f"{self.active_opponent}:{getattr(u, 'profile', 'default')}"
        else:
            side = "Baseline"

        self.actor_title.config(
            text=f"[{side}] {unit_label(u)} ({weapon_it}) — Pos {u.position}",
            fg=COLORS["gold"] if u.team == self.player_team else COLORS["enemy_light"],
        )
        self.actor_stats_label.config(
            text=(
                f"HP: {u.hp}/{bs.max_hp}   Atk: {fs.atk}   Hit: {fs.hit}%   Crit: {fs.crit}%\n"
                f"Def: {bs.defense}   Res: {bs.res}   Spd: {bs.spd}   Avo: {fs.avo}   Mov: {bs.mov}   Rng: {u.act_range[0]}-{u.act_range[1]}\n"
                f"Unguenti: {u.heal_uses}   Terreno: {TERRAIN_LABELS_IT.get(tkey, tkey)} (Def+{tstats.defense}, Avo+{tstats.avo})"
            )
        )

    def _refresh_hover_info(self):
        if self.grid is None or self.hovered_pos is None:
            self.hover_label.config(text="Passa il mouse su una casella o unità per ispezionarla.")
            return

        r, c = self.hovered_pos
        tile = self.grid[r][c]
        tkey = terrain_key(tile)
        t_info = f"Casella ({r}, {c}) — {TERRAIN_LABELS_IT.get(tkey, tkey)} | {format_terrain_modifiers(tkey)}"
        u = self._unit_at((r, c))
        if u is None:
            self.hover_label.config(text=t_info)
            return

        bs = u.job.base_stats
        fs = u.job.fight_stats
        if u.team == self.player_team:
            side = "Tu"
        elif self.active_opponent != "Baseline":
            side = f"{self.active_opponent}:{getattr(u, 'profile', 'default')}"
        else:
            side = "Baseline"
        weapon_it = WEAPON_LABELS_IT.get(u.job.weapon, u.job.weapon)
        u_info = (
            f"\n[{side}] {unit_label(u)} ({weapon_it}) — HP {u.hp}/{bs.max_hp} | "
            f"Atk {fs.atk} Hit {fs.hit}% Def {bs.defense} Res {bs.res} Spd {bs.spd} Mov {bs.mov} Rng {u.act_range[0]}-{u.act_range[1]}"
        )
        self.hover_label.config(text=t_info + u_info)

    def _refresh_actions_panel(self):
        for child in self.prospect_frame.winfo_children():
            child.destroy()
        for child in self.actions_container.winfo_children():
            child.destroy()

        if self.phase_state == "battle_over":
            self.action_header.config(text="Partita Terminata")
            tk.Label(
                self.prospect_frame, text="Premi 'Nuova Partita' in alto per iniziare una nuova battaglia.",
                bg=COLORS["panel_alt"], fg=COLORS["muted"], font=("Segoe UI", 9),
            ).pack(anchor="w")
            return

        if self.phase_state == "enemy_wait_step":
            self.action_header.config(text=f"Turno {self.active_opponent} (Passo-Passo)")
            tk.Label(
                self.prospect_frame,
                text="Azione nemica completata. Premi il pulsante qui sotto (o Spazio/Invio) per proseguire.",
                bg=COLORS["panel_alt"], fg=COLORS["text"], font=("Segoe UI", 9), wraplength=390, justify=tk.LEFT,
            ).pack(anchor="w")
            tk.Button(
                self.actions_container, text="Prossima Azione Nemica >>  [Spazio]",
                command=self._advance_enemy_step,
                bg=COLORS["btn_primary"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
                activeforeground=COLORS["text"], relief=tk.FLAT, padx=10, pady=6,
                font=("Segoe UI", 9, "bold"), cursor="hand2",
            ).pack(fill=tk.X, pady=2)
            return

        if self.phase_state in ("enemy_phase", "animating"):
            self.action_header.config(text="Esecuzione in corso...")
            tk.Label(
                self.prospect_frame, text="Attendi il completamento dello spostamento / azione.",
                bg=COLORS["panel_alt"], fg=COLORS["muted"], font=("Segoe UI", 9),
            ).pack(anchor="w")
            return

        if self.phase_state == "player_select_unit":
            self.action_header.config(text="Fase 1: Scegli Unità")
            tk.Label(
                self.prospect_frame,
                text="Seleziona una tua unità sulla griglia o nella barra 'Ordine unità' sotto la mappa.",
                bg=COLORS["panel_alt"], fg=COLORS["text"], font=("Segoe UI", 9), wraplength=390, justify=tk.LEFT,
            ).pack(anchor="w")
            return

        if self.phase_state == "player_select_move":
            u = self.active_unit
            self.action_header.config(text=f"Fase 2: Sposta {unit_label(u)}")
            tk.Label(
                self.prospect_frame,
                text=(
                    f"Clicca una casella evidenziata per spostare {unit_label(u)} "
                    f"(oppure clicca sulla sua casella {u.position} per agire sul posto)."
                ),
                bg=COLORS["panel_alt"], fg=COLORS["text"], font=("Segoe UI", 9), wraplength=390, justify=tk.LEFT,
            ).pack(anchor="w")
            tk.Button(
                self.actions_container, text=f"Agisci sul posto {u.position}  [W]",
                command=lambda: self._begin_player_move(tuple(u.position)),
                bg=COLORS["btn_primary"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
                activeforeground=COLORS["text"], relief=tk.FLAT, anchor="w", padx=10, pady=5,
                font=("Segoe UI", 9, "bold"), cursor="hand2",
            ).pack(fill=tk.X, pady=2)
            tk.Button(
                self.actions_container, text="Cambia Unità  [Esc / Click Destro]",
                command=lambda: self._on_canvas_right_click(None),
                bg=COLORS["btn"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
                activeforeground=COLORS["text"], relief=tk.FLAT, anchor="w", padx=10, pady=5,
                font=("Segoe UI", 9), cursor="hand2",
            ).pack(fill=tk.X, pady=2)
            return

        unit = self.active_unit
        dest = tuple(unit.position)
        self.action_header.config(text=f"Fase 3: Scegli Azione in {dest}")

        if self.pending_attack_target is not None:
            self._render_combat_prospect(unit, self.pending_attack_target, dest)
            return

        if self.pending_heal_target is not None:
            self._render_heal_prospect(unit, self.pending_heal_target)
            return

        tk.Label(
            self.prospect_frame,
            text=f"{unit_label(unit)} è arrivata in {dest}. Scegli quale azione eseguire:",
            bg=COLORS["panel_alt"], fg=COLORS["text"], font=("Segoe UI", 9), wraplength=390, justify=tk.LEFT,
        ).pack(anchor="w")

        attack_targets = self._attackable_enemies_from(unit, dest)
        for enemy in attack_targets:
            fc = compute_combat_forecast(unit, enemy, dest, self.grid)
            ctr = f"Ctr {fc['def_dmg']}x{fc['def_strikes']} ({fc['def_hit']}%)" if fc["counter"] else "No Ctr"
            btn_txt = (
                f"Prospetto Attacco vs {unit_label(enemy)} — "
                f"Dmg {fc['att_dmg']}x{fc['att_strikes']} ({fc['att_hit']}%) | {ctr}"
            )
            tk.Button(
                self.actions_container, text=btn_txt,
                command=lambda e=enemy: self._open_attack_prospect(e),
                bg=COLORS["btn_danger"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
                activeforeground=COLORS["text"], relief=tk.FLAT, anchor="w", padx=10, pady=5,
                font=("Segoe UI", 9, "bold"), cursor="hand2",
            ).pack(fill=tk.X, pady=2)

        heal_targets = self._healable_allies_from(unit, dest)
        for ally in heal_targets:
            gain = min(heal_amount(unit), ally.job.base_stats.max_hp - ally.hp)
            tk.Button(
                self.actions_container,
                text=f"Cura {unit_label(ally)} con Staffa (+{gain} HP)",
                command=lambda a=ally: self._open_heal_prospect(a),
                bg=COLORS["btn_heal"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
                activeforeground=COLORS["text"], relief=tk.FLAT, anchor="w", padx=10, pady=5,
                font=("Segoe UI", 9, "bold"), cursor="hand2",
            ).pack(fill=tk.X, pady=2)

        if unit.heal_uses > 0 and unit.hp < unit.job.base_stats.max_hp:
            gain = min(OBJECT_HEAL, unit.job.base_stats.max_hp - unit.hp)
            tk.Button(
                self.actions_container,
                text=f"Usa Unguento (+{gain} HP -> {unit.hp + gain}/{unit.job.base_stats.max_hp})",
                command=lambda: self._commit_player_action("heal_item"),
                bg=COLORS["btn_heal"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
                activeforeground=COLORS["text"], relief=tk.FLAT, anchor="w", padx=10, pady=5,
                font=("Segoe UI", 9, "bold"), cursor="hand2",
            ).pack(fill=tk.X, pady=2)

        tk.Button(
            self.actions_container, text=f"Attendi in {dest}  [W / Invio]",
            command=lambda: self._commit_player_action("wait"),
            bg=COLORS["btn_primary"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
            activeforeground=COLORS["text"], relief=tk.FLAT, anchor="w", padx=10, pady=5,
            font=("Segoe UI", 9, "bold"), cursor="hand2",
        ).pack(fill=tk.X, pady=2)

        tk.Button(
            self.actions_container, text="Annulla Spostamento (Torna Indietro)  [Esc]",
            command=self._cancel_player_move,
            bg=COLORS["btn"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
            activeforeground=COLORS["text"], relief=tk.FLAT, anchor="w", padx=10, pady=5,
            font=("Segoe UI", 9), cursor="hand2",
        ).pack(fill=tk.X, pady=2)

    def _open_attack_prospect(self, enemy):
        self.pending_heal_target = None
        self.pending_attack_target = enemy
        self.status_hint = f"Controlla il prospetto contro {unit_label(enemy)} prima di confermare."
        self.refresh_all()

    def _open_heal_prospect(self, ally):
        self.pending_attack_target = None
        self.pending_heal_target = ally
        self.status_hint = f"Conferma la cura su {unit_label(ally)}."
        self.refresh_all()

    def _render_combat_prospect(self, attacker, defender, dest: tuple[int, int]):
        fc = compute_combat_forecast(attacker, defender, dest, self.grid)

        if fc["triangle_atk"] > 0:
            tri_txt, tri_col = "Triangolo Armi: VANTAGGIO (+1 Atk, +10% Hit)", COLORS["green"]
        elif fc["triangle_atk"] < 0:
            tri_txt, tri_col = "Triangolo Armi: SVANTAGGIO (-1 Atk, -10% Hit)", COLORS["red"]
        else:
            tri_txt, tri_col = "Triangolo Armi: Neutro", COLORS["muted"]

        tk.Label(
            self.prospect_frame, text="PROSPETTO COMBATTIMENTO",
            bg=COLORS["panel_alt"], fg=COLORS["gold"], font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            self.prospect_frame, text=tri_txt,
            bg=COLORS["panel_alt"], fg=tri_col, font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        cols = tk.Frame(self.prospect_frame, bg=COLORS["panel_alt"])
        cols.pack(fill=tk.X)

        att_max = attacker.job.base_stats.max_hp
        def_max = defender.job.base_stats.max_hp
        att_weapon = WEAPON_LABELS_IT.get(attacker.job.weapon, attacker.job.weapon)
        def_weapon = WEAPON_LABELS_IT.get(defender.job.weapon, defender.job.weapon)

        att_ko = " (KO!)" if fc["est_att_hp"] == 0 else ""
        def_ko = " (KO!)" if fc["est_def_hp"] == 0 else ""

        left_box = tk.Frame(cols, bg=COLORS["panel"], padx=8, pady=6, highlightthickness=1, highlightbackground=COLORS["ally_light"])
        left_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
        tk.Label(
            left_box, text=f"TU: {unit_label(attacker)} ({att_weapon})",
            bg=COLORS["panel"], fg=COLORS["ally_light"], font=("Segoe UI", 8, "bold"), anchor="w",
        ).pack(fill=tk.X)
        tk.Label(
            left_box,
            text=(
                f"HP   : {attacker.hp}/{att_max} -> ~{fc['est_att_hp']}{att_ko}\n"
                f"Danno: {fc['att_dmg']} x{fc['att_strikes']}\n"
                f"Hit  : {fc['att_hit']}%\n"
                f"Crit : {fc['att_crit']}%\n"
                f"Su   : {TERRAIN_LABELS_IT.get(fc['att_terrain'], fc['att_terrain'])} "
                f"(+{fc['att_tstats'].defense} Def, +{fc['att_tstats'].avo} Avo)"
            ),
            bg=COLORS["panel"], fg=COLORS["text"], font=("Consolas", 8), justify=tk.LEFT, anchor="w",
        ).pack(fill=tk.X)

        right_box = tk.Frame(cols, bg=COLORS["panel"], padx=8, pady=6, highlightthickness=1, highlightbackground=COLORS["enemy_light"])
        right_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0))
        tk.Label(
            right_box, text=f"NEMICO: {unit_label(defender)} ({def_weapon})",
            bg=COLORS["panel"], fg=COLORS["enemy_light"], font=("Segoe UI", 8, "bold"), anchor="w",
        ).pack(fill=tk.X)
        ctr_line = (
            f"Danno: {fc['def_dmg']} x{fc['def_strikes']}\n"
            f"Hit  : {fc['def_hit']}%\n"
            f"Crit : {fc['def_crit']}%"
            if fc["counter"]
            else "Contrattacco: NO\n(fuori portata)\n-"
        )
        tk.Label(
            right_box,
            text=(
                f"HP   : {defender.hp}/{def_max} -> ~{fc['est_def_hp']}{def_ko}\n"
                f"{ctr_line}\n"
                f"Su   : {TERRAIN_LABELS_IT.get(fc['def_terrain'], fc['def_terrain'])} "
                f"(+{fc['def_tstats'].defense} Def, +{fc['def_tstats'].avo} Avo)"
            ),
            bg=COLORS["panel"], fg=COLORS["text"], font=("Consolas", 8), justify=tk.LEFT, anchor="w",
        ).pack(fill=tk.X)

        tk.Button(
            self.actions_container,
            text=f"Conferma Attacco su {unit_label(defender)}  [Invio]",
            command=lambda: self._commit_player_action("attack", target=defender),
            bg=COLORS["btn_danger"], fg=COLORS["text"], activebackground="#991b1b",
            activeforeground=COLORS["text"], relief=tk.FLAT, padx=10, pady=6,
            font=("Segoe UI", 9, "bold"), cursor="hand2",
        ).pack(fill=tk.X, pady=2)

        tk.Button(
            self.actions_container,
            text="Indietro (Scegli altra azione)  [Esc]",
            command=self._close_prospect,
            bg=COLORS["btn"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
            activeforeground=COLORS["text"], relief=tk.FLAT, padx=10, pady=5,
            font=("Segoe UI", 9), cursor="hand2",
        ).pack(fill=tk.X, pady=2)

    def _render_heal_prospect(self, healer, ally):
        amount = heal_amount(healer)
        max_hp = ally.job.base_stats.max_hp
        new_hp = min(max_hp, ally.hp + amount)
        gain = new_hp - ally.hp

        tk.Label(
            self.prospect_frame, text="PROSPETTO CURA CON STAFFA",
            bg=COLORS["panel_alt"], fg=COLORS["green"], font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            self.prospect_frame,
            text=(
                f"Curatore : {unit_label(healer)} (Staffa: +{amount} HP)\n"
                f"Bersaglio: {unit_label(ally)}\n"
                f"HP       : {ally.hp}/{max_hp} -> {new_hp}/{max_hp} (+{gain} HP)"
            ),
            bg=COLORS["panel_alt"], fg=COLORS["text"], font=("Consolas", 9), justify=tk.LEFT,
        ).pack(anchor="w", pady=(4, 0))

        tk.Button(
            self.actions_container,
            text=f"Conferma Cura su {unit_label(ally)}  [Invio]",
            command=lambda: self._commit_player_action("heal_staff", target=ally),
            bg=COLORS["btn_heal"], fg=COLORS["text"], activebackground="#166534",
            activeforeground=COLORS["text"], relief=tk.FLAT, padx=10, pady=6,
            font=("Segoe UI", 9, "bold"), cursor="hand2",
        ).pack(fill=tk.X, pady=2)

        tk.Button(
            self.actions_container,
            text="Indietro (Scegli altra azione)  [Esc]",
            command=self._close_prospect,
            bg=COLORS["btn"], fg=COLORS["text"], activebackground=COLORS["btn_hover"],
            activeforeground=COLORS["text"], relief=tk.FLAT, padx=10, pady=5,
            font=("Segoe UI", 9), cursor="hand2",
        ).pack(fill=tk.X, pady=2)

    def _close_prospect(self):
        self.pending_attack_target = None
        self.pending_heal_target = None
        self.refresh_all()

    def _refresh_roster(self):
        lines = []
        opp_tag = self._opponent_tag()
        for team in ("ally", "enemy"):
            role = "TU" if team == self.player_team else opp_tag
            parts = []
            for u in self.units.get(team, []):
                short = JOB_SHORT.get(u.job_ID, u.job_ID[:3])
                if u.alive:
                    flag = "✓" if u.acted else "•"
                    parts.append(f"{flag}#{u.id} {short} {u.hp}/{u.job.base_stats.max_hp}")
                else:
                    parts.append(f"✕#{u.id} {short} KO")
            lines.append(f"{team_label_it(team):7s} [{role:4s}]: " + "  |  ".join(parts))
        self.roster_label.config(text="\n".join(lines))

    def _clear_log(self):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _append_log(self, msg: str, tag: str = "system"):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n", tag)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    @staticmethod
    def _format_action_message(prefix: str, action: Action, outcome: dict, target_id, target_job) -> str:
        from_pos = outcome.get("from")
        to_pos = outcome.get("to")
        atype = action.action_type
        move_str = f"{from_pos}->{to_pos}" if from_pos != to_pos else f"{to_pos}"
        if atype == "attack" and target_id is not None:
            dealt = outcome.get("damage_dealt", 0)
            recv = outcome.get("damage_received", 0)
            notes = []
            if outcome.get("target_defeated"):
                notes.append("KO bersaglio!")
            if outcome.get("actor_defeated"):
                notes.append("KO attaccante!")
            suffix = (" [" + ", ".join(notes) + "]") if notes else ""
            return (
                f"{prefix} ({move_str}) attacca #{target_id} {target_job}: "
                f"{dealt} dmg inflitti, {recv} dmg subiti.{suffix}"
            )
        if atype == "heal_staff" and target_id is not None:
            return (
                f"{prefix} ({move_str}) cura #{target_id} {target_job} "
                f"con Staffa (+{outcome.get('healed', 0)} HP)."
            )
        if atype == "heal_item":
            return (
                f"{prefix} ({move_str}) usa Unguento "
                f"(+{outcome.get('healed', 0)} HP)."
            )
        if from_pos != to_pos:
            return f"{prefix} si sposta {from_pos} -> {to_pos} e attende."
        return f"{prefix} attende in {to_pos}."


def main():
    root = tk.Tk()
    FireEmblemPlayGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
