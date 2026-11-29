# Tactical Enemy Agents

Multi-style Deep Reinforcement Learning agents (**Maskable PPO** vs. **Dueling Double DQN**) conditioned via **Feature-wise Linear Modulation (FiLM)** in a turn-based **Tactical RPG** simulator inspired by *Fire Emblem*.

Built as a **Context-Conditioned Markov Decision Process (CMDP)**, a single shared neural network controls heterogeneous squads in which each unit independently follows an assigned tactical profile (`default`, `tactical`, or `aggressive`) without training separate networks per playstyle.

---

## Key Features

- **Stochastic Tactical Engine (`classes/`)**:
  - 5 unit archetypes (`Barbarian`, `Knight`, `Cavalier`, `Mage`, `Priest`) with Weapon Triangle bonuses (`Sword > Axe > Spear > Sword`), ranged magic (`Tome`), staff healing (`Staff`), single-use healing items, and follow-up strikes (`SPD` gap $\ge 5$).
  - **2RN (Two Random Numbers)** triangular probability resolution for hit and critical rolls.
  - 6 terrain types (`None`, `River`, `Village`, `Forest`, `Fort`, `Cliff`) with movement costs, `DEF`/`AVO` modifiers, and start-of-turn Fort regeneration (`20%` max HP).
  - Weighted shortest-path navigation via Dijkstra and a priority-tree heuristic baseline with 3 softmax target-selection temperatures (`easy`: `T=3.0`, `medium`: `T=1.0`, `hard`: `T=0.3`).
- **Team-Relative Gymnasium Environment (`training/environment/`)**:
  - Invariant team-relative observation encoding (`506` features on `8x8` 3v3, `776` features on `10x10` 4v4).
  - Flat discrete action space (`513` actions on `8x8`, `1001` actions on `10x10`) with dynamic **Invalid Action Masking**.
  - **Potential-Based Spatial Shaping** for `tactical` units, anti-stall `approach_reward`, mixed **Fictitious Self-Play**, and **Side-Swapping Arena** mode (`ally`/`enemy` symmetry).
- **On-Policy vs. Off-Policy FiLM Conditioning (`training/`)**:
  - **Maskable PPO** (`sb3-contrib`): `ProfileConditionedPolicy` with `ProfileMlpExtractor`, zero-initialized FiLM layers on Actor and Critic branches, and input scalar masking (`profile_features.py`).
  - **Dueling Double DQN** (`PyTorch`): `TacticalQNetwork` with `LayerNorm`, multi-layer FiLM modulation, masked dueling advantage mean over legal actions only, Huber loss (`SmoothL1Loss`), gradient clipping, Polyak soft target updates, and a **3-bucket profile-stratified circular `ReplayBuffer`**.
- **Automated Training, Benchmarking & Reporting**:
  - 7-phase progressive curriculum (`1M` steps/seed on `8x8`, `2M` steps/seed on `10x10`) with cumulative map introduction and Experience Rehearsal.
  - 5 evaluation suites: per-phase & per-map vs. baseline, softmax difficulty robustness, Side-Swapping Arena with engagement/stall diagnostics, per-profile & per-class behavioral analysis, and fixed-state causal FiLM sensitivity.
  - Automated Markdown, LaTeX, PNG (300 DPI), and vector PDF report generation.
- **Interactive Tkinter GUI (`play/play_test.py`)**:
  - Play manually against the heuristic baseline or loaded PPO/DQN checkpoints (`8x8` and `10x10`) with per-unit or mixed team profiles, combat forecasts, and step-by-step path animation.

---

## Repository Structure

```text
tactical-enemy-agents/
├── classes/
│   ├── battle/
│   │   ├── Action.py               # Heuristic priority tree & action execution
│   │   ├── Attack_Evaluation.py    # Deterministic forecast & softmax target sampling
│   │   ├── Movement.py             # Dijkstra pathfinding, threat margins & approach costs
│   │   ├── Support_Evaluation.py   # Safe healing tile selection
│   │   └── Turn.py                 # Priority turn order, terrain regen & win/draw checks
│   ├── grid/
│   │   ├── Map.py                  # 8x8 (3v3) and 10x10 (4v4) map databases (3 maps each)
│   │   └── Tile.py                 # Terrain stats (AVO, DEF, HEAL, MOV cost, walkable)
│   └── units/
│       ├── Combat.py               # 2RN combat resolution, Weapon Triangle & formulas
│       ├── Job.py                  # Unit classes, weapons & random team generation
│       └── Unit.py                 # Unit state, reachable/target search & healing items
├── play/
│   ├── models/                     # Sample PPO (.zip) and DQN (.pt) checkpoints (8x8, 10x10)
│   ├── ai_opponent.py              # Adapter for Baseline/PPO/DQN inference in GUI
│   └── play_test.py                # Interactive Tkinter playable prototype
├── tests/                          # Unit tests (90 tests) + ANSI/HTML visualizers
├── training/
│   ├── DQN/                        # MaskedDQNAgent, TacticalQNetwork, ReplayBuffer & CLIs
│   ├── PPO/                        # ProfileConditionedPolicy, ProfileMlpExtractor & CLIs
│   ├── environment/                # BattleEnv, TacticalGridEnv, RewardCalculator, Arena
│   ├── profile_features.py         # Active profile extraction & input scalar masking
│   ├── run_training.py             # 7-phase curriculum orchestrator
│   ├── run_evaluation.py           # Multi-seed benchmark & sensitivity orchestrator
│   └── generate_report.py          # Markdown/LaTeX tables & Matplotlib figures
└── requirements.txt
```

---

## Environment & Behavioral Profiles

### State and Action Spaces

| Grid Size | Squad Size | Observation Dim | Action Dim | Maps |
| --- | --- | --- | --- | --- |
| `8x8` | 3 vs 3 | `506` | `513` | 3 |
| `10x10` | 4 vs 4 | `776` | `1001` | 3 |

- **Observation vector** $\in [-1, 1]^{D_{\text{obs}}}$: `7` grid channels per tile (`walkable`, normalized `mov_cost`, `defense`, `avo`, `heal`, team occupancy `+1/-1/0`, HP ratio) + `2 * U_max * 9` per-unit descriptors + `4` global context features (`active_slot`, turn progress, ally/enemy survivors).
- **Action encoding**: `0` (`wait`) and `1 + (r * N + c) * (2 + 2 * U_max) + variant` covering `move_only`, `heal_item`, `attack` (per enemy slot), and `heal_staff` (per ally slot).
- **Episode turn limit**: `30` turns (`draw` terminal reward `-12.0` for both teams).

### Reward Profiles & FiLM Context

| Parameter | `default` (`z=0.0`) | `tactical` (`z=0.5`) | `aggressive` (`z=1.0`) |
| --- | :---: | :---: | :---: |
| `dmg_dealt` | `2.0` | `1.5` | `3.2` |
| `dmg_received` | `2.0` | `2.6` | `0.7` |
| `kill` | `2.5` | `2.0` | `3.5` |
| `death` | `-2.5` | `-3.5` | `-1.5` |
| `heal` | `1.5` | `3.2` | `-0.6` |
| `step_penalty` | `-0.015` | `-0.008` | `-0.04` |
| `use_spatial_shaping` | `False` | `True` | `False` |

Terminal battle rewards are `+12.0` (win) and `-12.0` (loss or turn-limit draw). Opponent-phase combat outcomes are buffered and credited on the agent's next step using each defending unit's own profile weights.

---

## Setup

Python `3.12+` is recommended (tested with `Python 3.12` / `3.14`, `PyTorch`, `Gymnasium 1.4.0`, and `sb3-contrib 2.9.2`).

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> If you need CUDA GPU support, install the matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before or alongside `requirements.txt`.

---

## Usage

Run all commands from the `tactical-enemy-agents/` root directory.

### 1. Play Interactive Match (Tkinter GUI)

```bash
python -B play/play_test.py
```

The GUI automatically detects the included sample checkpoints in `play/models/` (`test_ppo_sz8.zip`, `test_dqn_sz8.pt`, `test_ppo_sz10.zip`, `test_dqn_sz10.pt`) or full Phase 7 checkpoints under `results/models/`.

### 2. Run Unit Tests & Visualizers

```bash
# Run full unit test suite (90 tests)
python -m unittest discover -s tests -v

# Terminal ANSI map & search inspector
python -B tests/visualize_map.py --size 8 --map 1 --seed 42

# HTML search case visualizer (generates tests/search_visualization.html)
python -B tests/visualize_search.py

# Full battle simulator + interactive HTML replay (tests/battle_visualization.html)
python -B tests/visualize_battle.py --size 8 --map 1 --seed 42 --open
```

### 3. Curriculum Training Pipeline

```bash
# Quick smoke test (~7,000 steps per seed/grid)
python -m training.run_training --sizes 8 --seeds 42 --quick

# Full 5-seed curriculum on 8x8 (1M steps/seed) and 10x10 (2M steps/seed)
python -m training.run_training --sizes 8 10 --algo both --seeds 42 123 999 2026 31415
```

Main flags for `training.run_training`:
- `--algo {ppo,dqn,both}` (default: `both`)
- `--sizes 8 10` (default: `8`)
- `--seeds ...` (default: `42 123 999 2026 31415`)
- `--device {auto,cuda,cpu}` (default: `auto`)
- `--n-envs` (default: `8`), `--batch-size` (default: `250`)
- `--approach-reward` (default: `0.10`), `--max-turns` (default: `30`)
- `--no-self-play`: disable mixed Fictitious Self-Play in Phases 5–7
- `--out-dir`: output directory (default: `results`)

### 4. Multi-Seed Evaluation & Report Generation

```bash
# Quick evaluation check
python -m training.run_evaluation --sizes 8 --seeds 42 --quick

# Full benchmark suite (20,000 episodes per seed + softmax difficulties)
python -m training.run_evaluation --sizes 8 10 --eval-episodes 20000 --include-difficulty --require-paired

# Selective re-evaluation modes
python -m training.run_evaluation --sizes 8 10 --eval-episodes 20000 --arena-only
python -m training.run_evaluation --sizes 8 10 --eval-episodes 20000 --profiles-only
python -m training.run_evaluation --sizes 8 10 --eval-episodes 20000 --difficulty-only

# Generate Markdown/LaTeX tables and PNG/PDF figures in results/tables and results/figures
python -m training.generate_report --results-dir results
```

### 5. Standalone Training & Arena Scripts

```bash
# Single-agent PPO / DQN runs
python -m training.PPO.PPO_train --size 8 --timesteps 50000 --seed 42 --output results/ppo_test
python -m training.PPO.PPO_eval --model results/ppo_test.zip --episodes 200 --seed 10000

python -m training.DQN.DQN_train --size 8 --timesteps 50000 --seed 42 --output results/dqn_test
python -m training.DQN.DQN_eval --model results/dqn_test.pt --episodes 200 --seed 10000

# Direct PPO vs. DQN Arena match with Side-Swapping
python -m training.environment.arena_eval \
  --model-a play/models/sz8/test_ppo_sz8.zip --type-a ppo \
  --model-b play/models/sz8/test_dqn_sz8.pt --type-b dqn \
  --size 8 --episodes 200 --seed 20000
```

---

## Curriculum Schedule

| Phase | Active Maps | Active Profiles | Steps (`8x8`) | Steps (`10x10`) | DQN $\epsilon_{\text{start}}$ | PPO Entropy | Self-Play |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: |
| 1 | Map 1 | `default` | 40k | 80k | 1.00 | 0.010 | 0% |
| 2 | Maps 1–2 | `default` | 60k | 120k | 0.35 | 0.010 | 0% |
| 3 | Maps 1–3 | `default` | 60k | 120k | 0.25 | 0.010 | 0% |
| 4 | All Maps | `default` | 90k | 180k | 0.20 | 0.010 | 0% |
| 5 | All Maps | `default, tactical` | 170k | 340k | 0.25 | 0.015 | 5% |
| 6 | All Maps | `default, tactical, aggressive` | 170k | 340k | 0.25 | 0.012 | 5% |
| 7 | All Maps | `default, tactical, aggressive` | 410k | 820k | 0.15 | 0.010 | 10% |
| **Total** | — | — | **1M** | **2M** | — | — | — |

---

## Experimental Highlights (5 Seeds × 20,000 Evaluation Episodes)

| Criterion | Maskable PPO (`8x8` / `10x10`) | Dueling Double DQN (`8x8` / `10x10`) |
| --- | :---: | :---: |
| **Network Parameters** | `530,952` / `796,072` | `467,973` / `663,973` |
| **Win Rate vs. Medium Baseline** | `60.3±0.6%` / `55.8±3.3%` | `54.9±1.1%` / `46.1±0.3%` |
| **Baseline Reference (vs. itself)** | `50.1%` / `48.6%` | `50.1%` / `48.6%` |
| **Direct Arena Win Rate (Side-Swapping)** | `37.9%` / `24.9%` | `32.1%` / `16.1%` |
| **Training Time per Seed (CUDA)** | `557.6 s` / `1,634.9 s` | `875.7 s` / `2,478.2 s` |
| **Fixed-State Profile Action Switch** | `13.1%` / `14.5%` (TV ~`8.5%`) | `43.1%` / `42.4%` |
| **Behavioral Style Separation** | Flat ($\Delta \le 1.1\text{ pp}$) | Distinct ($\Delta$ Attack `+28.0 / +25.6 pp`, $\Delta$ Heal `-38.2 / -34.8 pp`) |

- **Maskable PPO** achieves stronger competitive win rates, faster training (~1.55x), and better scalability on `10x10`, while uniform terminal-reward credit assignment limits behavioral differentiation across profiles.
- **Dueling Double DQN** exhibits strong causal FiLM sensitivity and clear per-class style separation (`tactical` vs. `aggressive`) on compact `8x8` grids while beating the heuristic baseline, trading off scalability on larger `10x10` flat MLP spaces.
