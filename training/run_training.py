from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import gymnasium as gym
import pandas as pd
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from training.environment.battle_env import BattleEnv, PROFILE_ENCODING
from training.DQN.DQN_agent import DQNConfig, MaskedDQNAgent, ReplayBuffer
from training.PPO.PPO_agent import PPOConfig, create_ppo, load_checkpoint
from classes.grid.Map import DB_Maps
from classes.grid.Tile import DB_Terrains_Stats
from training.environment.reward_system import RewardCalculator


@dataclass(frozen=True)
class CurriculumPhase:
    name: str
    label: str
    map_id: int | tuple[int, ...] | None
    reward_profile: str
    profile_pool: tuple[str, ...] | None
    base_timesteps: int
    dqn_eps_start: float
    self_play_prob: float = 0.0
    approach_reward_weight: float = 0.0


ALL_PROFILES = tuple(PROFILE_ENCODING)
DEFAULT_TRAIN_SEEDS = (42, 123, 999, 2026, 31415)
DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_PPO_ENVS = 8
DEFAULT_BATCH_SIZE = 250
FULL_ROLLOUT_SIZE = 2_000


FULL_CURRICULUM = [
    # Block 1: Topographic curriculum with default profile
    CurriculumPhase(
        name="fase1_map1_baseline",
        label="Fase 1 (Mappa 1 - Default)",
        map_id=1,
        reward_profile="default",
        profile_pool=None,
        base_timesteps=40_000,
        dqn_eps_start=1.0,
        self_play_prob=0.0,
    ),
    CurriculumPhase(
        name="fase2_map2_baseline",
        label="Fase 2 (Mappe 1-2 - Default)",
        map_id=(1, 2),
        reward_profile="default",
        profile_pool=None,
        base_timesteps=60_000,
        dqn_eps_start=0.35,
        self_play_prob=0.0,
    ),
    CurriculumPhase(
        name="fase3_map3_baseline",
        label="Fase 3 (Mappe 1-3 - Default)",
        map_id=(1, 2, 3),
        reward_profile="default",
        profile_pool=None,
        base_timesteps=60_000,
        dqn_eps_start=0.25,
        self_play_prob=0.0,
    ),
    CurriculumPhase(
        name="fase4_allmaps_baseline",
        label="Fase 4 (Tutte Mappe - Consolidamento Default)",
        map_id=None,
        reward_profile="default",
        profile_pool=None,
        base_timesteps=90_000,
        dqn_eps_start=0.20,
        self_play_prob=0.0,
    ),
    # Block 2: Multi-profile behavioral curriculum
    CurriculumPhase(
        name="fase5_tactical",
        label="Fase 5 (Tutte Mappe - Tactical)",
        map_id=None,
        reward_profile="tactical",
        profile_pool=("default", "tactical"),
        base_timesteps=170_000,
        dqn_eps_start=0.25,
        self_play_prob=0.05,
    ),
    CurriculumPhase(
        name="fase6_aggressive",
        label="Fase 6 (Tutte Mappe - Multi-Profilo + Aggressive)",
        map_id=None,
        reward_profile="aggressive",
        profile_pool=ALL_PROFILES,
        base_timesteps=170_000,
        dqn_eps_start=0.25,
        self_play_prob=0.05,
    ),
    CurriculumPhase(
        name="fase7_multiprofile",
        label="Fase 7 (Consolidamento Multi-Profilo)",
        map_id=None,
        reward_profile="default",
        profile_pool=ALL_PROFILES,
        base_timesteps=410_000,
        dqn_eps_start=0.15,
        self_play_prob=0.10,
    ),
]

SIZE_STEP_MULTIPLIER = {
    8: 1.0,
    10: 2.0,
}


# Detects GPU/VRAM and CPU cores, returning (device, n_envs, batch_size, summary)
def auto_hardware_config(
    device_arg: str,
    n_envs_arg: int | None,
    batch_size_arg: int | None,
) -> tuple[str, int, int, str]:
    has_cuda = torch.cuda.is_available()
    if device_arg == "cuda" and not has_cuda:
        raise RuntimeError(
            "Hai richiesto --device cuda, ma PyTorch non rileva alcuna GPU CUDA disponibile."
        )

    device = "cuda" if (device_arg in ("auto", "cuda") and has_cuda) else "cpu"
    cpu_cores = os.cpu_count() or 4

    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        if vram_gb >= 16.0:
            auto_envs = min(16, max(4, cpu_cores - 2))
            auto_batch = 256
            tier = f"GPU fascia alta ({props.name}, {vram_gb:.1f} GB VRAM)"
        else:
            auto_envs = min(8, max(2, cpu_cores // 2))
            auto_batch = 128
            tier = f"GPU standard ({props.name}, {vram_gb:.1f} GB VRAM)"
    else:
        auto_envs = min(4, max(1, cpu_cores // 2))
        auto_batch = 64
        tier = f"Solo CPU ({cpu_cores} thread logici)"

    n_envs = n_envs_arg if n_envs_arg is not None else auto_envs
    batch_size = batch_size_arg if batch_size_arg is not None else auto_batch
    return device, n_envs, batch_size, f"{tier} | {cpu_cores} core CPU"


# Records per-episode metrics and seeds training scenarios separately from eval seeds
class EpisodeMetricsWrapper(gym.Wrapper):

    def __init__(
        self,
        env: BattleEnv,
        algo: str,
        grid_size: int,
        phase: str,
        seed: int,
        step_offset: int = 0,
        n_envs: int = 1,
        *,
        run_id: str | None = None,
        worker_index: int = 0,
        opponent_model_path: Path | None = None,
    ):
        super().__init__(env)
        self.algo = algo
        self.grid_size = grid_size
        self.phase = phase
        self.seed = seed
        self.step_offset = step_offset
        self.n_envs = n_envs
        self.run_id = run_id
        self.worker_index = worker_index
        self.opponent_model_path = opponent_model_path
        self.local_steps = 0
        self.rng = random.Random(f"{seed}:{phase}")
        self._next_agent_team = "enemy" if seed % 2 else "ally"
        self.episode_idx = 0
        self.ep_reward = 0.0
        self.records: list[dict] = []

    def action_masks(self):
        return self.env.unwrapped.action_masks()

    def reset(self, **kwargs):
        self.ep_reward = 0.0
        self.ep_steps = 0
        self.approach_bonus_count = 0
        self.approach_penalty_count = 0
        self.approach_bonus_sum = 0.0
        self.approach_penalty_sum = 0.0
        # Reserve small integer seeds for evaluation while keeping exact ints in CSVs
        self.scenario_seed = (1 << 52) + self.rng.getrandbits(52)
        kwargs["seed"] = self.scenario_seed
        kwargs["options"] = {**(kwargs.get("options") or {}), "agent_team": self._next_agent_team}
        observation, info = self.env.reset(**kwargs)
        self.episode_self_play = self.env.unwrapped._use_self_play
        self.episode_team = self._next_agent_team
        self._next_agent_team = "enemy" if self.episode_team == "ally" else "ally"
        return observation, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.local_steps += 1
        self.ep_reward += float(reward)
        self.ep_steps += 1
        approach_reward = float(info.get("approach_reward", 0.0))
        if approach_reward > 0:
            self.approach_bonus_count += 1
            self.approach_bonus_sum += approach_reward
        elif approach_reward < 0:
            self.approach_penalty_count += 1
            self.approach_penalty_sum += approach_reward

        if terminated or truncated:
            self.episode_idx += 1
            base_env = self.env.unwrapped
            winner = info.get("winner", "draw")
            global_step = self.step_offset + (self.local_steps * self.n_envs)
            self.records.append(
                {
                    "run_id": self.run_id,
                    "algorithm": self.algo,
                    "grid_size": self.grid_size,
                    "phase": self.phase,
                    "agent_team": self.episode_team,
                    "profile": "mixed" if base_env.profile_pool else base_env.reward_profile,
                    "scenario_seed": self.scenario_seed,
                    "seed": self.seed,
                    "timestep": global_step,
                    "episode": self.episode_idx,
                    "worker_index": self.worker_index,
                    "opponent_type": "checkpoint" if self.episode_self_play else "baseline",
                    "opponent_checkpoint": str(self.opponent_model_path)
                    if self.episode_self_play and self.opponent_model_path is not None else None,
                    "self_play_prob": base_env.self_play_prob,
                    "ep_steps": self.ep_steps,
                    "approach_reward_weight": base_env.approach_reward_weight,
                    "approach_reward_count": self.approach_bonus_count + self.approach_penalty_count,
                    "approach_reward_bonus_count": self.approach_bonus_count,
                    "approach_reward_penalty_count": self.approach_penalty_count,
                    "approach_reward_bonus_sum": round(self.approach_bonus_sum, 8),
                    "approach_reward_penalty_sum": round(self.approach_penalty_sum, 8),
                    "approach_reward_sum": round(self.approach_bonus_sum + self.approach_penalty_sum, 8),
                    "ep_reward": round(self.ep_reward, 4),
                    "ep_turns": int(info.get("turn", 0)),
                    "win": 1 if winner == self.episode_team else 0,
                    "draw": 1 if winner == "draw" else 0,
                    "loss": 1 if winner in ("ally", "enemy") and winner != self.episode_team else 0,
                }
            )
        return obs, reward, terminated, truncated, info


def _make_env_worker(
    algo: str,
    phase: CurriculumPhase,
    seed: int,
    worker_idx: int,
    grid_size: int,
    max_turns: int,
    step_offset: int,
    n_envs: int,
    prev_model_path: Path | None = None,
    opponent_reward_profile: str = "default",
    opponent_profile_pool: tuple[str, ...] | None = None,
    run_id: str | None = None,
):
    def _init():
        if n_envs > 1:
            torch.set_num_threads(1)
        raw_env = BattleEnv(
            grid_size=grid_size,
            map_id=phase.map_id,
            agent_team="ally",
            reward_profile=phase.reward_profile,
            max_turns=max_turns,
            vs_baseline=True,
            self_play_prob=phase.self_play_prob,
            opponent_model_path=prev_model_path,
            opponent_algo=algo,
            opponent_reward_profile=opponent_reward_profile,
            profile_pool=phase.profile_pool,
            opponent_profile_pool=opponent_profile_pool,
            approach_reward_weight=phase.approach_reward_weight,
            mix_profiles_in_team=True,
            return_mask_in_info=(algo == "DQN"),
        )
        return EpisodeMetricsWrapper(
            raw_env,
            algo=algo,
            grid_size=grid_size,
            phase=phase.name,
            seed=seed + worker_idx,
            step_offset=step_offset,
            n_envs=n_envs,
            run_id=run_id,
            worker_index=worker_idx,
            opponent_model_path=prev_model_path,
        )

    return _init


def _collect_vec_records(vec_env, seed: int) -> list[dict]:
    worker_records = vec_env.get_attr("records")
    merged_records = []
    for rec_list in worker_records:
        for r in rec_list:
            r["seed"] = seed
            merged_records.append(r)
    merged_records.sort(key=lambda x: x["timestep"])
    return merged_records


def train_ppo_phase(
    phase: CurriculumPhase,
    timesteps: int,
    seed: int,
    grid_size: int,
    max_turns: int,
    prev_model_path: Path | None,
    save_path: Path,
    step_offset: int,
    device: str,
    n_envs: int,
    batch_size: int,
    n_steps_per_env: int,
    *,
    opponent_reward_profile: str = "default",
    opponent_profile_pool: tuple[str, ...] | None = None,
    run_id: str | None = None,
) -> tuple[list[dict], float, int]:
    env_fns = [
        _make_env_worker(
            "PPO", phase, seed, i, grid_size, max_turns, step_offset, n_envs,
            prev_model_path, opponent_reward_profile, opponent_profile_pool,
            run_id,
        )
        for i in range(n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

    if prev_model_path is None:
        model = create_ppo(
            vec_env,
            PPOConfig(n_steps=n_steps_per_env, batch_size=batch_size, seed=seed),
            device=device,
        )
    else:
        model = load_checkpoint(prev_model_path, env=vec_env, device=device)

    if phase.name == "fase5_tactical":
        model.ent_coef = 0.015
    elif phase.name == "fase6_aggressive":
        model.ent_coef = 0.012
    elif phase.name == "fase7_multiprofile":
        model.ent_coef = 0.01
    else:
        model.ent_coef = PPOConfig.ent_coef

    initial_steps = model.num_timesteps
    t0 = time.perf_counter()
    model.learn(
        total_timesteps=timesteps,
        reset_num_timesteps=(prev_model_path is None),
    )
    elapsed = time.perf_counter() - t0

    merged_records = _collect_vec_records(vec_env, seed)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    vec_env.close()
    return merged_records, elapsed, model.num_timesteps - initial_steps


def train_dqn_phase(
    phase: CurriculumPhase,
    timesteps: int,
    seed: int,
    grid_size: int,
    max_turns: int,
    prev_model_path: Path | None,
    save_path: Path,
    step_offset: int,
    device: str,
    batch_size: int,
    *,
    n_envs: int = 1,
    quick: bool = False,
    memory: ReplayBuffer | None = None,
    opponent_reward_profile: str = "default",
    opponent_profile_pool: tuple[str, ...] | None = None,
    run_id: str | None = None,
) -> tuple[list[dict], float, int, ReplayBuffer]:
    env_fns = [
        _make_env_worker(
            "DQN", phase, seed, i, grid_size, max_turns, step_offset, n_envs,
            prev_model_path, opponent_reward_profile, opponent_profile_pool,
            run_id,
        )
        for i in range(n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

    config = _dqn_config(phase, timesteps, seed, batch_size, quick, n_envs=n_envs)
    if prev_model_path is None:
        agent = MaskedDQNAgent(vec_env, config=config, device=device, memory=memory)
    else:
        agent = MaskedDQNAgent.load(
            prev_model_path, env=vec_env, device=device, config=config, memory=memory
        )

    t0 = time.perf_counter()
    agent.learn(total_timesteps=timesteps)
    elapsed = time.perf_counter() - t0

    merged_records = _collect_vec_records(vec_env, seed)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(save_path))
    vec_env.close()
    return merged_records, elapsed, agent.steps_done, agent.memory


def _dqn_config(phase, timesteps, seed, batch_size, quick, n_envs: int = 1):
    train_freq = max(DQNConfig.train_freq, n_envs)
    gradient_steps = 1
    return DQNConfig(
        batch_size=batch_size,
        learning_starts=min(DQNConfig.learning_starts, timesteps // 2)
        if quick else DQNConfig.learning_starts,
        train_freq=train_freq,
        gradient_steps=gradient_steps,
        seed=seed,
        eps_start=phase.dqn_eps_start,
        eps_end=0.05,
        eps_decay_steps=max(1, timesteps // 2),
    )


def _phase_timesteps(phase, grid_size, quick, rollout_size, batch_size):
    multiplier = 1.0 if quick else SIZE_STEP_MULTIPLIER[grid_size]
    first_update = math.ceil(batch_size / DQNConfig.train_freq) * DQNConfig.train_freq
    nominal = max(first_update, round(phase.base_timesteps * multiplier))
    return ((nominal + rollout_size - 1) // rollout_size) * rollout_size


def _git_output(root, *arguments):
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=root, check=True, capture_output=True,
            text=True, encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


# Saves resolved experiment config before training and returns its run_id
def _save_experiment_config(args, curriculum, device, n_envs, batch_size, n_steps_per_env):
    root = Path(__file__).resolve().parents[1]
    started_at = datetime.now(timezone.utc)
    run_id = f"{started_at:%Y%m%dT%H%M%S}_{uuid4().hex}"
    source_paths = sorted([
        *root.joinpath("classes").rglob("*.py"),
        *root.joinpath("training").rglob("*.py"),
        root / "requirements.txt",
    ])
    rollout_size = n_steps_per_env * n_envs
    plan = []
    for grid_size in sorted(set(args.sizes)):
        for phase in curriculum:
            timesteps = _phase_timesteps(phase, grid_size, args.quick, rollout_size, batch_size)
            dqn_parameters = asdict(_dqn_config(phase, timesteps, None, batch_size, args.quick, n_envs=n_envs))
            dqn_parameters.pop("seed")
            plan.append({
                "grid_size": grid_size,
                "phase": asdict(phase),
                "timesteps_per_algorithm": timesteps,
                "dqn_parameters": dqn_parameters,
            })
    ppo_parameters = asdict(PPOConfig(n_steps=n_steps_per_env, batch_size=batch_size))
    ppo_parameters.pop("seed")
    calculator = RewardCalculator()
    config = {
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "working_directory": str(Path.cwd()),
        "arguments": vars(args),
        "git": {
            "commit": _git_output(root, "rev-parse", "HEAD"),
            "branch": _git_output(root, "branch", "--show-current"),
            "tracked_changes": _git_output(root, "status", "--short", "--untracked-files=no"),
            "source_diff": _git_output(root, "diff", "--no-ext-diff", "HEAD", "--", "*.py", "requirements.txt"),
        },
        "source_sha256": {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "device": device,
            "torch_threads": torch.get_num_threads(),
            "packages": {
                package: version(package)
                for package in ("torch", "gymnasium", "stable-baselines3", "sb3-contrib", "numpy", "pandas")
            },
        },
        "ppo_n_envs": n_envs,
        "dqn_n_envs": n_envs,
        "rollout_size": rollout_size,
        "batch_size": batch_size,
        "seeds": args.seeds,
        "ppo_parameters": ppo_parameters,
        "training_plan": plan,
        "maps": {size: DB_Maps[size] for size in sorted(set(args.sizes))},
        "terrain_stats": {name: vars(stats) for name, stats in DB_Terrains_Stats.items()},
        "reward_profiles": calculator.profiles,
        "terminal_rewards": calculator.TERMINAL_REWARDS,
    }
    directory = args.out_dir / "logs" / "experiments"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_id}.json"
    with path.open("x", encoding="utf-8") as output:
        json.dump(config, output, indent=2, ensure_ascii=False, default=str, allow_nan=False)
        output.write("\n")
    print(f"=== Configurazione esperimento salvata in {path.resolve()} ===")
    return run_id


def _upsert_csv(csv_path: Path, new_df: pd.DataFrame, key_cols: list[str]):
    if new_df.empty:
        return
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        if all(col in old_df.columns for col in key_cols):
            new_keys = set(new_df[key_cols].itertuples(index=False, name=None))
            keep_mask = [
                row not in new_keys
                for row in old_df[key_cols].itertuples(index=False, name=None)
            ]
            combined = pd.concat([old_df[keep_mask], new_df], ignore_index=True)
        else:
            combined = new_df
    else:
        combined = new_df
    combined.to_csv(csv_path, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Esegue il Curriculum Training adattandosi automaticamente all'hardware."
    )
    parser.add_argument("--algo", choices=("ppo", "dqn", "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--n-envs",
        type=int,
        default=DEFAULT_PPO_ENVS,
        help=f"Ambienti PPO in parallelo (default: {DEFAULT_PPO_ENVS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Dimensione mini-batch per PPO e DQN (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        choices=tuple(DB_Maps),
        default=[8],
        help="Dimensioni delle griglie attive da addestrare.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_TRAIN_SEEDS))
    parser.add_argument("--no-self-play", action="store_true", help="Usa solo la baseline euristica come avversario.")
    parser.add_argument(
        "--approach-reward", type=float, default=0.10,
        help="Ampiezza massima del reward di avvicinamento dopo tre turni completi senza danni (default: 0.10).",
    )
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Usa fasi brevi per verificare la pipeline, con almeno 7.000 passi per seed e griglia.",
    )
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds richiede seed distinti")
    if not math.isfinite(args.approach_reward) or args.approach_reward < 0:
        parser.error("--approach-reward deve essere finito e non negativo")

    device, n_envs, batch_size, hw_summary = auto_hardware_config(
        args.device, args.n_envs, args.batch_size
    )
    if n_envs < 1 or batch_size < 2:
        parser.error("--n-envs deve essere almeno 1 e --batch-size almeno 2")

    if args.quick:
        step_unit = batch_size // math.gcd(n_envs, batch_size)
        min_steps = max(2, math.ceil(128 / n_envs))
        n_steps_per_env = math.ceil(min_steps / step_unit) * step_unit
    else:
        # A 2,000-step rollout evenly divides all 8x8 phase budgets
        n_steps_per_env = max(2, math.ceil(max(FULL_ROLLOUT_SIZE, batch_size) / n_envs))
    rollout_size = n_steps_per_env * n_envs

    print(f"=== Hardware rilevato: {hw_summary} ===")
    print(
        f"=== Configurazione attiva: device={device.upper()} | n_envs={n_envs} | batch_size={batch_size} ==="
    )
    print("=== Lato dell'agente: Ally ed Enemy alternati a ogni episodio ===")

    ordered_sizes = sorted(set(args.sizes))
    curriculum = [
        replace(
            phase,
            base_timesteps=1_000 if args.quick else phase.base_timesteps,
            self_play_prob=0.0 if args.no_self_play else phase.self_play_prob,
            approach_reward_weight=args.approach_reward,
        )
        for phase in FULL_CURRICULUM
    ]
    logs_dir = args.out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_id = _save_experiment_config(
        args, curriculum, device, n_envs, batch_size, n_steps_per_env,
    )

    run_ppo = args.algo in ("ppo", "both")
    run_dqn = args.algo in ("dqn", "both")

    all_curves: list[dict] = []
    timing_rows: list[dict] = []

    for grid_size in ordered_sizes:
        mult = 1.0 if args.quick else SIZE_STEP_MULTIPLIER[grid_size]
        models_dir = args.out_dir / "models" / f"sz{grid_size}"
        models_dir.mkdir(parents=True, exist_ok=True)

        print(f"=== GRIGLIA {grid_size}x{grid_size} (moltiplicatore step: {mult}x) ===")

        for seed in args.seeds:
            print(f"\n==================== TRAINING {grid_size}x{grid_size} | SEED {seed} ====================")
            ppo_prev: Path | None = None
            dqn_prev: Path | None = None
            dqn_memory: ReplayBuffer | None = None
            ppo_steps = 0
            dqn_steps = 0
            opponent_reward_profile = "default"
            opponent_profile_pool = None

            for phase in curriculum:
                # Reset the replay buffer only when entering the multi-profile block (Phase 5),
                # keeping experience rehearsal within Phases 1-4 and within Phases 5-7
                if phase.name == "fase5_tactical":
                    dqn_memory = None

                # Align interaction budget to whole PPO rollouts for both algorithms
                phase_steps = _phase_timesteps(phase, grid_size, args.quick, rollout_size, batch_size)

                if run_ppo:
                    print(f"[{phase.label}] Training PPO ({phase_steps:,} step, seed={seed})...")
                    ppo_path = models_dir / f"ppo_{phase.name}_s{seed}.zip"
                    ppo_records, ppo_sec, ppo_actual_steps = train_ppo_phase(
                        phase,
                        phase_steps,
                        seed,
                        grid_size,
                        args.max_turns,
                        ppo_prev,
                        ppo_path,
                        ppo_steps,
                        device,
                        n_envs,
                        batch_size,
                        n_steps_per_env,
                        opponent_reward_profile=opponent_reward_profile,
                        opponent_profile_pool=opponent_profile_pool,
                        run_id=run_id,
                    )
                    all_curves.extend(ppo_records)
                    ppo_steps += ppo_actual_steps
                    ppo_prev = ppo_path
                    timing_rows.append(
                        {
                            "run_id": run_id,
                            "algorithm": "PPO",
                            "grid_size": grid_size,
                            "phase": phase.name,
                            "seed": seed,
                            "timesteps": ppo_actual_steps,
                            "approach_reward_weight": phase.approach_reward_weight,
                            "self_play_prob": phase.self_play_prob,
                            "seconds": round(ppo_sec, 2),
                        }
                    )
                    print(
                        f"  -> Salvato {ppo_path.name} in {ppo_sec:.1f}s "
                        f"({ppo_actual_steps:,} passi, {ppo_actual_steps / max(ppo_sec, 1e-6):.0f} step/s)"
                    )

                if run_dqn:
                    print(f"[{phase.label}] Training DQN ({phase_steps:,} step, seed={seed})...")
                    dqn_path = models_dir / f"dqn_{phase.name}_s{seed}.pt"
                    dqn_records, dqn_sec, dqn_actual_steps, dqn_memory = train_dqn_phase(
                        phase,
                        phase_steps,
                        seed,
                        grid_size,
                        args.max_turns,
                        dqn_prev,
                        dqn_path,
                        dqn_steps,
                        device,
                        batch_size,
                        n_envs=n_envs,
                        quick=args.quick,
                        memory=dqn_memory,
                        opponent_reward_profile=opponent_reward_profile,
                        opponent_profile_pool=opponent_profile_pool,
                        run_id=run_id,
                    )
                    all_curves.extend(dqn_records)
                    dqn_steps += dqn_actual_steps
                    dqn_prev = dqn_path
                    timing_rows.append(
                        {
                            "run_id": run_id,
                            "algorithm": "DQN",
                            "grid_size": grid_size,
                            "phase": phase.name,
                            "seed": seed,
                            "timesteps": dqn_actual_steps,
                            "approach_reward_weight": phase.approach_reward_weight,
                            "self_play_prob": phase.self_play_prob,
                            "seconds": round(dqn_sec, 2),
                        }
                    )
                    print(
                        f"  -> Salvato {dqn_path.name} in {dqn_sec:.1f}s "
                        f"({dqn_actual_steps:,} passi, {dqn_actual_steps / max(dqn_sec, 1e-6):.0f} step/s)"
                    )
                opponent_reward_profile = phase.reward_profile
                opponent_profile_pool = phase.profile_pool

            dqn_memory = None

    _upsert_csv(
        logs_dir / "training_curves.csv",
        pd.DataFrame(all_curves),
        key_cols=["algorithm", "grid_size", "phase", "seed"],
    )
    _upsert_csv(
        logs_dir / "training_times.csv",
        pd.DataFrame(timing_rows),
        key_cols=["algorithm", "grid_size", "phase", "seed"],
    )

    print(f"\nTraining completato! Checkpoint salvati in: {(args.out_dir / 'models').resolve()}")


if __name__ == "__main__":
    main()
