from __future__ import annotations

import argparse
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from classes.battle.Attack_Evaluation import DIFFICULTY_TEMPERATURES
from classes.battle.Turn import run_battle
from classes.grid.Map import DB_Maps
from training.environment.arena_eval import paired_arena_seeds, play_match_with_stats
from training.environment.battle_env import BattleEnv
from training.DQN.DQN_agent import MaskedDQNAgent
from training.environment.grid_setup import TacticalGridEnv
from training.PPO.PPO_agent import load_checkpoint
from training.run_training import (
    ALL_PROFILES,
    DEFAULT_RESULTS_DIR,
    DEFAULT_TRAIN_SEEDS,
    FULL_CURRICULUM,
)


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Hai richiesto --device cuda, ma PyTorch non rileva alcuna GPU CUDA disponibile."
        )
    return device_arg


def _load_agent(algo: str, model_path: Path, env: BattleEnv, device: str = "cpu"):
    if algo == "PPO":
        return load_checkpoint(model_path, env=env, device=device)
    return MaskedDQNAgent.load(model_path, env=env, device=device)


def evaluate_heuristic_baseline(
    eval_episodes: int,
    eval_start_seed: int,
    grid_size: int,
    max_turns: int,
    *,
    enemy_difficulty: str | None = None,
) -> list[dict]:
    setup = TacticalGridEnv(grid_size=grid_size, map_id=None)
    battle_diff = (
        {"ally": "medium", "enemy": enemy_difficulty}
        if enemy_difficulty is not None
        else "medium"
    )
    rows = []
    for ep in range(eval_episodes):
        ep_seed = eval_start_seed + ep
        grid, info = setup.reset(seed=ep_seed)
        battle = run_battle(
            grid,
            info["units"],
            max_turns=max_turns,
            rng=random.Random(ep_seed),
            difficulty=battle_diff,
        )
        winner = battle["winner"]
        row = {
            "algorithm": "Baseline",
            "grid_size": grid_size,
            "phase": "heuristic",
            "train_seed": 0,
            "eval_seed": ep_seed,
            "map_id": info["map_id"],
            "winner": winner,
            "win": 1 if winner == "ally" else 0,
            "draw": 1 if winner == "draw" else 0,
            "loss": 1 if winner == "enemy" else 0,
            "turns": int(battle["total_turns"]),
            "ep_reward": np.nan,
        }
        if enemy_difficulty is not None:
            row["difficulty"] = enemy_difficulty
            row["temperature"] = DIFFICULTY_TEMPERATURES[enemy_difficulty]
        rows.append(row)
    return rows


def _run_baseline_episodes(
    env: BattleEnv,
    model,
    algo: str,
    phase_name: str,
    train_seed: int,
    eval_episodes: int,
    eval_start_seed: int,
    grid_size: int,
    *,
    extra_fields: dict | None = None,
) -> list[dict]:
    rows = []
    for ep in range(eval_episodes):
        ep_seed = eval_start_seed + ep
        obs, info = env.reset(seed=ep_seed)
        map_id = info["map_id"]
        ep_reward = 0.0

        while True:
            action, _ = model.predict(
                obs, action_masks=env.action_masks(), deterministic=True
            )
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_reward += float(reward)
            if terminated or truncated:
                winner = info["winner"]
                row = {
                    "algorithm": algo,
                    "grid_size": grid_size,
                    "phase": phase_name,
                    "train_seed": train_seed,
                    "eval_seed": ep_seed,
                    "map_id": map_id,
                    "winner": winner,
                    "win": 1 if winner == "ally" else 0,
                    "draw": 1 if winner == "draw" else 0,
                    "loss": 1 if winner == "enemy" else 0,
                    "turns": int(info["turn"]),
                    "ep_reward": round(ep_reward, 4),
                }
                if extra_fields:
                    row.update(extra_fields)
                rows.append(row)
                break
    return rows


def evaluate_vs_baseline(
    algo: str,
    model_path: Path,
    phase_name: str,
    train_seed: int,
    eval_episodes: int,
    eval_start_seed: int,
    grid_size: int,
    max_turns: int,
    reward_profile: str,
    device: str,
    *,
    profile_pool: tuple[str, ...] | None = None,
    baseline_difficulty: str = "medium",
) -> list[dict]:
    env = BattleEnv(
        grid_size=grid_size,
        map_id=None,
        agent_team="ally",
        reward_profile=reward_profile,
        profile_pool=profile_pool,
        max_turns=max_turns,
        vs_baseline=True,
        baseline_difficulty=baseline_difficulty,
    )
    model = _load_agent(algo, model_path, env, device=device)
    try:
        return _run_baseline_episodes(
            env, model, algo, phase_name, train_seed,
            eval_episodes, eval_start_seed, grid_size,
        )
    finally:
        env.close()


# Evaluates a checkpoint against the heuristic baseline across softmax temperatures
def evaluate_vs_difficulty(
    algo: str,
    model_path: Path,
    phase_name: str,
    train_seed: int,
    eval_episodes: int,
    eval_start_seed: int,
    grid_size: int,
    max_turns: int,
    reward_profile: str,
    device: str,
    *,
    profile_pool: tuple[str, ...] | None = None,
    difficulties: tuple[str, ...] = tuple(DIFFICULTY_TEMPERATURES),
) -> list[dict]:
    env = BattleEnv(
        grid_size=grid_size,
        map_id=None,
        agent_team="ally",
        reward_profile=reward_profile,
        profile_pool=profile_pool,
        max_turns=max_turns,
        vs_baseline=True,
        baseline_difficulty=difficulties[0],
    )
    model = _load_agent(algo, model_path, env, device=device)
    rows = []
    try:
        for difficulty in difficulties:
            if difficulty not in DIFFICULTY_TEMPERATURES:
                raise ValueError(f"Difficoltà sconosciuta: {difficulty}")
            env.baseline_difficulty = difficulty
            rows.extend(
                _run_baseline_episodes(
                    env, model, algo, phase_name, train_seed,
                    eval_episodes, eval_start_seed, grid_size,
                    extra_fields={
                        "difficulty": difficulty,
                        "temperature": DIFFICULTY_TEMPERATURES[difficulty],
                    },
                )
            )
    finally:
        env.close()
    return rows


def evaluate_arena_sideswap(
    ppo_path: Path,
    dqn_path: Path,
    train_seed: int,
    episodes: int,
    arena_start_seed: int,
    grid_size: int,
    max_turns: int,
    device: str,
) -> list[dict]:
    seeds = paired_arena_seeds(episodes, arena_start_seed)
    env = BattleEnv(
        grid_size=grid_size,
        map_id=None,
        agent_team="ally",
        profile_pool=ALL_PROFILES,
        max_turns=max_turns,
        vs_baseline=False,
    )
    ppo_model = _load_agent("PPO", ppo_path, env, device=device)
    dqn_model = _load_agent("DQN", dqn_path, env, device=device)

    rows = []
    for ally_name, enemy_name, ally, enemy in (
        ("PPO", "DQN", ppo_model, dqn_model),
        ("DQN", "PPO", dqn_model, ppo_model),
    ):
        names = {"ally": ally_name, "enemy": enemy_name}
        for seed in seeds:
            match = play_match_with_stats(env, ally, enemy, seed)
            rows.append({
                "grid_size": grid_size,
                "train_seed": train_seed,
                "arena_seed": seed,
                "side_config": f"{ally_name}_ally_vs_{enemy_name}_enemy",
                "map_id": match.map_id,
                "outcome": names.get(match.winner, "Draw"),
                "turns": match.turns,
                "first_attack_turn": match.first_attack_turn,
                "last_attack_turn": match.last_attack_turn,
                "ally_attacks": match.ally_attacks,
                "enemy_attacks": match.enemy_attacks,
                "turn_limit_reached": int(match.turn_limit_reached),
            })

    env.close()
    return rows


def evaluate_behavioral_profiles(
    algo: str,
    model_path: Path,
    train_seed: int,
    eval_episodes: int,
    eval_start_seed: int,
    grid_size: int,
    max_turns: int,
    device: str,
    *,
    class_rows: list[dict] | None = None,
) -> list[dict]:
    env = BattleEnv(grid_size=grid_size, max_turns=max_turns, profile_pool=ALL_PROFILES)
    model = _load_agent(algo, model_path, env, device=device)
    rows = []
    heal_types = {"heal_staff", "heal_item"}

    def percentage(count, total):
        return round(100 * count / total, 2) if total else None

    def summarize(tally):
        return {
            "total_actions": tally["total"],
            "attack_actions": tally["attack"],
            "heal_actions": tally["heal"],
            "attack_opportunities": tally["can_attack"],
            "heal_opportunities": tally["can_heal"],
            "attack_pct": percentage(tally["attack"], tally["total"]),
            "melee_pct": percentage(tally["melee"], tally["total"]),
            "heal_pct": percentage(tally["heal"], tally["total"]),
            "fort_pct": percentage(tally["fort"], tally["total"]),
            "attack_when_possible_pct": percentage(tally["attack"], tally["can_attack"]),
            "heal_when_possible_pct": percentage(tally["heal"], tally["can_heal"]),
        }

    for ep in range(eval_episodes):
        ep_seed = eval_start_seed + ep
        obs, info = env.reset(seed=ep_seed)
        map_id = info["map_id"]
        assigned_units = Counter((unit.profile, unit.job_ID) for unit in env.units["ally"])
        class_counts = {key: Counter() for key in assigned_units}

        while True:
            actor = env.current_actor
            action_types = {action.action_type for action in env._legal_actions().values()}
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))

            if actor is not None and "action_type" in info:
                tally = class_counts[actor.profile, actor.job_ID]
                action_type = info["action_type"]
                r, c = info["outcome"]["to"]
                tally["total"] += 1
                tally["attack"] += action_type == "attack"
                tally["melee"] += action_type == "attack" and actor.job.fight_stats.max_range == 1
                tally["heal"] += action_type in heal_types
                tally["can_attack"] += "attack" in action_types
                tally["can_heal"] += bool(action_types & heal_types)
                tally["fort"] += (
                    not info["outcome"].get("actor_defeated", False)
                    and env.grid[r][c].terrain.defense >= 2
                )

            if terminated or truncated:
                break

        episode = {
            "algorithm": algo, "grid_size": grid_size, "train_seed": train_seed,
            "eval_seed": ep_seed, "map_id": map_id,
        }
        counts = {profile: Counter() for profile in ALL_PROFILES}
        assigned_by_profile = Counter()
        for (profile, job), tally in class_counts.items():
            units_for_class = assigned_units[profile, job]
            assigned_by_profile[profile] += units_for_class
            counts[profile].update(tally)
            if class_rows is not None:
                class_rows.append({
                    **episode,
                    "profile": profile,
                    "job": job,
                    "assigned_units": units_for_class,
                    **summarize(tally),
                })
        for profile, tally in counts.items():
            rows.append({
                **episode,
                "profile": profile,
                "win": int(info["winner"] == "ally"),
                "turns": int(info["turn"]),
                "assigned_units": assigned_by_profile[profile],
                **summarize(tally),
            })

    env.close()
    return rows


def _profile_observations(env, actor):
    original_profile = actor.profile
    observations = []
    try:
        for profile in ALL_PROFILES:
            actor.profile = profile
            observations.append(env._observation())
    finally:
        actor.profile = original_profile
    return np.stack(observations)


# Evaluates both agents on identical states across all three active-unit profile variants
@torch.inference_mode()
def evaluate_profile_sensitivity(
    ppo_path: Path,
    dqn_path: Path,
    train_seed: int,
    eval_episodes: int,
    eval_start_seed: int,
    grid_size: int,
    max_turns: int,
    device: str,
) -> list[dict]:
    env = BattleEnv(grid_size=grid_size, max_turns=max_turns, profile_pool=ALL_PROFILES)
    ppo = _load_agent("PPO", ppo_path, env, device=device)
    dqn = _load_agent("DQN", dqn_path, env, device=device)
    ppo.policy.set_training_mode(False)
    dqn.q_net.eval()
    drivers = ("PPO", "DQN")
    models = {"PPO": ppo, "DQN": dqn}
    rows = []

    for ep in range(eval_episodes):
        ep_seed = eval_start_seed + ep
        obs, info = env.reset(seed=ep_seed)
        map_id = info["map_id"]
        driver = drivers[ep % len(drivers)]
        decision_index = 0
        while True:
            actor = env.current_actor
            mask = env.action_masks()
            legal_actions = int(mask.sum())
            if decision_index % 3 == 0 and actor is not None and legal_actions > 1:
                variants = _profile_observations(env, actor)
                masks = np.repeat(mask[None, :], len(ALL_PROFILES), axis=0)
                ppo_obs, _ = ppo.policy.obs_to_tensor(variants)
                probabilities = ppo.policy.get_distribution(
                    ppo_obs, action_masks=masks
                ).distribution.probs
                tv = max(
                    float((first - second).abs().sum().item()) / 2
                    for first, second in combinations(probabilities, 2)
                )
                dqn_obs = torch.as_tensor(variants, device=dqn.device)
                dqn_masks = torch.as_tensor(masks, device=dqn.device)
                q_values = dqn.q_net(dqn_obs, mask=dqn_masks).masked_fill(~dqn_masks, -torch.inf)
                for algorithm, scores in (("PPO", probabilities), ("DQN", q_values)):
                    actions = scores.argmax(dim=1).tolist()
                    rows.append({
                        "algorithm": algorithm,
                        "grid_size": grid_size,
                        "train_seed": train_seed,
                        "eval_seed": ep_seed,
                        "map_id": map_id,
                        "driver": driver,
                        "decision_index": decision_index,
                        "actor_id": actor.id,
                        "job": actor.job_ID,
                        "original_profile": actor.profile,
                        "legal_actions": legal_actions,
                        **{f"action_{profile}": action for profile, action in zip(ALL_PROFILES, actions)},
                        "action_changed": int(len(set(actions)) > 1),
                        "max_probability_shift_pct": 100 * tv if algorithm == "PPO" else None,
                    })

            action, _ = models[driver].predict(obs, action_masks=mask, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(int(action))
            decision_index += 1
            if terminated or truncated:
                break

    env.close()
    return rows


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
    parser = argparse.ArgumentParser(description="Valuta i modelli salvati dal curriculum.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cpu")
    parser.add_argument("--sizes", type=int, nargs="+", choices=tuple(DB_Maps), default=[8])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_TRAIN_SEEDS))
    parser.add_argument(
        "--require-paired", action="store_true",
        help="Richiede i checkpoint di entrambi gli algoritmi per le fasi selezionate e tutti i seed.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--profiles-only", action="store_true",
        help="Valuta i profili usando i checkpoint finali, saltando benchmark e arena.",
    )
    modes.add_argument(
        "--arena-only", action="store_true",
        help="Valuta lo scontro diretto usando i checkpoint finali.",
    )
    modes.add_argument(
        "--difficulty-only", action="store_true",
        help="Valuta i checkpoint finali contro la baseline alle diverse difficoltà softmax.",
    )
    parser.add_argument(
        "--include-difficulty", action="store_true",
        help="In valutazione completa, aggiunge anche il benchmark sulle difficoltà softmax.",
    )
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds richiede seed distinti")

    device = resolve_device(args.device)
    ordered_sizes = sorted(set(args.sizes))
    full_evaluation = not (args.arena_only or args.profiles_only or args.difficulty_only)
    run_difficulty = args.difficulty_only or args.include_difficulty
    phases = FULL_CURRICULUM if full_evaluation else ()
    final_phase = FULL_CURRICULUM[-1]
    if args.require_paired:
        missing = []
        for size in ordered_sizes:
            directory = args.results_dir / "models" / f"sz{size}"
            for seed in args.seeds:
                for phase in phases or (final_phase,):
                    for algorithm, extension in (("ppo", "zip"), ("dqn", "pt")):
                        path = directory / f"{algorithm}_{phase.name}_s{seed}.{extension}"
                        if not path.is_file():
                            missing.append(path)
        if missing:
            parser.error(f"Mancano {len(missing)} checkpoint richiesti, a partire da {missing[0]}")
    eval_episodes = 20 if args.quick else args.eval_episodes
    if eval_episodes < 1:
        parser.error("--eval-episodes deve essere positivo")
    if full_evaluation or args.arena_only:
        paired_arena_seeds(eval_episodes, 20_000)
    logs_dir = args.results_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    all_evals: list[dict] = []
    all_arena: list[dict] = []
    all_profiles: list[dict] = []
    all_profiles_by_class: list[dict] = []
    all_sensitivity: list[dict] = []
    all_difficulty: list[dict] = []

    for grid_size in ordered_sizes:
        models_dir = args.results_dir / "models" / f"sz{grid_size}"
        if not models_dir.exists():
            raise FileNotFoundError(
                f"Cartella modelli non trovata: {models_dir}. Esegui prima run_training.py."
            )

        if full_evaluation:
            print(f"\n=== Valutazione Baseline Euristica ({grid_size}x{grid_size}) ===")
            all_evals.extend(
                evaluate_heuristic_baseline(
                    eval_episodes, eval_start_seed=10_000, grid_size=grid_size, max_turns=args.max_turns
                )
            )
        if run_difficulty:
            print(f"\n=== Valutazione Difficoltà Softmax Baseline ({grid_size}x{grid_size}) ===")
            for difficulty in DIFFICULTY_TEMPERATURES:
                all_difficulty.extend(
                    evaluate_heuristic_baseline(
                        eval_episodes, eval_start_seed=10_000, grid_size=grid_size,
                        max_turns=args.max_turns, enemy_difficulty=difficulty,
                    )
                )

        for seed in args.seeds:
            print(f"\n==================== EVALUATION {grid_size}x{grid_size} | SEED {seed} ====================")
            for phase in phases:
                phase_name = phase.name
                ppo_path = models_dir / f"ppo_{phase_name}_s{seed}.zip"
                if ppo_path.exists():
                    print(f"  -> Valutazione {ppo_path.name} vs Baseline...")
                    all_evals.extend(
                        evaluate_vs_baseline(
                            "PPO",
                            ppo_path,
                            phase_name,
                            seed,
                            eval_episodes,
                            10_000,
                            grid_size,
                            args.max_turns,
                            phase.reward_profile,
                            device,
                            profile_pool=phase.profile_pool,
                        )
                    )

                dqn_path = models_dir / f"dqn_{phase_name}_s{seed}.pt"
                if dqn_path.exists():
                    print(f"  -> Valutazione {dqn_path.name} vs Baseline...")
                    all_evals.extend(
                        evaluate_vs_baseline(
                            "DQN",
                            dqn_path,
                            phase_name,
                            seed,
                            eval_episodes,
                            10_000,
                            grid_size,
                            args.max_turns,
                            phase.reward_profile,
                            device,
                            profile_pool=phase.profile_pool,
                        )
                    )

            ppo_final = models_dir / f"ppo_{final_phase.name}_s{seed}.zip"
            dqn_final = models_dir / f"dqn_{final_phase.name}_s{seed}.pt"

            if ppo_final.is_file() and dqn_final.is_file():
                if full_evaluation or args.arena_only:
                    print(f"  -> Scontro diretto in Arena (Side-Swapping) seed={seed}...")
                    all_arena.extend(
                        evaluate_arena_sideswap(
                            ppo_final, dqn_final, seed, eval_episodes, 20_000,
                            grid_size, args.max_turns, device,
                        )
                    )
                if full_evaluation or args.profiles_only:
                    print(f"  -> Sensibilità dei due agenti al profilo, a stato fisso, seed={seed}...")
                    all_sensitivity.extend(
                        evaluate_profile_sensitivity(
                            ppo_final, dqn_final, seed, eval_episodes, 30_000,
                            grid_size, args.max_turns, device,
                        )
                    )

            if full_evaluation or args.profiles_only:
                for algorithm, checkpoint in (("PPO", ppo_final), ("DQN", dqn_final)):
                    if checkpoint.is_file():
                        print(f"  -> Analisi Profili Comportamentali {algorithm} seed={seed}...")
                        all_profiles.extend(
                            evaluate_behavioral_profiles(
                                algorithm, checkpoint, seed, eval_episodes, 10_000,
                                grid_size, args.max_turns, device, class_rows=all_profiles_by_class,
                            )
                        )

            if run_difficulty:
                for algorithm, checkpoint in (("PPO", ppo_final), ("DQN", dqn_final)):
                    if checkpoint.is_file():
                        print(f"  -> Valutazione Difficoltà Softmax {algorithm} seed={seed}...")
                        all_difficulty.extend(
                            evaluate_vs_difficulty(
                                algorithm,
                                checkpoint,
                                final_phase.name,
                                seed,
                                eval_episodes,
                                10_000,
                                grid_size,
                                args.max_turns,
                                final_phase.reward_profile,
                                device,
                                profile_pool=final_phase.profile_pool,
                            )
                        )

    if args.profiles_only and not all_profiles:
        parser.error(f"Nessun checkpoint finale per griglie e seed selezionati in {args.results_dir}")
    if args.arena_only and not all_arena:
        parser.error(f"Nessuna coppia di checkpoint finali per griglie e seed selezionati in {args.results_dir}")
    if args.difficulty_only and not any(r["algorithm"] != "Baseline" for r in all_difficulty):
        parser.error(f"Nessun checkpoint finale per griglie e seed selezionati in {args.results_dir}")

    _upsert_csv(
        logs_dir / "baseline_eval.csv",
        pd.DataFrame(all_evals),
        key_cols=["algorithm", "grid_size", "phase", "train_seed"],
    )
    _upsert_csv(
        logs_dir / "arena_eval.csv",
        pd.DataFrame(all_arena),
        key_cols=["grid_size", "train_seed"],
    )
    profile_keys = ["algorithm", "grid_size", "train_seed"]
    _upsert_csv(
        logs_dir / "profile_behavior.csv",
        pd.DataFrame(all_profiles),
        key_cols=profile_keys,
    )
    _upsert_csv(
        logs_dir / "profile_behavior_by_class.csv",
        pd.DataFrame(all_profiles_by_class),
        key_cols=profile_keys,
    )
    _upsert_csv(
        logs_dir / "profile_sensitivity.csv",
        pd.DataFrame(all_sensitivity),
        key_cols=["grid_size", "train_seed"],
    )
    _upsert_csv(
        logs_dir / "difficulty_eval.csv",
        pd.DataFrame(all_difficulty),
        key_cols=["algorithm", "grid_size", "difficulty", "train_seed"],
    )

    print(f"\nEvaluation completata! Log salvati in: {logs_dir.resolve()}")


if __name__ == "__main__":
    main()
