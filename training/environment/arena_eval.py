from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from classes.grid.Map import DB_Maps

from training.environment.battle_env import BattleEnv
from training.DQN.DQN_agent import MaskedDQNAgent
from training.PPO.PPO_agent import load_checkpoint


def load_agent(model_type: str, model_path: Path, env: BattleEnv):
    if model_type == "dqn":
        return MaskedDQNAgent.load(model_path, env=env, device="cpu")
    if model_type == "ppo":
        return load_checkpoint(model_path, env=env)
    raise ValueError(f"Tipo modello non supportato: {model_type}")


@dataclass(frozen=True)
class ArenaMatch:
    winner: str | None
    turns: int
    map_id: int
    first_attack_turn: int | None
    ally_attacks: int
    enemy_attacks: int
    turn_limit_reached: bool
    last_attack_turn: int | None = None


def play_match_with_stats(env: BattleEnv, model_ally, model_enemy, seed: int) -> ArenaMatch:
    obs, info = env.reset(seed=seed)
    map_id = info["map_id"]
    models = {"ally": model_ally, "enemy": model_enemy}
    attacks = Counter()
    first_attack_turn = None
    last_attack_turn = None
    while True:
        team, turn = env.agent_team, env.turn_number
        action, _ = models[team].predict(
            obs, action_masks=env.action_masks(), deterministic=True
        )
        obs, _, terminated, truncated, info = env.step(int(action))
        if info.get("action_type") == "attack":
            attacks[team] += 1
            last_attack_turn = turn
            if first_attack_turn is None:
                first_attack_turn = turn
        if terminated or truncated:
            return ArenaMatch(
                winner=info["winner"],
                turns=info["turn"],
                map_id=map_id,
                first_attack_turn=first_attack_turn,
                ally_attacks=attacks["ally"],
                enemy_attacks=attacks["enemy"],
                turn_limit_reached=info.get("turn_limit_reached", False),
                last_attack_turn=last_attack_turn,
            )


def play_match(env: BattleEnv, model_ally, model_enemy, seed: int):
    match = play_match_with_stats(env, model_ally, model_enemy, seed)
    return match.winner, match.turns


def paired_arena_seeds(episodes: int, start_seed: int) -> range:
    if episodes < 2 or episodes % 2:
        raise ValueError("episodes deve essere un numero pari e almeno 2")
    return range(start_seed, start_seed + episodes // 2)


def evaluate_arena(
    env: BattleEnv, model_a, model_b, episodes: int, start_seed: int,
    *, matches: list[ArenaMatch] | None = None,
):
    seeds = paired_arena_seeds(episodes, start_seed)
    results = Counter()
    by_side = {}
    total_turns = 0
    for side, ally, enemy, ally_name, enemy_name in (
        ("A_ally_vs_B_enemy", model_a, model_b, "model_a", "model_b"),
        ("B_ally_vs_A_enemy", model_b, model_a, "model_b", "model_a"),
    ):
        side_results = Counter()
        names = {"ally": ally_name, "enemy": enemy_name}
        for seed in seeds:
            match = play_match_with_stats(env, ally, enemy, seed)
            side_results[names.get(match.winner, "draw")] += 1
            total_turns += match.turns
            if matches is not None:
                matches.append(match)
        by_side[side] = side_results
        results.update(side_results)
    return results, by_side, total_turns / episodes


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Valuta uno scontro diretto in Arena tra due modelli RL."
    )
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--type-a", choices=("dqn", "ppo"), required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--type-b", choices=("dqn", "ppo"), required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, choices=tuple(DB_Maps), default=8)
    parser.add_argument(
        "--map", type=int, choices=(1, 2, 3), default=None, dest="map_id"
    )
    parser.add_argument("--max-turns", type=int, default=30)
    args = parser.parse_args(argv)

    paired_arena_seeds(args.episodes, args.seed)

    env = BattleEnv(
        grid_size=args.size,
        map_id=args.map_id,
        agent_team="ally",
        max_turns=args.max_turns,
        vs_baseline=False,
    )

    model_a = load_agent(args.type_a, args.model_a, env)
    model_b = load_agent(args.type_b, args.model_b, env)

    matches = []
    results, by_side, avg_turns = evaluate_arena(
        env, model_a, model_b, args.episodes, args.seed, matches=matches
    )

    print(
        f"Arena ({args.episodes} battaglie) | "
        f"A={args.model_a.name} ({args.type_a.upper()}) vs "
        f"B={args.model_b.name} ({args.type_b.upper()})"
    )
    print(f"Risultati complessivi: {dict(results)}")
    print(
        f"Win Rate -> Model A: {results['model_a'] / args.episodes * 100:.1f}% | "
        f"Model B: {results['model_b'] / args.episodes * 100:.1f}% | "
        f"Draw: {results['draw'] / args.episodes * 100:.1f}%"
    )
    print(f"Dettaglio per lato: { {k: dict(v) for k, v in by_side.items()} }")
    print(f"Durata media battaglia: {avg_turns:.2f} turni")
    first_attacks = [
        match.first_attack_turn for match in matches if match.first_attack_turn is not None
    ]
    first_attack_median = f"{median(first_attacks):g}" if first_attacks else "—"
    draws_without_attacks = sum(
        match.winner == "draw" and match.first_attack_turn is None for match in matches
    )
    draws_with_attacks = results["draw"] - draws_without_attacks
    engaged_draws_at_limit = sum(
        match.turn_limit_reached and match.first_attack_turn is not None for match in matches
    )
    print(f"Turno mediano del primo attacco: {first_attack_median}")
    print(
        f"Attacchi totali per lato: Ally {sum(m.ally_attacks for m in matches)}, "
        f"Enemy {sum(m.enemy_attacks for m in matches)}"
    )
    print(
        f"Pareggi senza attacchi: {draws_without_attacks} | "
        f"Pareggi con attacchi: {draws_with_attacks} "
        f"(di cui {engaged_draws_at_limit} al limite di turni)"
    )

    env.close()


if __name__ == "__main__":
    main()
