from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from classes.grid.Map import DB_Maps

from training.DQN.DQN_agent import MaskedDQNAgent
from training.environment.battle_env import BattleEnv
from training.environment.grid_setup import TacticalGridEnv
from battle.Turn import run_battle


def evaluate_checkpoint(model, env, episodes: int, start_seed: int):
    results = Counter()
    by_map = defaultdict(Counter)
    for episode in range(episodes):
        observation, info = env.reset(seed=start_seed + episode)
        map_id = info["map_id"]
        while True:
            action, _ = model.predict(
                observation, action_masks=env.action_masks(), deterministic=True
            )
            observation, _, terminated, truncated, info = env.step(int(action))
            if terminated or truncated:
                results[info["winner"]] += 1
                by_map[map_id][info["winner"]] += 1
                break
    return results, by_map


def evaluate_baseline(size: int, map_id: int | None, max_turns: int,
                      episodes: int, start_seed: int):
    setup = TacticalGridEnv(grid_size=size, map_id=map_id)
    results = Counter()
    for episode in range(episodes):
        seed = start_seed + episode
        grid, info = setup.reset(seed=seed)
        battle = run_battle(grid, info["units"], max_turns=max_turns,
                            rng=random.Random(seed))
        results[battle["winner"]] += 1
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Valuta DQN contro la baseline.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--size", type=int, choices=tuple(DB_Maps), default=8)
    parser.add_argument("--map", type=int, choices=(1, 2, 3), default=None, dest="map_id")
    parser.add_argument("--agent-team", choices=("ally", "enemy"), default="ally")
    parser.add_argument("--reward-profile", choices=("default", "tactical", "aggressive"),
                        default="default")
    parser.add_argument("--max-turns", type=int, default=30)
    args = parser.parse_args(argv)
    
    if args.episodes < 1:
        raise ValueError("episodes deve essere positivo")

    env = BattleEnv(grid_size=args.size, map_id=args.map_id,
                       agent_team=args.agent_team,
                       reward_profile=args.reward_profile,
                       max_turns=args.max_turns)
                       
    model = MaskedDQNAgent.load(args.model, env=env, device="cpu")

    results, by_map = evaluate_checkpoint(model, env, args.episodes, args.seed)
    baseline = evaluate_baseline(args.size, args.map_id, args.max_turns,
                                 args.episodes, args.seed)
                                 
    print(f"DQN ({args.episodes} battaglie): {dict(results)}")
    print(f"DQN per mappa: { {key: dict(value) for key, value in sorted(by_map.items())} }")
    print(f"Baseline contro baseline: {dict(baseline)}")
    env.close()


if __name__ == "__main__":
    main()
