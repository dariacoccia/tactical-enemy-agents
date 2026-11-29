from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3.common.env_checker import check_env

from classes.grid.Map import DB_Maps

from training.PPO.PPO_agent import PPOConfig, create_ppo
from training.environment.battle_env import BattleEnv


def build_parser():
    parser = argparse.ArgumentParser(description="Addestra PPO contro la baseline.")
    parser.add_argument("--size", type=int, choices=tuple(DB_Maps), default=8)
    parser.add_argument("--map", type=int, choices=(1, 2, 3), default=None, dest="map_id")
    parser.add_argument("--agent-team", choices=("ally", "enemy"), default="ally")
    parser.add_argument(
        "--reward-profile", choices=("default", "tactical", "aggressive"),
        default="default",
    )
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--timesteps", type=int, required=True)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eval-episodes", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def evaluate(model, env, episodes, start_seed):
    results = {"ally": 0, "enemy": 0, "draw": 0}
    for episode in range(episodes):
        observation, _ = env.reset(seed=start_seed + episode)
        while True:
            action, _ = model.predict(
                observation, action_masks=env.action_masks(), deterministic=True
            )
            observation, _, terminated, truncated, info = env.step(int(action))
            if terminated or truncated:
                results[info["winner"]] += 1
                break
    return results


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.timesteps < 1 or args.rollout_steps < 2 or args.batch_size < 1:
        raise ValueError("timesteps e batch-size devono essere positivi; rollout-steps almeno 2")
    if args.eval_episodes < 0:
        raise ValueError("eval-episodes non può essere negativo")

    env = BattleEnv(
        grid_size=args.size,
        map_id=args.map_id,
        agent_team=args.agent_team,
        reward_profile=args.reward_profile,
        max_turns=args.max_turns,
    )
    check_env(env, warn=False)

    model = create_ppo(
        env, PPOConfig(
            n_steps=args.rollout_steps,
            batch_size=args.batch_size,
            seed=args.seed,
        ),
    )
    model.learn(total_timesteps=args.timesteps)
    print(f"Passi effettivi di addestramento PPO: {model.num_timesteps}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))
    saved_path = args.output if str(args.output).endswith(".zip") else Path(f"{args.output}.zip")
    print(f"Modello salvato in {saved_path}")

    if args.eval_episodes:
        results = evaluate(model, env, args.eval_episodes, args.seed + 1000)
        print(f"Valutazione su {args.eval_episodes} battaglie: {results}")
    env.close()


if __name__ == "__main__":
    main()
