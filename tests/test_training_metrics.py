import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import pandas as pd

from training.environment.battle_env import BattleEnv
from training.run_training import EpisodeMetricsWrapper, FULL_CURRICULUM, main


class ScriptedRewardEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Discrete(1)
        self.observation_space = gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32)
        self.profile_pool = None
        self.reward_profile = "baseline"
        self.self_play_prob = 0.25
        self.approach_reward_weight = 0.05
        self._use_self_play = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        info = {"winner": "ally", "turn": self.steps}
        if self.steps < 3:
            info["approach_reward"] = (0.05, -0.05)[self.steps - 1]
        return np.zeros(1, dtype=np.float32), 1.0, self.steps == 3, False, info


class TrainingMetricsTests(unittest.TestCase):
    def test_reward_counts_preserve_opposite_contributions_and_reset_per_episode(self):
        env = EpisodeMetricsWrapper(
            ScriptedRewardEnv(), "PPO", 8, "test", 42, run_id="run-test", worker_index=2,
        )
        for _ in range(2):
            env.reset()
            for _ in range(3):
                _, reward, _, _, _ = env.step(0)
                self.assertEqual(reward, 1.0)
        self.assertEqual(len(env.records), 2)
        for record in env.records:
            self.assertEqual(record["run_id"], "run-test")
            self.assertEqual(record["worker_index"], 2)
            self.assertEqual(record["ep_steps"], 3)
            self.assertEqual(record["ep_reward"], 3.0)
            self.assertEqual(record["approach_reward_count"], 2)
            self.assertEqual(record["approach_reward_bonus_count"], 1)
            self.assertEqual(record["approach_reward_penalty_count"], 1)
            self.assertEqual(record["approach_reward_bonus_sum"], 0.05)
            self.assertEqual(record["approach_reward_penalty_sum"], -0.05)
            self.assertEqual(record["approach_reward_sum"], 0.0)

    def test_opponent_is_logged_from_actual_selection_and_checkpoint_availability(self):
        for probability, available, expected in (
            (0.0, True, "baseline"), (1.0, False, "baseline"), (1.0, True, "checkpoint"),
        ):
            with self.subTest(probability=probability, available=available):
                raw = BattleEnv(grid_size=8, map_id=1, max_turns=1, self_play_prob=probability)
                if available:
                    raw.opponent_model = Mock()
                    raw.opponent_model.predict.return_value = (0, None)
                env = EpisodeMetricsWrapper(
                    raw, "DQN", 8, "test", 42, opponent_model_path=Path("previous.pt"),
                )
                env.reset()
                for _ in range(6):
                    _, _, terminated, truncated, _ = env.step(0)
                    if terminated or truncated:
                        break
                record = env.records[0]
                self.assertEqual(record["opponent_type"], expected)
                self.assertEqual(record["self_play_prob"], probability)
                self.assertEqual(
                    record["opponent_checkpoint"], "previous.pt" if expected == "checkpoint" else None,
                )
                env.close()

    def test_logging_keeps_ppo_and_dqn_scenarios_and_opponent_selection_paired(self):
        wrappers = []
        for algorithm in ("PPO", "DQN"):
            raw = BattleEnv(grid_size=8, self_play_prob=0.5)
            raw.opponent_model = Mock()
            raw.opponent_model.predict.return_value = (0, None)
            wrappers.append(EpisodeMetricsWrapper(raw, algorithm, 8, "test", 42))
        for _ in range(8):
            observations = [env.reset()[0] for env in wrappers]
            np.testing.assert_array_equal(*observations)
            self.assertEqual(wrappers[0].scenario_seed, wrappers[1].scenario_seed)
            self.assertEqual(wrappers[0].episode_team, wrappers[1].episode_team)
            self.assertEqual(wrappers[0].episode_self_play, wrappers[1].episode_self_play)
        for env in wrappers:
            env.close()

    def test_cli_links_both_algorithms_to_effective_config_and_retains_run_history(self):
        phase = replace(FULL_CURRICULUM[0], self_play_prob=0.5)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            arguments = [
                "--algo", "both", "--sizes", "8", "--seeds", "42", "--quick",
                "--no-self-play", "--out-dir", directory,
            ]
            with (
                patch("training.run_training.FULL_CURRICULUM", [phase]),
                patch("training.run_training.auto_hardware_config", return_value=("cpu", 1, 4, "test")),
                patch("training.run_training._git_output", return_value="test-git"),
                patch("training.run_training.train_ppo_phase", return_value=([], 0.1, 1024)) as ppo,
                patch("training.run_training.train_dqn_phase", return_value=([], 0.1, 1024, None)) as dqn,
                redirect_stdout(io.StringIO()),
            ):
                main(arguments)
                main(arguments)
            paths = list((output / "logs" / "experiments").glob("*.json"))
            self.assertEqual(len(paths), 2)
            configs = {config["run_id"]: config for config in (
                json.loads(path.read_text(encoding="utf-8")) for path in paths
            )}
            run_id = ppo.call_args.kwargs["run_id"]
            self.assertEqual(run_id, dqn.call_args.kwargs["run_id"])
            config = configs[run_id]
            self.assertEqual(config["git"]["commit"], "test-git")
            self.assertEqual(config["seeds"], [42])
            self.assertTrue(config["arguments"]["no_self_play"])
            self.assertEqual(config["ppo_parameters"]["batch_size"], 4)
            plan = config["training_plan"][0]
            self.assertEqual(plan["phase"]["self_play_prob"], 0.0)
            self.assertEqual(plan["phase"]["approach_reward_weight"], 0.10)
            self.assertEqual(ppo.call_args.args[0].approach_reward_weight, 0.10)
            self.assertEqual(dqn.call_args.args[0].approach_reward_weight, 0.10)
            self.assertEqual(plan["timesteps_per_algorithm"], ppo.call_args.args[1])
            self.assertEqual(plan["dqn_parameters"]["eps_decay_steps"], ppo.call_args.args[1] // 2)
            self.assertEqual(plan["timesteps_per_algorithm"], dqn.call_args.args[1])
            self.assertIn("classes/grid/Map.py", config["source_sha256"])
            self.assertIn("8", config["maps"])
            self.assertEqual(config["terrain_stats"]["River"]["mov_cost"], 3)
            times = pd.read_csv(output / "logs" / "training_times.csv")
            self.assertEqual(set(times["run_id"]), {run_id})
            self.assertEqual(set(times["algorithm"]), {"PPO", "DQN"})
            self.assertTrue(times["self_play_prob"].eq(0).all())

    def test_default_curriculum_uses_one_million_steps_per_seed_for_both_algorithms(self):
        def ppo_phase(*args, **kwargs):
            return [], 1.0, args[1]

        def dqn_phase(*args, **kwargs):
            return [], 1.0, args[1], None

        with TemporaryDirectory() as directory:
            with (
                patch("training.run_training._git_output", return_value="test-git"),
                patch("training.run_training.train_ppo_phase", side_effect=ppo_phase),
                patch("training.run_training.train_dqn_phase", side_effect=dqn_phase),
                redirect_stdout(io.StringIO()),
            ):
                main(["--device", "cpu", "--out-dir", directory])

            logs = Path(directory) / "logs"
            config_path = next((logs / "experiments").glob("*.json"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["ppo_n_envs"], 8)
            self.assertEqual(config["dqn_n_envs"], 8)
            self.assertEqual(config["ppo_parameters"]["hidden_layers"], [256, 256])
            self.assertEqual(config["ppo_parameters"]["n_steps"], 250)
            self.assertEqual(set(config["maps"]), {"8"})
            self.assertTrue(all(plan["dqn_parameters"]["stream_width"] == 256 for plan in config["training_plan"]))

            times = pd.read_csv(logs / "training_times.csv")
            totals = times.groupby(["algorithm", "seed"])["timesteps"].sum()
            self.assertEqual(len(totals), 10)
            self.assertTrue(totals.eq(1_000_000).all())
            per_phase = times.pivot(index=["seed", "phase"], columns="algorithm", values="timesteps")
            pd.testing.assert_series_equal(per_phase["PPO"], per_phase["DQN"], check_names=False)


if __name__ == "__main__":
    unittest.main()
