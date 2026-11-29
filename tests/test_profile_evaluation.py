import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from training.DQN.DQN_agent import DQNConfig, MaskedDQNAgent
from training.PPO.PPO_agent import PPOConfig, create_ppo
from training.environment.battle_env import BattleEnv
from training.generate_report import (
    _profile_table,
    build_difficulty_table,
    plot_difficulty_softmax,
)
from training.run_evaluation import (
    ALL_PROFILES,
    evaluate_behavioral_profiles,
    evaluate_heuristic_baseline,
    evaluate_profile_sensitivity,
    evaluate_vs_difficulty,
    main,
)


class ProfileEvaluationTests(unittest.TestCase):
    def test_sensitivity_shares_states_and_measures_ppo_shift_with_constant_action(self):
        env = BattleEnv(profile_pool=ALL_PROFILES, max_turns=1)
        env.reset(seed=42)
        mask = env.action_masks()
        best, second = np.flatnonzero(mask)[:2]
        invalid = np.flatnonzero(~mask)[0]
        ppo = create_ppo(env, PPOConfig(n_steps=8, batch_size=4, seed=42), device="cpu")
        dqn = MaskedDQNAgent(env, DQNConfig(seed=42), device="cpu")

        with torch.no_grad():
            for head in (ppo.policy.action_net, dqn.q_net.advantage_stream[-1]):
                head.weight.zero_()
                head.bias.zero_()
                head.bias[invalid] = 100.0
            ppo.policy.action_net.bias[best] = 3.0
            ppo.policy.action_net.weight[second, -1] = 2.0
            dqn.q_net.advantage_stream[-1].bias[best] = 1.0
            dqn.q_net.advantage_stream[-1].weight[second, -1] = 2.0

        with patch("training.run_evaluation._load_agent", side_effect=(ppo, dqn)):
            rows = evaluate_profile_sensitivity(
                Path("ppo.zip"), Path("dqn.pt"), 123, 2, 42, 8, 1, "cpu",
            )

        def state_keys(algorithm):
            return [
                (row["eval_seed"], row["decision_index"], row["actor_id"], row["original_profile"])
                for row in rows if row["algorithm"] == algorithm
            ]

        self.assertEqual(state_keys("PPO"), state_keys("DQN"))
        first_ppo, first_dqn = rows[:2]
        self.assertEqual(first_ppo["algorithm"], "PPO")
        self.assertEqual(first_ppo["eval_seed"], 42)
        self.assertEqual(first_ppo["decision_index"], 0)
        self.assertEqual(first_ppo["action_default"], best)
        self.assertEqual(first_ppo["action_aggressive"], best)
        self.assertEqual(first_ppo["action_changed"], 0)
        self.assertGreater(first_ppo["max_probability_shift_pct"], 0)
        self.assertEqual(first_dqn["action_default"], best)
        self.assertEqual(first_dqn["action_aggressive"], second)
        self.assertEqual(first_dqn["action_changed"], 1)
        self.assertIsNone(first_dqn["max_probability_shift_pct"])
        self.assertEqual({row["driver"] for row in rows if row["eval_seed"] == 43}, {"DQN"})

    def test_behavior_by_class_reconciles_to_profile_totals(self):
        class ChooseAttack:
            def predict(self, observation, *, action_masks, deterministic):
                return int(np.flatnonzero(action_masks)[-1]), None

        by_class = []
        with patch("training.run_evaluation._load_agent", return_value=ChooseAttack()):
            overall = evaluate_behavioral_profiles(
                "PPO", Path("model.zip"), 42, 3, 42, 8, 4, "cpu", class_rows=by_class,
            )
        keys = ["eval_seed", "profile"]
        totals = ["assigned_units", "total_actions", "attack_actions", "heal_actions",
                  "attack_opportunities", "heal_opportunities"]
        detailed = pd.DataFrame(by_class)
        combined = detailed.groupby(keys)[totals].sum()
        expected = pd.DataFrame(overall).set_index(keys)[totals].sort_index()
        pd.testing.assert_frame_equal(combined, expected)
        self.assertGreater(detailed["attack_actions"].sum(), 0)
        self.assertTrue(detailed["attack_actions"].le(detailed["attack_opportunities"]).all())
        self.assertTrue(detailed.loc[detailed["heal_opportunities"].eq(0), "heal_when_possible_pct"].isna().all())

    def test_report_pools_opportunities_per_seed_and_leaves_missing_rates_empty(self):
        rows = pd.DataFrame({
            "algorithm": ["PPO", "PPO"],
            "profile": ["baseline", "baseline"],
            "job": ["Mage", "Mage"],
            "train_seed": [42, 42],
            "attack_pct": [10, 0],
            "heal_pct": [0, 0],
            "fort_pct": [0, 0],
            "attack_actions": [1, 0],
            "attack_opportunities": [1, 9],
            "attack_when_possible_pct": [100, 0],
            "heal_actions": [0, 0],
            "heal_opportunities": [0, 0],
            "heal_when_possible_pct": [None, None],
        })
        for df in (rows, rows.drop(columns=["attack_actions", "heal_actions"])):
            result = _profile_table(df).iloc[0]
            self.assertEqual(result["Attacchi (%)"], "5.0")
            self.assertEqual(result["Att. se poss. (%)"], "10.0")
            self.assertEqual(result["Cure se poss. (%)"], "—")

    def test_shorter_reevaluation_replaces_all_profiles_and_classes_for_selected_seed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models" / "sz8"
            models.mkdir(parents=True)
            (models / "ppo_fase7_multiprofile_s42.zip").touch()
            logs = root / "logs"
            logs.mkdir()

            common = {"algorithm": "PPO", "grid_size": 8}
            archived = [
                {**common, "train_seed": 42, "eval_seed": 10010, "profile": "baseline", "job": "Mage"},
                {**common, "train_seed": 42, "eval_seed": 10010, "profile": "aggressive", "job": "Knight"},
                {**common, "train_seed": 123, "eval_seed": 10010, "profile": "aggressive", "job": "Knight"},
            ]
            class_log = logs / "profile_behavior_by_class.csv"
            profile_log = logs / "profile_behavior.csv"
            pd.DataFrame(archived).to_csv(class_log, index=False)
            pd.DataFrame(archived).drop(columns="job").to_csv(profile_log, index=False)
            fresh = {**common, "train_seed": 42, "eval_seed": 10000, "profile": "baseline", "job": "Priest"}

            def evaluate(*args, class_rows):
                class_rows.append(fresh)
                return [{key: value for key, value in fresh.items() if key != "job"}]

            with (
                patch("training.run_evaluation.evaluate_behavioral_profiles", side_effect=evaluate),
                patch("builtins.print"),
            ):
                main(["--profiles-only", "--eval-episodes", "1", "--seeds", "42",
                      "--results-dir", directory])

            expected = pd.DataFrame([archived[-1], fresh])
            pd.testing.assert_frame_equal(pd.read_csv(class_log), expected)
            pd.testing.assert_frame_equal(pd.read_csv(profile_log), expected.drop(columns="job"))

    def test_difficulty_softmax_propagation_and_report_outputs(self):
        with self.assertRaises(ValueError):
            BattleEnv(baseline_difficulty="invalid")

        env = BattleEnv(grid_size=8, max_turns=1, baseline_difficulty="hard")
        env.reset(seed=42)
        with patch(
            "training.environment.battle_env.execute_phase",
            return_value={"actions": []},
        ) as exec_phase:
            env._run_baseline_phase()
        self.assertEqual(exec_phase.call_args.kwargs["difficulty"], "hard")
        env.close()

        class AlwaysWait:
            def predict(self, observation, *, action_masks, deterministic):
                return 0, None

        baseline_rows = evaluate_heuristic_baseline(2, 10_000, 8, 2, enemy_difficulty="easy")
        self.assertEqual(len(baseline_rows), 2)
        self.assertTrue(all(r["difficulty"] == "easy" and r["temperature"] == 3.0 for r in baseline_rows))

        with patch("training.run_evaluation._load_agent", return_value=AlwaysWait()):
            agent_rows = evaluate_vs_difficulty(
                "PPO", Path("ppo.zip"), "fase7_multiprofile", 42, 2, 10_000,
                8, 2, "default", "cpu", profile_pool=ALL_PROFILES,
                difficulties=("easy", "hard"),
            )
        self.assertEqual([r["difficulty"] for r in agent_rows], ["easy", "easy", "hard", "hard"])

        df = pd.DataFrame(baseline_rows + agent_rows)
        with TemporaryDirectory() as directory:
            out = Path(directory)
            build_difficulty_table(8, df, out)
            plot_difficulty_softmax(df, out, 8)
            self.assertTrue((out / "tabella_6_difficolta_softmax.md").is_file())
            self.assertTrue((out / "tabella_6_difficolta_softmax.tex").is_file())
            self.assertTrue((out / "fig8_difficulty_softmax.png").is_file())
            self.assertTrue((out / "fig8_difficulty_softmax.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
