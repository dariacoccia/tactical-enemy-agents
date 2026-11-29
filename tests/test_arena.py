import unittest
from unittest.mock import call, patch

import numpy as np
import pandas as pd

from training.environment.battle_env import BattleEnv
from training.environment.arena_eval import ArenaMatch, evaluate_arena, play_match, play_match_with_stats
from training.environment import arena_eval, battle_env
from training.DQN.DQN_agent import DQNConfig, MaskedDQNAgent
from training.generate_report import _arena_engagement_table
from grid.Tile import Tile
from units.Unit import Unit


class ArenaModeTests(unittest.TestCase):
    def test_arena_reset_does_not_run_baseline_even_for_enemy(self):
        env = BattleEnv(grid_size=8, map_id=1, agent_team="enemy", vs_baseline=False)
        with patch.object(battle_env, "execute_phase") as mock_baseline:
            obs, info = env.reset(seed=42)

        mock_baseline.assert_not_called()
        self.assertEqual(env.agent_team, "enemy")
        self.assertEqual(env.opponent_team, "ally")
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(info["turn"], 1)

    def test_arena_alternates_teams_without_baseline(self):
        env = BattleEnv(grid_size=8, map_id=1, agent_team="ally", vs_baseline=False)
        env.reset(seed=42)

        with patch.object(battle_env, "execute_phase") as mock_baseline:
            # Complete the entire 'ally' phase by waiting (action 0)
            steps = 0
            while env.agent_team == "ally":
                obs, reward, terminated, truncated, info = env.step(0)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertFalse(terminated or truncated)
                steps += 1
                self.assertLessEqual(steps, 10)

            # Now 'enemy' must act within turn 1 without calling the heuristic
            mock_baseline.assert_not_called()
            self.assertEqual(env.agent_team, "enemy")
            self.assertEqual(env.opponent_team, "ally")
            self.assertEqual(env.turn_number, 1)
            self.assertIsNotNone(env.current_actor)
            self.assertEqual(env.current_actor.team, "enemy")

    def test_arena_turn_increment_and_terminal_draw(self):
        env = BattleEnv(
            grid_size=8, map_id=1, agent_team="ally", max_turns=2, vs_baseline=False
        )
        env.reset(seed=42)

        # Turn 1: ally -> enemy -> start of turn 2
        while env.turn_number == 1:
            _, _, terminated, truncated, _ = env.step(0)
            self.assertFalse(terminated)
            self.assertFalse(truncated)

        self.assertEqual(env.turn_number, 2)
        self.assertEqual(env.agent_team, "ally")

        # Turn 2: ally -> enemy -> end of turn 2 (max_turns=2 -> draw)
        for _ in range(20):
            _, _, terminated, truncated, info = env.step(0)
            if terminated or truncated:
                break
        else:
            self.fail("L'episodio in modalità arena non si è concluso al limite dei turni")

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["winner"], "draw")
        self.assertTrue(info["turn_limit_reached"])

    def test_arena_opened_by_enemy_plays_both_phases_before_draw(self):
        env = BattleEnv(
            grid_size=8, map_id=1, agent_team="enemy", max_turns=1, vs_baseline=False
        )
        env.reset(seed=42)
        expected_actors = [
            team
            for team in ("enemy", "ally")
            for unit in env.units[team]
            if unit.alive
        ]

        for index, team in enumerate(expected_actors):
            with self.subTest(step=index, team=team):
                self.assertEqual(env.current_actor.team, team)
                _, _, terminated, truncated, info = env.step(0)
                is_final_step = index == len(expected_actors) - 1
                self.assertEqual(terminated, is_final_step)
                self.assertFalse(truncated)
                self.assertEqual(info["turn"], 1)
                self.assertEqual(info["winner"], "draw" if is_final_step else None)

    def test_enemy_victory_uses_enemy_perspective_and_selected_profile(self):
        ally = Unit("Mage", (0, 0))
        ally.id, ally.team, ally.hp = 1, "ally", 1
        enemy = Unit("Knight", (0, 1))
        enemy.id, enemy.team = 100, "enemy"
        units = {"ally": [ally], "enemy": [enemy]}
        grid = [[Tile("None", None) for _ in range(8)] for _ in range(8)]
        grid[0][0].unit_id = ally.id
        grid[0][1].unit_id = enemy.id

        env = BattleEnv(reward_profile="tactical", max_turns=1, vs_baseline=False)
        with patch.object(env.setup, "reset", return_value=(grid, {"units": units, "map_id": 1})):
            env.reset(seed=42)

        self.assertEqual(ally.profile, "tactical")
        self.assertEqual(enemy.profile, "tactical")
        env.step(0)
        self.assertIs(env.current_actor, enemy)

        attack = env._action_index(enemy.position, 2)
        self.assertTrue(env.action_masks()[attack])
        with patch.object(env._rng, "randrange", return_value=0):
            _, reward, terminated, truncated, info = env.step(attack)

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["winner"], "enemy")
        self.assertFalse(info["turn_limit_reached"])
        self.assertAlmostEqual(reward, -0.008 + 1.5 / 16 + 2.0 + 12.0)

    def test_arena_reset_restores_initial_team_after_enemy_turn(self):
        env = BattleEnv(grid_size=8, map_id=1, agent_team="ally", vs_baseline=False)
        env.reset(seed=42)

        while env.agent_team == "ally":
            env.step(0)
        self.assertEqual(env.agent_team, "enemy")

        env.reset(seed=43)
        self.assertEqual(env.agent_team, "ally")
        self.assertEqual(env.opponent_team, "enemy")
        self.assertEqual(env.turn_number, 1)

    def test_play_match_is_deterministic_with_same_seed(self):
        env = BattleEnv(grid_size=8, map_id=1, max_turns=15, vs_baseline=False)
        model_a = MaskedDQNAgent(env, DQNConfig(seed=10), device="cpu")
        model_b = MaskedDQNAgent(env, DQNConfig(seed=20), device="cpu")

        first_outcome = play_match(env, model_a, model_b, seed=123)
        second_outcome = play_match(env, model_a, model_b, seed=123)

        self.assertEqual(first_outcome, second_outcome)
        self.assertIn(first_outcome[0], ("ally", "enemy", "draw"))
        self.assertGreaterEqual(first_outcome[1], 1)

    def test_evaluate_arena_rejects_unpaired_episode_counts(self):
        with patch.object(arena_eval, "play_match_with_stats") as match:
            for episodes in (0, 1, 5):
                with self.subTest(episodes=episodes):
                    with self.assertRaisesRegex(ValueError, "pari e almeno 2"):
                        evaluate_arena(None, None, None, episodes=episodes, start_seed=100)
        match.assert_not_called()

    def test_evaluate_arena_pairs_each_seed_on_both_sides(self):
        env = BattleEnv(vs_baseline=False)
        model_a, model_b = object(), object()
        result = ArenaMatch("ally", 3, 1, 2, 1, 0, False)
        with patch.object(arena_eval, "play_match_with_stats", return_value=result) as match:
            results, _, _ = evaluate_arena(env, model_a, model_b, episodes=4, start_seed=100)

        self.assertCountEqual(match.call_args_list, [
            call(env, model_a, model_b, 100),
            call(env, model_a, model_b, 101),
            call(env, model_b, model_a, 100),
            call(env, model_b, model_a, 101),
        ])
        self.assertEqual(results, {"model_a": 2, "model_b": 2})

    def test_match_counts_a_missed_attack_before_the_turn_advances(self):
        env = BattleEnv(max_turns=2, vs_baseline=False)
        ally, enemy = Unit("Knight", (0, 0)), Unit("Knight", (0, 1))
        ally.id, ally.team = 1, "ally"
        enemy.id, enemy.team = 100, "enemy"
        grid = [[Tile("None", None) for _ in range(8)] for _ in range(8)]
        grid[0][0].unit_id, grid[0][1].unit_id = ally.id, enemy.id

        class Wait:
            def predict(self, observation, *, action_masks, deterministic):
                return 0, None

        class AttackOnFirstTurn:
            def predict(self, observation, *, action_masks, deterministic):
                if env.turn_number == 1:
                    return env._action_index(enemy.position, 2), None
                return 0, None

        with (
            patch.object(env.setup, "reset", return_value=(grid, {
                "units": {"ally": [ally], "enemy": [enemy]}, "map_id": 1,
            })),
            patch("classes.battle.Action.resolve_combat", return_value=(0, 0)) as combat,
        ):
            result = play_match_with_stats(env, Wait(), AttackOnFirstTurn(), seed=42)
            no_attack = play_match_with_stats(env, Wait(), Wait(), seed=42)

        combat.assert_called_once()
        self.assertEqual(result, ArenaMatch("draw", 2, 1, 1, 0, 1, True, last_attack_turn=1))
        self.assertEqual(no_attack, ArenaMatch("draw", 2, 1, None, 0, 0, True))

    def test_engagement_report_excludes_legacy_rows_and_handles_early_draws(self):
        fields = ["outcome", "first_attack_turn", "ally_attacks", "enemy_attacks", "turn_limit_reached"]
        arena = pd.DataFrame([
            ("Draw", None, None, None, None),
            ("Draw", None, 0, 0, 1),
            ("Draw", 6, 0, 2, 1),
            ("Draw", 2, 1, 2, 0),
            ("PPO", 4, 2, 0, 0),
        ], columns=fields).assign(side_config="PPO_ally_vs_DQN_enemy")

        total = _arena_engagement_table(arena).iloc[-1]
        self.assertEqual(total["Partite"], 4)
        self.assertEqual(total["Pareggi senza att."], 1)
        self.assertEqual(total["Pareggi con att."], 2)
        self.assertEqual(total["Con att. al limite"], 1)
        self.assertEqual(total["1° att. (turno)"], "4")
        self.assertEqual(total["Att. medi Ally"], "0.8")
        self.assertEqual(total["Att. medi Enemy"], "1.0")

        measured = arena.assign(turns=[30, 30, 30, 15, 12], last_attack_turn=[None, None, 20, 3, 10])
        self.assertEqual(_arena_engagement_table(measured).iloc[-1]["Senza att. negli ultimi 10"], "1/1")

    def test_evaluate_arena_side_swapping_mirror_match(self):
        env = BattleEnv(grid_size=8, map_id=1, max_turns=10, vs_baseline=False)
        agent = MaskedDQNAgent(env, DQNConfig(seed=42), device="cpu")

        results, by_side, avg_turns = evaluate_arena(
            env, agent, agent, episodes=4, start_seed=100
        )

        total_games = results["model_a"] + results["model_b"] + results["draw"]
        self.assertEqual(total_games, 4)
        self.assertEqual(sum(by_side["A_ally_vs_B_enemy"].values()), 2)
        self.assertEqual(sum(by_side["B_ally_vs_A_enemy"].values()), 2)
        self.assertGreaterEqual(avg_turns, 1.0)


if __name__ == "__main__":
    unittest.main()
