import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch

from classes.grid.Map import DB_Maps
from training.DQN.DQN_agent import DQNConfig, MaskedDQNAgent
from training.PPO.PPO_agent import PPOConfig, create_ppo, load_checkpoint
from training.environment.battle_env import BattleEnv
from training.run_training import ALL_PROFILES, DEFAULT_TRAIN_SEEDS, EpisodeMetricsWrapper


class PPOBattleEnvTests(unittest.TestCase):
    def test_reset_is_seeded_and_observation_is_valid(self):
        env = BattleEnv(grid_size=8, map_id=1)
        first, info = env.reset(seed=42)
        first_mask = env.action_masks()
        second, _ = env.reset(seed=42)

        self.assertEqual(info["map_id"], 1)
        self.assertTrue(env.observation_space.contains(first))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_mask, env.action_masks())
        self.assertEqual(first_mask.shape, (env.action_space.n,))
        self.assertTrue(first_mask[0])
        self.assertGreater(first_mask.sum(), 1)

    def test_masked_move_updates_unit_and_grid(self):
        env = BattleEnv(grid_size=8, map_id=1)
        env.reset(seed=42)
        actor = env.current_actor
        start = actor.position
        destination = next(pos for pos in actor.walkable if pos != start)
        action = env._action_index(destination, 0)
        self.assertTrue(env.action_masks()[action])

        observation, reward, terminated, truncated, info = env.step(action)

        self.assertEqual(actor.position, destination)
        self.assertIsNone(env.grid[start[0]][start[1]].unit_id)
        self.assertEqual(env.grid[destination[0]][destination[1]].unit_id, actor.id)
        self.assertEqual(info["action_type"], "move_only")
        self.assertFalse(info["invalid_action"])
        self.assertTrue(env.observation_space.contains(observation))
        self.assertIsInstance(reward, float)
        self.assertFalse(terminated or truncated)

    def test_unmasked_action_becomes_penalized_wait(self):
        env = BattleEnv(grid_size=8, map_id=1)
        env.reset(seed=42)
        actor = env.current_actor
        start = actor.position
        invalid = int(np.flatnonzero(~env.action_masks())[0])

        _, reward, _, _, info = env.step(invalid)

        self.assertEqual(actor.position, start)
        self.assertEqual(info["action_type"], "wait")
        self.assertTrue(info["invalid_action"])
        self.assertLess(reward, 0)

    def test_action_masks_and_step_share_search_only_for_current_decision(self):
        env = BattleEnv(grid_size=8, map_id=1, vs_baseline=False)
        env.reset(seed=42)
        first_actor = env.current_actor

        with patch.object(first_actor, "search", wraps=first_actor.search) as search:
            first_mask = env.action_masks()
            np.testing.assert_array_equal(env.action_masks(), first_mask)
            _, _, _, _, info = env.step(0)
            self.assertEqual(info["actor_id"], first_actor.id)
            search.assert_called_once_with(env.grid, env.units, include_approach=False)

        next_actor = env.current_actor
        self.assertIsNot(next_actor, first_actor)
        with patch.object(next_actor, "search", wraps=next_actor.search) as search:
            env.action_masks()
            search.assert_called_once()

        env.reset(seed=42)
        reset_actor = env.current_actor
        with patch.object(reset_actor, "search", wraps=reset_actor.search) as search:
            np.testing.assert_array_equal(env.action_masks(), first_mask)
            search.assert_called_once()

    def test_baseline_phase_and_turn_limit(self):
        env = BattleEnv(grid_size=8, map_id=1, max_turns=1)
        observation, _ = env.reset(seed=42)
        for _ in range(6):
            observation, _, terminated, truncated, info = env.step(0)
            self.assertTrue(env.observation_space.contains(observation))
            if terminated or truncated:
                break
        else:
            self.fail("La fase baseline o il limite dei turni non termina l'episodio")
        self.assertEqual(info["winner"], "draw")
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_self_play_recomputes_actions_for_each_unit(self):
        env = BattleEnv(
            grid_size=8, map_id=1, self_play_prob=1.0,
            reward_profile="aggressive", opponent_reward_profile="tactical",
        )

        def first_move(observation, *, action_masks, deterministic):
            self.assertEqual(observation[env.profile_observation_index], 0.5)
            return int(np.flatnonzero(action_masks)[1]), None

        env.opponent_model = Mock()
        env.opponent_model.predict.side_effect = first_move
        env.reset(seed=42)

        for _ in env.units["ally"]:
            env.step(0)

        enemies = [unit for unit in env.units["enemy"] if unit.alive]
        self.assertEqual(env.opponent_model.predict.call_count, len(enemies))
        self.assertEqual(len({unit.position for unit in enemies}), len(enemies))
        for unit in enemies:
            row, col = unit.position
            self.assertEqual(env.grid[row][col].unit_id, unit.id)
        self.assertEqual(env.current_actor.team, "ally")
        self.assertNotIn(env.current_actor.position, {unit.position for unit in enemies})
        self.assertEqual(env._observation()[env.profile_observation_index], 1.0)

    def test_enemy_team_receives_ally_baseline_opening(self):
        env = BattleEnv(grid_size=8, map_id=1, agent_team="enemy")
        observation, _ = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue(env.action_masks()[0])
        self.assertTrue(all(unit.acted for unit in env.units["ally"] if unit.alive))

    def test_reset_can_choose_side_for_one_episode(self):
        env = BattleEnv(grid_size=8, map_id=1, profile_pool=ALL_PROFILES)
        env.reset(seed=42, options={"agent_team": "enemy", "unit_profiles": {100: "aggressive"}})
        self.assertEqual(env.current_actor.team, "enemy")
        self.assertEqual(env.units["enemy"][0].profile, "aggressive")
        self.assertTrue(all(unit.acted for unit in env.units["ally"] if unit.alive))

        env.reset(seed=42)
        self.assertEqual(env.current_actor.team, "ally")
        self.assertTrue(all(not unit.acted for unit in env.units["enemy"] if unit.alive))
        self.assertTrue(all(unit.profile == "default" for unit in env.units["enemy"]))

    def test_saved_checkpoint_can_predict_with_action_mask(self):
        env = BattleEnv(grid_size=8, map_id=1)
        model = create_ppo(env, PPOConfig(n_steps=8, batch_size=4, seed=42))
        self.assertEqual(model.num_timesteps, 0)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.zip"
            model.save(checkpoint)
            loaded = load_checkpoint(checkpoint.with_suffix(""), env=env)
            observation, _ = env.reset(seed=42)
            mask = env.action_masks()
            action, _ = loaded.predict(observation, action_masks=mask)

        self.assertTrue(mask[int(action)])

    def test_only_active_profile_directly_conditions_both_action_heads(self):
        env = BattleEnv(grid_size=8, map_id=1, profile_pool=ALL_PROFILES)
        env.reset(seed=42)
        actor, first_unit = env.current_actor, env.units["ally"][0]
        self.assertIsNot(actor, first_unit)
        mask = env.action_masks()
        expected_actions = np.flatnonzero(mask)[:3]
        ppo = create_ppo(env, PPOConfig(n_steps=8, batch_size=4, seed=42), device="cpu")
        dqn = MaskedDQNAgent(env, DQNConfig(seed=42), device="cpu")
        heads = [ppo.policy.action_net, dqn.q_net.advantage_stream[-1]]
        with torch.no_grad():
            for head in heads:
                head.weight.zero_()
                head.bias.zero_()
                for column, action in enumerate(expected_actions):
                    head.weight[action, -3 + column] = 4.0
                head.bias[np.flatnonzero(~mask)[0]] = 10.0

        for profile, expected_action in zip(ALL_PROFILES, expected_actions):
            with self.subTest(profile=profile):
                actor.profile = profile
                first_unit.profile = next(name for name in ALL_PROFILES if name != profile)
                profiled_obs = env._observation()
                np.testing.assert_array_equal(mask, env.action_masks())
                for model in (ppo, dqn):
                    action, _ = model.predict(profiled_obs, action_masks=mask, deterministic=True)
                    self.assertEqual(int(action), expected_action)
                tensor, _ = ppo.policy.obs_to_tensor(profiled_obs)
                with torch.no_grad():
                    selected, _, log_prob = ppo.policy(tensor, deterministic=True, action_masks=mask)
                    _, recomputed, _ = ppo.policy.evaluate_actions(tensor, selected, action_masks=mask)
                self.assertEqual(int(selected.item()), expected_action)
                torch.testing.assert_close(log_prob, recomputed)

    def test_scoped_override_and_profiles_stay_fixed_until_reset(self):
        env = BattleEnv(map_id=1, profile_pool=ALL_PROFILES)
        env.reset(seed=42)
        unit = env.units["ally"][0]
        override = next(profile for profile in ALL_PROFILES if profile != unit.profile)
        original_profiles = {member.id: member.profile for member in env.units["ally"]}
        env.reset(seed=42, options={"unit_profiles": {unit.id: override}})
        expected_profiles = {**original_profiles, unit.id: override}
        for _ in range(len(env.units["ally"])):
            actor = env.current_actor
            _, _, _, _, info = env.step(0)
            self.assertEqual(info["actor_profile"], expected_profiles[actor.id])
        self.assertEqual({u.id: u.profile for u in env.units["ally"]}, expected_profiles)
        self.assertTrue(all(u.profile == "default" for u in env.units["enemy"]))
        env.reset(seed=42)
        self.assertEqual({u.id: u.profile for u in env.units["ally"]}, original_profiles)

    def test_homogeneous_team_profiles_when_mix_disabled(self):
        env = BattleEnv(map_id=1, profile_pool=ALL_PROFILES, mix_profiles_in_team=False)
        seen = set()
        for seed in range(42, 72):
            env.reset(seed=seed)
            team_profiles = {u.profile for u in env.units[env.agent_team]}
            self.assertEqual(len(team_profiles), 1)
            seen.update(team_profiles)
        self.assertEqual(seen, set(ALL_PROFILES))
        env.close()

    def test_training_pairs_initial_scenarios_for_five_seeds(self):
        def lineup(env):
            return [
                (u.id, u.job_ID, u.profile, u.position)
                for members in env.unwrapped.units.values() for u in members
            ]

        first_seeds = set()
        for seed in DEFAULT_TRAIN_SEEDS:
            sides = ("enemy", "ally") if seed % 2 else ("ally", "enemy")
            ppo, dqn = [
                EpisodeMetricsWrapper(
                    BattleEnv(profile_pool=ALL_PROFILES, max_turns=1),
                    algo, 8, "fase7_multiprofile", seed,
                )
                for algo in ("PPO", "DQN")
            ]
            for episode, team in enumerate(sides * 2):
                ppo_obs, ppo_info = ppo.reset()
                dqn_obs, dqn_info = dqn.reset()
                self.assertEqual(ppo_info["map_id"], dqn_info["map_id"])
                self.assertEqual(ppo.scenario_seed, dqn.scenario_seed)
                self.assertEqual(ppo.unwrapped.agent_team, team)
                self.assertEqual(dqn.unwrapped.agent_team, team)
                self.assertEqual(lineup(ppo), lineup(dqn))
                np.testing.assert_array_equal(ppo_obs, dqn_obs)
                profiles = [unit.profile for unit in ppo.unwrapped.units[team]]
                self.assertEqual(set(profiles), set(ALL_PROFILES))
                if episode == 0:
                    first_seeds.add(ppo.scenario_seed)
                for env in (ppo, dqn):
                    while True:
                        action = 0 if env is ppo else int(np.flatnonzero(env.action_masks())[-1])
                        _, _, done, truncated, info = env.step(action)
                        if done or truncated:
                            break
                    record = env.records[-1]
                    self.assertEqual(record["episode"], episode + 1)
                    self.assertEqual(record["agent_team"], team)
                    self.assertEqual(record["win"], int(info["winner"] == team))
                    self.assertEqual(record["loss"], int(info["winner"] == env.unwrapped.opponent_team))
            ppo.close()
            dqn.close()
        self.assertGreaterEqual(len(first_seeds), 5)

    def test_arena_balances_profiles_on_both_sides_for_each_grid_size(self):
        for size in DB_Maps:
            with self.subTest(size=size):
                env = BattleEnv(grid_size=size, vs_baseline=False, profile_pool=ALL_PROFILES)
                env.reset(seed=42)
                previous = {
                    team: [(u.id, u.profile) for u in units]
                    for team, units in env.units.items()
                }
                for members in env.units.values():
                    distribution = Counter(u.profile for u in members)
                    self.assertEqual(set(distribution), set(ALL_PROFILES))
                    self.assertLessEqual(max(distribution.values()) - min(distribution.values()), 1)
                for _ in env.units["ally"]:
                    env.step(0)
                self.assertEqual(env.agent_team, "enemy")
                self.assertEqual(previous, {
                    team: [(u.id, u.profile) for u in units]
                    for team, units in env.units.items()
                })
                env.close()


if __name__ == "__main__":
    unittest.main()
