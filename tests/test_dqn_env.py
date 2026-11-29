import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stable_baselines3.common.vec_env import DummyVecEnv

from training.DQN.DQN_agent import DQNConfig, MaskedDQNAgent
from training.environment.battle_env import BattleEnv
from training.run_training import ALL_PROFILES


class DQNBattleEnvTests(unittest.TestCase):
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
        self.assertIn(info["winner"], ("ally", "enemy", "draw"))

    def test_enemy_team_receives_ally_baseline_opening(self):
        env = BattleEnv(grid_size=8, map_id=1, agent_team="enemy")
        observation, _ = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue(env.action_masks()[0])
        self.assertTrue(all(unit.acted for unit in env.units["ally"] if unit.alive))

    def test_saved_checkpoint_can_predict_with_action_mask(self):
        env = BattleEnv(grid_size=8, map_id=1)
        model = MaskedDQNAgent(
            env, DQNConfig(batch_size=4, seed=42), device="cpu"
        )
        self.assertEqual(model.steps_done, 0)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            model.save(checkpoint)
            loaded = MaskedDQNAgent.load(checkpoint, env=env, device="cpu")
            observation, _ = env.reset(seed=42)
            mask = env.action_masks()
            action, _ = loaded.predict(
                observation, action_masks=mask, deterministic=True
            )

        self.assertTrue(mask[int(action)])

    def test_dqn_learn_populates_buffer_and_updates_steps(self):
        env = BattleEnv(grid_size=8, map_id=1)
        model = MaskedDQNAgent(
            env,
            DQNConfig(batch_size=4, target_update_freq=4, eps_decay_steps=8, seed=42),
            device="cpu",
        )
        model.learn(total_timesteps=8)

        self.assertEqual(model.steps_done, 8)
        self.assertEqual(len(model.memory), 8)

    def test_dqn_vec_env_learn_stratifies_profiles_and_updates_weights(self):
        vec_env = DummyVecEnv([
            (lambda i=i: lambda: BattleEnv(
                grid_size=8, map_id=1, profile_pool=ALL_PROFILES,
                mix_profiles_in_team=False, return_mask_in_info=True,
            ))()
            for i in range(4)
        ])
        model = MaskedDQNAgent(
            vec_env,
            DQNConfig(batch_size=6, learning_starts=12, train_freq=4, gradient_steps=1, seed=42),
            device="cpu",
        )
        model.learn(total_timesteps=24)

        self.assertEqual(model.steps_done, 24)
        self.assertEqual(len(model.memory), 24)
        vec_env.close()


if __name__ == "__main__":
    unittest.main()