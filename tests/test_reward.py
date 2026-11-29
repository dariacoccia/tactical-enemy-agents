import unittest
from unittest.mock import patch

from training.environment.battle_env import BattleEnv
from training.environment.reward_system import RewardCalculator
from battle.Action import Action
from grid.Tile import Tile
from units.Unit import Unit


def make_unit(job, position, unit_id, team, profile="default"):
    unit = Unit(job, position, profile=profile)
    unit.id = unit_id
    unit.team = team
    return unit


class RewardTests(unittest.TestCase):
    def test_approach_reward_works_before_first_combat_after_three_complete_turns(self):
        actor = make_unit("Knight", (1, 1), 1, "ally")
        enemy = make_unit("Knight", (1, 7), 100, "enemy")
        grid = [[Tile("None", None) for _ in range(8)] for _ in range(8)]
        grid[1][1].unit_id, grid[1][7].unit_id = actor.id, enemy.id
        units = {"ally": [actor], "enemy": [enemy]}
        env = BattleEnv(grid_size=8, vs_baseline=False, approach_reward_weight=0.10)
        with patch.object(env.setup, "reset", return_value=(grid, {"units": units, "map_id": 1})):
            env.reset(seed=42)
        actions = env._legal_actions()
        approach = env._action_index((1, 3), 0)
        retreat = env._action_index((1, 0), 0)
        for turn in (1, 2, 3):
            env.turn_number = turn
            self.assertEqual(env._approach_reward(actor, actions[approach], actions), 0.0)
        env.turn_number = 4
        self.assertIsNone(env._last_damage_turn)
        self.assertAlmostEqual(env._approach_reward(actor, actions[approach], actions), 0.10)
        self.assertAlmostEqual(env._approach_reward(actor, actions[retreat], actions), -0.05)
        actor.hp = 4
        self.assertEqual(env._approach_reward(actor, actions[retreat], actions), 0.0)
        actor.hp = actor.job.base_stats.max_hp
        _, reward, _, _, info = env.step(approach)
        self.assertAlmostEqual(info["approach_reward"], 0.10)
        self.assertAlmostEqual(reward, 0.085)

    def test_damage_stops_approach_reward_and_reset_clears_it(self):
        actor = make_unit("Knight", (1, 1), 1, "ally")
        action = Action("move_only", (1, 3))
        actions = {0: action}
        env = BattleEnv(grid_size=8, approach_reward_weight=0.10)
        costs = {actor.position: 2, action.destination: 0}
        with patch("training.environment.battle_env.attack_approach_costs", return_value=costs):
            env.turn_number = 4
            self.assertAlmostEqual(env._approach_reward(actor, action, actions), 0.10)
            env._record_damage({"damage_dealt": 3, "damage_received": 0})
            for turn in (4, 5, 6, 7, 8):
                env.turn_number = turn
                self.assertEqual(env._approach_reward(actor, action, actions), 0.0)
            self.assertEqual(env._last_damage_turn, 4)
            env.approach_reward_weight = 0
            self.assertEqual(env._approach_reward(actor, action, actions), 0.0)
        env.reset(seed=42)
        self.assertIsNone(env._last_damage_turn)
        self.assertEqual(env.turn_number, 1)
        env.close()

    def test_attack_reward_uses_damage_fractions(self):
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 2), 100, "enemy")
        units = {"ally": [actor], "enemy": [enemy]}
        action = Action("attack", actor.position, target=enemy)
        outcome = {"damage_dealt": 9, "damage_received": 3, "healed": 0}

        reward = RewardCalculator("ally").compute_step_reward(
            actor, action, outcome, units
        )

        self.assertAlmostEqual(reward, -0.015 + 2.0 * 9 / 18 - 2.0 * 3 / 18)

    def test_staff_heal_uses_target_max_hp(self):
        priest = make_unit("Priest", (0, 0), 1, "ally")
        ally = make_unit("Knight", (0, 1), 2, "ally")
        enemy = make_unit("Knight", (3, 3), 100, "enemy")
        units = {"ally": [priest, ally], "enemy": [enemy]}
        action = Action("heal_staff", priest.position, target=ally)
        outcome = {"damage_dealt": 0, "damage_received": 0, "healed": 4}

        reward = RewardCalculator("ally").compute_step_reward(
            priest, action, outcome, units
        )

        self.assertAlmostEqual(reward, -0.015 + 1.5 * 4 / 18)

    def test_final_kill_adds_kill_and_win_rewards(self):
        actor = make_unit("Knight", (0, 0), 1, "ally")
        enemy = make_unit("Knight", (0, 2), 100, "enemy")
        enemy.hp = 0
        units = {"ally": [actor], "enemy": [enemy]}
        action = Action("attack", actor.position, target=enemy)
        outcome = {
            "damage_dealt": 18, "damage_received": 0, "healed": 0,
            "target_defeated": True,
        }

        reward = RewardCalculator("ally").compute_step_reward(
            actor, action, outcome, units
        )

        self.assertAlmostEqual(reward, -0.015 + 2.0 + 2.5 + 12.0)

    def test_tactical_position_reward_compares_safety_and_healing_terrain(self):
        safe, exposed, fort = (0, 4), (0, 3), (0, 5)
        actor = make_unit("Mage", safe, 1, "ally")
        actor.hp = 8
        enemy = make_unit("Knight", (0, 0), 100, "enemy")
        units = {"ally": [actor], "enemy": [enemy]}
        grid = [[Tile("None", None) for _ in range(8)] for _ in range(8)]
        grid[0][5] = Tile("Fort", None)
        for unit in (actor, enemy):
            row, col = unit.position
            grid[row][col].unit_id = unit.id

        env = BattleEnv(reward_profile="tactical", vs_baseline=False)
        with patch.object(env.setup, "reset", return_value=(grid, {"units": units, "map_id": 1})):
            env.reset(seed=42)

        for label, destination, expected_position, expected_hp, expected_reward in (
            ("attesa in sicurezza", None, safe, 8, -0.008),
            ("ingresso nella zona di minaccia", exposed, exposed, 8, -0.188),
            ("ritirata", safe, safe, 8, 0.172),
            ("ingresso sul forte", fort, fort, 8, 0.872),
            ("attesa sul forte", None, fort, 11, -0.008),
            ("uscita dal forte", safe, safe, 14, -0.858),
        ):
            with self.subTest(action=label):
                self.assertEqual(actor.hp, expected_hp)
                action = 0 if destination is None else env._action_index(destination, 0)
                _, reward, _, _, info = env.step(action)
                self.assertFalse(info["invalid_action"])
                self.assertEqual(actor.position, expected_position)
                self.assertEqual(actor.hp, expected_hp)
                self.assertAlmostEqual(reward, expected_reward)
                env.step(0)  # Opponent stays idle

    def test_opponent_phase_uses_each_defenders_profile(self):
        tactical = make_unit("Knight", (0, 0), 1, "ally", "tactical")
        aggressive = make_unit("Knight", (0, 2), 2, "ally", "aggressive")
        enemies = [
            make_unit("Knight", (0, 1), 100, "enemy"),
            make_unit("Knight", (0, 3), 101, "enemy"),
        ]
        calculator = RewardCalculator("ally")
        phase_actions = [
            {
                "unit": enemies[0],
                "action": Action("attack", enemies[0].position, target=tactical),
                "outcome": {"damage_dealt": 18, "damage_received": 0, "target_defeated": True},
            },
            {
                "unit": enemies[1],
                "action": Action("attack", enemies[1].position, target=aggressive),
                "outcome": {"damage_dealt": 2, "damage_received": 3, "actor_defeated": True},
            },
        ]

        result = calculator.compute_opponent_phase_reward(phase_actions)

        self.assertAlmostEqual(result, -2.6 - 3.5 - 0.7 * 2 / 18 + 3.2 * 3 / 18 + 3.5)

    def test_opponent_phase_applies_team_loss_once(self):
        env = BattleEnv(map_id=1, profile_pool=("default", "tactical", "aggressive"))
        env.reset(seed=42)
        attacker = env.units["enemy"][0]
        defenders = env.units["ally"]
        actions = []
        for defender in defenders:
            hp = defender.hp
            defender.hp = 0
            actions.append({
                "unit": attacker,
                "action": Action("attack", attacker.position, target=defender),
                "outcome": {"damage_dealt": hp, "damage_received": 0, "target_defeated": True},
            })

        with patch("training.environment.battle_env.execute_phase", return_value={"actions": actions}):
            reward = env._run_baseline_phase()

        self.assertAlmostEqual(reward, env.rewards.compute_opponent_phase_reward(actions) - 12.0)

    def test_tactical_fort_bonus_applies_to_threatened_fort_and_staff_heal_only(self):
        mage = make_unit("Mage", (0, 4), 1, "ally", "tactical")
        priest = make_unit("Priest", (0, 4), 3, "ally", "tactical")
        ally = make_unit("Knight", (0, 2), 2, "ally", "tactical")
        enemy = make_unit("Knight", (0, 0), 100, "enemy")
        units = {"ally": [mage, priest, ally], "enemy": [enemy]}
        grid = [[Tile("None", None) for _ in range(8)] for _ in range(8)]
        grid[0][3] = Tile("Fort", None)  # Inside enemy threat range (Knight mov=2 + range=1 -> margin <= 0)
        fort_terrain = grid[0][3].terrain

        calc = RewardCalculator("ally", profile="tactical")
        # Moving from safe (0,4 -> safety 0.12) to threatened Fort (0,3 -> terrain 0.84 + safety 0.06)
        shaping = calc.compute_spatial_shaping(mage, Action("move_only", (0, 3)), grid, units)
        self.assertAlmostEqual(shaping, (0.84 + 0.06) - 0.12)

        outcome_idle = {"damage_dealt": 0, "damage_received": 0, "healed": 0}
        wait_rew = calc.compute_step_reward(
            mage, Action("wait", (0, 3)), outcome_idle, units, destination_terrain=fort_terrain
        )
        move_rew = calc.compute_step_reward(
            mage, Action("move_only", (0, 3)), outcome_idle, units, destination_terrain=fort_terrain
        )
        self.assertAlmostEqual(wait_rew, -0.008)
        self.assertAlmostEqual(move_rew, -0.008)

        # Attacking from a Fort grants no extra bonus (avoids inflating attack_when_possible in tactical)
        outcome_atk = {"damage_dealt": 6, "damage_received": 0, "healed": 0}
        atk_plain = calc.compute_step_reward(
            mage, Action("attack", (0, 4), target=enemy), outcome_atk, units,
            destination_terrain=grid[0][4].terrain,
        )
        atk_fort = calc.compute_step_reward(
            mage, Action("attack", (0, 3), target=enemy), outcome_atk, units,
            destination_terrain=fort_terrain,
        )
        self.assertAlmostEqual(atk_fort, atk_plain)

        # Staff healing from a Fort under tactical profile gets +0.12 extra over a plain tile
        outcome_heal = {"damage_dealt": 0, "damage_received": 0, "healed": 6}
        heal_plain = calc.compute_step_reward(
            priest, Action("heal_staff", (0, 4), target=ally), outcome_heal, units,
            destination_terrain=grid[0][4].terrain,
        )
        heal_fort = calc.compute_step_reward(
            priest, Action("heal_staff", (0, 3), target=ally), outcome_heal, units,
            destination_terrain=fort_terrain,
        )
        self.assertAlmostEqual(heal_fort - heal_plain, 0.12)

        # Default profile on the same Fort does not receive the tactical bonus
        priest.profile = "default"
        heal_default_plain = calc.compute_step_reward(
            priest, Action("heal_staff", (0, 4), target=ally), outcome_heal, units,
            destination_terrain=grid[0][4].terrain,
        )
        heal_default_fort = calc.compute_step_reward(
            priest, Action("heal_staff", (0, 3), target=ally), outcome_heal, units,
            destination_terrain=fort_terrain,
        )
        self.assertAlmostEqual(heal_default_fort, heal_default_plain)


if __name__ == "__main__":
    unittest.main()
