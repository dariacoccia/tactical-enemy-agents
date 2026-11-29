# -*- coding: utf-8 -*-
# Adapter for running RL opponents (PPO and DQN) inside play_test.py

from __future__ import annotations

from pathlib import Path
import random

from classes.battle.Action import Action, decide_action
from training.environment.battle_env import BattleEnv, PROFILE_ENCODING

PLAY_DIR = Path(__file__).resolve().parent
ROOT_DIR = PLAY_DIR.parent

OPPONENT_CHOICES = ("Baseline", "PPO", "DQN")
PROFILE_LABELS_IT = {
    "default": "Default",
    "tactical": "Tactical",
    "aggressive": "Aggressive",
    "misto": "Misto (squadra)",
}

# Mapping (grid_size, algo) -> candidate checkpoint filenames in priority order
MODEL_FILENAMES: dict[int, dict[str, tuple[str, ...]]] = {
    8: {
        "PPO": ("ppo_fase7_multiprofile_s31415.zip", "test_ppo_sz8.zip"),
        "DQN": ("dqn_fase7_multiprofile_s123.pt", "test_dqn_sz8.pt"),
    },
    10: {
        "PPO": ("ppo_fase7_multiprofile_s999.zip", "test_ppo_sz10.zip"),
        "DQN": ("dqn_fase7_multiprofile_s123.pt", "test_dqn_sz10.pt"),
    },
}


# Returns the checkpoint path for (algo, grid_size), or None if unavailable
def resolve_model_path(algo: str, grid_size: int) -> Path | None:
    filenames = MODEL_FILENAMES.get(grid_size, {}).get(algo)
    if not filenames:
        return None
    for filename in filenames:
        for base in (PLAY_DIR / "models", ROOT_DIR / "results" / "models"):
            candidate = base / f"sz{grid_size}" / filename
            if candidate.exists():
                return candidate
    return None


# Returns grid sizes supported by the selected opponent
def supported_sizes_for(opponent: str) -> tuple[int, ...]:
    if opponent == "Baseline":
        return ()
    return tuple(
        size for size in sorted(MODEL_FILENAMES)
        if resolve_model_path(opponent, size) is not None
    )


# Assigns behavioral profiles to AI-controlled units
def assign_team_profiles(units_list: list, profile_choice: str, rng: random.Random) -> None:
    if profile_choice in PROFILE_ENCODING:
        for unit in units_list:
            unit.profile = profile_choice
        return

    pool = tuple(PROFILE_ENCODING)
    n = len(units_list)
    profiles = list(pool) * (n // len(pool))
    profiles += rng.sample(pool, n % len(pool))
    rng.shuffle(profiles)
    for unit, prof in zip(units_list, profiles):
        unit.profile = prof


# Handles cached loading and inference for PPO/DQN opponent checkpoints
class ModelOpponentManager:

    def __init__(self):
        self._envs: dict[int, BattleEnv] = {}
        self._models: dict[tuple[str, int], object] = {}

    def _get_env(self, grid_size: int) -> BattleEnv:
        env = self._envs.get(grid_size)
        if env is None:
            env = BattleEnv(grid_size=grid_size, vs_baseline=True)
            self._envs[grid_size] = env
        return env

    def get_model(self, algo: str, grid_size: int):
        key = (algo, grid_size)
        model = self._models.get(key)
        if model is not None:
            return model

        path = resolve_model_path(algo, grid_size)
        if path is None:
            raise FileNotFoundError(
                f"Nessun modello {algo} disponibile per la griglia {grid_size}x{grid_size}."
            )

        env = self._get_env(grid_size)
        if algo == "PPO":
            from training.PPO.PPO_agent import load_checkpoint
            model = load_checkpoint(path, env=env, device="cpu")
        elif algo == "DQN":
            from training.DQN.DQN_agent import MaskedDQNAgent
            model = MaskedDQNAgent.load(path, env=env, device="cpu")
        else:
            raise ValueError(f"Algoritmo non supportato: {algo}")

        self._models[key] = model
        return model

    # Returns the Action chosen by the active opponent (Baseline, PPO, or DQN)
    def choose_action(
        self,
        *,
        opponent: str,
        grid,
        units: dict[str, list],
        actor,
        opponent_team: str,
        player_team: str,
        turn_number: int,
        max_turns: int,
        rng: random.Random,
    ) -> Action:
        if opponent == "Baseline":
            actor.search(grid, units)
            return decide_action(actor, grid, units, rng=rng)

        import torch

        grid_size = len(grid)
        env = self._get_env(grid_size)
        model = self.get_model(opponent, grid_size)

        # Synchronize BattleEnv state with the current live match
        env.grid = grid
        env.units = units
        env.agent_team = opponent_team
        env.opponent_team = player_team
        env.max_turns = max(1, int(max_turns))
        env.turn_number = min(int(turn_number), env.max_turns)
        env._order = [actor]
        env._order_index = 0
        env._terminated = False
        env._pending_terminal = False
        env._cached_legal_actions = None
        env._cache_static_terrain()

        obs = env._observation()
        mask = env.action_masks()
        with torch.inference_mode():
            action_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
        legal_actions = env._legal_actions()
        return legal_actions.get(int(action_idx), legal_actions[0])
