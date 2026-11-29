from __future__ import annotations

import random
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from stable_baselines3.common.vec_env import VecEnv

from training.environment.battle_env import PROFILE_ENCODING
from training.profile_features import (
    active_profile_indicators,
    mask_profile_features,
)


@dataclass(frozen=True)
class DQNConfig:
    learning_rate: float = 1.0e-4
    gamma: float = 0.995
    batch_size: int = 128
    buffer_capacity: int = 90_000
    learning_starts: int = 2_000
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_freq: int = 1_000
    tau: float = 0.005
    eps_start: float = 1.0
    eps_end: float = 0.03
    eps_decay_steps: int = 40_000
    seed: int | None = None
    stream_width: int = 256


def _apply_film(hidden: torch.Tensor, film_layer: nn.Linear, indicators: torch.Tensor) -> torch.Tensor:
    scale_delta, shift = film_layer(indicators).chunk(2, dim=1)
    return hidden * (1.0 + torch.tanh(scale_delta)) + shift


def _init_film(layer: nn.Linear) -> None:
    nn.init.zeros_(layer.weight)


# Dueling DQN architecture with LayerNorm and multi-layer FiLM profile conditioning
class TacticalQNetwork(nn.Module):

    def __init__(
        self, obs_length: int, action_dim: int, *, profile_index=None, team_slots=None,
        stream_width: int = 256,
    ):
        super().__init__()
        self.profile_index = profile_index
        self.team_slots = team_slots
        n_profiles = len(PROFILE_ENCODING) if profile_index is not None else 0

        self.feature = nn.Sequential(
            nn.Linear(obs_length, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
        )
        if profile_index is not None:
            self.film_1 = nn.Linear(n_profiles, 2 * 256, bias=False)
            self.film_2 = nn.Linear(n_profiles, 2 * 256, bias=False)
            self.film_val = nn.Linear(n_profiles, 2 * stream_width, bias=False)
            self.film_adv = nn.Linear(n_profiles, 2 * stream_width, bias=False)
            for layer in (self.film_1, self.film_2, self.film_val, self.film_adv):
                _init_film(layer)

        self.value_stream = nn.Sequential(
            nn.Linear(256, stream_width),
            nn.ReLU(),
            nn.Linear(stream_width, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, stream_width),
            nn.ReLU(),
            nn.Linear(stream_width + n_profiles, action_dim),
        )

    def forward(self, x, mask=None):
        if self.profile_index is None:
            feat = self.feature(x)
            value = self.value_stream(feat)
            advantage = self.advantage_stream(feat)
        else:
            indicators = active_profile_indicators(x, self.profile_index, self.team_slots)
            h = mask_profile_features(x, self.profile_index, self.team_slots)
            h = self.feature[:3](h)
            h = _apply_film(h, self.film_1, indicators)
            h = self.feature[3:](h)
            feat = _apply_film(h, self.film_2, indicators)

            val_latent = self.value_stream[1](self.value_stream[0](feat))
            val_latent = _apply_film(val_latent, self.film_val, indicators)
            value = self.value_stream[2](val_latent)

            adv_latent = self.advantage_stream[1](self.advantage_stream[0](feat))
            adv_latent = _apply_film(adv_latent, self.film_adv, indicators)
            advantage = self.advantage_stream[2](torch.cat((adv_latent, indicators), dim=1))
        if mask is not None:
            valid_float = mask.float()
            denom = valid_float.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_adv = (advantage * valid_float).sum(dim=1, keepdim=True) / denom
        else:
            mean_adv = advantage.mean(dim=1, keepdim=True)
        return value + (advantage - mean_adv)


# Contiguous ring buffer backed by preallocated NumPy arrays
class _RingBucket:

    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))
        self.ptr = 0
        self.size = 0
        self._allocated = False
        self.states = None
        self.masks = None
        self.actions = None
        self.rewards = None
        self.next_states = None
        self.next_masks = None
        self.dones = None

    def _allocate(self, obs_dim: int, action_dim: int) -> None:
        self.states = np.empty((self.capacity, obs_dim), dtype=np.float32)
        self.masks = np.empty((self.capacity, action_dim), dtype=bool)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.next_states = np.empty((self.capacity, obs_dim), dtype=np.float32)
        self.next_masks = np.empty((self.capacity, action_dim), dtype=bool)
        self.dones = np.empty(self.capacity, dtype=np.float32)
        self._allocated = True

    def push_batch(self, states, masks, actions, rewards, next_states, next_masks, dones) -> None:
        n = len(actions)
        if n == 0:
            return
        if not self._allocated:
            self._allocate(states.shape[1], masks.shape[1])

        if n >= self.capacity:
            tail = slice(n - self.capacity, n)
            self.states[:] = states[tail]
            self.masks[:] = masks[tail]
            self.actions[:] = actions[tail]
            self.rewards[:] = rewards[tail]
            self.next_states[:] = next_states[tail]
            self.next_masks[:] = next_masks[tail]
            self.dones[:] = dones[tail]
            self.ptr = 0
            self.size = self.capacity
            return

        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.states[sl] = states
            self.masks[sl] = masks
            self.actions[sl] = actions
            self.rewards[sl] = rewards
            self.next_states[sl] = next_states
            self.next_masks[sl] = next_masks
            self.dones[sl] = dones
        else:
            first = self.capacity - self.ptr
            self.states[self.ptr:] = states[:first]
            self.masks[self.ptr:] = masks[:first]
            self.actions[self.ptr:] = actions[:first]
            self.rewards[self.ptr:] = rewards[:first]
            self.next_states[self.ptr:] = next_states[:first]
            self.next_masks[self.ptr:] = next_masks[:first]
            self.dones[self.ptr:] = dones[:first]

            rem = n - first
            self.states[:rem] = states[first:]
            self.masks[:rem] = masks[first:]
            self.actions[:rem] = actions[first:]
            self.rewards[:rem] = rewards[first:]
            self.next_states[:rem] = next_states[first:]
            self.next_masks[:rem] = next_masks[first:]
            self.dones[:rem] = dones[first:]

        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample_indices(self, rng: np.random.Generator, count: int) -> tuple:
        idx = rng.integers(0, self.size, size=count)
        return (
            self.states[idx],
            self.masks[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.next_masks[idx],
            self.dones[idx],
        )


# Profile-stratified replay buffer with equal-quota sampling across active buckets
class ReplayBuffer:

    def __init__(self, capacity: int = 90_000, *, n_buckets: int = len(PROFILE_ENCODING), seed: int | None = None):
        self.capacity = max(1, int(capacity))
        n_buckets = max(1, int(n_buckets))
        per_bucket = max(1, self.capacity // n_buckets)
        self._buckets = [_RingBucket(per_bucket) for _ in range(n_buckets)]
        self._rng = np.random.default_rng(seed)

    def push(self, state, mask, action, reward, next_state, next_mask, done, profile_id: int = 0):
        bucket = self._buckets[profile_id % len(self._buckets)]
        bucket.push_batch(
            np.asarray(state, dtype=np.float32)[None, :],
            np.asarray(mask, dtype=bool)[None, :],
            np.asarray([action], dtype=np.int64),
            np.asarray([reward], dtype=np.float32),
            np.asarray(next_state, dtype=np.float32)[None, :],
            np.asarray(next_mask, dtype=bool)[None, :],
            np.asarray([done], dtype=np.float32),
        )

    def push_batch(
        self, states, masks, actions, rewards, next_states, next_masks, dones, profile_ids=None
    ):
        states = np.asarray(states, dtype=np.float32)
        masks = np.asarray(masks, dtype=bool)
        actions = np.asarray(actions, dtype=np.int64)
        rewards = np.asarray(rewards, dtype=np.float32)
        next_states = np.asarray(next_states, dtype=np.float32)
        next_masks = np.asarray(next_masks, dtype=bool)
        dones = np.asarray(dones, dtype=np.float32)

        if profile_ids is None or len(self._buckets) == 1:
            self._buckets[0].push_batch(states, masks, actions, rewards, next_states, next_masks, dones)
            return

        profile_ids = np.asarray(profile_ids, dtype=np.int64)
        for bucket_idx, bucket in enumerate(self._buckets):
            sel = profile_ids == bucket_idx
            if np.any(sel):
                bucket.push_batch(
                    states[sel], masks[sel], actions[sel], rewards[sel],
                    next_states[sel], next_masks[sel], dones[sel],
                )

    def sample(self, batch_size: int):
        min_bucket = max(16, batch_size // len(self._buckets))
        active = [b for b in self._buckets if b.size >= min_bucket]
        if not active:
            active = [b for b in self._buckets if b.size > 0]
        if len(active) == 1:
            s, m, a, r, ns, nm, d = active[0].sample_indices(self._rng, batch_size)
        else:
            base = batch_size // len(active)
            rem = batch_size % len(active)
            parts = [
                bucket.sample_indices(self._rng, base + (1 if i < rem else 0))
                for i, bucket in enumerate(active)
                if base + (1 if i < rem else 0) > 0
            ]
            s = np.concatenate([p[0] for p in parts], axis=0)
            m = np.concatenate([p[1] for p in parts], axis=0)
            a = np.concatenate([p[2] for p in parts], axis=0)
            r = np.concatenate([p[3] for p in parts], axis=0)
            ns = np.concatenate([p[4] for p in parts], axis=0)
            nm = np.concatenate([p[5] for p in parts], axis=0)
            d = np.concatenate([p[6] for p in parts], axis=0)

        return (
            torch.from_numpy(s),
            torch.from_numpy(m),
            torch.from_numpy(a),
            torch.from_numpy(r),
            torch.from_numpy(ns),
            torch.from_numpy(nm),
            torch.from_numpy(d),
        )

    def __len__(self):
        return sum(bucket.size for bucket in self._buckets)


# Dueling Double DQN agent with action masking and an SB3-compatible interface
class MaskedDQNAgent:

    def __init__(
        self,
        env,
        config: DQNConfig | None = None,
        device=None,
        memory: ReplayBuffer | None = None,
        *,
        condition_on_profile: bool = True,
    ):
        self.env = env
        self.config = config or DQNConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.is_vec_env = isinstance(env, VecEnv)
        self.n_envs = env.num_envs if self.is_vec_env else 1

        if self.config.seed is not None:
            random.seed(self.config.seed)
            np.random.seed(self.config.seed)
            torch.manual_seed(self.config.seed)

        self.action_dim = env.action_space.n
        obs_length = env.observation_space.shape[0]

        if self.is_vec_env:
            profile_index = (
                env.get_attr("profile_observation_index")[0]
                if env.has_attr("profile_observation_index") else None
            )
            team_slots = env.get_attr("max_units")[0] if env.has_attr("max_units") else None
        else:
            base_env = getattr(env, "unwrapped", env)
            profile_index = getattr(base_env, "profile_observation_index", None)
            team_slots = getattr(base_env, "max_units", None)

        if not condition_on_profile:
            profile_index = None

        self._profile_index = profile_index
        self._team_slots = team_slots
        self._profile_values = np.asarray(tuple(PROFILE_ENCODING.values()), dtype=np.float32)

        network_kwargs = {
            "profile_index": profile_index,
            "team_slots": team_slots,
            "stream_width": self.config.stream_width,
        }
        self.q_net = TacticalQNetwork(obs_length, self.action_dim, **network_kwargs).to(self.device)
        self.target_net = TacticalQNetwork(obs_length, self.action_dim, **network_kwargs).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(
            self.q_net.parameters(), lr=self.config.learning_rate
        )
        self.loss_fn = nn.SmoothL1Loss()
        n_buckets = len(PROFILE_ENCODING) if profile_index is not None else 1
        self.memory = (
            memory
            if memory is not None
            else ReplayBuffer(
                capacity=self.config.buffer_capacity,
                n_buckets=n_buckets,
                seed=self.config.seed,
            )
        )
        self.steps_done = 0

    def _extract_profile_ids(self, observations: np.ndarray) -> np.ndarray | None:
        if self._profile_index is None:
            return None
        if self._team_slots is None:
            profiles = observations[:, self._profile_index]
        else:
            slots = np.rint(observations[:, -4] * max(1, self._team_slots - 1)).astype(np.int64)
            cols = self._profile_index + 9 * slots
            profiles = observations[np.arange(len(observations)), cols]
        return np.abs(profiles[:, None] - self._profile_values[None, :]).argmin(axis=1)

    @property
    def epsilon(self):
        frac = min(1.0, self.steps_done / max(1, self.config.eps_decay_steps))
        return self.config.eps_start + frac * (
            self.config.eps_end - self.config.eps_start
        )

    def predict(self, observation, action_masks=None, deterministic: bool = True):
        if action_masks is None and hasattr(self.env, "action_masks"):
            action_masks = self.env.action_masks()

        valid_actions = np.flatnonzero(action_masks)
        if len(valid_actions) == 0:
            return 0, None

        if not deterministic:
            if random.random() < self.epsilon:
                return int(random.choice(valid_actions)), None

        state_t = torch.as_tensor(
            np.asarray(observation, dtype=np.float32), device=self.device
        ).unsqueeze(0)
        mask_t = torch.as_tensor(
            np.asarray(action_masks, dtype=bool), device=self.device
        ).unsqueeze(0)

        with torch.inference_mode():
            q_values = self.q_net(state_t, mask=mask_t)
            q_values = q_values.masked_fill(~mask_t, -1e9)
            return int(torch.argmax(q_values, dim=1).item()), None

    def predict_batch(self, observations: np.ndarray, action_masks: np.ndarray, deterministic: bool = False) -> np.ndarray:
        n = len(observations)
        actions = np.zeros(n, dtype=np.int64)
        eps = 0.0 if deterministic else self.epsilon
        explore = np.random.random(n) < eps if eps > 0.0 else np.zeros(n, dtype=bool)
        greedy_idx = np.flatnonzero(~explore)

        if len(greedy_idx) > 0:
            state_t = torch.as_tensor(
                observations[greedy_idx], dtype=torch.float32, device=self.device
            )
            mask_t = torch.as_tensor(
                action_masks[greedy_idx], dtype=torch.bool, device=self.device
            )
            with torch.inference_mode():
                q_values = self.q_net(state_t, mask=mask_t)
                q_values = q_values.masked_fill(~mask_t, -1e9)
                actions[greedy_idx] = torch.argmax(q_values, dim=1).cpu().numpy()

        for i in np.flatnonzero(explore):
            valid = np.flatnonzero(action_masks[i])
            actions[i] = int(random.choice(valid)) if len(valid) > 0 else 0

        return actions

    def _soft_update_target(self) -> None:
        tau = self.config.tau
        if tau >= 1.0:
            return
        with torch.no_grad():
            for target_param, param in zip(self.target_net.parameters(), self.q_net.parameters()):
                target_param.data.lerp_(param.data, tau)

    def _train_step(self):
        min_samples = max(self.config.batch_size, self.config.learning_starts)
        if len(self.memory) < min_samples:
            return

        states, masks, actions, rewards, next_states, next_masks, dones = (
            self.memory.sample(self.config.batch_size)
        )

        non_blocking = self.device != "cpu"
        states = states.to(self.device, non_blocking=non_blocking)
        masks = masks.to(self.device, non_blocking=non_blocking)
        actions = actions.to(self.device, non_blocking=non_blocking)
        rewards = rewards.to(self.device, non_blocking=non_blocking)
        next_states = next_states.to(self.device, non_blocking=non_blocking)
        next_masks = next_masks.to(self.device, non_blocking=non_blocking)
        dones = dones.to(self.device, non_blocking=non_blocking)

        q_values = (
            self.q_net(states, mask=masks).gather(1, actions.unsqueeze(1)).squeeze(1)
        )

        with torch.no_grad():
            online_next_q = self.q_net(next_states, mask=next_masks).masked_fill(
                ~next_masks, -1e9
            )
            best_next_actions = torch.argmax(online_next_q, dim=1, keepdim=True)
            target_next_q = (
                self.target_net(next_states, mask=next_masks)
                .gather(1, best_next_actions)
                .squeeze(1)
            )

            has_valid = next_masks.any(dim=1).float()
            targets = (
                rewards + (1.0 - dones) * self.config.gamma * target_next_q * has_valid
            )

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=5.0)
        self.optimizer.step()
        self._soft_update_target()

    def learn(self, total_timesteps: int):
        if self.is_vec_env:
            self._learn_vec(total_timesteps)
            return

        obs, _ = self.env.reset(seed=self.config.seed)
        mask = self.env.action_masks()
        for _ in range(total_timesteps):
            action, _ = self.predict(obs, action_masks=mask, deterministic=False)

            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            next_mask = mask if done else self.env.action_masks()

            profile_ids = self._extract_profile_ids(obs[None, :])
            profile_id = int(profile_ids[0]) if profile_ids is not None else 0
            self.memory.push(
                obs, mask, action, reward, next_obs, next_mask, float(done), profile_id=profile_id
            )
            self.steps_done += 1

            if self.steps_done % self.config.train_freq == 0:
                for _ in range(self.config.gradient_steps):
                    self._train_step()

            if self.config.tau >= 1.0 and self.steps_done % self.config.target_update_freq == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())

            if done:
                obs, _ = self.env.reset()
                mask = self.env.action_masks()
            else:
                obs = next_obs
                mask = next_mask

    def _learn_vec(self, total_timesteps: int) -> None:
        obs = np.asarray(self.env.reset(), dtype=np.float32)
        masks = np.asarray(self.env.env_method("action_masks"), dtype=bool)
        steps_collected = 0
        train_freq = max(1, self.config.train_freq)

        while steps_collected < total_timesteps:
            actions = self.predict_batch(obs, masks, deterministic=False)
            next_obs, rewards, dones, infos = self.env.step(actions)
            next_obs = np.asarray(next_obs, dtype=np.float32)

            if all(
                not done and "action_masks" in infos[idx]
                for idx, done in enumerate(dones)
            ):
                next_masks = np.stack([infos[idx]["action_masks"] for idx in range(self.n_envs)])
            elif all("action_masks" in infos[idx] or dones[idx] for idx in range(self.n_envs)):
                next_masks = np.empty_like(masks)
                done_indices = [idx for idx, done in enumerate(dones) if done]
                if done_indices:
                    reset_masks = self.env.env_method("action_masks", indices=done_indices)
                    for pos, env_idx in enumerate(done_indices):
                        next_masks[env_idx] = reset_masks[pos]
                for idx, done in enumerate(dones):
                    if not done:
                        next_masks[idx] = infos[idx]["action_masks"]
            else:
                next_masks = np.asarray(self.env.env_method("action_masks"), dtype=bool)

            terminal_obs = next_obs.copy()
            for idx, done in enumerate(dones):
                if done and "terminal_observation" in infos[idx]:
                    terminal_obs[idx] = infos[idx]["terminal_observation"]

            profile_ids = self._extract_profile_ids(obs)
            self.memory.push_batch(
                obs, masks, actions, rewards, terminal_obs, next_masks, dones, profile_ids=profile_ids
            )

            prev_bucket = self.steps_done // train_freq
            prev_target_bucket = self.steps_done // max(1, self.config.target_update_freq)
            self.steps_done += self.n_envs
            steps_collected += self.n_envs

            updates = (self.steps_done // train_freq) - prev_bucket
            if updates > 0:
                for _ in range(updates * self.config.gradient_steps):
                    self._train_step()

            if self.config.tau >= 1.0 and (
                self.steps_done // max(1, self.config.target_update_freq) > prev_target_bucket
            ):
                self.target_net.load_state_dict(self.q_net.state_dict())

            obs = next_obs
            masks = next_masks

    def save(self, path):
        torch.save(self.q_net.state_dict(), path)

    @classmethod
    def load(
        cls,
        path,
        env,
        device=None,
        *,
        config: DQNConfig | None = None,
        memory: ReplayBuffer | None = None,
    ):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("q_net", checkpoint)
        head = state_dict.get("advantage_stream.2.weight")
        value_input = state_dict.get("value_stream.0.weight")
        effective_config = config or DQNConfig()
        if value_input is not None:
            effective_config = replace(effective_config, stream_width=value_input.shape[0])
        if config is not None and memory is not None and len(memory) >= effective_config.batch_size:
            effective_config = replace(effective_config, learning_starts=effective_config.batch_size)
        condition_on_profile = (
            head is not None and head.shape[1] == effective_config.stream_width + len(PROFILE_ENCODING)
        )
        agent = cls(
            env,
            config=effective_config,
            device=device,
            memory=memory,
            condition_on_profile=condition_on_profile,
        )
        if condition_on_profile:
            model_state = agent.q_net.state_dict()
            for prefix in ("film_1", "film_2", "film_val", "film_adv"):
                bias_key = f"{prefix}.bias"
                weight_key = f"{prefix}.weight"
                if bias_key in state_dict and bias_key not in model_state:
                    bias = state_dict.pop(bias_key)
                    if weight_key in state_dict:
                        state_dict[weight_key] = state_dict[weight_key] + bias.unsqueeze(1)
            for key, param in model_state.items():
                if key not in state_dict and (key.startswith("film_") or key == "profile_gate.weight" or key == "profile_gate.bias"):
                    state_dict[key] = param.cpu().clone()
        try:
            agent.q_net.load_state_dict(state_dict)
        except RuntimeError as error:
            raise ValueError(
                f"Checkpoint DQN incompatibile con la rete e l'ambiente correnti: {path}"
            ) from error
        agent.target_net.load_state_dict(agent.q_net.state_dict())
        return agent
