from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import torch
import torch.nn as nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.maskable.utils import is_masking_supported
from stable_baselines3.common.torch_layers import MlpExtractor
from stable_baselines3.common.vec_env import VecEnv

from training.environment.battle_env import PROFILE_ENCODING
from training.profile_features import active_profile_indicators, mask_profile_features


# Builds a zero-initialized FiLM layer (gamma, beta) for each linear hidden block
def _build_film_layers(net: nn.Sequential, n_profiles: int) -> nn.ModuleList:
    layers = nn.ModuleList()
    for module in net:
        if isinstance(module, nn.Linear):
            film = nn.Linear(n_profiles, 2 * module.out_features, bias=False)
            nn.init.zeros_(film.weight)
            layers.append(film)
    return layers


# Modulates hidden features with FiLM and appends the profile vector to policy/value heads
class ProfileMlpExtractor(MlpExtractor):

    def __init__(
        self,
        *args,
        profile_index: int,
        team_slots: int | None = None,
        legacy_gate: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.profile_index = profile_index
        self.team_slots = team_slots
        self.legacy_gate = legacy_gate
        n_profiles = len(PROFILE_ENCODING)

        if legacy_gate:
            self.profile_gate_pi = nn.Linear(n_profiles, self.latent_dim_pi)
            self.profile_gate_vf = nn.Linear(n_profiles, self.latent_dim_vf)
            nn.init.zeros_(self.profile_gate_pi.weight)
            nn.init.zeros_(self.profile_gate_pi.bias)
            nn.init.zeros_(self.profile_gate_vf.weight)
            nn.init.zeros_(self.profile_gate_vf.bias)
        else:
            self.pi_films = _build_film_layers(self.policy_net, n_profiles)
            self.vf_films = _build_film_layers(self.value_net, n_profiles)

        self.latent_dim_pi += n_profiles
        self.latent_dim_vf += n_profiles

    def _condition_latent(
        self, latent: torch.Tensor, features: torch.Tensor, gate: nn.Linear
    ) -> torch.Tensor:
        indicators = active_profile_indicators(features, self.profile_index, self.team_slots)
        modulated = latent * (1.0 + torch.tanh(gate(indicators)))
        return torch.cat((modulated, indicators), dim=1)

    def _forward_film_branch(
        self, features: torch.Tensor, net: nn.Sequential, films: nn.ModuleList
    ) -> torch.Tensor:
        indicators = active_profile_indicators(features, self.profile_index, self.team_slots)
        hidden = mask_profile_features(features, self.profile_index, self.team_slots)
        film_idx = 0
        linear_indices = [i for i, mod in enumerate(net) if isinstance(mod, nn.Linear)]
        # Apply FiLM after each hidden linear+activation block
        bounds = [*linear_indices[1:], len(net)]
        for start, end in zip(linear_indices, bounds):
            hidden = net[start:end](hidden)
            gamma, beta = films[film_idx](indicators).chunk(2, dim=1)
            hidden = hidden * (1.0 + torch.tanh(gamma)) + beta
            film_idx += 1
        return torch.cat((hidden, indicators), dim=1)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        if self.legacy_gate:
            return self._condition_latent(
                super().forward_actor(features), features, self.profile_gate_pi
            )
        return self._forward_film_branch(features, self.policy_net, self.pi_films)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        if self.legacy_gate:
            return self._condition_latent(
                super().forward_critic(features), features, self.profile_gate_vf
            )
        return self._forward_film_branch(features, self.value_net, self.vf_films)


class ProfileConditionedPolicy(MaskableActorCriticPolicy):
    legacy_gate = False

    def __init__(self, *args, profile_index: int, team_slots: int | None = None, **kwargs):
        self.profile_index = profile_index
        self.team_slots = team_slots
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = ProfileMlpExtractor(
            self.features_dim,
            self.net_arch,
            self.activation_fn,
            device=self.device,
            profile_index=self.profile_index,
            team_slots=self.team_slots,
            legacy_gate=self.legacy_gate,
        )


class _LegacyProfileConditionedPolicy(ProfileConditionedPolicy):
    legacy_gate = True

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        n_profiles = len(PROFILE_ENCODING)
        with torch.no_grad():
            nn.init.normal_(self.action_net.weight[:, -n_profiles:], mean=0.0, std=0.1)

    def _get_constructor_parameters(self):
        return {
            **super()._get_constructor_parameters(),
            "profile_index": self.profile_index,
            "team_slots": self.team_slots,
        }


@dataclass(frozen=True)
class PPOConfig:
    n_steps: int = 128
    batch_size: int = 64
    n_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    seed: int | None = None
    hidden_layers: tuple[int, ...] = (256, 256)


# Creates a fresh MaskablePPO policy conditioned on active unit profiles
def create_ppo(env, config: PPOConfig | None = None, *, device="auto") -> MaskablePPO:
    config = config or PPOConfig()
    if not is_masking_supported(env):
        raise TypeError("L'ambiente PPO deve definire action_masks()")
    if config.n_steps < 2 or config.batch_size < 2 or config.n_epochs < 1:
        raise ValueError("n_steps e batch_size devono essere almeno 2; n_epochs almeno 1")

    if isinstance(env, VecEnv):
        profile_index = (
            env.get_attr("profile_observation_index")[0]
            if env.has_attr("profile_observation_index") else None
        )
    else:
        profile_index = getattr(env.unwrapped, "profile_observation_index", None)
    policy = ProfileConditionedPolicy if profile_index is not None else "MlpPolicy"
    policy_kwargs = {"net_arch": {"pi": list(config.hidden_layers), "vf": list(config.hidden_layers)}}
    if profile_index is not None:
        slots = env.get_attr("max_units")[0] if isinstance(env, VecEnv) else env.unwrapped.max_units
        policy_kwargs.update(profile_index=profile_index, team_slots=slots)
    return MaskablePPO(
        policy, env,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        seed=config.seed,
        device=device,
        policy_kwargs=policy_kwargs,
    )


def _has_legacy_profile_gate(path_or_buffer) -> bool:
    with ZipFile(path_or_buffer) as archive:
        if "policy.pth" not in archive.namelist():
            return False
        state = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)
    return "mlp_extractor.profile_gate_pi.weight" in state


# Loads a local PPO checkpoint, handling legacy profile gates and ZIP serialization issues
def load_checkpoint(path: str | Path, *, env=None, device="cpu") -> MaskablePPO:
    path = Path(path)
    zip_path = path if path.exists() else Path(f"{path}.zip")
    custom_objects = {"policy_class": _LegacyProfileConditionedPolicy} if (
        zip_path.exists() and _has_legacy_profile_gate(zip_path)
    ) else None
    try:
        return MaskablePPO.load(path, env=env, device=device, custom_objects=custom_objects)
    except RuntimeError as error:
        if ".data/serialization_id" not in str(error):
            raise

    converted = BytesIO()
    with ZipFile(zip_path) as source, ZipFile(converted, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            if name.endswith(".pth"):
                state = torch.load(BytesIO(content), map_location="cpu", weights_only=True)
                buffer = BytesIO()
                torch.save(state, buffer, _use_new_zipfile_serialization=False)
                content = buffer.getvalue()
            target.writestr(name, content)
    converted.seek(0)
    return MaskablePPO.load(converted, env=env, device=device, custom_objects=custom_objects)
