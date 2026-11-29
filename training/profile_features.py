import torch
from torch.nn.functional import one_hot

from training.environment.battle_env import PROFILE_ENCODING


# Returns the integer category index (0..n-1) for the active unit's profile
def active_profile_category(features, first_profile_index, team_slots):
    if team_slots is None:  # Backward compatibility with team-level PPO checkpoints
        profile = features[:, first_profile_index]
    else:
        slot = (features[:, -4] * max(1, team_slots - 1)).round().long()
        profile = features.gather(1, (first_profile_index + 9 * slot).unsqueeze(1)).squeeze(1)
    values = features.new_tensor(tuple(PROFILE_ENCODING.values()))
    return (profile.unsqueeze(1) - values).abs().argmin(dim=1)


# Extracts the active unit's profile as a one-hot vector from BattleEnv observations
def active_profile_indicators(features, first_profile_index, team_slots):
    category = active_profile_category(features, first_profile_index, team_slots)
    return one_hot(category, num_classes=len(PROFILE_ENCODING)).to(features.dtype)


# Zeros out per-unit profile scalars before feeding the shared trunk
def mask_profile_features(features, first_profile_index, team_slots):
    masked = features.clone()
    if team_slots is None:
        masked[:, first_profile_index] = 0.0
    else:
        indices = [first_profile_index + 9 * slot for slot in range(2 * team_slots)]
        masked[:, indices] = 0.0
    return masked
