from __future__ import annotations

import torch
import torch.nn.functional as F


def group_relative_advantages(
    rewards: torch.Tensor,
    group_ids: torch.Tensor,
    eps: float = 1e-6,
    clip: float | None = 2.0,
) -> torch.Tensor:
    """Compute per-group normalized advantages.

    Each prompt has its own candidate group. Centering and scaling inside the
    group makes the reward signal comparative for candidates from the same
    prompt, and produces both positive and negative advantages.
    """

    rewards = rewards.float()
    group_ids = group_ids.to(device=rewards.device)
    advantages = torch.zeros_like(rewards, dtype=torch.float32)

    for group_id in torch.unique(group_ids):
        mask = group_ids == group_id
        group_rewards = rewards[mask]
        if group_rewards.numel() < 2:
            continue
        std = group_rewards.std(unbiased=False)
        if std < eps:
            continue
        advantages[mask] = (group_rewards - group_rewards.mean()) / std.clamp_min(eps)

    if clip is not None:
        advantages = advantages.clamp(min=-float(clip), max=float(clip))
    return advantages


def per_example_noise_mse(model_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    per_example = F.mse_loss(model_pred.float(), target.float(), reduction="none")
    return per_example.mean(dim=tuple(range(1, per_example.ndim)))


def per_example_prediction_mse(model_pred: torch.Tensor, reference_pred: torch.Tensor) -> torch.Tensor:
    per_example = F.mse_loss(model_pred.float(), reference_pred.float(), reduction="none")
    return per_example.mean(dim=tuple(range(1, per_example.ndim)))
