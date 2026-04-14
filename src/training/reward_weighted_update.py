from __future__ import annotations

import torch
import torch.nn.functional as F


def reward_to_weights(
    rewards: torch.Tensor,
    beta: float,
    weight_min: float,
    weight_max: float,
) -> torch.Tensor:
    rewards = rewards.float()
    mean = rewards.mean()
    std = rewards.std(unbiased=False).clamp_min(1e-6)
    z = (rewards - mean) / std
    weights = torch.exp(beta * z).clamp(min=weight_min, max=weight_max)
    return weights


def reward_weighted_noise_loss(
    model_pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    per_example = F.mse_loss(model_pred.float(), target.float(), reduction="none")
    per_example = per_example.mean(dim=tuple(range(1, per_example.ndim)))
    loss = (per_example * weights.to(per_example.device)).mean()
    return loss, per_example.detach()
