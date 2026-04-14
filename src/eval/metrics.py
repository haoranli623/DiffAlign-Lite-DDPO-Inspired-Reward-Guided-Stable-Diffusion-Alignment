from __future__ import annotations

from itertools import combinations
from typing import Any

import lpips
import torch
from PIL import Image
from torchvision import transforms


def mean_pairwise_cosine_distance(embeddings: torch.Tensor) -> float:
    if embeddings.shape[0] < 2:
        return 0.0
    pairs = []
    for i, j in combinations(range(embeddings.shape[0]), 2):
        similarity = torch.nn.functional.cosine_similarity(
            embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0)
        ).item()
        pairs.append(1.0 - similarity)
    return float(sum(pairs) / len(pairs))


class LPIPSDiversity:
    def __init__(self, net: str, device: torch.device) -> None:
        self.device = device
        self.metric = lpips.LPIPS(net=net).to(device)
        self.metric.eval()
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    @torch.no_grad()
    def score(self, images: list[Image.Image]) -> float:
        if len(images) < 2:
            return 0.0
        tensors = [self.to_tensor(image.convert("RGB")).unsqueeze(0).to(self.device) for image in images]
        distances = []
        for i, j in combinations(range(len(tensors)), 2):
            distances.append(self.metric(tensors[i], tensors[j]).item())
        return float(sum(distances) / len(distances))


def summarize_group_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    if not rows:
        return summary
    numeric_keys = [key for key, value in rows[0].items() if isinstance(value, (float, int))]
    for key in numeric_keys:
        summary[key] = float(sum(float(row[key]) for row in rows) / len(rows))
    return summary
