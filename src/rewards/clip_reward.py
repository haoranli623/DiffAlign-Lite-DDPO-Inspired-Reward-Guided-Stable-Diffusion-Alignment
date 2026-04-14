from __future__ import annotations

from typing import Iterable

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class ClipRewardScorer:
    def __init__(self, model_id: str, device: torch.device) -> None:
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(device)
        self.model.eval()

    @torch.no_grad()
    def score(self, prompts: list[str], images: list[Image.Image]) -> torch.Tensor:
        inputs = self.processor(
            text=prompts,
            images=images,
            return_tensors="pt",
            padding=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.model(**inputs)
        image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        return (image_embeds * text_embeds).sum(dim=-1).detach().float().cpu()

    @torch.no_grad()
    def image_embeddings(self, images: Iterable[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=list(images), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        image_embeds = self.model.get_image_features(pixel_values=pixel_values)
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        return image_embeds.detach().float().cpu()
