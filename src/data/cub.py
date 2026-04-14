from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from datasets import load_dataset
from torch.utils.data import Dataset
from torchvision import transforms

from src.utils.io import slugify


SPECIES_ALIASES = {
    "cardinal": ["cardinal", "northern_cardinal"],
    "blue_jay": ["blue_jay"],
    "american_goldfinch": ["american_goldfinch", "goldfinch"],
    "indigo_bunting": ["indigo_bunting"],
    "painted_bunting": ["painted_bunting"],
    "red_winged_blackbird": ["red_winged_blackbird"],
    "ruby_throated_hummingbird": ["ruby_throated_hummingbird", "rufous_hummingbird", "hummingbird"],
    "baltimore_oriole": ["baltimore_oriole", "orchard_oriole", "oriole"],
}


def resolve_species_name(requested: str, available: set[str]) -> str:
    requested_slug = slugify(requested)
    aliases = SPECIES_ALIASES.get(requested_slug, [requested_slug])
    for alias in aliases:
        if alias in available:
            return alias
    for candidate in sorted(available):
        if any(alias in candidate for alias in aliases):
            return candidate
    raise KeyError(f"Could not resolve requested species '{requested}' in dataset labels.")


def species_to_readable(species_slug: str) -> str:
    return species_slug.replace("_", " ")


def crop_with_normalized_bbox(image: Image.Image, bbox: list[float], padding: float) -> Image.Image:
    width, height = image.size
    x0, y0, x1, y1 = bbox

    left = int(max(0, (x0 - padding) * width))
    top = int(max(0, (y0 - padding) * height))
    right = int(min(width, (x1 + padding) * width))
    bottom = int(min(height, (y1 + padding) * height))
    return image.crop((left, top, right, bottom))


def load_cub_dataset(dataset_name: str, cache_dir: str | Path):
    try:
        return load_dataset(dataset_name, cache_dir=str(cache_dir))
    except Exception:
        return load_dataset(dataset_name)


def prepare_cub_records(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dataset_cfg = config["dataset"]
    dataset = load_cub_dataset(dataset_cfg["hf_name"], dataset_cfg["cache_dir"])
    requested_species = dataset_cfg["species"]
    train_per_class = int(dataset_cfg["train_per_class"])
    eval_per_class = int(dataset_cfg["eval_per_class"])
    padding = float(dataset_cfg["bbox_padding"])
    image_size = int(dataset_cfg["image_size"])
    seed = int(dataset_cfg["random_seed"])

    available_species = {
        slugify(example["label_name"]) for split in dataset.keys() for example in dataset[split]
    }
    resolved_species = {
        requested: resolve_species_name(requested, available_species) for requested in requested_species
    }

    grouped_examples: dict[str, list[dict[str, Any]]] = {name: [] for name in requested_species}
    for split_name, split in dataset.items():
        for row in split:
            row_species = slugify(row["label_name"])
            for requested, resolved in resolved_species.items():
                if row_species == resolved:
                    grouped_examples[requested].append({"split": split_name, **row})
                    break

    rng = random.Random(seed)
    train_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []

    output_dir = Path(dataset_cfg["output_dir"])
    train_dir = output_dir / "images" / "train"
    eval_dir = output_dir / "images" / "eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    resize = transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC)

    for requested_species_name in requested_species:
        records = grouped_examples[requested_species_name]
        rng.shuffle(records)
        available = len(records)
        if available == 0:
            continue

        effective_eval = min(eval_per_class, max(1, available // 5))
        effective_train = min(train_per_class, max(1, available - effective_eval))
        if effective_train + effective_eval > available:
            overflow = effective_train + effective_eval - available
            effective_train = max(1, effective_train - overflow)

        selected = records[: effective_train + effective_eval]
        train_examples = selected[:effective_train]
        eval_examples = selected[effective_train : effective_train + effective_eval]

        for split_tag, examples, target_dir, sink in [
            ("train", train_examples, train_dir, train_records),
            ("eval", eval_examples, eval_dir, eval_records),
        ]:
            for index, row in enumerate(examples):
                image = row["image"].convert("RGB")
                cropped = crop_with_normalized_bbox(image, row["bbox"], padding)
                resized = resize(cropped)
                file_name = f"{requested_species_name}_{split_tag}_{index:04d}.png"
                out_path = target_dir / file_name
                resized.save(out_path)
                sink.append(
                    {
                        "image_path": str(out_path),
                        "species_slug": requested_species_name,
                        "species_readable": species_to_readable(requested_species_name),
                        "source_split": row["split"],
                        "source_label_name": row["label_name"],
                        "source_filename": row["image"]["path"] if isinstance(row["image"], dict) else None,
                    }
                )

    return train_records, eval_records


@dataclass
class ManifestExample:
    image_path: str
    prompt: str
    species_slug: str
    species_readable: str


class ManifestDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], image_size: int = 512) -> None:
        self.records = records
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        image = Image.open(row["image_path"]).convert("RGB")
        tensor = self.transform(image)
        return {
            "pixel_values": tensor,
            "prompt": row["prompt"],
            "species_slug": row["species_slug"],
        }


def prompt_annotated_records(
    manifest_records: list[dict[str, Any]],
    templates: list[str],
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    output = []
    for row in manifest_records:
        prompt = rng.choice(templates).format(species_readable=row["species_readable"])
        output.append({**row, "prompt": prompt})
    return output


def collate_latent_batch(examples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in examples]),
        "prompts": [item["prompt"] for item in examples],
        "species": [item["species_slug"] for item in examples],
    }
