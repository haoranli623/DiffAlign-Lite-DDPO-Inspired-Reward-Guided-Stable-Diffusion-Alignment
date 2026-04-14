#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cub import species_to_readable
from src.utils.io import load_json, load_yaml, write_jsonl


TRAIN_TEMPLATES = [
    "a wildlife photo of a {species_readable}",
    "a close-up wildlife photo of a {species_readable}",
    "a natural photo of a {species_readable}",
    "a bird photography shot of a {species_readable}",
]

EVAL_TEMPLATES = [
    "a realistic photo of a {species_readable}",
    "a detailed wildlife photo of a {species_readable}",
    "a high quality photograph of a {species_readable}",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_config = load_yaml(args.config)
    project_root = Path(eval_config["project_root"])
    species_summary = load_json(project_root / "data/processed/cub_birds_v1/species_summary.json")

    train_prompts = []
    eval_prompts = []
    for species in species_summary["species"]:
        readable = species_to_readable(species)
        for idx, template in enumerate(TRAIN_TEMPLATES):
            train_prompts.append(
                {
                    "prompt_id": f"train_{species}_{idx}",
                    "species_slug": species,
                    "prompt": template.format(species_readable=readable),
                }
            )
        for idx, template in enumerate(EVAL_TEMPLATES):
            eval_prompts.append(
                {
                    "prompt_id": f"eval_{species}_{idx}",
                    "species_slug": species,
                    "prompt": template.format(species_readable=readable),
                }
            )

    write_jsonl(train_prompts, project_root / "data/prompts/train_prompts.jsonl")
    write_jsonl(eval_prompts, project_root / "data/prompts/eval_prompts.jsonl")
    print(f"Wrote {len(train_prompts)} train prompts and {len(eval_prompts)} eval prompts.")


if __name__ == "__main__":
    main()
