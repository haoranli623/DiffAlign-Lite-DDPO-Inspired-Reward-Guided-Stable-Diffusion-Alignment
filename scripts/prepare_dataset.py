#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cub import prepare_cub_records, prompt_annotated_records
from src.utils.io import dump_json, ensure_dir, load_yaml, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    output_dir = Path(config["dataset"]["output_dir"])
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir = ensure_dir(output_dir)
    train_records, eval_records = prepare_cub_records(config)

    train_records = prompt_annotated_records(
        train_records,
        config["captions"]["train_templates"],
        config["dataset"]["random_seed"],
    )
    eval_records = prompt_annotated_records(
        eval_records,
        config["captions"]["eval_templates"],
        config["dataset"]["random_seed"] + 1,
    )

    write_jsonl(train_records, output_dir / "train_manifest.jsonl")
    write_jsonl(eval_records, output_dir / "eval_manifest.jsonl")

    species_summary = {
        "species": sorted({record["species_slug"] for record in train_records}),
        "train_count": len(train_records),
        "eval_count": len(eval_records),
        "output_dir": str(output_dir),
    }
    dump_json(species_summary, output_dir / "species_summary.json")
    print(f"Wrote dataset manifests to {output_dir}")


if __name__ == "__main__":
    main()
