#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.qualitative import make_image_grid
from src.utils.io import ensure_dir, load_yaml, read_jsonl, write_jsonl


def inference_context(device: str):
    if device == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["pretrained", "lora"])
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--num_seeds", type=int, default=None)
    parser.add_argument("--inference_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    eval_cfg = config["evaluation"]
    max_prompts = int(args.max_prompts) if args.max_prompts is not None else int(eval_cfg["max_prompts"])
    num_seeds = int(args.num_seeds) if args.num_seeds is not None else int(eval_cfg["num_seeds_per_prompt"])
    inference_steps = int(args.inference_steps) if args.inference_steps is not None else int(config["model"]["inference_steps"])
    guidance_scale = float(args.guidance_scale) if args.guidance_scale is not None else float(config["model"]["guidance_scale"])
    prompts = read_jsonl(eval_cfg["prompts_path"])[:max_prompts]

    if args.device == "cpu":
        device = "cpu"
    elif args.device == "cuda":
        device = "cuda"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = StableDiffusionPipeline.from_pretrained(
        config["model"]["model_id"],
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    if args.model == "lora":
        if not args.adapter:
            raise ValueError("--adapter is required when --model lora")
        pipe.load_lora_weights(args.adapter)

    run_dir = ensure_dir(Path(eval_cfg["output_root"]) / "samples" / args.run_name)
    records = []
    grid_paths = []
    grid_labels = []

    for prompt_row in prompts:
        for seed_offset in range(num_seeds):
            seed = int(eval_cfg["seed_start"]) + seed_offset
            generator = torch.Generator(device=device).manual_seed(seed)
            with inference_context(device):
                image = pipe(
                    prompt=prompt_row["prompt"],
                    num_inference_steps=inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                ).images[0]
            file_name = f"{prompt_row['prompt_id']}_seed{seed}.png"
            image_path = run_dir / file_name
            image.save(image_path)
            records.append(
                {
                    "run_name": args.run_name,
                    "prompt_id": prompt_row["prompt_id"],
                    "prompt": prompt_row["prompt"],
                    "species_slug": prompt_row["species_slug"],
                    "seed": seed,
                    "image_path": str(image_path),
                }
            )
            if len(grid_paths) < 12:
                grid_paths.append(str(image_path))
                grid_labels.append(f"{prompt_row['species_slug']} s={seed}")

    write_jsonl(records, run_dir / "manifest.jsonl")
    make_image_grid(grid_paths, grid_labels, str(run_dir / "preview_grid.png"), columns=4)
    print(f"Wrote {len(records)} samples to {run_dir}")


if __name__ == "__main__":
    main()
