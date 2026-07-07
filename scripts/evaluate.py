#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import LPIPSDiversity, mean_pairwise_cosine_distance
from src.eval.qualitative import make_image_grid
from src.rewards.clip_reward import ClipRewardScorer
from src.utils.io import dump_json, ensure_dir, load_yaml, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--eval_name", default="evaluation")
    parser.add_argument("--pretrained_run", default="eval_pretrained")
    parser.add_argument("--baseline_run", default="eval_lora")
    parser.add_argument("--reward_run", default="eval_reward_guided")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    output_root = Path(config["evaluation"]["output_root"])
    metrics_root = ensure_dir(output_root / "metrics" / args.eval_name)
    plot_root = ensure_dir(output_root / "plots" / args.eval_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_primary = ClipRewardScorer(config["metrics"]["clip_model_id"], device)
    clip_heldout = ClipRewardScorer(config["metrics"]["heldout_clip_model_id"], device)
    lpips_metric = LPIPSDiversity(config["metrics"]["lpips_net"], device)

    run_summaries = []
    all_prompt_rows = []
    run_rows_map: dict[str, list[dict]] = {}
    sample_rows_map: dict[str, list[dict]] = {}

    for run_name in args.runs:
        manifest_path = output_root / "samples" / run_name / "manifest.jsonl"
        rows = read_jsonl(manifest_path)
        sample_rows_map[run_name] = rows
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            grouped[row["prompt_id"]].append(row)

        prompt_rows = []
        for prompt_id, group in grouped.items():
            prompt = group[0]["prompt"]
            images = [Image.open(item["image_path"]).convert("RGB") for item in group]
            clip_scores = clip_primary.score([prompt] * len(images), images)
            clip_heldout_scores = clip_heldout.score([prompt] * len(images), images)
            image_embeds = clip_primary.image_embeddings(images)
            prompt_rows.append(
                {
                    "run_name": run_name,
                    "prompt_id": prompt_id,
                    "species_slug": group[0]["species_slug"],
                    "clip_b32": float(clip_scores.mean().item()),
                    "clip_l14": float(clip_heldout_scores.mean().item()),
                    "lpips_diversity_at4": float(lpips_metric.score(images)),
                    "clip_image_spread_at4": float(mean_pairwise_cosine_distance(image_embeds)),
                }
            )

        all_prompt_rows.extend(prompt_rows)
        run_rows_map[run_name] = prompt_rows
        summary = {
            "run_name": run_name,
            "clip_b32": float(sum(row["clip_b32"] for row in prompt_rows) / len(prompt_rows)),
            "clip_l14": float(sum(row["clip_l14"] for row in prompt_rows) / len(prompt_rows)),
            "lpips_diversity_at4": float(sum(row["lpips_diversity_at4"] for row in prompt_rows) / len(prompt_rows)),
            "clip_image_spread_at4": float(sum(row["clip_image_spread_at4"] for row in prompt_rows) / len(prompt_rows)),
        }
        run_summaries.append(summary)

        metrics_dir = ensure_dir(metrics_root / run_name)
        with (metrics_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        with (metrics_dir / "prompt_metrics.jsonl").open("w", encoding="utf-8") as handle:
            for row in prompt_rows:
                handle.write(json.dumps(row) + "\n")

        preview_images = [row["image_path"] for row in rows[:12]]
        preview_labels = [f"{row['species_slug']} s={row['seed']}" for row in rows[:12]]
        make_image_grid(preview_images, preview_labels, str(metrics_dir / "preview_grid.png"), columns=4)

    summary_df = pd.DataFrame(run_summaries)
    summary_df.to_csv(metrics_root / "summary_table.csv", index=False)
    with (metrics_root / "summary_table.json").open("w", encoding="utf-8") as handle:
        json.dump(run_summaries, handle, indent=2)

    prompt_df = pd.DataFrame(all_prompt_rows)
    prompt_df.to_csv(metrics_root / "prompt_metrics_table.csv", index=False)
    with (metrics_root / "prompt_metrics_table.json").open("w", encoding="utf-8") as handle:
        json.dump(all_prompt_rows, handle, indent=2)

    melted = summary_df.melt(id_vars=["run_name"], var_name="metric", value_name="value")
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted, x="metric", y="value", hue="run_name")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(plot_root / "metric_comparison.png")
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=summary_df,
        x="clip_l14",
        y="lpips_diversity_at4",
        hue="run_name",
        s=120,
    )
    plt.tight_layout()
    plt.savefig(plot_root / "alignment_vs_diversity.png")
    plt.close()

    if len(args.runs) >= 2 and args.baseline_run in run_rows_map and args.reward_run in run_rows_map:
        baseline_rows = {row["prompt_id"]: row for row in run_rows_map.get(args.baseline_run, [])}
        reward_rows = {row["prompt_id"]: row for row in run_rows_map.get(args.reward_run, [])}
        score_rows = []
        for prompt_id, reward_row in reward_rows.items():
            if prompt_id not in baseline_rows:
                continue
            baseline_row = baseline_rows[prompt_id]
            training_reward_gain = reward_row["clip_b32"] - baseline_row["clip_b32"]
            heldout_clip_gain = reward_row["clip_l14"] - baseline_row["clip_l14"]
            diversity_drop = baseline_row["lpips_diversity_at4"] - reward_row["lpips_diversity_at4"]
            spread_drop = baseline_row["clip_image_spread_at4"] - reward_row["clip_image_spread_at4"]
            heldout_clip_drop = -heldout_clip_gain
            independent_quality_falls = heldout_clip_gain < 0.0 or diversity_drop > 0.0 or spread_drop > 0.0
            score_rows.append(
                {
                    "prompt_id": prompt_id,
                    "species_slug": reward_row["species_slug"],
                    "baseline_run": args.baseline_run,
                    "reward_run": args.reward_run,
                    "training_reward_model": config["metrics"]["clip_model_id"],
                    "heldout_clip_model": config["metrics"]["heldout_clip_model_id"],
                    "training_reward_gain_clip_b32": training_reward_gain,
                    "heldout_clip_gain_l14": heldout_clip_gain,
                    "heldout_clip_drop_l14": heldout_clip_drop,
                    "diversity_drop_lpips": diversity_drop,
                    "spread_drop_clip": spread_drop,
                    "independent_quality_falls": independent_quality_falls,
                    "is_reward_hacking_candidate": training_reward_gain > 0.0 and independent_quality_falls,
                    # Backward-compatible aliases for older report readers.
                    "reward_clip_gain_b32": training_reward_gain,
                    "reward_clip_gain_l14": heldout_clip_gain,
                }
            )
        score_df = pd.DataFrame(score_rows)
        if not score_df.empty:
            score_df = score_df.sort_values(
                by=[
                    "is_reward_hacking_candidate",
                    "training_reward_gain_clip_b32",
                    "heldout_clip_drop_l14",
                    "diversity_drop_lpips",
                    "spread_drop_clip",
                ],
                ascending=[False, False, False, False, False],
            )
        score_df.to_csv(metrics_root / "reward_hacking_candidates.csv", index=False)
        dump_json(score_df.to_dict(orient="records"), metrics_root / "reward_hacking_candidates.json")

        target_runs = [run_name for run_name in args.runs if run_name in sample_rows_map]
        if all(run in sample_rows_map for run in target_runs):
            # Cross-model comparison grid using the first seed for the first 4 prompts.
            image_paths = []
            labels = []
            comparison_prompt_ids = [row["prompt_id"] for row in run_rows_map[target_runs[0]][:4]]
            for prompt_id in comparison_prompt_ids:
                for run_name in target_runs:
                    row = next(
                        (
                            sample
                            for sample in sample_rows_map[run_name]
                            if sample["prompt_id"] == prompt_id and sample["seed"] == int(config["evaluation"]["seed_start"])
                        ),
                        None,
                    )
                    if row is None:
                        continue
                    image_paths.append(row["image_path"])
                    labels.append(f"{run_name}\n{prompt_id}")
            make_image_grid(
                image_paths,
                labels,
                str(plot_root / "qualitative_comparison_grid.png"),
                columns=len(target_runs),
            )

            # Reward-hacking sheet: prompts where training reward rises while an
            # independent metric falls. If none meet the strict criterion, this
            # still shows the highest-risk diagnostic rows by training reward gain.
            if not score_df.empty:
                failure_candidates = score_df.head(4)
                failure_image_paths = []
                failure_labels = []
                for _, candidate in failure_candidates.iterrows():
                    prompt_id = candidate["prompt_id"]
                    for run_name in [args.baseline_run, args.reward_run]:
                        row = next(
                            (
                                sample
                                for sample in sample_rows_map[run_name]
                                if sample["prompt_id"] == prompt_id
                                and sample["seed"] == int(config["evaluation"]["seed_start"])
                            ),
                            None,
                        )
                        if row is None:
                            continue
                        failure_image_paths.append(row["image_path"])
                        if run_name == args.baseline_run:
                            failure_labels.append(f"baseline\n{prompt_id}")
                        else:
                            failure_labels.append(
                                f"reward\n{prompt_id}\nB32+={candidate['training_reward_gain_clip_b32']:.3f}\n"
                                f"L14+={candidate['heldout_clip_gain_l14']:.3f}\n"
                                f"lpips-={candidate['diversity_drop_lpips']:.3f}"
                            )
                if failure_image_paths:
                    make_image_grid(
                        failure_image_paths,
                        failure_labels,
                        str(plot_root / "reward_hacking_sheet.png"),
                        columns=2,
                    )

    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
