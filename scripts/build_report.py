#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import load_json, load_yaml


def reward_hacking_value(row: dict, primary_key: str, fallback_key: str | None = None, default: float = 0.0) -> float:
    if primary_key in row:
        return float(row[primary_key])
    if fallback_key is not None and fallback_key in row:
        return float(row[fallback_key])
    return default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--eval_name", default="evaluation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    output_root = Path(config["evaluation"]["output_root"])
    summary_path = output_root / "metrics" / args.eval_name / "summary_table.json"
    prompt_metrics_path = output_root / "metrics" / args.eval_name / "prompt_metrics_table.json"
    reward_hacking_path = output_root / "metrics" / args.eval_name / "reward_hacking_candidates.json"
    summary = load_json(summary_path)
    prompt_metrics = load_json(prompt_metrics_path)
    reward_hacking = load_json(reward_hacking_path) if reward_hacking_path.exists() else []

    lines = [
        "# DiffAlign-Lite Final Report",
        "",
        "## Summary",
        "",
        "This report compares pretrained SD1.5, supervised LoRA, and reward-guided tuning runs.",
        "",
        "## Aggregate Metrics",
        "",
    ]

    for row in summary:
        lines.append(f"### {row['run_name']}")
        lines.append(f"- CLIP-B/32: {row['clip_b32']:.4f}")
        lines.append(f"- CLIP-L/14: {row['clip_l14']:.4f}")
        lines.append(f"- LPIPS Diversity@4: {row['lpips_diversity_at4']:.4f}")
        lines.append(f"- CLIP Image Spread@4: {row['clip_image_spread_at4']:.4f}")
        lines.append("")

    lines.extend(
        [
            "## Artifact Paths",
            "",
            f"- Summary table: `{summary_path}`",
            f"- Prompt metrics: `{prompt_metrics_path}`",
            f"- Metric comparison plot: `{output_root / 'plots' / args.eval_name / 'metric_comparison.png'}`",
            f"- Alignment vs diversity plot: `{output_root / 'plots' / args.eval_name / 'alignment_vs_diversity.png'}`",
            f"- Comparison grid: `{output_root / 'plots' / args.eval_name / 'qualitative_comparison_grid.png'}`",
            f"- Reward-hacking sheet: `{output_root / 'plots' / args.eval_name / 'reward_hacking_sheet.png'}`",
            "",
        ]
    )

    if reward_hacking:
        lines.extend(
            [
                "## Reward-Hacking Candidates",
                "",
                "Definition used here: training reward rises while at least one independent metric falls.",
                "Training reward is CLIP-B/32; independent checks are CLIP-L/14, LPIPS diversity, and CLIP image spread.",
                "",
            ]
        )
        for row in reward_hacking[:4]:
            flag = "candidate" if row.get("is_reward_hacking_candidate") else "diagnostic"
            training_gain = reward_hacking_value(row, "training_reward_gain_clip_b32", "reward_clip_gain_b32")
            heldout_gain = reward_hacking_value(row, "heldout_clip_gain_l14", "reward_clip_gain_l14")
            diversity_drop = reward_hacking_value(row, "diversity_drop_lpips")
            spread_drop = reward_hacking_value(row, "spread_drop_clip")
            lines.append(
                f"- {row['prompt_id']} ({flag}): CLIP-B/32 training gain {training_gain:.4f}, "
                f"CLIP-L/14 held-out gain {heldout_gain:.4f}, "
                f"LPIPS drop {diversity_drop:.4f}, "
                f"CLIP spread drop {spread_drop:.4f}"
            )
        lines.append("")

    if prompt_metrics:
        best_alignment = max(prompt_metrics, key=lambda row: row["clip_l14"])
        lines.extend(
            [
                "## Best Prompt-Level Alignment",
                "",
                f"- Best prompt/run by CLIP-L/14: `{best_alignment['run_name']}` on `{best_alignment['prompt_id']}` "
                f"with score {best_alignment['clip_l14']:.4f}",
                "",
            ]
        )

    lines.extend(
        [
            "## Interpretation",
            "",
            "- Higher CLIP scores suggest stronger prompt-image semantic alignment.",
            "- Lower diversity scores can indicate reward-driven collapse toward canonical images.",
            "- Treat gains conservatively if alignment rises while diversity falls sharply.",
            "",
        ]
    )

    report_name = "final_report.md" if args.run_name == "final" and args.eval_name == "evaluation" else f"{args.run_name}_report.md"
    report_path = ROOT / "reports" / report_name
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()
