# DiffAlign-Lite Final Report

## Summary

This report compares pretrained SD1.5, supervised LoRA, and DDPO-inspired reward-guided tuning.

## Aggregate Metrics

### eval_pretrained
- CLIP-B/32: 0.3403
- CLIP-L/14: 0.2900
- LPIPS Diversity@4: 0.7359
- CLIP Image Spread@4: 0.0735

### eval_lora
- CLIP-B/32: 0.3405
- CLIP-L/14: 0.2973
- LPIPS Diversity@4: 0.7710
- CLIP Image Spread@4: 0.0960

### eval_reward_guided
- CLIP-B/32: 0.3072
- CLIP-L/14: 0.2685
- LPIPS Diversity@4: 0.6166
- CLIP Image Spread@4: 0.0948

## Artifact Paths

- Summary table: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/metrics/evaluation/summary_table.json`
- Prompt metrics: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/metrics/evaluation/prompt_metrics_table.json`
- Metric comparison plot: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/plots/evaluation/metric_comparison.png`
- Alignment vs diversity plot: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/plots/evaluation/alignment_vs_diversity.png`
- Comparison grid: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/plots/evaluation/qualitative_comparison_grid.png`
- Reward-hacking sheet: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/plots/evaluation/reward_hacking_sheet.png`

## Reward-Hacking Candidates

- eval_american_goldfinch_0: CLIP-L/14 gain -0.0468, LPIPS drop 0.1198, CLIP spread drop -0.0041
- eval_american_goldfinch_1: CLIP-L/14 gain -0.0513, LPIPS drop 0.1286, CLIP spread drop -0.0105
- eval_american_goldfinch_2: CLIP-L/14 gain -0.0461, LPIPS drop 0.1996, CLIP spread drop -0.0081
- eval_baltimore_oriole_0: CLIP-L/14 gain -0.0073, LPIPS drop 0.1092, CLIP spread drop 0.0236

## Best Prompt-Level Alignment

- Best prompt/run by CLIP-L/14: `eval_lora` on `eval_indigo_bunting_0` with score 0.3188

## Interpretation

- Higher CLIP scores suggest stronger prompt-image semantic alignment.
- Lower diversity scores can indicate reward-driven collapse toward canonical images.
- Treat gains conservatively if alignment rises while diversity falls sharply.
