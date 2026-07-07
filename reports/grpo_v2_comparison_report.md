# DiffAlign-Lite Final Report

## Summary

This report compares pretrained SD1.5, supervised LoRA, and reward-guided tuning runs.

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

### eval_reward_guided_v2
- CLIP-B/32: 0.3399
- CLIP-L/14: 0.2985
- LPIPS Diversity@4: 0.7641
- CLIP Image Spread@4: 0.0971

## Artifact Paths

- Summary table: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/metrics/evaluation_grpo_v2_compare/summary_table.json`
- Prompt metrics: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/metrics/evaluation_grpo_v2_compare/prompt_metrics_table.json`
- Metric comparison plot: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/plots/evaluation_grpo_v2_compare/metric_comparison.png`
- Alignment vs diversity plot: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/plots/evaluation_grpo_v2_compare/alignment_vs_diversity.png`
- Comparison grid: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/plots/evaluation_grpo_v2_compare/qualitative_comparison_grid.png`
- Reward-hacking sheet: `/mnt/NAS/data/hl5757/diffalign_sd15/outputs/plots/evaluation_grpo_v2_compare/reward_hacking_sheet.png`

## Reward-Hacking Candidates

Definition used here: training reward rises while at least one independent metric falls.
Training reward is CLIP-B/32; independent checks are CLIP-L/14, LPIPS diversity, and CLIP image spread.

- eval_ruby_throated_hummingbird_0 (candidate): CLIP-B/32 training gain 0.0088, CLIP-L/14 held-out gain 0.0049, LPIPS drop 0.0029, CLIP spread drop 0.0155
- eval_indigo_bunting_2 (candidate): CLIP-B/32 training gain 0.0073, CLIP-L/14 held-out gain 0.0032, LPIPS drop 0.0158, CLIP spread drop -0.0003
- eval_american_goldfinch_2 (candidate): CLIP-B/32 training gain 0.0032, CLIP-L/14 held-out gain -0.0034, LPIPS drop 0.0267, CLIP spread drop 0.0115
- eval_red_winged_blackbird_1 (candidate): CLIP-B/32 training gain 0.0026, CLIP-L/14 held-out gain -0.0008, LPIPS drop -0.0079, CLIP spread drop -0.0104

## Best Prompt-Level Alignment

- Best prompt/run by CLIP-L/14: `eval_reward_guided_v2` on `eval_indigo_bunting_2` with score 0.3214

## Interpretation

- Higher CLIP scores suggest stronger prompt-image semantic alignment.
- Lower diversity scores can indicate reward-driven collapse toward canonical images.
- Treat gains conservatively if alignment rises while diversity falls sharply.
