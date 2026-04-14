# DiffAlign-Lite: DDPO-Inspired Reward-Guided Stable Diffusion Alignment

DiffAlign-Lite is a standalone diffusion-alignment project built around `Stable Diffusion v1.5`, a fine-grained bird subset from `CUB-200-2011`, and a low-risk `DDPO-inspired` reward-guided tuning stage.

The project intentionally keeps scope tight:

- `pretrained SD1.5` baseline
- `LoRA` supervised fine-tuning baseline
- `DDPO-inspired v1` reward-weighted self-generated diffusion tuning
- fixed prompt evaluation with alignment, diversity, and reward-hacking analysis

## Repository Layout

```text
diffalign_sd15/
  README.md
  requirements.txt
  configs/
  scripts/
  src/
  third_party/
  data/
  outputs/
  reports/
```

## Stages

1. `Stage A`: environment setup, dataset preparation, prompt construction, pretrained sampling
2. `Stage B`: LoRA baseline training
3. `Stage C`: DDPO-inspired reward-guided tuning
4. `Stage D`: evaluation, plots, qualitative comparisons, report generation

## Quick Start

```bash
cd /mnt/NAS/data/hl5757/diffalign_sd15
bash scripts/setup_env.sh
source scripts/activate_env.sh
python3 scripts/prepare_dataset.py --config configs/dataset_cub.yaml
python3 scripts/build_prompts.py --config configs/eval.yaml
```

Generate pretrained samples:

```bash
python3 scripts/generate_samples.py \
  --model pretrained \
  --config configs/eval.yaml \
  --run_name stage_a_sd15
```

Recommended Stage A smoke:

```bash
python3 scripts/generate_samples.py \
  --model pretrained \
  --config configs/eval.yaml \
  --run_name stage_a_smoke_pretrained \
  --max_prompts 1 \
  --num_seeds 1 \
  --inference_steps 10 \
  --device cpu
```

Train the LoRA baseline:

```bash
scripts/accelerate_local.sh --config_file configs/accelerate_2gpu.yaml \
  scripts/train_lora.py \
  --config configs/lora.yaml \
  --run_name lora_baseline
```

Run reward-guided v1:

```bash
scripts/accelerate_local.sh --config_file configs/accelerate_2gpu.yaml \
  scripts/train_ddpo_inspired_v1.py \
  --config configs/ddpo_inspired_v1.yaml \
  --init_adapter outputs/checkpoints/lora_baseline/final_adapter \
  --run_name reward_guided_v1
```

Evaluate:

```bash
python3 scripts/evaluate.py \
  --config configs/eval.yaml \
  --runs eval_pretrained eval_lora eval_reward_guided_v1
python3 scripts/build_report.py --config configs/eval.yaml --run_name final
```

## Method Notes

The required Stage C implementation is intentionally labeled `DDPO-inspired`, not full DDPO.

`v1` uses:

- on-policy self-generated samples
- CLIP text-image reward
- reward-weighted denoising updates on generated latents
- LoRA-only parameter updates

`v1` does **not** claim:

- per-step rollout log-prob caching
- clipped importance-ratio PPO objectives
- exact DDPO trajectory optimization

That is reserved for the optional `v2` scaffold.
