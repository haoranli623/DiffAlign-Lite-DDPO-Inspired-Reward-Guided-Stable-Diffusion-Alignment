# DiffAlign-Lite: A Reward-Optimization Failure Study for Stable Diffusion

DiffAlign-Lite is a controlled engineering study of reward-guided diffusion
alignment on a small bird-generation task. It uses:

- Stable Diffusion v1.5 as the pretrained image model
- CUB-200-2011 bird prompts as the domain
- LoRA supervised fine-tuning as the SFT baseline
- CLIP-based reward-guided diffusion tuning as the alignment stage
- fixed held-out evaluation with CLIP-B/32, CLIP-L/14, LPIPS diversity, and CLIP image spread

This repository is not a state-of-the-art bird generator and does not claim a
complete DDPO/PPO implementation. The useful result is the debugging journey:
a naive reward-weighted v1 collapsed, the root causes were isolated, and a
group-relative + KL-regularized v2 largely removed the collapse.

For the full post-mortem, see
[reports/ENGINEERING_JOURNAL.md](reports/ENGINEERING_JOURNAL.md).

## Project Scope

The project compares four model states:

1. `eval_pretrained`: pretrained SD1.5
2. `eval_lora`: supervised LoRA fine-tuning on CUB bird images
3. `eval_reward_guided`: v1 reward-weighted tuning, which failed
4. `eval_reward_guided_v2`: corrected GRPO/DDPO-style group-relative tuning with KL regularization

The alignment method is intentionally labeled conservatively:

- v1 is `DDPO-inspired reward-weighted denoising`, not DDPO.
- v2 is `GRPO/DDPO-style group-relative, KL-regularized reward tuning`, not exact PPO/DDPO.
- Neither version caches full denoising trajectory log-probabilities or uses clipped PPO ratios.

## What Went Wrong in v1

The original reward-guided stage sampled images from the LoRA model, scored
them with CLIP-B/32, converted rewards into positive exponential weights, and
used those weights on denoising MSE. The intent was to nudge the model toward
higher-reward self-generated samples.

In practice it collapsed. Compared with the LoRA baseline:

| Run | CLIP-B/32 | CLIP-L/14 held-out | LPIPS diversity@4 | CLIP image spread@4 |
| --- | ---: | ---: | ---: | ---: |
| `eval_lora` | 0.3405 | 0.2973 | 0.7710 | 0.0960 |
| `eval_reward_guided` v1 | 0.3072 | 0.2685 | 0.6166 | 0.0948 |

The qualitative outputs showed high saturation, heavy outlining, repetitive
composition, and broken texture/background artifacts. This was not a clean
case of "training reward went up while hidden quality went down"; the training
reward itself fell. The better diagnosis is reward-optimization failure plus
mode collapse.

## Root-Cause Diagnosis

The failure came from several small implementation choices lining up badly.

### 1. Batch=2 z-score degeneration

v1 used batch-local reward z-scoring:

```python
z = (rewards - rewards.mean()) / rewards.std(unbiased=False)
weights = exp(beta * z)
```

With only two samples, any unequal rewards produce approximately `[-1, +1]`.
With `beta=0.5`, the weights collapse to almost fixed values:

```text
exp(-0.5) = 0.6065
exp(+0.5) = 1.6487
```

So reward differences of `0.01` and `0.40` have nearly the same optimization
effect. In the observed v1 logs, the mean weight standard deviation was around
`1.8e-5`, meaning the reward magnitude was effectively not being used.

### 2. All-positive weights create no negative advantage

The v1 loss always used positive weights. Low-reward samples were still trained
toward, just with a smaller coefficient. This is not a proper policy-gradient
style update with positive and negative advantages.

Operationally, v1 became self-distillation on self-generated images. Once
artifacts appeared in generated samples, the training objective still learned
those artifacts. This reinforced saturation, outlines, and repetitive
compositions instead of pushing bad samples away.

### 3. Optimizer-step accounting was misleading

The v1 loop logged every microstep as `global_step` while also using gradient
accumulation. With `gradient_accumulation_steps=4`, 400 logged steps were only
about 100 optimizer updates. Checkpoint names and learning-rate logs therefore
looked more advanced than the actual parameter update count.

### 4. Evaluation/report bugs hid the diagnosis

Two reporting bugs made the early analysis noisier:

- `evaluate.py` sorted a DataFrame, but wrote the original unsorted rows to JSON.
- The reward-hacking criterion mixed held-out CLIP-L/14 with training CLIP-B/32.

The corrected criterion is now explicit:

```text
training reward rises while at least one independent metric falls
```

Training reward is CLIP-B/32. Independent checks are held-out CLIP-L/14, LPIPS
diversity, and CLIP image spread.

## The v2 Fix

The corrected stage is implemented in:

- [scripts/train_grpo_v2.py](scripts/train_grpo_v2.py)
- [configs/grpo_v2.yaml](configs/grpo_v2.yaml)
- [src/training/group_relative_update.py](src/training/group_relative_update.py)

The v2 recipe:

- sample 8 candidates per prompt by default
- compute reward mean/std inside each prompt group
- use group-relative advantages, allowing negative advantages
- clamp advantages for stability
- train with `policy_loss = mean(advantage * denoising_mse)`
- add a frozen reference UNet prediction-MSE regularizer as an approximate diffusion KL
- default the reference to the LoRA-SFT initialization
- log true optimizer steps, rollout images, prompt groups, reward stats, advantage stats, policy loss, KL loss, and LR
- fix evaluation sorting and reward-hacking candidate definitions

This is still not exact DDPO/PPO. It does not cache denoising trajectory
log-probabilities and does not use clipped importance ratios. The goal is a
minimal, inspectable correction for the v1 failure mode.

## Results

The full v2 run used `grpo_v2`, initialized from
`outputs/checkpoints/lora_baseline_rerun/final_adapter`, with the same LoRA
adapter as the KL reference.

Training-health summary:

- 200 optimizer steps
- 3200 rollout images
- 400 prompt groups
- first 10 steps advantage std mean: 0.9803
- last 10 steps advantage std mean: 0.9948
- last 10 steps positive-advantage fraction mean: 0.525
- last 10 steps KL loss mean: `7.7e-6`

Evaluation:

| Run | CLIP-B/32 | CLIP-L/14 held-out | LPIPS diversity@4 | CLIP image spread@4 |
| --- | ---: | ---: | ---: | ---: |
| `eval_pretrained` | 0.3403 | 0.2900 | 0.7359 | 0.0735 |
| `eval_lora` | 0.3405 | 0.2973 | 0.7710 | 0.0960 |
| `eval_reward_guided` v1 | 0.3072 | 0.2685 | 0.6166 | 0.0948 |
| `eval_reward_guided_v2` | 0.3399 | 0.2985 | 0.7641 | 0.0971 |

Relative to v1, v2 restored:

- held-out CLIP-L/14: `0.2685 -> 0.2985`
- LPIPS diversity: `0.6166 -> 0.7641`
- CLIP-B/32: `0.3072 -> 0.3399`

Relative to LoRA, v2 is essentially matched:

- CLIP-B/32: `-0.0006`
- held-out CLIP-L/14: `+0.0013`
- LPIPS diversity: `-0.0070`
- CLIP image spread: `+0.0010`

There are still 9 minor prompt-level reward-hacking candidates under the strict
criterion. They are small effects, typically tiny CLIP-B/32 gains with slight
diversity or spread drops. The aggregate metrics and visual sheets no longer
show the v1 collapse.

## Lessons Learned

This project is a small diffusion analogue of a familiar RLHF lesson: optimizing
a learned reward without the right advantage structure, baseline, and KL
constraint can amplify artifacts instead of improving quality.

The important pieces were:

- compare candidates within the same prompt, not across unrelated prompts
- allow negative advantages so bad samples are pushed away
- keep a reference model close by with KL-style regularization
- log true optimizer steps rather than loop iterations
- evaluate with the actual training reward and independent held-out metrics

Group-relative advantage and KL regularization did not make the model SOTA, but
they did prevent the obvious collapse and turned the experiment into a useful,
honest reward-optimization case study.

## Reproduction

Set up the environment:

```bash
bash scripts/setup_env.sh
source scripts/activate_env.sh
python3.10 scripts/prepare_dataset.py --config configs/dataset_cub.yaml
python3.10 scripts/build_prompts.py --config configs/eval.yaml
```

Train the LoRA baseline:

```bash
scripts/accelerate_local.sh --config_file configs/accelerate_2gpu.yaml \
  scripts/train_lora.py \
  --config configs/lora.yaml \
  --run_name lora_baseline_rerun
```

Run v1, the intentionally flawed reward-weighted baseline:

```bash
scripts/accelerate_local.sh --config_file configs/accelerate_2gpu.yaml \
  scripts/train_ddpo_inspired_v1.py \
  --config configs/ddpo_inspired_v1.yaml \
  --init_adapter outputs/checkpoints/lora_baseline_rerun/final_adapter \
  --run_name reward_guided_v1_full
```

Run v2, the corrected group-relative + KL stage:

```bash
scripts/accelerate_local.sh --config_file configs/accelerate_2gpu.yaml \
  scripts/train_grpo_v2.py \
  --config configs/grpo_v2.yaml \
  --init_adapter outputs/checkpoints/lora_baseline_rerun/final_adapter \
  --run_name grpo_v2
```

Generate v2 evaluation samples:

```bash
python3.10 scripts/generate_samples.py \
  --model lora \
  --adapter outputs/checkpoints/grpo_v2/final_adapter \
  --config configs/eval.yaml \
  --run_name eval_reward_guided_v2 \
  --device cuda
```

Evaluate all four runs:

```bash
python3.10 scripts/evaluate.py \
  --config configs/eval.yaml \
  --runs eval_pretrained eval_lora eval_reward_guided eval_reward_guided_v2 \
  --baseline_run eval_lora \
  --reward_run eval_reward_guided_v2 \
  --eval_name evaluation_grpo_v2_compare
```

Build the comparison report:

```bash
python3.10 scripts/build_report.py \
  --config configs/eval.yaml \
  --run_name grpo_v2_comparison \
  --eval_name evaluation_grpo_v2_compare
```

Key outputs:

- `outputs/metrics/evaluation_grpo_v2_compare/summary_table.csv`
- `outputs/metrics/evaluation_grpo_v2_compare/reward_hacking_candidates.csv`
- `outputs/plots/evaluation_grpo_v2_compare/metric_comparison.png`
- `outputs/plots/evaluation_grpo_v2_compare/alignment_vs_diversity.png`
- `reports/grpo_v2_comparison_report.md`
