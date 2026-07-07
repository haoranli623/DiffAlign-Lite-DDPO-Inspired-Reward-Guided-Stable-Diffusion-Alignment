# DiffAlign-Lite Engineering Journal

This journal documents the full debugging arc of DiffAlign-Lite: a v1
reward-guided diffusion tuning attempt failed, the failure was diagnosed, and a
v2 group-relative + KL correction largely removed the collapse.

The goal of this project is not to ship a best-in-class bird generator. It is a
small, inspectable alignment experiment on Stable Diffusion v1.5 and CUB bird
prompts. The useful artifact is the engineering record: what went wrong, why it
went wrong, and which minimal changes made the behavior sane again.

## 1. System Overview

DiffAlign-Lite has four stages:

1. Build a controlled CUB bird prompt set.
2. Generate a pretrained SD1.5 baseline.
3. Train a LoRA supervised fine-tuning baseline on CUB birds.
4. Run reward-guided diffusion tuning and compare alignment/diversity metrics.

The evaluation suite uses:

- CLIP-B/32 as the training reward proxy
- CLIP-L/14 as a held-out alignment metric
- LPIPS diversity at 4 samples per prompt
- CLIP image spread at 4 samples per prompt
- qualitative grids for visual collapse checks

The main comparison runs are:

| Run | Meaning |
| --- | --- |
| `eval_pretrained` | SD1.5 without project fine-tuning |
| `eval_lora` | supervised LoRA baseline |
| `eval_reward_guided` | v1 reward-weighted tuning |
| `eval_reward_guided_v2` | corrected group-relative + KL tuning |

The project deliberately avoids overstating the method. v1 is a
DDPO-inspired reward-weighted denoising baseline. v2 is a GRPO/DDPO-style
group-relative, KL-regularized reward-tuning stage. Neither is exact DDPO/PPO.

## 2. v1: The Failed Reward-Weighted Update

The first reward-guided stage used this rough loop:

1. Sample images from the current LoRA model.
2. Score each prompt/image pair with CLIP-B/32.
3. Convert rewards into exponential positive weights.
4. Train the UNet LoRA layers with weighted denoising MSE on generated images.

The relevant v1 helper is:

```python
def reward_to_weights(rewards, beta, weight_min, weight_max):
    mean = rewards.mean()
    std = rewards.std(unbiased=False).clamp_min(1e-6)
    z = (rewards - mean) / std
    return torch.exp(beta * z).clamp(min=weight_min, max=weight_max)
```

The intended behavior was simple: high-CLIP generated images should pull the
policy toward better prompt alignment.

The observed behavior was the opposite. The v1 model produced highly saturated,
outlined birds, repetitive compositions, and broken texture/background artifacts.
It looked like a reward-optimized caricature, but the metrics showed an even
cleaner diagnosis: the reward itself did not improve.

Aggregate evaluation:

| Run | CLIP-B/32 | CLIP-L/14 held-out | LPIPS diversity@4 | CLIP spread@4 |
| --- | ---: | ---: | ---: | ---: |
| `eval_lora` | 0.3405 | 0.2973 | 0.7710 | 0.0960 |
| `eval_reward_guided` v1 | 0.3072 | 0.2685 | 0.6166 | 0.0948 |

Prompt-level checks showed:

- CLIP-B/32 fell on 24/24 prompts.
- LPIPS diversity fell on 24/24 prompts.
- held-out CLIP-L/14 fell in aggregate from 0.2973 to 0.2685.

The training reward log also fell rather than rising. The first 5 v1 reward
entries averaged about 0.3427; the last 5 averaged about 0.3082. This is not
classic reward hacking in the narrow sense. It is reward-optimization failure
plus mode collapse.

## 3. Root-Cause Diagnosis

The failure was not caused by one dramatic bug. It was caused by several
reasonable-looking simplifications interacting badly.

### 3.1 Batch=2 z-score degeneration

v1 used `rollout_batch_size_per_gpu=2`. With two rewards, batch-local z-scoring
collapses almost completely.

For any unequal two-sample reward vector, the normalized scores are effectively:

```text
[-1, +1]
```

With `beta=0.5`, the exponential weights become:

```text
exp(-0.5) = 0.6065
exp(+0.5) = 1.6487
```

This means a tiny reward gap and a huge reward gap produce almost identical
optimization pressure. The training reward magnitude is discarded. In the
observed v1 logs, the mean weight standard deviation was around `1.8e-5`, which
is a strong practical signal that the weighting mechanism had degenerated.

The intended reward signal had become a fixed "one image gets low weight, one
image gets high weight" heuristic.

### 3.2 Positive weights do not create a negative advantage

Even worse, both v1 weights are positive. Low-reward samples are still trained
toward, only less strongly.

That matters because generated images are not clean supervision. They contain
the model's current biases and artifacts. If the update always minimizes MSE on
those samples, then even low-quality artifacts remain part of the target
distribution. The model is not being told "move away from this bad sample"; it
is being told "learn this sample, but not quite as hard."

The resulting dynamic is closer to self-distillation on self-generated images
than to policy optimization. Once saturated outlines and repeated compositions
appear, the loss reinforces them.

### 3.3 Step counting was misleading

v1 used gradient accumulation, but the loop logged every microstep as
`global_step`. With `gradient_accumulation_steps=4`, 400 logged steps corresponded
to roughly 100 real optimizer updates.

This did not directly cause collapse, but it made the training trace harder to
interpret:

- checkpoint names overstated the number of parameter updates
- learning-rate progress looked farther along than it really was
- comparisons between runs were easy to misread

For reward tuning, where small changes can produce large visual shifts, this
kind of logging mismatch is not harmless.

### 3.4 Evaluation bugs made the story noisier

The first evaluation/report pass had two issues:

1. `evaluate.py` sorted the DataFrame used for ranking reward-hacking candidates,
   but wrote the unsorted `score_rows` list to JSON.
2. The reward-hacking candidate definition was inconsistent: it used held-out
   CLIP-L/14 as if it were the training reward, while the actual training reward
   was CLIP-B/32.

The corrected definition is:

```text
is_reward_hacking_candidate =
    training_reward_gain_clip_b32 > 0
    and any independent metric falls
```

Independent metrics are held-out CLIP-L/14, LPIPS diversity, and CLIP image
spread. This made the report honest: v1 was not successful reward hacking; it
was a failed optimization run with collapse.

## 4. v2: Group-Relative + KL-Regularized Tuning

The v2 correction changed the training signal rather than only changing
hyperparameters.

Core files:

- `scripts/train_grpo_v2.py`
- `configs/grpo_v2.yaml`
- `src/training/group_relative_update.py`

### 4.1 Per-prompt candidate groups

Each optimizer step samples multiple candidates for the same prompt:

```yaml
rollout:
  prompt_batch_size_per_gpu: 1
  num_candidates_per_prompt: 8
```

On 2 GPUs, each optimizer update sees 2 prompt groups and 16 total candidates.

Advantages are normalized inside each prompt group:

```python
adv_i = (reward_i - mean_reward_for_same_prompt) / std_reward_for_same_prompt
adv_i = clamp(adv_i, -advantage_clip, advantage_clip)
```

This fixes two v1 problems at once:

- candidates are compared against other samples for the same prompt, not against
  unrelated species/prompts
- low-reward samples get negative advantages

### 4.2 Negative advantages change the update direction

v2 uses:

```python
policy_loss = mean(advantage_i * denoising_mse_i)
```

Because optimization minimizes the loss:

- positive-advantage examples have their denoising MSE reduced
- negative-advantage examples have their denoising MSE increased

This is still a diffusion-MSE proxy rather than exact trajectory PPO, but it is
qualitatively different from v1. Bad samples are no longer merely "less
reinforced"; they can be pushed away.

### 4.3 Frozen LoRA reference and KL-style regularization

v2 adds a frozen reference UNet:

```yaml
kl:
  reference: lora_init
  adapter_path: null
  weight: 0.05
```

The default reference is the LoRA-SFT initialization passed through
`--init_adapter`. The regularizer is a prediction-space MSE between the current
UNet and reference UNet:

```python
kl_loss = mean((current_unet_pred - reference_unet_pred) ** 2)
loss = policy_loss_coef * policy_loss + kl_weight * kl_loss
```

This is an approximate diffusion transition KL under a fixed-variance
interpretation. It is not exact DDPO trajectory KL, but it is enough to keep the
reward tuning anchored to the SFT distribution.

### 4.4 Correct optimizer-step accounting

v2 logs true optimizer updates:

- `optimizer_step`
- `rollout_images_seen`
- `prompt_groups_seen`
- reward mean/std
- advantage mean/std/min/max
- positive-advantage fraction
- policy loss
- KL loss
- total loss
- learning rate

Checkpoints are named by true optimizer step:

```text
checkpoint-000050
checkpoint-000100
checkpoint-000150
checkpoint-000200
```

### 4.5 Evaluation/report fixes

The evaluation scripts now support:

- custom `--eval_name`
- explicit `--baseline_run`
- explicit `--reward_run`
- sorted reward-hacking JSON output
- CLIP-B/32 training reward gain fields
- CLIP-L/14 held-out gain fields
- residual diversity/spread drops

The v2 comparison writes to:

```text
outputs/metrics/evaluation_grpo_v2_compare/
outputs/plots/evaluation_grpo_v2_compare/
reports/grpo_v2_comparison_report.md
```

## 5. v2 Smoke and Full Run

A 10-step smoke test was run before the full training run. It verified that:

- advantage std stayed close to 1
- positive-advantage fraction was in a reasonable range
- KL started small
- checkpoints and samples were written correctly

Smoke summary:

```text
steps: 10
rollout_images_seen: 160
prompt_groups_seen: 20
reward_mean mean: 0.3379
advantage_std mean: 0.9806
positive_advantage_frac mean: 0.5750
kl_loss mean: 1.40e-7
```

The full run used:

```text
run_name: grpo_v2
init_adapter: outputs/checkpoints/lora_baseline_rerun/final_adapter
KL reference: lora_init
optimizer steps: 200
```

Full-run training summary:

```text
rows: 200
first optimizer_step: 1
last optimizer_step: 200
rollout_images_seen: 3200
prompt_groups_seen: 400
first10 advantage_std mean: 0.9803
last10 advantage_std mean: 0.9948
last10 positive_advantage_frac mean: 0.525
last10 kl_loss mean: 7.7e-6
```

The KL rose from about `1e-7` to `1e-5` scale, but did not explode. The advantage
statistics did not collapse to zero.

## 6. Final Results

Four-run comparison:

| Run | CLIP-B/32 | CLIP-L/14 held-out | LPIPS diversity@4 | CLIP spread@4 |
| --- | ---: | ---: | ---: | ---: |
| `eval_pretrained` | 0.3403 | 0.2900 | 0.7359 | 0.0735 |
| `eval_lora` | 0.3405 | 0.2973 | 0.7710 | 0.0960 |
| `eval_reward_guided` v1 | 0.3072 | 0.2685 | 0.6166 | 0.0948 |
| `eval_reward_guided_v2` | 0.3399 | 0.2985 | 0.7641 | 0.0971 |

v2 versus v1:

| Metric | Change |
| --- | ---: |
| CLIP-B/32 | +0.0327 |
| CLIP-L/14 held-out | +0.0300 |
| LPIPS diversity@4 | +0.1475 |
| CLIP spread@4 | +0.0022 |

v2 versus LoRA:

| Metric | Change |
| --- | ---: |
| CLIP-B/32 | -0.0006 |
| CLIP-L/14 held-out | +0.0013 |
| LPIPS diversity@4 | -0.0070 |
| CLIP spread@4 | +0.0010 |

The main conclusion is that v2 restored the SFT baseline behavior while removing
the obvious v1 collapse. It did not create a large aggregate reward gain. That is
fine: the purpose of v2 was to fix a broken optimization dynamic, not to claim a
new SOTA result.

The strict prompt-level reward-hacking detector still found 9 minor candidates.
These were mostly tiny CLIP-B/32 gains with slight diversity/spread drops. Visual
inspection showed no recurrence of the v1 high-saturation, outlined,
wood-texture collapse.

## 7. Lessons for Reward Optimization

The v1 failure is a small but useful example of a broader reward-optimization
lesson. If a reward model is optimized through a weak or mis-specified update,
the system can amplify artifacts even when the intended reward signal appears
reasonable.

The closest analogy in LLM RLHF is over-optimizing a learned reward without:

- a meaningful advantage estimate
- a per-query baseline
- negative pressure on bad samples
- a KL constraint to a trusted reference policy
- independent held-out evaluation

In DiffAlign-Lite, the fix was not "use a better reward model." The fix was to
make the optimization structure sane:

- compare multiple candidates for the same prompt
- normalize advantages inside that prompt group
- allow negative advantages
- keep a frozen SFT reference close with KL-style regularization
- audit with independent metrics and qualitative grids

## 8. Limitations

The project remains intentionally limited:

- CLIP reward is a crude proxy for image quality and fine-grained bird correctness.
- v2 uses denoising-MSE as a proxy update, not exact DDPO/PPO trajectory log-probs.
- The dataset and prompt set are small.
- Evaluation uses 24 prompts and 4 seeds per prompt.
- The residual prompt-level reward-hacking candidates should be taken seriously,
  even though the aggregate collapse is gone.

Future improvements would include exact denoising trajectory likelihoods,
importance-ratio clipping, stronger species classifiers or human preference
checks, larger prompt sets, and automatic dashboards for reward/KL/diversity
monitoring.

## 9. Reproduction Commands

Train v1:

```bash
scripts/accelerate_local.sh --config_file configs/accelerate_2gpu.yaml \
  scripts/train_ddpo_inspired_v1.py \
  --config configs/ddpo_inspired_v1.yaml \
  --init_adapter outputs/checkpoints/lora_baseline_rerun/final_adapter \
  --run_name reward_guided_v1_full
```

Train v2:

```bash
scripts/accelerate_local.sh --config_file configs/accelerate_2gpu.yaml \
  scripts/train_grpo_v2.py \
  --config configs/grpo_v2.yaml \
  --init_adapter outputs/checkpoints/lora_baseline_rerun/final_adapter \
  --run_name grpo_v2
```

Generate v2 eval samples:

```bash
python3.10 scripts/generate_samples.py \
  --model lora \
  --adapter outputs/checkpoints/grpo_v2/final_adapter \
  --config configs/eval.yaml \
  --run_name eval_reward_guided_v2 \
  --device cuda
```

Run the four-way comparison:

```bash
python3.10 scripts/evaluate.py \
  --config configs/eval.yaml \
  --runs eval_pretrained eval_lora eval_reward_guided eval_reward_guided_v2 \
  --baseline_run eval_lora \
  --reward_run eval_reward_guided_v2 \
  --eval_name evaluation_grpo_v2_compare
```

Build the report:

```bash
python3.10 scripts/build_report.py \
  --config configs/eval.yaml \
  --run_name grpo_v2_comparison \
  --eval_name evaluation_grpo_v2_compare
```

Primary report:

```text
reports/grpo_v2_comparison_report.md
```
