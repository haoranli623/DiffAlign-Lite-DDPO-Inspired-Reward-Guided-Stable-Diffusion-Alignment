#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft.utils import get_peft_model_state_dict
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rewards.clip_reward import ClipRewardScorer
from src.training.group_relative_update import (
    group_relative_advantages,
    per_example_noise_mse,
    per_example_prediction_mse,
)
from src.utils.io import ensure_dir, load_yaml, read_jsonl, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--init_adapter", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--max_optimizer_steps", type=int, default=None)
    parser.add_argument("--num_candidates_per_prompt", type=int, default=None)
    return parser.parse_args()


def save_lora_adapter(unet: UNet2DConditionModel, output_dir: Path) -> None:
    state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(save_directory=str(output_dir), unet_lora_layers=state_dict)


def pil_to_normalized_tensor(image: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)


def pipeline_autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype == torch.float16:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return nullcontext()


def build_pipeline(
    model_id: str,
    unet: UNet2DConditionModel,
    vae: AutoencoderKL,
    text_encoder: CLIPTextModel,
    tokenizer: CLIPTokenizer,
    device: torch.device,
    dtype: torch.dtype,
) -> StableDiffusionPipeline:
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        unet=unet,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        safety_checker=None,
        torch_dtype=dtype,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_unet_with_optional_lora(
    model_id: str,
    dtype: torch.dtype,
    adapter_path: str | None,
    adapter_name: str,
) -> UNet2DConditionModel:
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype)
    unet.requires_grad_(False)
    if adapter_path:
        lora_state_dict, network_alphas = StableDiffusionPipeline.lora_state_dict(adapter_path)
        StableDiffusionPipeline.load_lora_into_unet(
            state_dict=lora_state_dict,
            network_alphas=network_alphas,
            unet=unet,
            adapter_name=adapter_name,
        )
    return unet


def build_reference_unet(
    model_id: str,
    dtype: torch.dtype,
    kl_cfg: dict[str, Any],
    init_adapter: str,
    device: torch.device,
) -> UNet2DConditionModel:
    reference = str(kl_cfg.get("reference", "lora_init"))
    if reference == "lora_init":
        adapter_path = init_adapter
    elif reference == "pretrained":
        adapter_path = None
    elif reference == "adapter_path":
        adapter_path = kl_cfg.get("adapter_path")
        if not adapter_path:
            raise ValueError("kl.reference=adapter_path requires kl.adapter_path")
    else:
        raise ValueError(f"Unsupported kl.reference: {reference}")

    reference_unet = load_unet_with_optional_lora(
        model_id=model_id,
        dtype=dtype,
        adapter_path=adapter_path,
        adapter_name="reference",
    )
    reference_unet.requires_grad_(False)
    reference_unet.eval()
    reference_unet.to(device)
    return reference_unet


def validate_training_inputs(
    init_adapter: str,
    rollout_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    kl_cfg: dict[str, Any],
) -> None:
    init_adapter_path = Path(init_adapter)
    if not init_adapter_path.exists():
        raise FileNotFoundError(f"--init_adapter does not exist: {init_adapter}")
    if int(rollout_cfg["prompt_batch_size_per_gpu"]) < 1:
        raise ValueError("rollout.prompt_batch_size_per_gpu must be at least 1")
    if int(rollout_cfg["num_candidates_per_prompt"]) < 2:
        raise ValueError("rollout.num_candidates_per_prompt must be at least 2 for group-relative advantages")
    if int(train_cfg["train_chunk_size_per_gpu"]) < 1:
        raise ValueError("training.train_chunk_size_per_gpu must be at least 1")
    if str(kl_cfg.get("reference", "lora_init")) == "adapter_path":
        adapter_path = kl_cfg.get("adapter_path")
        if not adapter_path:
            raise ValueError("kl.reference=adapter_path requires kl.adapter_path")
        if not Path(adapter_path).exists():
            raise FileNotFoundError(f"kl.adapter_path does not exist: {adapter_path}")


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    train_cfg = config["training"]
    rollout_cfg = config["rollout"]
    kl_cfg = config["kl"]

    if args.max_optimizer_steps is not None:
        train_cfg["max_optimizer_steps"] = int(args.max_optimizer_steps)
    if args.num_candidates_per_prompt is not None:
        rollout_cfg["num_candidates_per_prompt"] = int(args.num_candidates_per_prompt)

    validate_training_inputs(args.init_adapter, rollout_cfg, train_cfg, kl_cfg)

    set_global_seed(int(train_cfg["seed"]))

    if bool(train_cfg.get("require_cuda", True)) and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for grpo_v2 by default, but torch.cuda.is_available() is False. "
            "Check NVIDIA driver/container GPU access, or set training.require_cuda=false for an explicit CPU debug run."
        )

    accelerator = Accelerator(mixed_precision=str(train_cfg.get("mixed_precision", "fp16")))
    weight_dtype = torch.float16 if accelerator.mixed_precision == "fp16" else torch.float32
    model_id = config["model"]["model_id"]

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=weight_dtype)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=weight_dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    unet = load_unet_with_optional_lora(
        model_id=model_id,
        dtype=weight_dtype,
        adapter_path=args.init_adapter,
        adapter_name="default",
    )
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    if bool(train_cfg.get("gradient_checkpointing", False)):
        unet.enable_gradient_checkpointing()

    trainable_params = [param for param in unet.parameters() if param.requires_grad]
    for param in trainable_params:
        param.data = param.data.float()
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found after loading --init_adapter")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    max_optimizer_steps = int(train_cfg["max_optimizer_steps"])
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=int(train_cfg.get("num_warmup_steps", max(1, max_optimizer_steps // 20))),
        num_training_steps=max_optimizer_steps,
    )

    unet, optimizer, lr_scheduler = accelerator.prepare(unet, optimizer, lr_scheduler)
    vae.to(accelerator.device)
    text_encoder.to(accelerator.device)
    vae.eval()
    text_encoder.eval()

    reference_unet = build_reference_unet(
        model_id=model_id,
        dtype=weight_dtype,
        kl_cfg=kl_cfg,
        init_adapter=args.init_adapter,
        device=accelerator.device,
    )
    reward_scorer = ClipRewardScorer(config["reward"]["model_id"], accelerator.device)

    pipeline = build_pipeline(
        model_id=model_id,
        unet=accelerator.unwrap_model(unet),
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        device=accelerator.device,
        dtype=weight_dtype,
    )

    prompts_pool = read_jsonl(rollout_cfg["train_prompts_path"])
    eval_prompts = read_jsonl(rollout_cfg["eval_prompts_path"])[:4]
    output_root = ensure_dir(Path(train_cfg["output_root"]) / args.run_name)
    reward_log_dir = ensure_dir(Path(train_cfg["reward_log_root"]) / args.run_name)
    sample_root = ensure_dir(Path(train_cfg["sample_root"]) / args.run_name)
    reward_log_path = reward_log_dir / "reward_metrics.jsonl"

    prompt_batch_size = int(rollout_cfg["prompt_batch_size_per_gpu"])
    candidates_per_prompt = int(rollout_cfg["num_candidates_per_prompt"])
    train_chunk_size = int(train_cfg["train_chunk_size_per_gpu"])
    kl_weight = float(kl_cfg["weight"])
    policy_loss_coef = float(train_cfg.get("policy_loss_coef", 1.0))

    progress = tqdm(range(max_optimizer_steps), disable=not accelerator.is_local_main_process)
    prompt_index = accelerator.process_index
    rollout_images_seen = 0
    prompt_groups_seen = 0

    for optimizer_step in range(1, max_optimizer_steps + 1):
        unwrapped_unet = accelerator.unwrap_model(unet)
        unwrapped_unet.eval()

        prompt_rows = []
        for _ in range(prompt_batch_size):
            prompt_rows.append(prompts_pool[prompt_index % len(prompts_pool)])
            prompt_index += accelerator.num_processes

        images: list[Image.Image] = []
        prompts: list[str] = []
        prompt_ids: list[str] = []
        seeds: list[int] = []
        group_ids: list[int] = []

        with torch.no_grad():
            for group_idx, prompt_row in enumerate(prompt_rows):
                for candidate_idx in range(candidates_per_prompt):
                    seed = (
                        int(train_cfg["seed"])
                        + optimizer_step * 100_000
                        + accelerator.process_index * 10_000
                        + group_idx * candidates_per_prompt
                        + candidate_idx
                    )
                    generator = torch.Generator(device=accelerator.device.type).manual_seed(seed)
                    with pipeline_autocast_context(accelerator.device, weight_dtype):
                        image = pipeline(
                            prompt=prompt_row["prompt"],
                            num_inference_steps=int(rollout_cfg["num_inference_steps"]),
                            guidance_scale=float(rollout_cfg["guidance_scale"]),
                            generator=generator,
                        ).images[0]
                    images.append(image)
                    prompts.append(prompt_row["prompt"])
                    prompt_ids.append(prompt_row["prompt_id"])
                    seeds.append(seed)
                    group_ids.append(group_idx)

        rewards_cpu = reward_scorer.score(prompts, images)
        rewards = rewards_cpu.to(accelerator.device)
        group_ids_tensor = torch.tensor(group_ids, device=accelerator.device, dtype=torch.long)
        advantages = group_relative_advantages(
            rewards,
            group_ids_tensor,
            eps=float(train_cfg["advantage_eps"]),
            clip=float(train_cfg["advantage_clip"]),
        )

        image_tensor = torch.cat(
            [pil_to_normalized_tensor(image, accelerator.device, weight_dtype) for image in images],
            dim=0,
        )
        token_ids = tokenizer(
            prompts,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(accelerator.device)

        unwrapped_unet.train()
        optimizer.zero_grad(set_to_none=True)
        total_examples = image_tensor.shape[0]
        policy_loss_total = torch.zeros((), device=accelerator.device)
        kl_loss_total = torch.zeros((), device=accelerator.device)
        mse_total = torch.zeros((), device=accelerator.device)

        for chunk_start in range(0, total_examples, train_chunk_size):
            chunk_end = min(chunk_start + train_chunk_size, total_examples)
            is_last_chunk = chunk_end >= total_examples
            sync_context = nullcontext() if is_last_chunk else accelerator.no_sync(unet)
            with sync_context:
                image_chunk = image_tensor[chunk_start:chunk_end]
                token_chunk = token_ids[chunk_start:chunk_end]
                advantage_chunk = advantages[chunk_start:chunk_end]

                with torch.no_grad():
                    latents = vae.encode(image_chunk).latent_dist.sample() * vae.config.scaling_factor
                    encoder_hidden_states = text_encoder(token_chunk)[0]
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(
                        0,
                        noise_scheduler.config.num_train_timesteps,
                        (latents.shape[0],),
                        device=latents.device,
                        dtype=torch.long,
                    )
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                    reference_pred = reference_unet(noisy_latents, timesteps, encoder_hidden_states).sample

                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                per_example_mse = per_example_noise_mse(model_pred, noise)
                per_example_kl = per_example_prediction_mse(model_pred, reference_pred)

                chunk_policy_loss = (advantage_chunk.to(per_example_mse.device) * per_example_mse).sum() / total_examples
                chunk_kl_loss = per_example_kl.sum() / total_examples
                chunk_loss = policy_loss_coef * chunk_policy_loss + kl_weight * chunk_kl_loss

                policy_loss_total = policy_loss_total + chunk_policy_loss.detach()
                kl_loss_total = kl_loss_total + chunk_kl_loss.detach()
                mse_total = mse_total + per_example_mse.detach().sum() / total_examples
                accelerator.backward(chunk_loss)

        accelerator.clip_grad_norm_(unet.parameters(), float(train_cfg["max_grad_norm"]))
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        rollout_images_seen += total_examples * accelerator.num_processes
        prompt_groups_seen += prompt_batch_size * accelerator.num_processes

        gathered_rewards = accelerator.gather(rewards.detach())
        gathered_advantages = accelerator.gather(advantages.detach())
        gathered_policy = accelerator.gather(policy_loss_total.detach().unsqueeze(0))
        gathered_kl = accelerator.gather(kl_loss_total.detach().unsqueeze(0))
        gathered_mse = accelerator.gather(mse_total.detach().unsqueeze(0))

        reward_mean = gathered_rewards.mean().item()
        reward_std = gathered_rewards.std(unbiased=False).item()
        advantage_mean = gathered_advantages.mean().item()
        advantage_std = gathered_advantages.std(unbiased=False).item()
        advantage_min = gathered_advantages.min().item()
        advantage_max = gathered_advantages.max().item()
        positive_advantage_frac = (gathered_advantages > 0).float().mean().item()
        policy_loss_mean = gathered_policy.mean().item()
        kl_loss_mean = gathered_kl.mean().item()
        mse_mean = gathered_mse.mean().item()
        total_loss_mean = policy_loss_coef * policy_loss_mean + kl_weight * kl_loss_mean

        progress.update(1)
        progress.set_postfix(
            reward=reward_mean,
            adv_std=advantage_std,
            policy=policy_loss_mean,
            kl=kl_loss_mean,
        )

        if accelerator.is_main_process:
            with reward_log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "optimizer_step": optimizer_step,
                            "rollout_images_seen": rollout_images_seen,
                            "prompt_groups_seen": prompt_groups_seen,
                            "prompt_ids": prompt_ids,
                            "seeds": seeds,
                            "training_reward_model": config["reward"]["model_id"],
                            "kl_reference": kl_cfg.get("reference", "lora_init"),
                            "kl_weight": kl_weight,
                            "policy_loss_coef": policy_loss_coef,
                            "num_candidates_per_prompt": candidates_per_prompt,
                            "prompt_batch_size_per_gpu": prompt_batch_size,
                            "train_chunk_size_per_gpu": train_chunk_size,
                            "reward_mean": reward_mean,
                            "reward_std": reward_std,
                            "advantage_mean": advantage_mean,
                            "advantage_std": advantage_std,
                            "advantage_min": advantage_min,
                            "advantage_max": advantage_max,
                            "positive_advantage_frac": positive_advantage_frac,
                            "policy_loss": policy_loss_mean,
                            "kl_loss": kl_loss_mean,
                            "mse": mse_mean,
                            "total_loss": total_loss_mean,
                            "lr": float(lr_scheduler.get_last_lr()[0]),
                        }
                    )
                    + "\n"
                )

            if optimizer_step % int(train_cfg["sample_every"]) == 0 or optimizer_step == max_optimizer_steps:
                for idx, image in enumerate(images[: int(train_cfg["save_image_limit"])]):
                    image.save(sample_root / f"step_{optimizer_step:06d}_{idx:02d}.png")

        if optimizer_step % int(train_cfg["checkpoint_every"]) == 0 or optimizer_step == max_optimizer_steps:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                save_lora_adapter(unwrapped_unet, output_root / f"checkpoint-{optimizer_step:06d}")

        if accelerator.is_main_process and (
            optimizer_step % int(train_cfg["sample_every"]) == 0 or optimizer_step == max_optimizer_steps
        ):
            unwrapped_unet.eval()
            with torch.no_grad():
                for idx, eval_prompt in enumerate(eval_prompts):
                    with pipeline_autocast_context(accelerator.device, weight_dtype):
                        eval_image = pipeline(
                            prompt=eval_prompt["prompt"],
                            num_inference_steps=int(rollout_cfg["num_inference_steps"]),
                            guidance_scale=float(rollout_cfg["guidance_scale"]),
                        ).images[0]
                    eval_image.save(sample_root / f"eval_step_{optimizer_step:06d}_{idx:02d}.png")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_lora_adapter(accelerator.unwrap_model(unet), output_root / "final_adapter")
        run_config = {
            "config": config,
            "cli_args": vars(args),
            "method_label": "GRPO/DDPO-style group-relative, KL-regularized reward tuning",
            "notes": [
                "Uses per-prompt group-relative advantages over sampled candidates.",
                "Uses a frozen reference UNet prediction-MSE regularizer as an approximate diffusion KL.",
                "Does not implement exact DDPO/PPO trajectory log-prob caching or clipped importance ratios.",
            ],
        }
        with (output_root / "run_config.json").open("w", encoding="utf-8") as handle:
            json.dump(run_config, handle, indent=2)


if __name__ == "__main__":
    main()
