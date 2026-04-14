#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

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
from src.training.reward_weighted_update import reward_to_weights, reward_weighted_noise_loss
from src.utils.io import ensure_dir, load_yaml, read_jsonl, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--init_adapter", required=True)
    parser.add_argument("--run_name", required=True)
    return parser.parse_args()


def save_lora_adapter(unet: UNet2DConditionModel, output_dir: Path) -> None:
    state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(save_directory=str(output_dir), unet_lora_layers=state_dict)


def pil_to_normalized_tensor(image: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    return tensor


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


def pipeline_autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype == torch.float16:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return nullcontext()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    train_cfg = config["training"]
    set_global_seed(int(train_cfg["seed"]))

    accelerator = Accelerator(gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]), mixed_precision="fp16")
    weight_dtype = torch.float16 if accelerator.mixed_precision == "fp16" else torch.float32
    model_id = config["model"]["model_id"]

    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=weight_dtype)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=weight_dtype)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=weight_dtype)
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    lora_state_dict, network_alphas = StableDiffusionPipeline.lora_state_dict(args.init_adapter)
    StableDiffusionPipeline.load_lora_into_unet(
        state_dict=lora_state_dict,
        network_alphas=network_alphas,
        unet=unet,
        adapter_name="default",
    )
    for param in unet.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    optimizer = torch.optim.AdamW(
        [param for param in unet.parameters() if param.requires_grad],
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=max(10, int(train_cfg["max_train_steps"]) // 20),
        num_training_steps=int(train_cfg["max_train_steps"]),
    )

    unet, optimizer, lr_scheduler = accelerator.prepare(unet, optimizer, lr_scheduler)
    vae.to(accelerator.device)
    text_encoder.to(accelerator.device)

    prompts_pool = read_jsonl(config["rollout"]["train_prompts_path"])
    eval_prompts = read_jsonl(config["rollout"]["eval_prompts_path"])[:4]
    output_root = ensure_dir(Path(train_cfg["output_root"]) / args.run_name)
    reward_log_dir = ensure_dir(Path(train_cfg["reward_log_root"]) / args.run_name)
    sample_root = ensure_dir(Path(train_cfg["sample_root"]) / args.run_name)
    reward_log_path = reward_log_dir / "reward_metrics.jsonl"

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

    progress = tqdm(range(int(train_cfg["max_train_steps"])), disable=not accelerator.is_local_main_process)
    prompt_index = accelerator.process_index

    for global_step in range(1, int(train_cfg["max_train_steps"]) + 1):
        batch_size = int(config["rollout"]["rollout_batch_size_per_gpu"])
        prompt_rows = []
        for _ in range(batch_size):
            prompt_rows.append(prompts_pool[prompt_index % len(prompts_pool)])
            prompt_index += accelerator.num_processes
        prompts = [row["prompt"] for row in prompt_rows]
        seeds = [
            int(train_cfg["seed"]) + global_step * 1000 + accelerator.process_index * 100 + idx
            for idx in range(batch_size)
        ]

        images = []
        with torch.no_grad():
            for prompt, seed in zip(prompts, seeds):
                generator = torch.Generator(device=accelerator.device.type).manual_seed(seed)
                with pipeline_autocast_context(accelerator.device, weight_dtype):
                    image = pipeline(
                        prompt=prompt,
                        num_inference_steps=int(config["rollout"]["num_inference_steps"]),
                        guidance_scale=float(config["rollout"]["guidance_scale"]),
                        generator=generator,
                    ).images[0]
                images.append(image)

        rewards_cpu = reward_scorer.score(prompts, images)
        rewards = rewards_cpu.to(accelerator.device)
        weights = reward_to_weights(
            rewards,
            beta=float(train_cfg["reward_beta"]),
            weight_min=float(train_cfg["reward_weight_min"]),
            weight_max=float(train_cfg["reward_weight_max"]),
        ).to(accelerator.device)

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

        with accelerator.accumulate(unet):
            with torch.no_grad():
                latents = vae.encode(image_tensor).latent_dist.sample() * vae.config.scaling_factor
                encoder_hidden_states = text_encoder(token_ids)[0]
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=latents.device,
                dtype=torch.long,
            )
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            loss, per_example_mse = reward_weighted_noise_loss(model_pred, noise, weights)

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(unet.parameters(), float(train_cfg["max_grad_norm"]))
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        reward_mean = accelerator.gather(rewards.detach()).mean().item()
        loss_mean = accelerator.gather(loss.detach().unsqueeze(0)).mean().item()
        weight_mean = accelerator.gather(weights.detach()).mean().item()
        mse_mean = accelerator.gather(per_example_mse.detach()).mean().item()

        progress.update(1)
        progress.set_postfix(reward=reward_mean, loss=loss_mean, weight=weight_mean)

        if accelerator.is_main_process:
            with reward_log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "step": global_step,
                            "prompts": prompts,
                            "seeds": seeds,
                            "reward": reward_mean,
                            "weight": weight_mean,
                            "loss": loss_mean,
                            "per_example_mse": mse_mean,
                            "lr": float(lr_scheduler.get_last_lr()[0]),
                        }
                    )
                    + "\n"
                )
            if global_step % int(train_cfg["sample_every"]) == 0:
                for idx, image in enumerate(images[: int(train_cfg["save_image_limit"])]):
                    save_path = sample_root / f"step_{global_step:06d}_{idx:02d}.png"
                    image.save(save_path)

        if global_step % int(train_cfg["checkpoint_every"]) == 0:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                save_lora_adapter(accelerator.unwrap_model(unet), output_root / f"checkpoint-{global_step:06d}")

        if accelerator.is_main_process and global_step % int(train_cfg["sample_every"]) == 0:
            with torch.no_grad():
                for idx, eval_prompt in enumerate(eval_prompts):
                    with pipeline_autocast_context(accelerator.device, weight_dtype):
                        eval_image = pipeline(
                            prompt=eval_prompt["prompt"],
                            num_inference_steps=int(config["rollout"]["num_inference_steps"]),
                            guidance_scale=float(config["rollout"]["guidance_scale"]),
                        ).images[0]
                    eval_image.save(sample_root / f"eval_step_{global_step:06d}_{idx:02d}.png")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_lora_adapter(accelerator.unwrap_model(unet), output_root / "final_adapter")
        with (output_root / "run_config.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)


if __name__ == "__main__":
    main()
