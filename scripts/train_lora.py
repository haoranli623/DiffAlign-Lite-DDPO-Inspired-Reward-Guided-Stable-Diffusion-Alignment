#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cub import ManifestDataset, collate_latent_batch
from src.utils.io import ensure_dir, load_yaml, read_jsonl, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--checkpoint_every", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=None)
    parser.add_argument("--num_eval_prompts", type=int, default=None)
    return parser.parse_args()


def save_lora_adapter(unet: UNet2DConditionModel, output_dir: Path) -> None:
    state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(save_directory=str(output_dir), unet_lora_layers=state_dict)


def sample_eval_images(
    model_id: str,
    unet: UNet2DConditionModel,
    vae: AutoencoderKL,
    text_encoder: CLIPTextModel,
    tokenizer: CLIPTokenizer,
    prompts: list[str],
    output_dir: Path,
    step: int,
    dtype: torch.dtype,
) -> None:
    device = next(unet.parameters()).device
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
    output_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for idx, prompt in enumerate(prompts):
            autocast_context = (
                torch.autocast(device_type=device.type, dtype=dtype)
                if device.type == "cuda" and dtype == torch.float16
                else nullcontext()
            )
            with autocast_context:
                image = pipe(prompt=prompt, num_inference_steps=25, guidance_scale=7.5).images[0]
            image.save(output_dir / f"step_{step:06d}_{idx:02d}.png")


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    train_cfg = config["training"]
    if args.max_train_steps is not None:
        train_cfg["max_train_steps"] = args.max_train_steps
    if args.checkpoint_every is not None:
        train_cfg["checkpoint_every"] = args.checkpoint_every
    if args.eval_every is not None:
        train_cfg["eval_every"] = args.eval_every
    if args.num_eval_prompts is not None:
        train_cfg["num_eval_prompts"] = args.num_eval_prompts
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

    lora_config = LoraConfig(
        r=int(train_cfg["lora_rank"]),
        lora_alpha=int(train_cfg["lora_alpha"]),
        lora_dropout=float(train_cfg["lora_dropout"]),
        target_modules=list(train_cfg["target_modules"]),
    )
    unet.add_adapter(lora_config)
    for param in unet.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    train_records = read_jsonl(config["data"]["manifest_path"])
    dataset = ManifestDataset(train_records, image_size=int(config["model"]["image_size"]))
    dataloader = DataLoader(
        dataset,
        batch_size=int(train_cfg["train_batch_size_per_gpu"]),
        shuffle=True,
        num_workers=int(train_cfg["dataloader_num_workers"]),
        collate_fn=collate_latent_batch,
    )

    optimizer = torch.optim.AdamW(
        [param for param in unet.parameters() if param.requires_grad],
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=int(train_cfg["num_warmup_steps"]),
        num_training_steps=int(train_cfg["max_train_steps"]),
    )

    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(unet, optimizer, dataloader, lr_scheduler)
    text_encoder.to(accelerator.device)
    vae.to(accelerator.device)

    output_root = ensure_dir(Path(train_cfg["output_root"]) / args.run_name)
    sample_root = ensure_dir(ROOT / "outputs/samples" / args.run_name)
    eval_prompts = [row["prompt"] for row in read_jsonl(config["paths"]["eval_prompts_path"])[: int(train_cfg["num_eval_prompts"])]]

    progress_bar = tqdm(range(int(train_cfg["max_train_steps"])), disable=not accelerator.is_local_main_process)
    global_step = 0
    metrics_path = output_root / "train_metrics.jsonl"

    while global_step < int(train_cfg["max_train_steps"]):
        for batch in dataloader:
            with accelerator.accumulate(unet):
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                    token_ids = tokenizer(
                        batch["prompts"],
                        max_length=tokenizer.model_max_length,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    ).input_ids.to(accelerator.device)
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
                target = noise
                loss = torch.nn.functional.mse_loss(model_pred.float(), target.float(), reduction="mean")

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), float(train_cfg["max_grad_norm"]))
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix(loss=float(loss.detach().item()), lr=float(lr_scheduler.get_last_lr()[0]))

                if accelerator.is_main_process:
                    with metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps(
                                {
                                    "step": global_step,
                                    "loss": float(loss.detach().item()),
                                    "lr": float(lr_scheduler.get_last_lr()[0]),
                                }
                            )
                            + "\n"
                        )

                if global_step % int(train_cfg["checkpoint_every"]) == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        save_dir = output_root / f"checkpoint-{global_step:06d}"
                        save_lora_adapter(accelerator.unwrap_model(unet), save_dir)

                if global_step % int(train_cfg["eval_every"]) == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        sample_eval_images(
                            model_id=model_id,
                            unet=accelerator.unwrap_model(unet),
                            vae=vae,
                            text_encoder=text_encoder,
                            tokenizer=tokenizer,
                            prompts=eval_prompts,
                            output_dir=sample_root,
                            step=global_step,
                            dtype=weight_dtype,
                        )

                if global_step >= int(train_cfg["max_train_steps"]):
                    break
        else:
            continue
        break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_lora_adapter(accelerator.unwrap_model(unet), output_root / "final_adapter")
        with (output_root / "run_config.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)


if __name__ == "__main__":
    main()
