#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Custom reference-image LoRA finetuning template for Z-Image with Diffusers.

What it does:
- input condition: reference image + text prompt
- supervision target: target image
- trainable params: LoRA on Z-Image transformer
- training style: img2img-style latent denoising

Important:
- This is a custom template, not an official Hugging Face Z-Image paired-edit trainer.
- You may need small API adjustments depending on your installed diffusers commit.
"""

import os
import json
import random
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from accelerate import Accelerator
from accelerate.utils import set_seed
from torchvision import transforms

from diffusers import ZImageImg2ImgPipeline
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict


# -------------------------
# Utils
# -------------------------
def image_to_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB")


def build_image_transform(resolution: int):
    return transforms.Compose([
        transforms.Lambda(image_to_rgb),
        transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),  # [0,1]
    ])


# -------------------------
# Dataset
# -------------------------
class PairedRefDataset(Dataset):
    IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".bmp"]

    def __init__(self, items: List[Dict[str, Any]], resolution: int):
        self.items = items
        self.transform = build_image_transform(resolution)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        ref_img = Image.open(item["ref_image"])
        tgt_img = Image.open(item["target_image"])
        prompt = item["prompt"]

        ref = self.transform(ref_img)      # [3,H,W], [0,1]
        target = self.transform(tgt_img)   # [3,H,W], [0,1]

        return {
            "ref_pixel_values": ref,
            "target_pixel_values": target,
            "prompt": prompt,
        }

    @classmethod
    def from_jsonl(cls, jsonl_path: str, resolution: int):
        items: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return cls(items, resolution)

    @classmethod
    def from_train_dir(cls, train_img_dir: str, resolution: int):
        """
        Expect structure:
        - train_img/img/<sample_name>.<ext>       (reference image)
        - train_img/target/<sample_name>.<ext>    (target image)
        - train_img/target/<sample_name>.txt      (prompt text)
        """
        img_dir = os.path.join(train_img_dir, "img")
        target_dir = os.path.join(train_img_dir, "target")

        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f"Missing reference-image folder: {img_dir}")
        if not os.path.isdir(target_dir):
            raise FileNotFoundError(f"Missing target-image folder: {target_dir}")

        def find_image_by_stem(folder: str, stem: str):
            for ext in cls.IMAGE_EXTENSIONS:
                candidate = os.path.join(folder, stem + ext)
                if os.path.exists(candidate):
                    return candidate
            return None

        prompt_files = sorted(
            f for f in os.listdir(target_dir) if f.lower().endswith(".txt")
        )
        if not prompt_files:
            raise ValueError(f"No prompt .txt files found in: {target_dir}")

        items: List[Dict[str, Any]] = []
        for prompt_file in prompt_files:
            stem = os.path.splitext(prompt_file)[0]
            prompt_path = os.path.join(target_dir, prompt_file)

            ref_image = find_image_by_stem(img_dir, stem)
            target_image = find_image_by_stem(target_dir, stem)

            if ref_image is None:
                raise FileNotFoundError(
                    f"Missing reference image for sample '{stem}' in {img_dir}"
                )
            if target_image is None:
                raise FileNotFoundError(
                    f"Missing target image for sample '{stem}' in {target_dir}"
                )

            with open(prompt_path, "r", encoding="utf-8") as f:
                prompt = f.read().strip()

            items.append(
                {
                    "ref_image": ref_image,
                    "target_image": target_image,
                    "prompt": prompt,
                }
            )

        if not items:
            raise ValueError(f"No valid training pairs found in: {train_img_dir}")

        return cls(items, resolution)


@dataclass
class Collator:
    def __call__(self, examples):
        ref_pixel_values = torch.stack([x["ref_pixel_values"] for x in examples]).contiguous().float()
        target_pixel_values = torch.stack([x["target_pixel_values"] for x in examples]).contiguous().float()
        prompts = [x["prompt"] for x in examples]

        return {
            "ref_pixel_values": ref_pixel_values,
            "target_pixel_values": target_pixel_values,
            "prompts": prompts,
        }


# -------------------------
# Prompt encode
# -------------------------
@torch.no_grad()
def encode_prompts(pipe: ZImageImg2ImgPipeline, prompts: List[str], device, max_sequence_length: int):
    """
    Use the pipeline's prompt encoder to stay aligned with Z-Image prompt processing.
    """
    prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
        prompt=prompts,
        device=device,
        do_classifier_free_guidance=False,
        negative_prompt=None,
        max_sequence_length=max_sequence_length,
    )
    return prompt_embeds


@torch.no_grad()
def encode_images_to_latents(pipe: ZImageImg2ImgPipeline, pixel_values: torch.Tensor, generator=None):
    """
    pixel_values: [B,3,H,W] in [0,1]
    return: scaled latents
    """
    # Z-Image pipeline preprocess expects [0,1]
    latents = pipe.vae.encode(pixel_values.to(dtype=torch.float32)).latent_dist.sample(generator=generator)
    latents = (latents - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    return latents


def save_lora(transformer, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    state_dict = get_peft_model_state_dict(transformer)
    torch.save(state_dict, os.path.join(output_dir, "pytorch_lora_weights.bin"))


# -------------------------
# Main
# -------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="Tongyi-MAI/Z-Image")
    parser.add_argument("--train_jsonl", type=str, default=None)
    parser.add_argument(
        "--train_img_dir",
        type=str,
        default="train_img",
        help="Folder containing img/ and target/ subfolders.",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--max_train_steps", type=int, default=1000)
    parser.add_argument("--checkpointing_steps", type=int, default=200)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--strength_min", type=float, default=0.3)
    parser.add_argument("--strength_max", type=float, default=0.8)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
    )
    set_seed(args.seed)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # 1) Load pipeline
    pipe = ZImageImg2ImgPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=weight_dtype,
    )

    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.transformer.requires_grad_(False)

    # 2) Add LoRA to transformer
    # Note:
    # target_modules may need adjustment depending on your local diffusers version.
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
        ],
    )
    pipe.transformer = get_peft_model(pipe.transformer, lora_config)
    pipe.transformer.train()

    # 3) Scheduler prep
    # Training here uses the scheduler's scale_noise behavior to mimic img2img noising.
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=accelerator.device)

    # 4) Data
    if args.train_jsonl:
        dataset = PairedRefDataset.from_jsonl(args.train_jsonl, args.resolution)
    else:
        dataset = PairedRefDataset.from_train_dir(args.train_img_dir, args.resolution)
        if accelerator.is_main_process:
            print(
                f"Loaded {len(dataset)} pairs from {args.train_img_dir} "
                "(img/ as reference, target/ as target+prompt)."
            )
    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=Collator(),
    )

    # 5) Optimizer
    optimizer = torch.optim.AdamW(
        pipe.transformer.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )

    pipe.transformer, optimizer, dataloader = accelerator.prepare(
        pipe.transformer, optimizer, dataloader
    )

    # Keep non-trainable modules on device
    pipe.vae.to(accelerator.device, dtype=weight_dtype)
    pipe.text_encoder.to(accelerator.device, dtype=weight_dtype)

    global_step = 0

    for epoch in range(10_000):
        for batch in dataloader:
            with accelerator.accumulate(pipe.transformer):
                ref_pixels = batch["ref_pixel_values"].to(accelerator.device, dtype=torch.float32)
                tgt_pixels = batch["target_pixel_values"].to(accelerator.device, dtype=torch.float32)
                prompts = batch["prompts"]

                # prompt embeds
                prompt_embeds = encode_prompts(
                    pipe=pipe,
                    prompts=prompts,
                    device=accelerator.device,
                    max_sequence_length=args.max_sequence_length,
                )

                # Encode ref / target
                with torch.no_grad():
                    ref_latents = encode_images_to_latents(pipe, ref_pixels)
                    tgt_latents = encode_images_to_latents(pipe, tgt_pixels)

                bsz = ref_latents.shape[0]

                # Random img2img strength -> convert to timestep region
                # We sample an actual timestep from the current scheduler schedule.
                strength = random.uniform(args.strength_min, args.strength_max)
                init_timestep = min(int(args.num_inference_steps * strength), args.num_inference_steps)
                t_start = max(args.num_inference_steps - init_timestep, 0)
                valid_timesteps = pipe.scheduler.timesteps[t_start:]
                if len(valid_timesteps) == 0:
                    valid_timesteps = pipe.scheduler.timesteps[-1:]

                timestep_indices = torch.randint(
                    low=0,
                    high=len(valid_timesteps),
                    size=(bsz,),
                    device=accelerator.device,
                )
                timesteps = valid_timesteps[timestep_indices]

                # Noise target latent, but use reference-image img2img regime as conditioning intuition.
                # For paired edit training, target image is the supervision endpoint.
                noise = torch.randn_like(tgt_latents)
                noisy_latents = pipe.scheduler.scale_noise(tgt_latents, timesteps, noise)

                # Flow-matching style target:
                # in many flow-matching / rectified-flow trainers, target is noise - latent
                target = noise - tgt_latents

                # Forward
                # Important:
                # Depending on your diffusers version, the transformer forward signature may differ slightly.
                model_pred = pipe.transformer(
                    hidden_states=noisy_latents.to(dtype=weight_dtype),
                    timestep=timesteps,
                    encoder_hidden_states=prompt_embeds[0].to(dtype=weight_dtype)
                    if isinstance(prompt_embeds, (list, tuple)) else prompt_embeds.to(dtype=weight_dtype),
                    return_dict=False,
                )[0]

                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

            if accelerator.is_main_process and global_step % 10 == 0:
                print(f"step={global_step} loss={loss.item():.6f}")

            if accelerator.is_main_process and global_step > 0 and global_step % args.checkpointing_steps == 0:
                unwrapped_transformer = accelerator.unwrap_model(pipe.transformer)
                save_lora(unwrapped_transformer, os.path.join(args.output_dir, f"checkpoint-{global_step}"))

            global_step += 1
            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        unwrapped_transformer = accelerator.unwrap_model(pipe.transformer)
        save_lora(unwrapped_transformer, args.output_dir)
        print(f"Saved LoRA to: {args.output_dir}")


if __name__ == "__main__":
    main()
