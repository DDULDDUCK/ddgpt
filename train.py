from __future__ import annotations

import math
import os
import time
from pathlib import Path

import torch

from config import ModelConfig, TrainConfig
from dataset import create_dataloaders, download_sample_data, tokenize_and_save
from model import GPT
from tokenizer import ByteBPETokenizer

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


def get_lr(step: int, config: TrainConfig) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps

    decay_steps = config.max_steps - config.warmup_steps
    progress = (step - config.warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr + (config.learning_rate - config.min_lr) * coeff


@torch.no_grad()
def estimate_loss(
    model: GPT,
    val_loader: torch.utils.data.DataLoader,
    config: TrainConfig,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(val_loader):
        if i >= config.eval_steps:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float("inf")


def train(
    model_config: ModelConfig | None = None,
    train_config: TrainConfig | None = None,
    data_dir: str = "data/processed",
    checkpoint_dir: str = "checkpoints",
    tokenizer_dir: str = "data/tokenizer",
    resume_from: str | None = None,
) -> None:
    model_config = model_config or ModelConfig()
    train_config = train_config or TrainConfig()

    torch.manual_seed(train_config.seed)

    device = torch.device(train_config.device)
    dtype = torch.bfloat16 if train_config.dtype == "bfloat16" else torch.float32

    data_path = Path(data_dir)
    if not (data_path / "train.bin").exists():
        print("No preprocessed data found. Generating sample data...")
        from config import TokenizerConfig

        texts = download_sample_data()
        tok_config = TokenizerConfig(vocab_size=model_config.vocab_size)
        tokenizer = ByteBPETokenizer(tok_config)
        tokenizer.train(texts, verbose=True)
        tokenizer.save(tokenizer_dir)
        tokenize_and_save(texts, tokenizer, data_dir)

    train_loader, val_loader = create_dataloaders(
        data_dir,
        seq_len=model_config.max_seq_len,
        batch_size=train_config.batch_size,
    )

    model = GPT(model_config).to(device)
    print(f"Model parameters: {model.param_count():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=train_config.weight_decay,
        fused=False,
    )

    start_step = 0
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"Resumed from step {start_step}")

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    train_iter = iter(train_loader)
    model.train()

    for step in range(start_step, train_config.max_steps):
        t0 = time.time()

        lr = get_lr(step, train_config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad()
        accum_loss = 0.0

        for micro_step in range(train_config.gradient_accumulation_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device), y.to(device)

            with torch.autocast(device_type=train_config.device, dtype=dtype):
                _, loss = model(x, y)
                loss = loss / train_config.gradient_accumulation_steps

            loss.backward()
            accum_loss += loss.item()

        if train_config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

        optimizer.step()

        dt = time.time() - t0
        tokens_per_sec = (
            train_config.batch_size
            * train_config.gradient_accumulation_steps
            * model_config.max_seq_len
            / dt
        )

        if step % train_config.log_interval == 0:
            print(
                f"step {step:>6d} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                f"{dt * 1000:.0f}ms | {tokens_per_sec:.0f} tok/s"
            )

        if step > 0 and step % train_config.eval_interval == 0:
            val_loss = estimate_loss(model, val_loader, train_config, device)
            print(f"  -> val_loss: {val_loss:.4f}")

        if step > 0 and step % train_config.save_interval == 0:
            ckpt_path = Path(checkpoint_dir) / f"step_{step:06d}.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "model_config": model_config,
                    "train_config": train_config,
                },
                ckpt_path,
            )
            print(f"  -> saved checkpoint: {ckpt_path}")

    final_path = Path(checkpoint_dir) / "final.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "step": train_config.max_steps,
            "model_config": model_config,
        },
        final_path,
    )
    print(f"Training complete. Final checkpoint: {final_path}")


if __name__ == "__main__":
    train()
