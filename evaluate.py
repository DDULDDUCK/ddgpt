from __future__ import annotations

import argparse
import math
import os

import torch

from config import ModelConfig
from dataset import create_dataloaders
from model import GPT
from tokenizer import ByteBPETokenizer

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


@torch.no_grad()
def compute_perplexity(
    model: GPT,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int = 100,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for i, (x, y) in enumerate(data_loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        total_batches += 1

    avg_loss = total_loss / total_batches if total_batches > 0 else float("inf")
    return math.exp(avg_loss)


def evaluate_generation(
    model: GPT,
    tokenizer: ByteBPETokenizer,
    prompts: list[str],
    device: str = "mps",
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
) -> list[str]:
    model.eval()
    results = []

    for prompt in prompts:
        token_ids = tokenizer.encode(prompt, add_special=True)
        idx = torch.tensor([token_ids], dtype=torch.long, device=device)

        generated = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

        output = tokenizer.decode(generated[0].tolist())
        results.append(output)

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--max-batches", type=int, default=100)
    args = parser.parse_args()

    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_config = ckpt.get("model_config", ModelConfig())

    model = GPT(model_config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    print(f"Model: {model.param_count():,} parameters")

    from pathlib import Path

    if (Path(args.data_dir) / "val.bin").exists():
        _, val_loader = create_dataloaders(
            args.data_dir,
            seq_len=model_config.max_seq_len,
            batch_size=4,
        )
        ppl = compute_perplexity(model, val_loader, device, args.max_batches)
        print(f"Perplexity: {ppl:.2f}")

    tokenizer = ByteBPETokenizer.load(args.tokenizer)

    test_prompts = [
        "대한민국의 수도는",
        "인공지능 기술은",
        "오늘 날씨가",
        "한글은 세종대왕이",
    ]

    print("\n--- Generation Samples ---")
    outputs = evaluate_generation(model, tokenizer, test_prompts, args.device)
    for prompt, output in zip(test_prompts, outputs):
        print(f"\nPrompt: {prompt}")
        print(f"Output: {output}")
        print("-" * 50)


if __name__ == "__main__":
    main()
