from __future__ import annotations

import argparse

import torch

from config import ModelConfig
from model import GPT
from tokenizer import ByteBPETokenizer


def load_model(
    checkpoint_path: str,
    device: str = "mps",
) -> tuple[GPT, ModelConfig]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "model_config" in ckpt:
        config = ckpt["model_config"]
    else:
        config = ModelConfig()

    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, config


def generate_text(
    model: GPT,
    tokenizer: ByteBPETokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    device: str = "mps",
) -> str:
    token_ids = tokenizer.encode(prompt, add_special=True)
    idx = torch.tensor([token_ids], dtype=torch.long, device=device)

    generated = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

    return tokenizer.decode(generated[0].tolist())


def interactive_mode(
    model: GPT,
    tokenizer: ByteBPETokenizer,
    device: str = "mps",
) -> None:
    print("=== nanogpt-ko Interactive Mode ===")
    print("Type your prompt (or 'quit' to exit)\n")

    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if prompt.strip().lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        if not prompt.strip():
            continue

        output = generate_text(model, tokenizer, prompt, device=device)
        print(f"\n{output}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    model, _ = load_model(args.checkpoint, args.device)

    print(f"Model loaded: {model.param_count():,} parameters")

    if args.prompt:
        output = generate_text(
            model,
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=args.device,
        )
        print(output)
    else:
        interactive_mode(model, tokenizer, args.device)


if __name__ == "__main__":
    main()
