from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from config import ModelConfig, SFTConfig
from dataset import TextDataset
from model import GPT
from tokenizer import ByteBPETokenizer

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

CHAT_TEMPLATE = "<bos>[사용자] {user}\n[어시스턴트] {assistant}<eos>"


def format_chat_example(user: str, assistant: str) -> str:
    return f"[사용자] {user}\n[어시스턴트] {assistant}"


def load_sft_data(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)

    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [{"user": item["user"], "assistant": item["assistant"]} for item in raw]

    if path.suffix == ".jsonl":
        examples = []
        for line in path.read_text(encoding="utf-8").strip().split("\n"):
            if line.strip():
                item = json.loads(line)
                examples.append({"user": item["user"], "assistant": item["assistant"]})
        return examples

    raise ValueError(f"Unsupported file format: {path.suffix}")


def tokenize_sft_data(
    examples: list[dict[str, str]],
    tokenizer: ByteBPETokenizer,
    max_seq_len: int,
) -> np.ndarray:
    all_ids: list[int] = []
    for ex in examples:
        text = format_chat_example(ex["user"], ex["assistant"])
        ids = tokenizer.encode(text, add_special=True)
        if len(ids) <= max_seq_len:
            all_ids.extend(ids)
    return np.array(all_ids, dtype=np.uint16)


def create_sample_sft_data(output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    examples = [
        {"user": "안녕하세요!", "assistant": "안녕하세요! 무엇을 도와드릴까요?"},
        {
            "user": "오늘 날씨 어때?",
            "assistant": "저는 날씨 정보에 접근할 수 없지만, 기상청 앱을 확인해보시는 것을 추천드립니다.",
        },
        {
            "user": "파이썬이 뭐야?",
            "assistant": "파이썬은 1991년 귀도 반 로섬이 만든 프로그래밍 언어입니다. 문법이 간결하고 배우기 쉬워서 인기가 많습니다.",
        },
        {
            "user": "서울의 인구는?",
            "assistant": "서울의 인구는 약 950만 명입니다. 수도권 전체로 보면 약 2,600만 명이 거주하고 있습니다.",
        },
        {
            "user": "트랜스포머가 뭐야?",
            "assistant": "트랜스포머는 2017년 구글이 발표한 딥러닝 아키텍처입니다. 셀프 어텐션 메커니즘을 사용하여 자연어 처리에 혁명을 가져왔습니다.",
        },
        {
            "user": "한글은 누가 만들었어?",
            "assistant": "한글은 조선 제4대 왕인 세종대왕이 1443년에 창제하였습니다. 과학적이고 체계적인 문자 체계로 세계적으로 인정받고 있습니다.",
        },
        {
            "user": "감사합니다",
            "assistant": "천만에요! 다른 궁금한 점이 있으시면 언제든지 물어보세요.",
        },
        {"user": "1+1은?", "assistant": "1+1은 2입니다."},
    ]

    repeated = examples * 100
    output_path.write_text(
        json.dumps(repeated, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def sft_train(
    checkpoint_path: str,
    sft_data_path: str,
    tokenizer_dir: str = "data/tokenizer",
    output_dir: str = "checkpoints/sft",
    sft_config: SFTConfig | None = None,
    device: str = "mps",
) -> None:
    sft_config = sft_config or SFTConfig()

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ckpt.get("model_config", ModelConfig())

    model = GPT(model_config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.train()
    print(f"Loaded pretrained model: {model.param_count():,} params")

    tokenizer = ByteBPETokenizer.load(tokenizer_dir)

    data_path = Path(sft_data_path)
    if not data_path.exists():
        print("No SFT data found. Creating sample data...")
        create_sample_sft_data(data_path)

    examples = load_sft_data(data_path)
    print(f"Loaded {len(examples)} SFT examples")

    token_ids = tokenize_sft_data(examples, tokenizer, sft_config.max_seq_len)
    dataset = TextDataset(token_ids, sft_config.max_seq_len)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=sft_config.batch_size,
        shuffle=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=sft_config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    train_iter = iter(loader)
    for step in range(sft_config.max_steps):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            _, loss = model(x, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0:
            print(f"SFT step {step:>5d} | loss {loss.item():.4f}")

    output_path = Path(output_dir) / "sft_final.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model_config,
            "step": sft_config.max_steps,
        },
        output_path,
    )
    print(f"SFT complete. Saved to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/final.pt")
    parser.add_argument("--sft-data", type=str, default="data/sft_data.json")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer")
    parser.add_argument("--output", type=str, default="checkpoints/sft")
    parser.add_argument("--device", type=str, default="mps")
    args = parser.parse_args()

    sft_train(
        args.checkpoint, args.sft_data, args.tokenizer, args.output, device=args.device
    )
