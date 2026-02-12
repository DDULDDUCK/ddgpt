from __future__ import annotations

import os
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import ByteBPETokenizer


class TextDataset(Dataset):
    def __init__(self, token_ids: np.ndarray, seq_len: int):
        self.token_ids = token_ids
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.token_ids) - self.seq_len)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.token_ids[idx : idx + self.seq_len + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y


def clean_korean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if len(line) < 10:
            continue
        lines.append(line)
    return "\n".join(lines)


def load_text_files(data_dir: str | Path) -> list[str]:
    data_dir = Path(data_dir)
    texts = []
    for ext in ("*.txt", "*.md"):
        for fpath in sorted(data_dir.glob(ext)):
            raw = fpath.read_text(encoding="utf-8", errors="ignore")
            cleaned = clean_korean_text(raw)
            if cleaned:
                texts.append(cleaned)
    return texts


def tokenize_and_save(
    texts: list[str],
    tokenizer: ByteBPETokenizer,
    output_path: str | Path,
    split_ratio: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    all_ids: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text, add_special=True)
        all_ids.extend(ids)

    all_ids_np = np.array(all_ids, dtype=np.uint16)

    split_idx = int(len(all_ids_np) * split_ratio)
    train_ids = all_ids_np[:split_idx]
    val_ids = all_ids_np[split_idx:]

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    train_ids.tofile(output_path / "train.bin")
    val_ids.tofile(output_path / "val.bin")

    print(f"Train tokens: {len(train_ids):,}")
    print(f"Val tokens:   {len(val_ids):,}")

    return train_ids, val_ids


def load_tokens(path: str | Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint16)


def create_dataloaders(
    data_dir: str | Path,
    seq_len: int,
    batch_size: int,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    data_dir = Path(data_dir)
    train_ids = load_tokens(data_dir / "train.bin")
    val_ids = load_tokens(data_dir / "val.bin")

    train_ds = TextDataset(train_ids, seq_len)
    val_ds = TextDataset(val_ids, seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )
    return train_loader, val_loader


def download_sample_data(output_dir: str | Path = "data") -> list[str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_path = output_dir / "sample_ko.txt"
    if sample_path.exists():
        return [sample_path.read_text(encoding="utf-8")]

    sample_texts = [
        "대한민국은 동아시아에 위치한 국가이다. 수도는 서울이며, 한반도의 남쪽에 자리잡고 있다.",
        "인공지능은 인간의 지능을 모방하여 만든 컴퓨터 시스템이다. 머신러닝과 딥러닝은 인공지능의 하위 분야이다.",
        "한글은 세종대왕이 1443년에 창제한 문자 체계이다. 과학적이고 체계적인 구조로 세계에서 인정받고 있다.",
        "파이썬은 프로그래밍 언어 중 하나로, 문법이 간결하고 배우기 쉽다는 장점이 있다.",
        "트랜스포머는 2017년 구글이 발표한 딥러닝 아키텍처이다. 자연어 처리 분야에 혁명을 가져왔다.",
        "서울은 대한민국의 수도이자 최대 도시이다. 한강이 도시를 관통하며 흐르고 있다.",
        "봄이 되면 벚꽃이 피어나고, 여름에는 무더위가 찾아온다. 가을에는 단풍이 물들고, 겨울에는 눈이 내린다.",
        "음식은 문화의 중요한 부분이다. 한국의 대표적인 음식으로는 김치, 비빔밥, 불고기 등이 있다.",
        "교육은 사회 발전의 기초이다. 대한민국은 높은 교육열로 유명하며, 대학 진학률이 매우 높다.",
        "기술의 발전은 우리의 삶을 크게 변화시켰다. 스마트폰의 등장으로 정보 접근이 훨씬 쉬워졌다.",
        "경제는 국가의 발전에 핵심적인 역할을 한다. 대한민국은 세계 10위권의 경제 대국으로 성장하였다.",
        "건강한 생활 습관은 장수의 비결이다. 규칙적인 운동과 균형 잡힌 식사가 중요하다.",
        "문학은 인간의 감정과 경험을 언어로 표현하는 예술이다. 한국 문학은 오랜 역사와 전통을 가지고 있다.",
        "환경 보호는 미래 세대를 위한 우리의 의무이다. 지구 온난화와 기후 변화는 심각한 문제이다.",
        "우주 탐사는 인류의 오랜 꿈이다. 화성 탐사와 달 기지 건설 등 다양한 프로젝트가 진행되고 있다.",
    ]

    full_text = "\n\n".join(sample_texts)
    repeated = "\n\n".join([full_text] * 50)
    sample_path.write_text(repeated, encoding="utf-8")

    return [repeated]


if __name__ == "__main__":
    from config import TokenizerConfig

    texts = download_sample_data()
    print(f"Loaded {len(texts)} text(s), total chars: {sum(len(t) for t in texts):,}")

    config = TokenizerConfig(vocab_size=1000)
    tokenizer = ByteBPETokenizer(config)
    tokenizer.train(texts, verbose=True)

    train_ids, val_ids = tokenize_and_save(texts, tokenizer, "data/processed")
    print(f"\nSaved to data/processed/")
