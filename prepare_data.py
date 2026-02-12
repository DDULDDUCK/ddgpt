from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

from config import TokenizerConfig
from dataset import tokenize_and_save
from tokenizer import ByteBPETokenizer


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if len(line) < 20:
            continue
        lines.append(line)
    return "\n".join(lines)


def download_kowiki() -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError:
        print("pip install datasets")
        return []

    print("Downloading Korean Wikipedia (lcw99/wikipedia-korean-20221001)...")
    ds = load_dataset("lcw99/wikipedia-korean-20221001", split="train")

    texts = []
    for item in ds:
        row = dict(item)  # type: ignore[arg-type]
        text = row.get("text", "")
        if text and len(text) > 100:
            texts.append(clean_text(text))

    print(f"  -> {len(texts)} documents loaded")
    return texts


def download_korean_textbooks() -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError:
        return []

    print("Downloading Korean Textbooks from HuggingFace...")
    ds = load_dataset("maywell/korean_textbooks", split="train", trust_remote_code=True)

    texts = []
    for item in ds:
        row = dict(item)  # type: ignore[arg-type]
        text = row.get("text", row.get("content", ""))
        if text and len(text) > 100:
            texts.append(clean_text(text))

    print(f"  -> {len(texts)} documents loaded")
    return texts


def prepare_data(
    sources: list[str],
    vocab_size: int = 32768,
    output_dir: str = "data/processed",
    tokenizer_dir: str = "data/tokenizer",
    max_docs: int | None = None,
) -> None:
    all_texts: list[str] = []

    for source in sources:
        if source == "kowiki":
            texts = download_kowiki()
        elif source == "textbooks":
            texts = download_korean_textbooks()
        elif Path(source).exists():
            raw = Path(source).read_text(encoding="utf-8", errors="ignore")
            texts = [clean_text(raw)]
        else:
            print(f"Unknown source: {source}, skipping")
            continue

        if max_docs and len(texts) > max_docs:
            texts = texts[:max_docs]

        all_texts.extend(texts)

    if not all_texts:
        print("No data collected. Using sample data.")
        from dataset import download_sample_data

        all_texts = download_sample_data()

    total_chars = sum(len(t) for t in all_texts)
    print(f"\nTotal: {len(all_texts)} documents, {total_chars:,} characters")

    tok_config = TokenizerConfig(vocab_size=vocab_size)
    tokenizer = ByteBPETokenizer(tok_config)

    training_sample = all_texts[: min(1000, len(all_texts))]
    tokenizer.train(training_sample, verbose=True)
    tokenizer.save(tokenizer_dir)
    print(f"Tokenizer saved to {tokenizer_dir}")

    tokenize_and_save(all_texts, tokenizer, output_dir)
    print(f"Processed data saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["kowiki"],
        help="Data sources: kowiki, textbooks, or path to text file",
    )
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--output", type=str, default="data/processed")
    parser.add_argument("--tokenizer-dir", type=str, default="data/tokenizer")
    parser.add_argument("--max-docs", type=int, default=None)
    args = parser.parse_args()

    prepare_data(
        args.sources, args.vocab_size, args.output, args.tokenizer_dir, args.max_docs
    )
