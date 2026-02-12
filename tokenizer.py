"""
Byte-level BPE Tokenizer — 밑바닥부터 구현

핵심 알고리즘:
1. 텍스트를 UTF-8 바이트 시퀀스로 변환
2. 가장 빈번한 바이트 쌍(pair)을 반복적으로 병합
3. vocab_size에 도달할 때까지 반복
4. 한국어는 UTF-8에서 3바이트이므로 초기 merge에서 자연스럽게 한글 음절이 형성됨
"""

from __future__ import annotations

import json
import unicodedata

import regex as re
from collections import Counter
from pathlib import Path

from config import TokenizerConfig

# --- 한국어 pre-tokenization 패턴 ---
# GPT-4 스타일 패턴을 한국어에 맞게 확장:
#   - 한글 음절 블록 (가-힣) 연속
#   - 영문 단어
#   - 숫자
#   - 공백
#   - 개별 특수문자
PAT = re.compile(
    r"""[가-힣]+|'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+"""
    r"""|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""",
    re.UNICODE,
)


def _get_pairs(token_ids: list[int]) -> Counter:
    pairs: Counter = Counter()
    for i in range(len(token_ids) - 1):
        pairs[(token_ids[i], token_ids[i + 1])] += 1
    return pairs


class ByteBPETokenizer:
    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()
        self.merges: list[tuple[int, int]] = []
        self.vocab: dict[int, bytes] = {}
        self.inverse_vocab: dict[bytes, int] = {}
        self.special_tokens: dict[str, int] = {}
        self._build_base_vocab()

    def _build_base_vocab(self) -> None:
        n_special = len(self.config.special_tokens)
        for idx, tok in enumerate(self.config.special_tokens):
            self.special_tokens[tok] = idx

        for b in range(256):
            self.vocab[n_special + b] = bytes([b])
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

    @property
    def base_vocab_size(self) -> int:
        return len(self.special_tokens) + 256

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.special_tokens["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.special_tokens["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.special_tokens["<unk>"]

    def train(self, texts: list[str], verbose: bool = True) -> None:
        text = unicodedata.normalize("NFC", "\n".join(texts))

        chunks: list[list[int]] = []
        for match in PAT.finditer(text):
            word = match.group()
            token_bytes = word.encode("utf-8")
            chunk = [self.inverse_vocab[bytes([b])] for b in token_bytes]
            chunks.append(chunk)

        num_merges = self.config.vocab_size - self.base_vocab_size
        if verbose:
            print(f"Training BPE: {num_merges} merges on {len(chunks)} chunks")

        for i in range(num_merges):
            pair_counts: Counter = Counter()
            for chunk in chunks:
                for j in range(len(chunk) - 1):
                    pair_counts[(chunk[j], chunk[j + 1])] += 1

            if not pair_counts:
                break

            best_pair = pair_counts.most_common(1)[0][0]
            new_id = self.base_vocab_size + i

            new_token_bytes = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.vocab[new_id] = new_token_bytes
            self.inverse_vocab[new_token_bytes] = new_id
            self.merges.append(best_pair)

            chunks = [self._merge_chunk(chunk, best_pair, new_id) for chunk in chunks]

            if verbose and (i + 1) % 1000 == 0:
                sample = new_token_bytes.decode("utf-8", errors="replace")
                print(
                    f"  merge {i + 1}/{num_merges}: {best_pair} -> {new_id} '{sample}'"
                )

        if verbose:
            print(f"Final vocab size: {self.vocab_size}")

    @staticmethod
    def _merge_chunk(chunk: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged: list[int] = []
        i = 0
        while i < len(chunk):
            if i < len(chunk) - 1 and chunk[i] == pair[0] and chunk[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(chunk[i])
                i += 1
        return merged

    def encode(self, text: str, add_special: bool = True) -> list[int]:
        text = unicodedata.normalize("NFC", text)
        token_ids: list[int] = []

        for match in PAT.finditer(text):
            word = match.group()
            chunk = [self.inverse_vocab[bytes([b])] for b in word.encode("utf-8")]

            for left, right in self.merges:
                chunk = self._merge_chunk(
                    chunk,
                    (left, right),
                    self.inverse_vocab.get(
                        self.vocab.get(left, b"") + self.vocab.get(right, b""),
                        -1,
                    ),
                )

            token_ids.extend(chunk)

        if add_special:
            token_ids = [self.bos_id] + token_ids + [self.eos_id]

        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        raw_bytes = b""
        special_ids = set(self.special_tokens.values())
        for tid in token_ids:
            if tid in special_ids:
                continue
            raw_bytes += self.vocab.get(tid, b"")
        return raw_bytes.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        merges_str = [f"{a} {b}" for a, b in self.merges]
        (path / "merges.txt").write_text("\n".join(merges_str), encoding="utf-8")

        vocab_serializable = {str(k): list(v) for k, v in self.vocab.items()}
        (path / "vocab.json").write_text(
            json.dumps(vocab_serializable, ensure_ascii=False), encoding="utf-8"
        )

        (path / "config.json").write_text(
            json.dumps(
                {
                    "vocab_size": self.config.vocab_size,
                    "special_tokens": dict(self.special_tokens),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        path = Path(path)

        meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
        config = TokenizerConfig(vocab_size=meta["vocab_size"])
        tok = cls(config)
        tok.special_tokens = meta["special_tokens"]

        vocab_raw = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        tok.vocab = {int(k): bytes(v) for k, v in vocab_raw.items()}
        tok.inverse_vocab = {v: k for k, v in tok.vocab.items()}

        merges_text = (path / "merges.txt").read_text(encoding="utf-8")
        tok.merges = []
        for line in merges_text.strip().split("\n"):
            if line:
                a, b = line.split()
                tok.merges.append((int(a), int(b)))

        return tok


if __name__ == "__main__":
    sample_texts = [
        "안녕하세요, 저는 한국어 언어 모델입니다.",
        "오늘 날씨가 정말 좋습니다. 산책하러 나가볼까요?",
        "인공지능 기술은 빠르게 발전하고 있습니다.",
        "대한민국의 수도는 서울입니다.",
        "프로그래밍을 배우는 것은 매우 재미있습니다.",
        "The quick brown fox jumps over the lazy dog.",
        "Hello world! This is a multilingual tokenizer.",
    ]

    config = TokenizerConfig(vocab_size=500)
    tokenizer = ByteBPETokenizer(config)
    tokenizer.train(sample_texts)

    test = "안녕하세요! Hello!"
    encoded = tokenizer.encode(test)
    decoded = tokenizer.decode(encoded)
    print(f"\nOriginal: {test}")
    print(f"Encoded:  {encoded}")
    print(f"Decoded:  {decoded}")
    print(f"Match:    {test == decoded}")
