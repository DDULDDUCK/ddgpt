# nanogpt-ko

한국어 LLM을 밑바닥부터 구현한 프로젝트. ~46M 파라미터, M4 Pro 24GB 최적화.

## 아키텍처 (2025-2026 최신)

| 컴포넌트 | 선택 | 이유 |
|----------|------|------|
| Attention | GQA (8Q / 4KV) | 40% 메모리 절약 |
| Activation | SwiGLU | 업계 표준, GELU 대비 +0.5~2% |
| Position | RoPE | 상대 위치 인코딩, 파라미터 불필요 |
| Normalization | RMSNorm (Pre-LN) | LayerNorm 대비 15% 빠름 |
| Tokenizer | Byte-level BPE | 한국어 UTF-8 3바이트 자연 병합 |

## 모델 스펙

```
vocab_size:    32,768
d_model:       512
n_layers:      10
n_heads:       8 (query) / 4 (KV)
head_dim:      64
ffn_hidden:    1,408
max_seq_len:   2,048
parameters:    ~46M
```

## 설치

```bash
cd nanogpt-ko
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy tqdm datasets wandb tiktoken regex
```

## 사용법

### 1. 데이터 준비

```bash
# 샘플 데이터로 빠른 테스트
python train.py

# 한국어 위키피디아 다운로드
python prepare_data.py --sources kowiki

# 여러 소스 혼합
python prepare_data.py --sources kowiki textbooks

# 커스텀 텍스트 파일
python prepare_data.py --sources my_data.txt
```

### 2. 학습

```bash
python train.py
```

### 3. 텍스트 생성

```bash
# 단일 프롬프트
python generate.py --checkpoint checkpoints/final.pt --prompt "대한민국의 수도는"

# 대화형 모드
python generate.py --checkpoint checkpoints/final.pt
```

### 4. SFT (대화형 전환)

```bash
# data/sft_data.json 준비 후:
python sft.py --checkpoint checkpoints/final.pt
```

SFT 데이터 형식:
```json
[
  {"user": "안녕하세요!", "assistant": "안녕하세요! 무엇을 도와드릴까요?"}
]
```

### 5. 평가

```bash
python evaluate.py --checkpoint checkpoints/final.pt
```

## 프로젝트 구조

```
nanogpt-ko/
├── config.py          # 하이퍼파라미터
├── tokenizer.py       # Byte-level BPE (직접 구현)
├── model.py           # GPT Transformer (RoPE, RMSNorm, GQA, SwiGLU)
├── dataset.py         # 데이터 로딩/전처리
├── train.py           # 사전학습 루프
├── generate.py        # 텍스트 생성 (interactive/batch)
├── sft.py             # Supervised Fine-Tuning
├── evaluate.py        # Perplexity 평가
├── prepare_data.py    # 한국어 데이터 다운로드
├── data/              # 학습 데이터
└── checkpoints/       # 모델 체크포인트
```

## 하드웨어 요구사항

- Apple M4 Pro 24GB (MPS backend)
- PyTorch 2.5+
- 저장공간: 데이터 크기에 따라 10~100GB
