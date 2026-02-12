from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 64
    ffn_hidden: int = 1408
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    dropout: float = 0.1
    norm_eps: float = 1e-6
    use_bias: bool = False
    tie_embeddings: bool = True

    @property
    def kv_heads_ratio(self) -> int:
        assert self.n_heads % self.n_kv_heads == 0
        return self.n_heads // self.n_kv_heads


@dataclass
class TrainConfig:
    batch_size: int = 8
    gradient_accumulation_steps: int = 8
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 10
    max_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    eval_interval: int = 500
    eval_steps: int = 20
    save_interval: int = 5000
    log_interval: int = 10
    device: str = "mps"
    compile_model: bool = False
    seed: int = 42


@dataclass
class TokenizerConfig:
    vocab_size: int = 32768
    min_frequency: int = 2
    special_tokens: tuple = ("<pad>", "<bos>", "<eos>", "<unk>")


@dataclass
class SFTConfig:
    learning_rate: float = 2e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_steps: int = 100
    warmup_steps: int = 20
    max_seq_len: int = 1024
    lora_rank: int = 0
