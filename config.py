from dataclasses import dataclass

@dataclass
class GPTConfig:
    block_size: int = 256       
    vocab_size: int = 4096      # <-- Updated for the new tokenizer
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 192
    dropout: float = 0.1

@dataclass
class TrainConfig:
    data_dir: str = "data"
    out_dir: str = "checkpoints"
    batch_size: int = 32
    max_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_iters: int = 100
    lr_decay_iters: int = 5000
    min_lr: float = 3e-5
    device: str = "cuda"
    