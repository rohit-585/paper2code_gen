from dataclasses import dataclass


@dataclass
class TransformerConfig:
    # Model architecture parameters (Section 3 & Table 3)
    d_model: int = 512
    d_ff: int = 2048
    num_layers: int = 6           # N = 6
    num_heads: int = 8            # h = 8
    d_k: int = 64                 # d_k = d_model / h
    d_v: int = 64                 # d_v = d_model / h
    dropout: float = 0.1          # P_drop = 0.1 (base model)
    src_vocab_size: int = 37000   # BPE shared vocabulary size (Section 5.1)
    tgt_vocab_size: int = 37000
    share_embeddings: bool = True # Share weights between src, tgt embeddings and pre-softmax linear
    max_len: int = 5000           # Maximum sequence length supported by sinusoidal encodings

    # Optimization hyperparameters (Section 5.3)
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_eps: float = 1e-9
    warmup_steps: int = 4000
    label_smoothing: float = 0.1  # ϵ_ls = 0.1 (Section 5.4)

    # Decoding hyperparameters (Section 6.1)
    beam_size: int = 4
    length_penalty_alpha: float = 0.6
    max_len_offset: int = 50      # input length + 50 (Section 6.1)

    # Special token ids
    pad_idx: int = 0
    bos_idx: int = 1
    eos_idx: int = 2
    unk_idx: int = 3


def get_base_config() -> TransformerConfig:
    """Base model configuration from Table 3."""
    return TransformerConfig(
        d_model=512,
        d_ff=2048,
        num_layers=6,
        num_heads=8,
        d_k=64,
        d_v=64,
        dropout=0.1,
    )


def get_big_config() -> TransformerConfig:
    """Big model configuration from Table 3."""
    return TransformerConfig(
        d_model=1024,
        d_ff=4096,
        num_layers=6,
        num_heads=16,
        d_k=64,
        d_v=64,
        dropout=0.3, # 0.3 for En-De; 0.1 for En-Fr (Section 6.1)
    )


def get_parsing_config() -> TransformerConfig:
    """English constituency parsing configuration (Section 6.3)."""
    return TransformerConfig(
        d_model=1024,
        d_ff=4096,
        num_layers=4,
        num_heads=16,
        d_k=64,
        d_v=64,
        dropout=0.2, # guessed tuned value between 0.1 and 0.3 for WSJ
        beam_size=21,
        length_penalty_alpha=0.3,
        max_len_offset=300,
    )
