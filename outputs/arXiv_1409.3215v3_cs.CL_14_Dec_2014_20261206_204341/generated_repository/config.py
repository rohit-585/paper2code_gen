"""
Configuration parameters for Sequence-to-Sequence Learning.
Values strictly follow the paper specifications (with guessed/default values marked).
"""

class Config:
    # Vocabulary sizes (Paper Section 3.1 & 3.4)
    src_vocab_size = 160000
    tgt_vocab_size = 80000

    # Model dimensions (Paper Section 3.4)
    embed_dim = 1000
    hidden_dim = 1000
    num_layers = 4

    # Special tokens
    pad_token = "<PAD>"
    unk_token = "<UNK>"
    eos_token = "<EOS>"
    bos_token = "<BOS>"

    # Training hyperparameters (Paper Section 3.4)
    batch_size = 128
    learning_rate = 0.7
    max_epochs = 7.5
    lr_decay_start_epoch = 5.0
    grad_clip_threshold = 5.0
    init_weight_bound = 0.08  # Uniform distribution between -0.08 and 0.08

    # Decoding / Beam Search
    beam_size = 12  # Paper Table 1
    max_decode_len = 50
