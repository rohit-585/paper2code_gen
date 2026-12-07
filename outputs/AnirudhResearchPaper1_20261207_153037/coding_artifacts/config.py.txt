from dataclasses import dataclass, field
from typing import List, Tuple, Dict


@dataclass
class DatasetConfig:
    name: str
    image_size: int
    in_channels: int
    tau_schedule: str
    ch_mult: Tuple[int, ...]
    attn_resolutions: Tuple[int, ...]
    base_channels: int
    num_res_blocks: int
    dropout: float


@dataclass
class DiffusionConfig:
    T: int = 1000  # Stated in Section 5
    beta_start: float = 1e-4  # guessed: Ho et al. (2020) linear schedule heuristic referenced in Appendix D.1
    beta_end: float = 0.02  # guessed: Ho et al. (2020) linear schedule heuristic referenced in Appendix D.1


@dataclass
class TrainConfig:
    batch_size: int = 128  # guessed: standard DDPM training batch size for 32x32
    lr: float = 2e-4  # guessed: standard Adam learning rate from Ho et al. (2020)
    epochs: int = 200  # guessed
    ema_decay: float = 0.9999  # guessed: standard DDPM EMA decay
    grad_clip: float = 1.0  # guessed
    num_workers: int = 4  # guessed
    log_interval: int = 100  # guessed
    save_interval: int = 10  # guessed


@dataclass
class EvalConfig:
    steps_options: List[int] = field(default_factory=lambda: [10, 20, 50, 100, 1000])  # Stated in Table 1
    eta_options: List[float] = field(default_factory=lambda: [0.0, 0.2, 0.5, 1.0])  # Stated in Table 1
    interp_steps: int = 50  # Stated in Figure 6, 11, 12, 13 (dim(tau) = 50)
    eval_batch_size: int = 64  # guessed


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "cifar10": DatasetConfig(
        name="cifar10",
        image_size=32,  # Stated in Appendix D.1 (32x32)
        in_channels=3,
        tau_schedule="quadratic",  # Stated in Appendix D.2
        ch_mult=(1, 2, 2, 2),  # guessed: 4 resolutions (32->16->8->4) matching Ho et al. (2020)
        attn_resolutions=(16,),  # guessed: self-attention at 16x16
        base_channels=128,  # guessed: Ho et al. (2020) CIFAR10 base width
        num_res_blocks=2,  # guessed: Ho et al. (2020)
        dropout=0.1,  # guessed: Ho et al. (2020) CIFAR10 dropout
    ),
    "celeba": DatasetConfig(
        name="celeba",
        image_size=64,  # Stated in Appendix D.1 (64x64)
        in_channels=3,
        tau_schedule="linear",  # Stated in Appendix D.2
        ch_mult=(1, 2, 2, 2, 4),  # 5 resolutions 64->32->16->8->4 stated in Appendix D.1; multipliers # guessed
        attn_resolutions=(16,),  # guessed
        base_channels=128,  # guessed
        num_res_blocks=2,  # guessed
        dropout=0.1,  # guessed
    ),
    "lsun_bedroom": DatasetConfig(
        name="lsun_bedroom",
        image_size=256,  # Stated in Appendix D.1 (256x256)
        in_channels=3,
        tau_schedule="linear",  # Stated in Appendix D.2
        ch_mult=(1, 1, 2, 2, 4, 4),  # guessed: 6 resolutions 256->8 for 256x256 images
        attn_resolutions=(16,),  # guessed
        base_channels=128,  # guessed
        num_res_blocks=2,  # guessed
        dropout=0.0,  # guessed
    ),
    "lsun_church": DatasetConfig(
        name="lsun_church",
        image_size=256,  # Stated in Appendix D.1 (256x256)
        in_channels=3,
        tau_schedule="linear",  # Stated in Appendix D.2
        ch_mult=(1, 1, 2, 2, 4, 4),  # guessed
        attn_resolutions=(16,),  # guessed
        base_channels=128,  # guessed
        num_res_blocks=2,  # guessed
        dropout=0.0,  # guessed
    ),
    "synthetic": DatasetConfig(
        name="synthetic",
        image_size=32,  # guessed: lightweight smoke-test resolution
        in_channels=3,
        tau_schedule="quadratic",
        ch_mult=(1, 2, 2, 2),  # guessed
        attn_resolutions=(16,),  # guessed
        base_channels=64,  # guessed: lightweight width for smoke testing
        num_res_blocks=1,  # guessed
        dropout=0.0,  # guessed
    ),
}


def get_dataset_config(name: str) -> DatasetConfig:
    key = name.lower()
    if key not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(DATASET_CONFIGS.keys())}")
    return DATASET_CONFIGS[key]
