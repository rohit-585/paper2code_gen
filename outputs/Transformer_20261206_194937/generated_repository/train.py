import os
import glob
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from config import TransformerConfig, get_base_config
from model import Transformer


class TransformerLRScheduler:
    """
    Custom learning rate schedule (Section 5.3, Equation 3):
    lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))
    """

    def __init__(self, optimizer: optim.Optimizer, d_model: int, warmup_steps: int = 4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = (self.d_model ** -0.5) * min(
            self.step_num ** -0.5,
            self.step_num * (self.warmup_steps ** -1.5),
        )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label smoothing cross entropy loss (Section 5.4):
    epsilon_ls = 0.1
    """

    def __init__(self, epsilon: float = 0.1, pad_idx: int = 0):
        super().__init__()
        self.epsilon = epsilon
        self.pad_idx = pad_idx

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: [batch_size * seq_len, vocab_size]
        # targets: [batch_size * seq_len]
        vocab_size = logits.size(-1)
        log_probs = torch.log_softmax(logits, dim=-1)

        mask = (targets != self.pad_idx)
        targets_clamped = targets.clone()
        targets_clamped[~mask] = 0

        # One-hot target
        true_dist = torch.zeros_like(log_probs)
        true_dist.fill_(self.epsilon / (vocab_size - 1))
        true_dist.scatter_(1, targets_clamped.unsqueeze(1), 1.0 - self.epsilon)

        loss = -(true_dist * log_probs).sum(dim=-1)
        # Zero out loss on padding tokens
        loss = loss * mask.float()
        return loss.sum() / mask.float().sum().clamp(min=1.0)


class SyntheticSequenceDataset(Dataset):
    """
    Toy sequence-to-sequence translation task (reversing / symbol shifting)
    for deterministic training verification and reproducible demonstrations.
    """

    def __init__(self, num_samples: int, seq_len: int, vocab_size: int, config: TransformerConfig):
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.config = config

        # Generate deterministic sequences
        torch.manual_seed(42)
        # Tokens are between 4 and vocab_size - 1 (leaving 0=pad, 1=bos, 2=eos, 3=unk)
        self.data = torch.randint(4, vocab_size, (num_samples, seq_len))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src_seq = self.data[idx]
        # Target is reversed sequence flanked by BOS and EOS
        tgt_content = torch.flip(src_seq, dims=[0])
        tgt_in = torch.cat([torch.tensor([self.config.bos_idx]), tgt_content])
        tgt_out = torch.cat([tgt_content, torch.tensor([self.config.eos_idx])])
        return src_seq, tgt_in, tgt_out


def average_checkpoints(checkpoint_paths: List[str], output_path: str) -> None:
    """
    Averages model weights across multiple checkpoints (Section 6.1).
    """
    assert len(checkpoint_paths) > 0, "Must provide at least one checkpoint to average."
    avg_state = {}
    num_ckpts = len(checkpoint_paths)

    for i, path in enumerate(checkpoint_paths):
        ckpt = torch.load(path, map_location="cpu")
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        for k, v in state.items():
            if k not in avg_state:
                avg_state[k] = v.clone().float()
            else:
                avg_state[k] += v.float()

    for k in avg_state:
        avg_state[k] = (avg_state[k] / num_ckpts).to(torch.float32)

    torch.save({"model_state_dict": avg_state}, output_path)
    print(f"Saved averaged model from {num_ckpts} checkpoints to {output_path}")


def train(
    total_steps: int = 500, # default small step count for functional verification; paper used 100k
    batch_size: int = 32,
    ckpt_interval: int = 100,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_dir: str = "./checkpoints",
):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device_str)

    # Use compact vocab for testing demo
    config = get_base_config()
    config.src_vocab_size = 100
    config.tgt_vocab_size = 100

    model = Transformer(config).to(device)

    # Optimizer parameters (Section 5.3): Adam with beta1=0.9, beta2=0.98, eps=1e-9
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.0,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_eps,
    )
    scheduler = TransformerLRScheduler(
        optimizer, d_model=config.d_model, warmup_steps=config.warmup_steps
    )
    criterion = LabelSmoothingCrossEntropy(
        epsilon=config.label_smoothing, pad_idx=config.pad_idx
    )

    dataset = SyntheticSequenceDataset(num_samples=2000, seq_len=10, vocab_size=100, config=config)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    step = 0
    saved_ckpts = []

    print(f"Starting training on {device} for {total_steps} steps...")
    while step < total_steps:
        for src, tgt_in, tgt_out in dataloader:
            if step >= total_steps:
                break
            step += 1

            src = src.to(device)
            tgt_in = tgt_in.to(device)
            tgt_out = tgt_out.to(device)

            optimizer.zero_grad()
            logits = model(src, tgt_in)
            loss = criterion(logits.view(-1, config.tgt_vocab_size), tgt_out.view(-1))

            loss.backward()
            optimizer.step()
            lr = scheduler.step()

            if step % 20 == 0 or step == 1:
                print(f"Step [{step:4d}/{total_steps}] | Loss: {loss.item():.4f} | LR: {lr:.6f}")

            if step % ckpt_interval == 0 or step == total_steps:
                ckpt_path = os.path.join(save_dir, f"model_step_{step}.pt")
                torch.save({"step": step, "model_state_dict": model.state_dict()}, ckpt_path)
                saved_ckpts.append(ckpt_path)

    # Average last checkpoints (Section 6.1 recommends averaging last 5 checkpoints)
    ckpts_to_average = saved_ckpts[-5:] if len(saved_ckpts) >= 5 else saved_ckpts
    if ckpts_to_average:
        avg_path = os.path.join(save_dir, "model_averaged.pt")
        average_checkpoints(ckpts_to_average, avg_path)

    return model, config


if __name__ == "__main__":
    train()
