import argparse
import copy
import os
from typing import Optional

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from tqdm import tqdm

from config import DiffusionConfig, TrainConfig, get_dataset_config
from model import DDIMDiffusion, UNet


def build_dataloader(dataset_name: str, data_dir: str, image_size: int, batch_size: int, num_workers: int) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    key = dataset_name.lower()
    if key == "cifar10":
        ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    elif key == "celeba":
        ds = datasets.CelebA(root=data_dir, split="train", download=True, transform=transform)
    elif key == "lsun_bedroom":
        ds = datasets.LSUN(root=data_dir, classes=["bedroom_train"], transform=transform)
    elif key == "lsun_church":
        ds = datasets.LSUN(root=data_dir, classes=["church_outdoor_train"], transform=transform)
    elif key == "synthetic":
        images = torch.rand(256, 3, image_size, image_size) * 2.0 - 1.0
        labels = torch.zeros(256, dtype=torch.long)
        ds = TensorDataset(images, labels)
    else:
        ds = datasets.ImageFolder(root=data_dir, transform=transform)

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0 if key == "synthetic" else num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    ds_cfg = get_dataset_config(args.dataset)
    diff_cfg = DiffusionConfig()
    tr_cfg = TrainConfig()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    batch_size = args.batch_size or tr_cfg.batch_size
    epochs = args.epochs or tr_cfg.epochs
    lr = args.lr or tr_cfg.lr

    unet = UNet(
        image_size=ds_cfg.image_size,
        in_channels=ds_cfg.in_channels,
        base_channels=ds_cfg.base_channels,
        ch_mult=ds_cfg.ch_mult,
        num_res_blocks=ds_cfg.num_res_blocks,
        attn_resolutions=ds_cfg.attn_resolutions,
        dropout=ds_cfg.dropout,
    ).to(device)

    ema_unet = copy.deepcopy(unet).eval()
    for p in ema_unet.parameters():
        p.requires_grad_(False)

    diffusion = DDIMDiffusion(
        model=unet,
        T=diff_cfg.T,
        beta_start=diff_cfg.beta_start,
        beta_end=diff_cfg.beta_end,
    ).to(device)

    optimizer = torch.optim.Adam(unet.parameters(), lr=lr)
    start_epoch = 0
    global_step = 0

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        unet.load_state_dict(ckpt["model"])
        ema_unet.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("step", 0)
        print(f"Resumed from {args.resume} at epoch {start_epoch}, step {global_step}")

    loader = build_dataloader(args.dataset, args.data_dir, ds_cfg.image_size, batch_size, tr_cfg.num_workers)
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(start_epoch, epochs):
        unet.train()
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for batch in pbar:
            x0 = batch[0].to(device)
            optimizer.zero_grad()
            loss = diffusion.training_loss(x0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), tr_cfg.grad_clip)
            optimizer.step()
            update_ema(ema_unet, unet, tr_cfg.ema_decay)

            global_step += 1
            running_loss += loss.item()
            if global_step % tr_cfg.log_interval == 0:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / max(len(loader), 1)
        print(f"Epoch {epoch + 1}/{epochs} | avg L1 loss: {avg_loss:.6f}")

        save_checkpoint(os.path.join(args.save_dir, "latest.pt"), unet, ema_unet, optimizer, epoch + 1, global_step)
        if (epoch + 1) % tr_cfg.save_interval == 0:
            save_checkpoint(
                os.path.join(args.save_dir, f"ckpt_epoch_{epoch + 1}.pt"),
                unet,
                ema_unet,
                optimizer,
                epoch + 1,
                global_step,
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DDPM/DDIM using L_1 denoising objective")
    parser.add_argument("--dataset", type=str, default="cifar10", help="cifar10 | celeba | lsun_bedroom | lsun_church | synthetic")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
