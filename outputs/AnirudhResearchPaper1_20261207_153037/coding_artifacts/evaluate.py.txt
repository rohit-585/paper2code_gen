import argparse
import os
import time
from typing import List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms, utils as vutils

from config import DiffusionConfig, EvalConfig, get_dataset_config
from model import DDIMDiffusion, UNet


def to_uint8_tensor(x: torch.Tensor) -> torch.Tensor:
    """Convert [-1, 1] images to [0, 1] range."""
    return torch.clamp((x + 1.0) * 0.5, 0.0, 1.0)


def load_diffusion(args: argparse.Namespace, device: torch.device) -> tuple:
    ds_cfg = get_dataset_config(args.dataset)
    diff_cfg = DiffusionConfig()

    unet = UNet(
        image_size=ds_cfg.image_size,
        in_channels=ds_cfg.in_channels,
        base_channels=ds_cfg.base_channels,
        ch_mult=ds_cfg.ch_mult,
        num_res_blocks=ds_cfg.num_res_blocks,
        attn_resolutions=ds_cfg.attn_resolutions,
        dropout=ds_cfg.dropout,
    ).to(device)

    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        if isinstance(ckpt, dict) and "ema_model" in ckpt:
            unet.load_state_dict(ckpt["ema_model"])
        elif isinstance(ckpt, dict) and "model" in ckpt:
            unet.load_state_dict(ckpt["model"])
        else:
            unet.load_state_dict(ckpt)
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        print("Warning: running with randomly initialized weights (no checkpoint provided).")

    unet.eval()
    diffusion = DDIMDiffusion(
        model=unet,
        T=diff_cfg.T,
        beta_start=diff_cfg.beta_start,
        beta_end=diff_cfg.beta_end,
    ).to(device)
    return diffusion, ds_cfg


def run_sample(args: argparse.Namespace, diffusion: DDIMDiffusion, ds_cfg, device: torch.device) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    schedule = args.schedule or ds_cfg.tau_schedule

    total = args.num_samples
    batch_size = args.batch_size
    generated: List[torch.Tensor] = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()

    remaining = total
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        samples = diffusion.sample(
            shape=(cur_bs, ds_cfg.in_channels, ds_cfg.image_size, ds_cfg.image_size),
            steps=args.steps,
            schedule=schedule,
            eta=args.eta,
            use_sigma_hat=args.use_sigma_hat,
        )
        generated.append(to_uint8_tensor(samples).cpu())
        remaining -= cur_bs

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    all_imgs = torch.cat(generated, dim=0)
    grid_path = os.path.join(
        args.output_dir,
        f"samples_{args.dataset}_S{args.steps}_eta{args.eta}{'_sigmahat' if args.use_sigma_hat else ''}.png",
    )
    vutils.save_image(all_imgs[:64], grid_path, nrow=8)
    print(f"Generated {total} samples in {elapsed:.2f}s ({elapsed / total * 1000:.2f} ms/img). Saved grid to {grid_path}")

    if args.fid_real_dir:
        from pytorch_fid import fid_score

        gen_dir = os.path.join(args.output_dir, f"fid_gen_S{args.steps}_eta{args.eta}")
        os.makedirs(gen_dir, exist_ok=True)
        for idx, img in enumerate(all_imgs):
            vutils.save_image(img, os.path.join(gen_dir, f"{idx:05d}.png"))
        fid = fid_score.calculate_fid_given_paths(
            [args.fid_real_dir, gen_dir],
            batch_size=min(64, total),
            device=device,
            dims=2048,
        )
        print(f"FID (S={args.steps}, eta={args.eta}, sigma_hat={args.use_sigma_hat}): {fid:.4f}")


def run_consistency(args: argparse.Namespace, diffusion: DDIMDiffusion, ds_cfg, device: torch.device) -> None:
    """Section 5.2: Fix initial x_T and compare DDIM outputs across different step counts S."""
    os.makedirs(args.output_dir, exist_ok=True)
    schedule = args.schedule or ds_cfg.tau_schedule
    steps_list = args.steps_list or EvalConfig().steps_options

    torch.manual_seed(args.seed)
    x_T = torch.randn(args.num_samples, ds_cfg.in_channels, ds_cfg.image_size, ds_cfg.image_size, device=device)

    rows = []
    for s in steps_list:
        imgs = diffusion.sample(x_T.shape, steps=s, schedule=schedule, eta=0.0, x_T=x_T)
        rows.append(to_uint8_tensor(imgs).cpu())
        print(f"Consistency sampling completed for S={s}")

    stacked = torch.cat(rows, dim=0)
    out_path = os.path.join(args.output_dir, f"consistency_{args.dataset}.png")
    vutils.save_image(stacked, out_path, nrow=args.num_samples)
    print(f"Saved consistency comparison grid to {out_path}")


def run_interpolate(args: argparse.Namespace, diffusion: DDIMDiffusion, ds_cfg, device: torch.device) -> None:
    """Section 5.3 & Appendix D.5: Spherical linear interpolation in x_T."""
    os.makedirs(args.output_dir, exist_ok=True)
    schedule = args.schedule or ds_cfg.tau_schedule
    steps = args.steps or EvalConfig().interp_steps
    shape = (1, ds_cfg.in_channels, ds_cfg.image_size, ds_cfg.image_size)

    torch.manual_seed(args.seed)
    if args.grid:
        z00 = torch.randn(shape, device=device)
        z01 = torch.randn(shape, device=device)
        z10 = torch.randn(shape, device=device)
        z11 = torch.randn(shape, device=device)
        imgs = diffusion.interpolate_grid(z00, z01, z10, z11, grid_size=8, steps=steps, schedule=schedule)
        out_path = os.path.join(args.output_dir, f"interp_grid_{args.dataset}_S{steps}.png")
        vutils.save_image(to_uint8_tensor(imgs).cpu(), out_path, nrow=8)
    else:
        z0 = torch.randn(shape, device=device)
        z1 = torch.randn(shape, device=device)
        imgs = diffusion.interpolate_line(z0, z1, num_alphas=9, steps=steps, schedule=schedule)
        out_path = os.path.join(args.output_dir, f"interp_line_{args.dataset}_S{steps}.png")
        vutils.save_image(to_uint8_tensor(imgs).cpu(), out_path, nrow=9)
    print(f"Saved interpolation image to {out_path}")


def run_reconstruct(args: argparse.Namespace, diffusion: DDIMDiffusion, ds_cfg, device: torch.device) -> None:
    """Section 5.4 & Table 2: Encode x_0 -> x_T via DDIM ODE and decode back to compute MSE in [0, 1]."""
    os.makedirs(args.output_dir, exist_ok=True)
    schedule = args.schedule or ds_cfg.tau_schedule

    transform = transforms.Compose(
        [
            transforms.Resize(ds_cfg.image_size),
            transforms.CenterCrop(ds_cfg.image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    if ds_cfg.name == "cifar10":
        ds = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=transform)
    elif ds_cfg.name == "synthetic":
        imgs = torch.rand(32, 3, ds_cfg.image_size, ds_cfg.image_size) * 2.0 - 1.0
        ds = TensorDataset(imgs, torch.zeros(32, dtype=torch.long))
    else:
        ds = datasets.ImageFolder(root=args.data_dir, transform=transform)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    total_mse = 0.0
    total_count = 0
    sample_orig = None
    sample_rec = None

    for batch in loader:
        x0 = batch[0].to(device)
        x_T = diffusion.encode(x0, steps=args.steps, schedule=schedule)
        x_rec = diffusion.sample(x0.shape, steps=args.steps, schedule=schedule, eta=0.0, x_T=x_T)

        # Per-dimension MSE scaled to [0, 1] as reported in Section 5.4 / Table 2
        x0_01 = to_uint8_tensor(x0)
        xrec_01 = to_uint8_tensor(x_rec)
        batch_mse = F.mse_loss(xrec_01, x0_01, reduction="none").mean(dim=(1, 2, 3))
        total_mse += batch_mse.sum().item()
        total_count += x0.shape[0]

        if sample_orig is None:
            sample_orig = x0_01[:8].cpu()
            sample_rec = xrec_01[:8].cpu()
        if total_count >= args.num_samples:
            break

    avg_mse = total_mse / max(total_count, 1)
    print(f"Reconstruction per-dimension MSE in [0, 1] (S={args.steps}, N={total_count}): {avg_mse:.6f}")
    if sample_orig is not None:
        comp = torch.cat([sample_orig, sample_rec], dim=0)
        out_path = os.path.join(args.output_dir, f"reconstruct_{args.dataset}_S{args.steps}.png")
        vutils.save_image(comp, out_path, nrow=8)
        print(f"Saved reconstruction comparison to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DDIM sampling, consistency, interpolation, and reconstruction")
    parser.add_argument("--mode", type=str, default="sample", choices=["sample", "consistency", "interpolate", "reconstruct"])
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--steps_list", type=int, nargs="+", default=None)
    parser.add_argument("--schedule", type=str, default=None, choices=["linear", "quadratic"])
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--use_sigma_hat", action="store_true")
    parser.add_argument("--num_samples", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--fid_real_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    diffusion, ds_cfg = load_diffusion(args, device)

    if args.mode == "sample":
        run_sample(args, diffusion, ds_cfg, device)
    elif args.mode == "consistency":
        run_consistency(args, diffusion, ds_cfg, device)
    elif args.mode == "interpolate":
        run_interpolate(args, diffusion, ds_cfg, device)
    elif args.mode == "reconstruct":
        run_reconstruct(args, diffusion, ds_cfg, device)


if __name__ == "__main__":
    main()
