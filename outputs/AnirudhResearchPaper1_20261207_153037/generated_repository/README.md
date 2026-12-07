# Denoising Diffusion Implicit Models (DDIM)

PyTorch implementation of **Denoising Diffusion Implicit Models** (Song, Meng, & Ermon, ICLR 2021).

## Overview

Denoising Diffusion Probabilistic Models (DDPMs) generate samples by reversing a Markovian diffusion process over many steps (e.g., $T = 1000$). DDIMs generalize DDPMs to a class of **non-Markovian** inference processes $q_\sigma(x_{1:T}|x_0)$ that preserve the same marginals $q_\sigma(x_t|x_0) = \mathcal{N}(\sqrt{\alpha_t} x_0, (1 - \alpha_t) I)$ and therefore share the exact same surrogate training objective $L_1$ as DDPMs.

Setting the stochasticity parameter $\eta = 0$ ($\sigma_t = 0$) yields a deterministic implicit generative process (DDIM) that:
- Produces high-quality samples **10x to 50x faster** using short sampling trajectories $\tau$ of length $S \ll T$.
- Preserves **sample consistency**: fixing $x_T$ produces similar high-level semantics across different trajectory lengths $S$.
- Enables **semantically meaningful latent-space interpolation** via spherical linear interpolation (`slerp`) in $x_T$.
- Allows **deterministic encoding** ($x_0 \to x_T$) and **reconstruction** ($x_T \to \hat{x}_0$) by integrating the corresponding probability flow ODE.

## Repository Structure

- `config.py` — Dataset, diffusion schedule, U-Net architecture, training, and sampling configurations.
- `model.py` — Wide ResNet-based U-Net noise predictor $\epsilon_\theta(x_t, t)$ and `DDIMDiffusion` implementing the $L_1$ objective, linear/quadratic sub-sequence selection $\tau$, generalized $\eta$-parameterized sampling (DDIM, DDPM, and $\hat{\sigma}$), deterministic ODE encoding, and `slerp` interpolation.
- `train.py` — Training script using the DDPM $L_1$ denoising objective with Exponential Moving Average (EMA).
- `evaluate.py` — Evaluation suite for accelerated sampling, wall-clock benchmarking, FID evaluation, trajectory consistency, latent interpolation, and reconstruction error (MSE in $[0, 1]$).
- `requirements.txt` — Python dependencies.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Training ($L_1$ Objective)

```bash
# Train on CIFAR-10 (32x32)
python train.py --dataset cifar10 --data_dir ./data --save_dir ./checkpoints/cifar10

# Train on CelebA (64x64)
python train.py --dataset celeba --data_dir ./data --save_dir ./checkpoints/celeba

# Quick smoke test on synthetic data
python train.py --dataset synthetic --epochs 2 --batch_size 16 --save_dir ./checkpoints/debug
```

### 2. Accelerated Sampling & FID Evaluation

```bash
# Deterministic DDIM sampling (eta = 0.0) with S = 50 steps
python evaluate.py --mode sample --dataset cifar10 --checkpoint ./checkpoints/cifar10/ema_latest.pt --steps 50 --eta 0.0 --num_samples 64

# Stochastic DDPM sampling (eta = 1.0) or large-variance DDPM (sigma_hat)
python evaluate.py --mode sample --dataset cifar10 --checkpoint ./checkpoints/cifar10/ema_latest.pt --steps 100 --eta 1.0
python evaluate.py --mode sample --dataset cifar10 --checkpoint ./checkpoints/cifar10/ema_latest.pt --steps 100 --use_sigma_hat

# Compute FID against a directory of real images
python evaluate.py --mode sample --dataset cifar10 --checkpoint ./checkpoints/cifar10/ema_latest.pt --steps 50 --eta 0.0 --num_samples 50000 --fid_real_dir ./data/cifar10_images
```

### 3. Sample Consistency Across Trajectory Lengths

```bash
python evaluate.py --mode consistency --dataset cifar10 --checkpoint ./checkpoints/cifar10/ema_latest.pt --steps_list 10 20 50 100 1000
```

### 4. Latent-Space Spherical Interpolation (`slerp`)

```bash
python evaluate.py --mode interpolate --dataset celeba --checkpoint ./checkpoints/celeba/ema_latest.pt --steps 50 --grid
```

### 5. Deterministic Encoding & Reconstruction

```bash
python evaluate.py --mode reconstruct --dataset cifar10 --data_dir ./data --checkpoint ./checkpoints/cifar10/ema_latest.pt --steps 50
```

## Note on Hyperparameters

Values directly specified in the paper (e.g., $T = 1000$, $\eta \in \{0.0, 0.2, 0.5, 1.0\}$, $\dim(\tau) \in \{10, 20, 50, 100, 1000\}$, quadratic $\tau$ for CIFAR-10 and linear $\tau$ for CelebA/LSUN, 5 feature map resolutions from $64\times 64$ to $4\times 4$ for CelebA) are used directly. Architectural channel widths, residual block counts, learning rates, and exact $\beta_1, \beta_T$ endpoints referenced from Ho et al. (2020) are marked with `# guessed` in `config.py`.
