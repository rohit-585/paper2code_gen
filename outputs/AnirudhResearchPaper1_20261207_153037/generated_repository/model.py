import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels: int, max_groups: int = 32) -> int:
    """Select largest divisor of channels <= max_groups for GroupNorm."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=torch.float32) / max(half_dim - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    """Wide ResNet residual block with timestep conditioning (Ho et al., 2020)."""

    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        self.norm2 = nn.GroupNorm(_num_groups(out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.shortcut(x)


class SelfAttention2d(nn.Module):
    """Spatial self-attention block used at designated feature map resolutions."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        h_norm = self.norm(x)
        qkv = self.qkv(h_norm).view(b, 3, c, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = c ** -0.5
        attn = torch.softmax(torch.bmm(q.transpose(1, 2), k) * scale, dim=-1)
        out = torch.bmm(v, attn.transpose(1, 2)).view(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net based on Wide ResNet predicting noise epsilon_theta(x_t, t)
    following Ho et al. (2020) and Appendix D.1.
    """

    def __init__(
        self,
        image_size: int = 32,
        in_channels: int = 3,
        base_channels: int = 128,
        ch_mult: Tuple[int, ...] = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        attn_resolutions: Tuple[int, ...] = (16,),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels
        time_emb_dim = base_channels * 4

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.conv_in = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.down_blocks = nn.ModuleList()
        ch = base_channels
        down_channels = [ch]
        curr_res = image_size
        num_levels = len(ch_mult)

        for level, mult in enumerate(ch_mult):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                block = nn.ModuleDict(
                    {
                        "res": ResBlock(ch, out_ch, time_emb_dim, dropout=dropout),
                        "attn": SelfAttention2d(out_ch) if curr_res in attn_resolutions else nn.Identity(),
                    }
                )
                self.down_blocks.append(block)
                ch = out_ch
                down_channels.append(ch)
            if level != num_levels - 1:
                self.down_blocks.append(nn.ModuleDict({"down": Downsample(ch)}))
                down_channels.append(ch)
                curr_res //= 2

        self.mid_block1 = ResBlock(ch, ch, time_emb_dim, dropout=dropout)
        self.mid_attn = SelfAttention2d(ch)
        self.mid_block2 = ResBlock(ch, ch, time_emb_dim, dropout=dropout)

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            out_ch = base_channels * mult
            for i in range(num_res_blocks + 1):
                skip_ch = down_channels.pop()
                block = nn.ModuleDict(
                    {
                        "res": ResBlock(ch + skip_ch, out_ch, time_emb_dim, dropout=dropout),
                        "attn": SelfAttention2d(out_ch) if curr_res in attn_resolutions else nn.Identity(),
                    }
                )
                if level != 0 and i == num_res_blocks:
                    block["up"] = Upsample(out_ch)
                    curr_res *= 2
                self.up_blocks.append(block)
                ch = out_ch

        self.norm_out = nn.GroupNorm(_num_groups(ch), ch)
        self.conv_out = nn.Conv2d(ch, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        h = self.conv_in(x)
        hs = [h]

        for block in self.down_blocks:
            if "down" in block:
                h = block["down"](h)
            else:
                h = block["res"](h, t_emb)
                h = block["attn"](h)
            hs.append(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for block in self.up_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = block["res"](h, t_emb)
            h = block["attn"](h)
            if "up" in block:
                h = block["up"](h)

        return self.conv_out(F.silu(self.norm_out(h)))


def slerp(val: float, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """
    Spherical linear interpolation (Shoemake, 1985; Appendix D.5 Eq. 67):
    x_T^(alpha) = [sin((1-alpha)*theta)/sin(theta)] * x_T^(0) + [sin(alpha*theta)/sin(theta)] * x_T^(1)
    """
    flat_low = low.flatten(start_dim=1)
    flat_high = high.flatten(start_dim=1)
    low_norm = F.normalize(flat_low, p=2, dim=1)
    high_norm = F.normalize(flat_high, p=2, dim=1)
    dot = torch.clamp((low_norm * high_norm).sum(dim=1, keepdim=True), -0.999999, 0.999999)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)

    linear_fallback = (1.0 - val) * flat_low + val * flat_high
    slerp_out = (
        torch.sin((1.0 - val) * theta) / sin_theta * flat_low
        + torch.sin(val * theta) / sin_theta * flat_high
    )
    out = torch.where(sin_theta.abs() < 1e-6, linear_fallback, slerp_out)
    return out.view_as(low)


class DDIMDiffusion(nn.Module):
    """
    Core DDIM / DDPM formulation from Song, Meng, & Ermon (ICLR 2021).

    Note on notation (Appendix C.2): `alphas_bar[t]` represents alpha_t in the paper
    (which corresponds to \bar{\alpha}_t in Ho et al., 2020), with alphas_bar[0] := 1.0.
    """

    def __init__(
        self,
        model: nn.Module,
        T: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.model = model
        self.T = T

        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        # Index 0 corresponds to alpha_0 := 1.0 (Section 4.1); indices 1..T correspond to alpha_1..alpha_T
        alphas_bar = torch.cat([torch.tensor([1.0], dtype=torch.float64), alphas_cumprod], dim=0)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas_bar", alphas_bar.float())

    def make_subsequence(self, steps: int, schedule: str = "linear") -> List[int]:
        """
        Construct increasing sub-sequence tau of [1, ..., T] of length S (Appendix D.2).
        - linear:    tau_i = floor(c * i)
        - quadratic: tau_i = floor(c * i^2)
        where c is selected so that tau_{-1} is close to T.
        """
        if steps <= 0 or steps > self.T:
            raise ValueError(f"steps must be in [1, {self.T}], got {steps}")
        if steps == self.T:
            return list(range(1, self.T + 1))

        if schedule == "linear":
            c = self.T / float(steps)
            tau = [max(1, min(self.T, int(math.floor(c * i)))) for i in range(1, steps + 1)]
        elif schedule == "quadratic":
            c = self.T / float(steps ** 2)
            tau = [max(1, min(self.T, int(math.floor(c * (i ** 2))))) for i in range(1, steps + 1)]
        else:
            raise ValueError(f"Unknown tau schedule '{schedule}'. Use 'linear' or 'quadratic'.")

        # Ensure strictly increasing sequence within [1, T]
        for idx in range(1, len(tau)):
            if tau[idx] <= tau[idx - 1]:
                tau[idx] = tau[idx - 1] + 1
        if tau[-1] > self.T:
            shift = tau[-1] - self.T
            tau = [max(1, t - shift) for t in tau]
            for idx in range(1, len(tau)):
                if tau[idx] <= tau[idx - 1]:
                    tau[idx] = tau[idx - 1] + 1
        return tau

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward marginal q(x_t | x_0) = N(sqrt(alpha_t) * x_0, (1 - alpha_t) * I), Eq. (4).
        t is expected to be in {1, ..., T}.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        a_t = self.alphas_bar[t].view(-1, 1, 1, 1)
        return torch.sqrt(a_t) * x0 + torch.sqrt(1.0 - a_t) * noise

    def training_loss(self, x0: torch.Tensor) -> torch.Tensor:
        """
        Surrogate variational objective L_1 (Eq. 5 & Eq. 66), identical for DDPM and DDIM.
        """
        batch_size = x0.shape[0]
        t = torch.randint(1, self.T + 1, (batch_size,), device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise=noise)
        eps_pred = self.model(x_t, t)
        return F.mse_loss(eps_pred, noise)

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: int, eps_pred: torch.Tensor) -> torch.Tensor:
        """Eq. (9): f_theta(x_t) = (x_t - sqrt(1 - alpha_t) * eps_theta(x_t)) / sqrt(alpha_t)."""
        a_t = self.alphas_bar[t]
        return (x_t - torch.sqrt(1.0 - a_t) * eps_pred) / torch.sqrt(a_t)

    @torch.no_grad()
    def sample_step(
        self,
        x_t: torch.Tensor,
        t: int,
        t_prev: int,
        eta: float = 0.0,
        use_sigma_hat: bool = False,
    ) -> torch.Tensor:
        """
        Generalized non-Markovian generative transition (Eq. 12, Eq. 16, Appendix D.3).
        - eta = 0.0: deterministic DDIM
        - eta = 1.0: DDPM
        - use_sigma_hat=True: DDPM with larger variance sigma_hat = sqrt(1 - alpha_t / alpha_{t_prev})
        """
        b = x_t.shape[0]
        t_tensor = torch.full((b,), t, device=x_t.device, dtype=torch.long)
        eps_pred = self.model(x_t, t_tensor)

        a_t = self.alphas_bar[t]
        a_prev = self.alphas_bar[t_prev]

        pred_x0 = (x_t - torch.sqrt(1.0 - a_t) * eps_pred) / torch.sqrt(a_t)

        # Eq. (16): sigma(eta) = eta * sqrt((1 - alpha_prev)/(1 - alpha_t)) * sqrt(1 - alpha_t / alpha_prev)
        sigma_1 = torch.sqrt(torch.clamp((1.0 - a_prev) / (1.0 - a_t), min=0.0)) * torch.sqrt(
            torch.clamp(1.0 - a_t / a_prev, min=0.0)
        )
        sigma = eta * sigma_1

        # Appendix D.3: sigma_hat uses the same non-stochastic direction coefficient as eta=1,
        # and larger noise std sqrt(1 - alpha_t / alpha_prev) for t_prev > 0.
        if use_sigma_hat:
            dir_coeff = torch.sqrt(torch.clamp(1.0 - a_prev - sigma_1 ** 2, min=0.0))
            noise_std = torch.sqrt(torch.clamp(1.0 - a_t / a_prev, min=0.0)) if t_prev > 0 else torch.tensor(0.0, device=x_t.device)
        else:
            dir_coeff = torch.sqrt(torch.clamp(1.0 - a_prev - sigma ** 2, min=0.0))
            noise_std = sigma

        x_prev = torch.sqrt(a_prev) * pred_x0 + dir_coeff * eps_pred
        if noise_std > 0:
            x_prev = x_prev + noise_std * torch.randn_like(x_t)
        return x_prev

    @torch.no_grad()
    def sample(
        self,
        shape: Tuple[int, ...],
        steps: int = 50,
        schedule: str = "linear",
        eta: float = 0.0,
        use_sigma_hat: bool = False,
        x_T: Optional[torch.Tensor] = None,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """
        Generate samples starting from x_T ~ N(0, I) along reversed(tau).
        """
        device = self.alphas_bar.device
        x = x_T.to(device) if x_T is not None else torch.randn(shape, device=device)
        tau = self.make_subsequence(steps, schedule=schedule)
        seq_prev = [0] + tau[:-1]

        for t, t_prev in reversed(list(zip(tau, seq_prev))):
            x = self.sample_step(x, t=t, t_prev=t_prev, eta=eta, use_sigma_hat=use_sigma_hat)

        if clip_denoised:
            x = torch.clamp(x, -1.0, 1.0)
        return x

    @torch.no_grad()
    def encode(
        self,
        x0: torch.Tensor,
        steps: int = 50,
        schedule: str = "linear",
    ) -> torch.Tensor:
        """
        Deterministic ODE encoding from x_0 to x_T (Section 4.3, Eq. 13 & Section 5.4).
        Integrates forward along [0, tau_1, ..., tau_S].
        """
        tau = self.make_subsequence(steps, schedule=schedule)
        t_seq = [0] + tau
        x = x0
        b = x.shape[0]

        for i in range(len(tau)):
            t_curr = t_seq[i]
            t_next = t_seq[i + 1]
            a_curr = self.alphas_bar[t_curr]
            a_next = self.alphas_bar[t_next]

            t_tensor = torch.full((b,), t_curr, device=x.device, dtype=torch.long)
            eps_pred = self.model(x, t_tensor)
            pred_x0 = (x - torch.sqrt(1.0 - a_curr) * eps_pred) / torch.sqrt(a_curr)
            x = torch.sqrt(a_next) * pred_x0 + torch.sqrt(1.0 - a_next) * eps_pred
        return x

    @torch.no_grad()
    def interpolate_line(
        self,
        x_T_0: torch.Tensor,
        x_T_1: torch.Tensor,
        num_alphas: int = 9,
        steps: int = 50,
        schedule: str = "linear",
    ) -> torch.Tensor:
        """Line interpolation in x_T using slerp (Appendix D.5)."""
        alphas = torch.linspace(0.0, 1.0, num_alphas).tolist()
        latents = torch.cat([slerp(a, x_T_0, x_T_1) for a in alphas], dim=0)
        return self.sample(latents.shape, steps=steps, schedule=schedule, eta=0.0, x_T=latents)

    @torch.no_grad()
    def interpolate_grid(
        self,
        x_T_00: torch.Tensor,
        x_T_01: torch.Tensor,
        x_T_10: torch.Tensor,
        x_T_11: torch.Tensor,
        grid_size: int = 8,
        steps: int = 50,
        schedule: str = "linear",
    ) -> torch.Tensor:
        """2D grid interpolation from 4 corner latents using nested slerp (Appendix D.5)."""
        vals = torch.linspace(0.0, 1.0, grid_size).tolist()
        latents = []
        for beta in vals:
            for alpha in vals:
                top = slerp(alpha, x_T_00, x_T_01)
                bottom = slerp(alpha, x_T_10, x_T_11)
                latents.append(slerp(beta, top, bottom))
        latents_tensor = torch.cat(latents, dim=0)
        return self.sample(latents_tensor.shape, steps=steps, schedule=schedule, eta=0.0, x_T=latents_tensor)
