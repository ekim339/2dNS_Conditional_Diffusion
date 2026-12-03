# ============================================
# PIDM: Physics-Informed Conditional DDPM (Sparse 8x8 -> Full 64x64)
# Classifier-Free Guidance (CFG) in PyTorch
#
# Assumptions:
# - `data` is a NumPy array or torch Tensor of shape (N, 64, 64) (vorticity).
#
# What this does:
# - Splits first 80% train, last 20% test.
# - Sparse 8x8 observations on a fixed grid (stride=8) + binary mask condition.
# - Trains conditional DDPM with optional CFG dropout.
# - Physics loss: predict vorticity from k-2 through k+2 and penalize the
#   five-frame temporal weak-form (WSINDy) balance of the repository
#   pseudo-spectral equation.
#
# Notes:
# - U-Net input: cat([x_t, sparse_field, mask], dim=1) -> 3 channels.
# - FiLM modulation uses only the diffusion timestep embedding.
# ============================================

import math
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, NamedTuple, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import mlflow
from mlflow.tracking import MlflowClient


# Physics configuration used by kolmogorov_demo.ipynb. Keep these values in
# one place so legacy cfgConditional checkpoints cannot silently restore an
# incompatible PDE configuration when training is extended with physics loss.
KOLMOGOROV_DT_PHYS = 0.001
KOLMOGOROV_REYNOLDS_NUMBER = 250.0
KOLMOGOROV_VISCOSITY = 1.0 / KOLMOGOROV_REYNOLDS_NUMBER
KOLMOGOROV_FORCING_WAVENUMBER = 4

DATA_MSE_TIMESTEP_RANGES = ((0, 99), (100, 299), (300, 599), (600, 999))


# -------------------------
# Utilities
# -------------------------
def seed_everything(seed: int = 0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_beta_schedule(T: int, kind: str = "cosine") -> torch.Tensor:
    """
    Returns betas of shape (T,) in float32.
    Cosine schedule per Nichol & Dhariwal (common stable default).
    """
    if kind == "linear":
        beta_start = 1e-4
        beta_end = 2e-2
        return torch.linspace(beta_start, beta_end, T, dtype=torch.float32)

    if kind != "cosine":
        raise ValueError(f"Unknown schedule: {kind}")

    # cosine
    s = 0.008
    steps = T + 1
    x = torch.linspace(0, T, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clip(betas, 1e-8, 0.999).float()
    return betas


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """
    Extract values from 1-D tensor a at indices t and reshape to [B, 1, 1, 1] for broadcast.
    """
    b = t.shape[0]
    out = a.gather(0, t).reshape(b, *((1,) * (len(x_shape) - 1)))
    return out


def physics_mlflow_params(
    grid_size: int = 64,
    dt_phys: float = KOLMOGOROV_DT_PHYS,
    reynolds_number: float = KOLMOGOROV_REYNOLDS_NUMBER,
    viscosity: float = KOLMOGOROV_VISCOSITY,
    forcing_wavenumber: int = KOLMOGOROV_FORCING_WAVENUMBER,
) -> Dict[str, str]:
    """Repository PDE settings plus the PIDM temporal weak-form stencil."""
    domain_length = 2.0 * math.pi
    return {
        "physics_residual": "five-frame temporal weak-form SINDy balance",
        "physics_domain": "[0,2*pi]^2 periodic",
        "physics_grid_size": str(grid_size),
        "physics_fft_dx": str(domain_length / grid_size),
        "physics_forcing_grid_spacing": str(domain_length / (grid_size - 1)),
        "physics_dt_phys": str(dt_phys),
        "physics_time_derivative": "integrated by parts (no pointwise derivative)",
        "physics_temporal_window": "k-2, k-1, k, k+1, k+2",
        "physics_temporal_test_function": "constant on [t_{k-2},t_{k+2}]",
        "physics_temporal_quadrature": "5-point composite Simpson",
        "physics_diffusion_noise_coupling": "shared across k-2 through k+2",
        "physics_gradient_objective": "weighted PDE plus spatial/time smoothness",
        "physics_reynolds_number": str(reynolds_number),
        "physics_viscosity": str(viscosity),
        "physics_forcing": f"f=[sin({forcing_wavenumber}*y), 0]^T",
        "physics_forcing_wavenumber": str(forcing_wavenumber),
        "physics_forcing_curl_z": "repository spectral curl",
        "physics_spatial_operator": "Controlling-Kolmogorov-Flow pseudo-spectral RHS",
    }


def log_physics_mlflow_params(
    grid_size: int = 64,
    dt_phys: float = KOLMOGOROV_DT_PHYS,
    reynolds_number: float = KOLMOGOROV_REYNOLDS_NUMBER,
    viscosity: float = KOLMOGOROV_VISCOSITY,
    forcing_wavenumber: int = KOLMOGOROV_FORCING_WAVENUMBER,
) -> None:
    mlflow.log_params(
        physics_mlflow_params(
            grid_size=grid_size,
            dt_phys=dt_phys,
            reynolds_number=reynolds_number,
            viscosity=viscosity,
            forcing_wavenumber=forcing_wavenumber,
        )
    )


# -------------------------
# Dataset: fixed split, full 64x64 field used as both target x0 and condition y
# -------------------------
class NavierStokesSparseDataset(Dataset):
    def __init__(
        self,
        full_fields: torch.Tensor,   # (N, 64, 64)
        mean: float,
        std: float,
        sensor_stride: int = 8,
    ):
        """
        sensor_stride=8 on a 64x64 grid gives an 8x8 observation lattice
        (i.e. 64 observed points total).

        Returns the same five-frame window as cfgConditional.py so the
        canonical handoff data-loss samples remain identical. PIDM's physics
        residual uses all five frames (k-2, ..., k+2). The two frames on each
        side are stacked so the public batch remains a six-tensor tuple:
        (omega_before, x0, omega_after, cond_before, cond, cond_after).
        """
        assert full_fields.ndim == 3 and full_fields.shape[1:] == (64, 64)
        self.x = full_fields.float()
        self.mean = float(mean)
        self.std = float(std)
        self.sensor_stride = int(sensor_stride)

    def __len__(self):
        # Centers k must have two temporal neighbors on each side.
        return max(0, self.x.shape[0] - 4)

    def _normalize(self, field: torch.Tensor) -> torch.Tensor:
        return (field - self.mean) / (self.std + 1e-8)

    def _sparse_cond(self, field_norm: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(field_norm)
        mask[::self.sensor_stride, ::self.sensor_stride] = 1.0
        y_sparse = field_norm * mask
        return torch.stack([y_sparse, mask], dim=0)  # (2, 64, 64)

    def __getitem__(self, idx: int):
        k = idx + 2
        x_minus_2 = self._normalize(self.x[k - 2])
        x_minus_1 = self._normalize(self.x[k - 1])
        x0 = self._normalize(self.x[k])
        x_plus_1 = self._normalize(self.x[k + 1])
        x_plus_2 = self._normalize(self.x[k + 2])

        omega_before = torch.stack([x_minus_2, x_minus_1], dim=0).unsqueeze(1)
        omega_after = torch.stack([x_plus_1, x_plus_2], dim=0).unsqueeze(1)
        cond_before = torch.stack(
            [self._sparse_cond(x_minus_2), self._sparse_cond(x_minus_1)], dim=0
        )
        cond = self._sparse_cond(x0)
        cond_after = torch.stack(
            [self._sparse_cond(x_plus_1), self._sparse_cond(x_plus_2)], dim=0
        )

        return (
            omega_before,
            x0.unsqueeze(0),
            omega_after,
            cond_before,
            cond,
            cond_after,
        )

# -------------------------
# Time embedding
# -------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (B,) int64 or float
        returns: (B, dim)
        """
        half = self.dim // 2
        device = t.device
        t = t.float()
        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half, device=device).float() / (half - 1)
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


# -------------------------
# ResBlock with FiLM (AdaGN-like) conditioning
# -------------------------
class ResBlockFiLM(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, groups: int = 8):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch

        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.emb_proj = nn.Linear(emb_dim, 2 * out_ch)  # gamma, beta
        self.act = nn.SiLU()

        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        emb: (B, emb_dim)
        """
        h = self.conv1(self.act(self.norm1(x)))

        # FiLM on second norm
        gamma_beta = self.emb_proj(emb)  # (B, 2*out_ch)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]

        h = self.norm2(h)
        h = h * (1 + gamma) + beta
        h = self.conv2(self.act(h))

        return h + self.skip(x)


# -------------------------
# Simple U-Net backbone (64x64)
# -------------------------
class UNet64FiLM(nn.Module):
    def __init__(self, base_ch: int = 64, emb_dim: int = 256):
        super().__init__()
        self.in_conv = nn.Conv2d(3, base_ch, 3, padding=1)

        # Down
        self.rb1 = ResBlockFiLM(base_ch, base_ch, emb_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch, 4, stride=2, padding=1)  # 64->32

        self.rb2 = ResBlockFiLM(base_ch, base_ch * 2, emb_dim)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 2, 4, stride=2, padding=1)  # 32->16

        self.rb3 = ResBlockFiLM(base_ch * 2, base_ch * 4, emb_dim)
        self.down3 = nn.Conv2d(base_ch * 4, base_ch * 4, 4, stride=2, padding=1)  # 16->8

        # Bottleneck
        self.rb_mid1 = ResBlockFiLM(base_ch * 4, base_ch * 4, emb_dim)
        self.rb_mid2 = ResBlockFiLM(base_ch * 4, base_ch * 4, emb_dim)

        # Up
        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, 4, stride=2, padding=1)  # 8->16
        self.rb_up3 = ResBlockFiLM(base_ch * 8, base_ch * 2, emb_dim)

        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, 4, stride=2, padding=1)  # 16->32
        self.rb_up2 = ResBlockFiLM(base_ch * 4, base_ch, emb_dim)

        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, 4, stride=2, padding=1)  # 32->64
        self.rb_up1 = ResBlockFiLM(base_ch * 2, base_ch, emb_dim)

        self.out_norm = nn.GroupNorm(8, base_ch)
        self.out_conv = nn.Conv2d(base_ch, 1, 3, padding=1)

        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        # x: (B,3,64,64)
        # channel 0 = x_t
        # channel 1 = sparse observed field
        # channel 2 = binary mask
        x = self.in_conv(x)

        h1 = self.rb1(x, emb)          # (B, base, 64,64)
        d1 = self.down1(h1)            # (B, base, 32,32)

        h2 = self.rb2(d1, emb)         # (B, 2base, 32,32)
        d2 = self.down2(h2)            # (B, 2base, 16,16)

        h3 = self.rb3(d2, emb)         # (B, 4base, 16,16)
        d3 = self.down3(h3)            # (B, 4base, 8,8)

        mid = self.rb_mid1(d3, emb)
        mid = self.rb_mid2(mid, emb)

        u3 = self.up3(mid)             # (B, 4base, 16,16)
        u3 = torch.cat([u3, h3], dim=1)
        u3 = self.rb_up3(u3, emb)      # (B, 2base, 16,16)

        u2 = self.up2(u3)              # (B, 2base, 32,32)
        u2 = torch.cat([u2, h2], dim=1)
        u2 = self.rb_up2(u2, emb)      # (B, base, 32,32)

        u1 = self.up1(u2)              # (B, base, 64,64)
        u1 = torch.cat([u1, h1], dim=1)
        u1 = self.rb_up1(u1, emb)      # (B, base, 64,64)

        out = self.out_conv(self.act(self.out_norm(u1)))
        return out  # predicted noise eps


# -------------------------
# Full Conditional DDPM Model (CFG-ready)
# -------------------------
class ConditionalDDPM(nn.Module):
    def __init__(self, T: int = 1000, emb_dim: int = 256, base_ch: int = 64):
        super().__init__()
        self.T = T

        self.time_emb = SinusoidalTimeEmbedding(emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 4),
            nn.SiLU(),
            nn.Linear(emb_dim * 4, emb_dim),
        )

        self.unet = UNet64FiLM(base_ch=base_ch, emb_dim=emb_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
        """
        x_t:  (B,1,64,64)
        t:    (B,) int64
        cond: (B,2,64,64) or None
            cond[:,0] = sparse observed field
            cond[:,1] = binary mask
        """
        emb = self.time_mlp(self.time_emb(t))

        B, _, H, W = x_t.shape

        if cond is None:
            cond_spatial = torch.zeros(B, 2, H, W, device=x_t.device, dtype=x_t.dtype)
        else:
            cond_spatial = cond

        x_in = torch.cat([x_t, cond_spatial], dim=1)  # (B,3,64,64)

        return self.unet(x_in, emb)


# -------------------------
# DDPM Diffusion wrapper (training + sampling)
# -------------------------
@dataclass
class DiffusionConfig:
    T: int = 1000
    beta_schedule: str = "cosine"
    emb_dim: int = 256
    base_ch: int = 64
    drop_prob: float = 0     # CFG condition dropout probability
    lr: float = 2e-4
    batch_size: int = 64
    num_workers: int = 0  # Set to 0 for macOS compatibility (multiprocessing issues)
    grad_clip: float = 1.0
    epochs: int = 30
    guidance_scale: float = 1.0  # CFG sampling scale
    use_amp: bool = True
    # Must match ddpm_sparse_cfg/cfgConditional.py. This deterministic metric
    # verifies the pure-diffusion -> PIDM checkpoint handoff before updates.
    data_loss_eval_seed: int = 0
    data_loss_eval_batches: int = 8
    #lambda_phys: float = 5e-9
    lambda_phys_start: float = 1e-14
    lambda_phys_max: float = 1e-10
    lambda_phys_warmup_ratio: float = 0.8
    auto_scale_physics: bool = True
    # Maximum weighted-physics/data-loss ratio after the warmup ramp.
    physics_loss_target_ratio: float = 1.0
    physics_loss_target_warmup_ratio: float = 0.8
    # Protect the diffusion/data objective by projecting away only the
    # component of the physics gradient that opposes the data gradient.
    use_pcgrad: bool = True
    # Every batch uses exactly this many independently selected examples for
    # physics, with diffusion timesteps sampled uniformly from [0, t_max).
    physics_examples_per_batch: int = 64
    physics_t_max: int = 100
    physics_scale_epsilon: float = 1e-12
    dt_phys: float = KOLMOGOROV_DT_PHYS
    reynolds_number: float = KOLMOGOROV_REYNOLDS_NUMBER
    viscosity: float = KOLMOGOROV_VISCOSITY
    forcing_wavenumber: int = KOLMOGOROV_FORCING_WAVENUMBER
    # Retained for old checkpoint compatibility; the exact repository RHS does
    # not apply this optional filter.
    low_freq_k_cutoff: Optional[float] = None


class TrainingEpochMetrics(NamedTuple):
    train_loss: float
    optimization_data_loss: float
    train_loss_physics: float
    train_loss_physics_weighted: float
    train_loss_physics_scale: float
    train_loss_spatial_nonsmoothness: float
    train_loss_time_acceleration: float
    train_grad_data_norm: float
    train_grad_physics_norm: float
    train_grad_cosine: float
    train_pcgrad_projection_fraction: float


class DDPMTrainer:
    def __init__(
        self,
        model: ConditionalDDPM,
        cfg: DiffusionConfig,
        device: torch.device,
        data_mean: float = 0.0,
        data_std: float = 1.0,
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.data_mean = float(data_mean)
        self.data_std = float(data_std)
        self.dt = cfg.dt_phys

        if cfg.physics_loss_target_ratio < 0:
            raise ValueError("physics_loss_target_ratio must be nonnegative")
        if not 0 < cfg.physics_loss_target_warmup_ratio <= 1:
            raise ValueError(
                "physics_loss_target_warmup_ratio must be in (0, 1]"
            )
        if cfg.physics_examples_per_batch <= 0:
            raise ValueError("physics_examples_per_batch must be positive")
        if cfg.physics_examples_per_batch > cfg.batch_size:
            raise ValueError(
                "physics_examples_per_batch cannot exceed batch_size; "
                f"got {cfg.physics_examples_per_batch} and {cfg.batch_size}"
            )
        if not 0 < cfg.physics_t_max <= cfg.T:
            raise ValueError(
                f"physics_t_max must be in [1, T={cfg.T}], got {cfg.physics_t_max}"
            )
        if cfg.physics_scale_epsilon <= 0:
            raise ValueError("physics_scale_epsilon must be positive")
        if cfg.dt_phys <= 0:
            raise ValueError("dt_phys must be positive")
        if cfg.reynolds_number <= 0:
            raise ValueError("reynolds_number must be positive")
        expected_viscosity = 1.0 / cfg.reynolds_number
        if not math.isclose(
            cfg.viscosity, expected_viscosity, rel_tol=1e-7, abs_tol=1e-12
        ):
            raise ValueError(
                "viscosity must equal 1 / reynolds_number for the referenced "
                f"solver; got viscosity={cfg.viscosity} and "
                f"reynolds_number={cfg.reynolds_number}"
            )

        betas = make_beta_schedule(cfg.T, cfg.beta_schedule).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        # posterior variance for sampling
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), alphas_cumprod[:-1]], dim=0)
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr)
        self.scaler = torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and device.type == "cuda"))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0 + \
               extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise

    @staticmethod
    def _repository_wavenumbers(
        nx: int,
        ny: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fourier mesh produced by FlowConfig.create_fft_mesh()."""
        domain_length = 2.0 * math.pi
        kx_1d = torch.fft.fftfreq(nx, d=domain_length / nx, device=device)
        ky_1d = torch.fft.rfftfreq(ny, d=domain_length / ny, device=device)
        kx = kx_1d.to(dtype).reshape(1, nx, 1)
        ky = ky_1d.to(dtype).reshape(1, 1, ny // 2 + 1)
        double_derivative = -(2.0 * math.pi) ** 2 * (kx.square() + ky.square())
        return kx, ky, double_derivative

    def _repository_forcing_hat(
        self,
        nx: int,
        ny: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Vorticity forcing returned by PseudoSpectralNavierStokes2D."""
        x = torch.linspace(0.0, 2.0 * math.pi, nx, device=device, dtype=dtype)
        y = torch.linspace(0.0, 2.0 * math.pi, ny, device=device, dtype=dtype)
        _, y_grid = torch.meshgrid(x, y, indexing="ij")
        force_x = torch.sin(self.cfg.forcing_wavenumber * y_grid)
        force_y = torch.zeros_like(force_x)

        force_x_hat = torch.fft.rfft2(force_x)
        force_y_hat = torch.fft.rfft2(force_y)
        kx, ky, _ = self._repository_wavenumbers(nx, ny, device, dtype)
        return (2j * math.pi) * (
            force_y_hat.unsqueeze(0) * kx - force_x_hat.unsqueeze(0) * ky
        )

    def _repository_rhs(self, omega: torch.Tensor) -> torch.Tensor:
        """Differentiable PyTorch port of the evaluator's repository RHS."""
        batch_size, nx, ny = omega.shape
        kx, ky, double_derivative = self._repository_wavenumbers(
            nx, ny, omega.device, omega.dtype
        )
        omega_hat = torch.fft.rfft2(omega)

        safe_double_derivative = double_derivative.clone()
        safe_double_derivative[:, 0, 0] = 1.0
        psi_hat = -omega_hat / safe_double_derivative
        velocity_x_hat = (2j * math.pi) * ky * psi_hat
        velocity_y_hat = (-2j * math.pi) * kx * psi_hat
        velocity_x = torch.fft.irfft2(velocity_x_hat, s=(nx, ny))
        velocity_y = torch.fft.irfft2(velocity_y_hat, s=(nx, ny))

        grad_x = torch.fft.irfft2((2j * math.pi) * kx * omega_hat, s=(nx, ny))
        grad_y = torch.fft.irfft2((2j * math.pi) * ky * omega_hat, s=(nx, ny))
        advection_hat = torch.fft.rfft2(-(grad_x * velocity_x + grad_y * velocity_y))

        # equations.utils.dealiasing() in the referenced repository currently
        # returns its input unchanged (its JAX .at[].set results are not
        # rebound), so exact evaluator parity requires no mask here.
        forcing_hat = self._repository_forcing_hat(nx, ny, omega.device, omega.dtype)
        diffusion_hat = self.cfg.viscosity * double_derivative * omega_hat
        rhs_hat = advection_hat + forcing_hat.expand(batch_size, -1, -1) + diffusion_hat
        return torch.fft.irfft2(rhs_hat, s=(nx, ny))

    def pde_residual(
        self,
        omega_k_minus_2: torch.Tensor,
        omega_k_minus_1: torch.Tensor,
        omega_k: torch.Tensor,
        omega_k_plus_1: torch.Tensor,
        omega_k_plus_2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Five-frame temporal weak-form (WSINDy) residual.

        With the constant temporal test function on
        ``[t_{k-2}, t_{k+2}]``, integration by parts gives

            ω_{k+2} - ω_{k-2} = ∫ RHS(ω(t)) dt.

        The RHS integral is evaluated with five-point composite Simpson
        quadrature. Dividing the resulting balance by the window width
        ``4*dt`` keeps the residual in the same units as the PDE while
        avoiding a pointwise time derivative of the predicted fields. Spatial
        terms at every frame use the evaluator's rfft2/irfft2 mesh,
        stream-function velocity, nonlinear product, forcing construction,
        and diffusion.
        """
        fields = (
            omega_k_minus_2,
            omega_k_minus_1,
            omega_k,
            omega_k_plus_1,
            omega_k_plus_2,
        )
        if any(field.ndim != 4 or field.shape[1] != 1 for field in fields):
            shapes = [tuple(field.shape) for field in fields]
            raise ValueError(
                f"Expected five (B,1,H,W) vorticity tensors, got {shapes}"
            )

        w_minus_2, w_minus_1, w_cur, w_plus_1, w_plus_2 = (
            field.squeeze(1) for field in fields
        )

        _, H, W = w_cur.shape
        if H != 64 or W != 64:
            raise ValueError(f"Expected 64x64 vorticity fields, got {H}x{W}")
        if any(
            field.shape != w_cur.shape
            for field in (w_minus_2, w_minus_1, w_plus_1, w_plus_2)
        ):
            raise ValueError("All five vorticity fields must have the same shape")

        (
            rhs_minus_2,
            rhs_minus_1,
            rhs_cur,
            rhs_plus_1,
            rhs_plus_2,
        ) = self._repository_rhs(
            torch.cat(
                (w_minus_2, w_minus_1, w_cur, w_plus_1, w_plus_2),
                dim=0,
            )
        ).chunk(5, dim=0)

        # Composite Simpson's rule over [t_{k-2}, t_{k+2}], with uniform
        # subinterval width dt and weights [1, 4, 2, 4, 1].
        integrated_rhs = (self.dt / 3.0) * (
            rhs_minus_2
            + 4.0 * rhs_minus_1
            + 2.0 * rhs_cur
            + 4.0 * rhs_plus_1
            + rhs_plus_2
        )
        weak_balance = w_plus_2 - w_minus_2 - integrated_rhs
        residual = weak_balance / (4.0 * self.dt)
        return residual.unsqueeze(1)

    def p_mean_variance(self, x_t: torch.Tensor, t: torch.Tensor, y: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns mean and variance of p(x_{t-1} | x_t, y).
        We predict eps, then compute x0_pred and posterior mean.
        """
        eps = self.model(x_t, t, y)

        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)

        x0_pred = (x_t - sqrt_om * eps) / (sqrt_acp + 1e-8)

        # DDPM posterior mean formula:
        betas_t = extract(self.betas, t, x_t.shape)
        alphas_t = extract(self.alphas, t, x_t.shape)

        acp_t = extract(self.alphas_cumprod, t, x_t.shape)
        acp_prev = torch.cat([torch.ones(1, device=self.device), self.alphas_cumprod[:-1]], dim=0)
        acp_prev_t = extract(acp_prev, t, x_t.shape)

        coef1 = betas_t * torch.sqrt(acp_prev_t) / (1.0 - acp_t + 1e-8)
        coef2 = (1.0 - acp_prev_t) * torch.sqrt(alphas_t) / (1.0 - acp_t + 1e-8)

        mean = coef1 * x0_pred + coef2 * x_t
        var = extract(self.posterior_variance, t, x_t.shape)
        return mean, var

    @torch.no_grad()
    def sample_cfg(self, cond: torch.Tensor, guidance_scale: float, shape: Tuple[int, int, int, int]) -> torch.Tensor:
        """
        CFG sampling:
          eps = eps_uncond + s*(eps_cond - eps_uncond)
        y: (B,1,64,64)
        shape: (B,1,64,64)
        returns x0 samples (B,1,64,64)
        """
        self.model.eval()
        x = torch.randn(shape, device=self.device)

        for i in reversed(range(self.cfg.T)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)

            # unconditional and conditional eps
            # eps_u = self.model(x, t, None)
            # eps_c = self.model(x, t, y)
            # eps = eps_u + guidance_scale * (eps_c - eps_u)
            eps = self.model(x, t, cond)

            # compute mean/var using eps (manual to avoid double forward)
            sqrt_acp = extract(self.sqrt_alphas_cumprod, t, x.shape)
            sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
            x0_pred = (x - sqrt_om * eps) / (sqrt_acp + 1e-8)

            betas_t = extract(self.betas, t, x.shape)
            alphas_t = extract(self.alphas, t, x.shape)
            acp_t = extract(self.alphas_cumprod, t, x.shape)
            acp_prev = torch.cat([torch.ones(1, device=self.device), self.alphas_cumprod[:-1]], dim=0)
            acp_prev_t = extract(acp_prev, t, x.shape)

            coef1 = betas_t * torch.sqrt(acp_prev_t) / (1.0 - acp_t + 1e-8)
            coef2 = (1.0 - acp_prev_t) * torch.sqrt(alphas_t) / (1.0 - acp_t + 1e-8)
            mean = coef1 * x0_pred + coef2 * x

            var = extract(self.posterior_variance, t, x.shape)
            if i > 0:
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(var + 1e-8) * noise
            else:
                x = mean

        return x

    def spatial_smoothness_loss(self, w):
        """
        w: (B, 1, H, W)
        Penalizes nonsmooth behavior in x and y directions.
        """
        dx = w[:, :, :, 1:] - w[:, :, :, :-1]
        dy = w[:, :, 1:, :] - w[:, :, :-1, :]
        return (dx ** 2).mean() + (dy ** 2).mean()

    def temporal_second_difference_loss(self, w_prev, w_cur, w_next):
        """
        Penalizes nonsmooth acceleration in time:
        w_{k+1} - 2w_k + w_{k-1}
        """
        dtt = w_next - 2.0 * w_cur + w_prev
        return (dtt ** 2).mean()


    @staticmethod
    def get_lambda_phys(epoch, total_epochs, lambda_start, lambda_max, warmup_ratio=0.5):
        warmup_epochs = max(1, int(total_epochs * warmup_ratio))
        progress = min(epoch / warmup_epochs, 1.0)

        # quadratic ramp
        ramp = progress ** 2

        return lambda_start + ramp * (lambda_max - lambda_start)

    @staticmethod
    def get_physics_target_ratio(
        epoch: int,
        total_epochs: int,
        max_target_ratio: float,
        warmup_ratio: float,
    ) -> float:
        """Linearly ramp the adaptive physics/data target from zero.

        Epoch 1 has no PDE contribution. The target reaches
        ``max_target_ratio`` at the end of the configured warmup interval.
        """
        if epoch <= 0 or total_epochs <= 0:
            raise ValueError("epoch and total_epochs must be positive")
        if max_target_ratio < 0:
            raise ValueError("max_target_ratio must be nonnegative")
        if not 0 < warmup_ratio <= 1:
            raise ValueError("warmup_ratio must be in (0, 1]")

        warmup_epochs = max(2, math.ceil(total_epochs * warmup_ratio))
        progress = min(max((epoch - 1) / (warmup_epochs - 1), 0.0), 1.0)
        return max_target_ratio * progress

    @staticmethod
    def scale_physics_loss_to_data(
        loss_diff: torch.Tensor,
        loss_phys: torch.Tensor,
        target_ratio: float = 1.0,
        epsilon: float = 1e-12,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scale physics loss to a target value ratio relative to data loss.

        The scale is detached so optimization cannot reduce the total loss by
        manipulating the weight itself. With ``target_ratio=1``, the weighted
        physics loss has the same scalar magnitude as the diffusion/data loss,
        up to ``epsilon`` when the raw physics loss is extremely small.
        """
        if target_ratio < 0:
            raise ValueError("target_ratio must be nonnegative")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        physics_scale = (
            target_ratio
            * loss_diff.detach()
            / loss_phys.detach().clamp_min(epsilon)
        )
        return physics_scale, physics_scale * loss_phys

    @staticmethod
    def combine_data_and_physics_gradients(
        parameters,
        data_gradients,
        physics_gradients,
        *,
        gradient_scale: float = 1.0,
        use_pcgrad: bool = True,
    ):
        """Combine scaled AMP gradients with data-priority PCGrad.

        Diagnostics describe the gradients before projection and after
        undoing ``gradient_scale``. The physics gradient is the complete
        non-data objective: weighted PDE loss plus both smoothness terms.
        """
        if gradient_scale <= 0:
            raise ValueError("gradient_scale must be positive")

        reference = next(
            (
                gradient
                for gradient in (*data_gradients, *physics_gradients)
                if gradient is not None
            ),
            None,
        )
        if reference is None:
            raise RuntimeError("Neither objective produced model gradients")

        data_norm_sq = reference.new_zeros(())
        physics_norm_sq = reference.new_zeros(())
        gradient_dot = reference.new_zeros(())
        for data_gradient, physics_gradient in zip(
            data_gradients, physics_gradients
        ):
            if data_gradient is not None:
                data_norm_sq = data_norm_sq + data_gradient.square().sum()
            if physics_gradient is not None:
                physics_norm_sq = (
                    physics_norm_sq + physics_gradient.square().sum()
                )
            if data_gradient is not None and physics_gradient is not None:
                gradient_dot = gradient_dot + (
                    data_gradient * physics_gradient
                ).sum()

        has_both_gradients = bool(
            data_norm_sq.detach().item() > 0.0
            and physics_norm_sq.detach().item() > 0.0
        )
        if has_both_gradients:
            cosine = gradient_dot / torch.sqrt(
                data_norm_sq * physics_norm_sq
            )
            cosine_value = float(cosine.detach().item())
        else:
            cosine_value = 0.0

        projection_applied = bool(
            use_pcgrad
            and has_both_gradients
            and gradient_dot.detach().item() < 0.0
        )
        projection_coefficient = (
            gradient_dot / data_norm_sq
            if projection_applied
            else reference.new_zeros(())
        )

        combined_gradients = []
        for parameter, data_gradient, physics_gradient in zip(
            parameters, data_gradients, physics_gradients
        ):
            if data_gradient is None and physics_gradient is None:
                combined_gradients.append(None)
                continue

            if projection_applied and data_gradient is not None:
                if physics_gradient is None:
                    projected_physics = -projection_coefficient * data_gradient
                else:
                    projected_physics = (
                        physics_gradient
                        - projection_coefficient * data_gradient
                    )
            else:
                projected_physics = physics_gradient

            if data_gradient is None:
                combined = projected_physics
            elif projected_physics is None:
                combined = data_gradient
            else:
                combined = data_gradient + projected_physics
            combined_gradients.append(combined.detach())

        inverse_scale = 1.0 / float(gradient_scale)
        data_norm = float(torch.sqrt(data_norm_sq).detach().item()) * inverse_scale
        physics_norm = (
            float(torch.sqrt(physics_norm_sq).detach().item()) * inverse_scale
        )
        return (
            combined_gradients,
            data_norm,
            physics_norm,
            cosine_value,
            projection_applied,
        )

    def _predict_physics_fields(self, batch, n_phys: int):
        """Denoise a five-frame window with shared diffusion timesteps and noise."""
        omega_before, x0, omega_after, cond_before, cond, cond_after = batch
        batch_size = x0.size(0)
        if batch_size < n_phys:
            raise ValueError(
                f"Batch has {batch_size} examples, but physics_examples_per_batch={n_phys}"
            )
        indices = torch.randperm(batch_size, device=self.device)[:n_phys]
        t = torch.randint(0, self.cfg.physics_t_max, (n_phys,), device=self.device)

        center = x0.to(self.device)[indices]
        noise = torch.randn_like(center)
        sqrt_acp = extract(self.sqrt_alphas_cumprod, t, center.shape)
        sqrt_om = extract(self.sqrt_one_minus_alphas_cumprod, t, center.shape)
        scale = self.data_std + 1e-8

        def predict_clean(field, field_cond):
            noisy = self.q_sample(field, t, noise)
            eps = self.model(noisy, t, field_cond.to(self.device)[indices])
            clean = (noisy - sqrt_om * eps) / (sqrt_acp + 1e-8)
            return clean * scale + self.data_mean

        center_prediction = predict_clean(center, cond)
        return (
            predict_clean(omega_before[:, 0].to(self.device)[indices], cond_before[:, 0]),
            predict_clean(omega_before[:, 1].to(self.device)[indices], cond_before[:, 1]),
            center_prediction,
            predict_clean(omega_after[:, 0].to(self.device)[indices], cond_after[:, 0]),
            predict_clean(omega_after[:, 1].to(self.device)[indices], cond_after[:, 1]),
        )

    def _physics_residual_and_loss(self, fields):
        # Keep the FFT calculation in float32 even when the model uses AMP.
        residual = self.pde_residual(*(field.float() for field in fields))
        return residual, F.mse_loss(residual, torch.zeros_like(residual))

    def train_one_epoch(
        self, loader: DataLoader, epoch: int, *, update_parameters: bool = True
    ) -> TrainingEpochMetrics:
        """Compute epoch metrics, optionally keeping the model weights fixed."""
        self.model.train(update_parameters)
        total_loss = 0.0
        total_diff_loss = 0.0
        total_phys_loss = 0.0
        total_weighted_phys_loss = 0.0
        total_phys_scale = 0.0
        total_smooth_space_loss = 0.0
        total_smooth_time_loss = 0.0
        total_data_grad_norm = 0.0
        total_physics_grad_norm = 0.0
        total_gradient_cosine = 0.0
        total_pcgrad_projection = 0.0
        n = 0
        num_batches = len(loader)
        trainable_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        lambda_smooth_space = 1e-7
        lambda_smooth_time = 2e-6
        physics_target_ratio_epoch = self.get_physics_target_ratio(
            epoch=epoch,
            total_epochs=self.cfg.epochs,
            max_target_ratio=self.cfg.physics_loss_target_ratio,
            warmup_ratio=self.cfg.physics_loss_target_warmup_ratio,
        )

        if update_parameters:
            print(
                f"  Starting epoch {epoch} ({num_batches} batches) | "
                f"physics examples/batch={self.cfg.physics_examples_per_batch}, "
                f"t_phys in [0,{self.cfg.physics_t_max}), "
                f"target ratio={physics_target_ratio_epoch:.6f}, "
                f"PCGrad={'enabled' if self.cfg.use_pcgrad else 'disabled'}"
            )

        for batch_idx, (
            omega_before,
            x0,
            omega_after,
            cond_before,
            cond,
            cond_after,
        ) in enumerate(loader):
            x0 = x0.to(self.device)
            cond = cond.to(self.device)

            B = x0.size(0)
            t = torch.randint(0, self.cfg.T, (B,), device=self.device, dtype=torch.long)
            noise = torch.randn_like(x0)
            x_t = self.q_sample(x0, t, noise)

            cond_mask = (torch.rand(B, device=self.device) > self.cfg.drop_prob)
            if update_parameters:
                self.opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(self.cfg.use_amp and self.device.type == "cuda")):
                idx_c = torch.nonzero(cond_mask, as_tuple=False).squeeze(1)
                idx_u = torch.nonzero(~cond_mask, as_tuple=False).squeeze(1)

                loss = 0.0
                denom = 0

                if idx_c.numel() > 0:
                    eps_pred_c = self.model(x_t[idx_c], t[idx_c], cond[idx_c])
                    loss_c = F.mse_loss(eps_pred_c, noise[idx_c])
                    loss = loss + loss_c * idx_c.numel()
                    denom += idx_c.numel()

                if idx_u.numel() > 0:
                    eps_pred_u = self.model(x_t[idx_u], t[idx_u], None)
                    loss_u = F.mse_loss(eps_pred_u, noise[idx_u])
                    loss = loss + loss_u * idx_u.numel()
                    denom += idx_u.numel()

                loss_diff = loss / max(denom, 1)

                # Evaluation can include a final partial batch.
                n_phys = self.cfg.physics_examples_per_batch
                if not update_parameters:
                    n_phys = min(B, n_phys)
                physics_fields = self._predict_physics_fields(
                    (omega_before, x0, omega_after, cond_before, cond, cond_after),
                    n_phys,
                )
                (
                    omega_minus_2_phys,
                    omega_minus_1_phys,
                    x0_phys,
                    omega_plus_1_phys,
                    omega_plus_2_phys,
                ) = physics_fields

                loss_smooth_space = self.spatial_smoothness_loss(x0_phys)
                loss_smooth_time = self.temporal_second_difference_loss(
                    omega_minus_1_phys,
                    x0_phys,
                    omega_plus_1_phys,
                )

                residual, loss_phys = self._physics_residual_and_loss(physics_fields)

                if self.cfg.auto_scale_physics:
                    physics_scale, weighted_phys = (
                        self.scale_physics_loss_to_data(
                            loss_diff,
                            loss_phys,
                            target_ratio=physics_target_ratio_epoch,
                            epsilon=self.cfg.physics_scale_epsilon,
                        )
                    )
                    weighted_phys_raw = weighted_phys
                else:
                    # Legacy fixed-coefficient mode computes lambda only when
                    # it is actually used.
                    lambda_phys_epoch = self.get_lambda_phys(
                        epoch=epoch,
                        total_epochs=self.cfg.epochs,
                        lambda_start=self.cfg.lambda_phys_start,
                        lambda_max=self.cfg.lambda_phys_max,
                        warmup_ratio=self.cfg.lambda_phys_warmup_ratio,
                    )
                    physics_scale = loss_phys.new_tensor(lambda_phys_epoch)
                    weighted_phys_raw = physics_scale * loss_phys
                    weighted_phys = torch.clamp(weighted_phys_raw, max=5.0)

                if update_parameters and loss_phys.item() > 1e8:
                    with torch.no_grad():
                        print("\n" + "=" * 80)
                        print(f"Large physics loss detected at epoch {epoch}, batch {batch_idx + 1}/{num_batches}")
                        print("=" * 80)

                        print(f"loss_diff:        {loss_diff.item():.6e}")
                        print(f"loss_phys:        {loss_phys.item():.6e}")
                        print(f"loss_phys scale:  {physics_scale.item():.6e}")
                        print(f"loss_phys weighted raw: {weighted_phys_raw.item():.6e}")
                        if self.cfg.auto_scale_physics:
                            print(f"loss_phys weighted: {weighted_phys.item():.6e}")
                        else:
                            print(f"loss_phys weighted cap: {weighted_phys.item():.6e}")
                        print(f"loss_smooth_space:{loss_smooth_space.item():.6e}")
                        print(f"loss_smooth_time: {loss_smooth_time.item():.6e}")

                        print("\nResidual stats:")
                        print(f"  residual abs mean: {residual.abs().mean().item():.6e}")
                        print(f"  residual abs max:  {residual.abs().max().item():.6e}")

                        print("\nPrediction field stats:")
                        for name, w in [
                            ("omega_minus_2_phys", omega_minus_2_phys),
                            ("omega_minus_1_phys", omega_minus_1_phys),
                            ("x0_phys", x0_phys),
                            ("omega_plus_1_phys", omega_plus_1_phys),
                            ("omega_plus_2_phys", omega_plus_2_phys),
                        ]:
                            print(
                                f"  {name}: "
                                f"mean={w.mean().item():.6e}, "
                                f"std={w.std().item():.6e}, "
                                f"min={w.min().item():.6e}, "
                                f"max={w.max().item():.6e}, "
                                f"absmax={w.abs().max().item():.6e}"
                            )

                        print("\nTemporal jump stats:")
                        dt_prev = x0_phys - omega_minus_1_phys
                        dt_next = omega_plus_1_phys - x0_phys
                        dtt = omega_plus_1_phys - 2.0 * x0_phys + omega_minus_1_phys

                        print(f"  |x0 - prev| mean: {dt_prev.abs().mean().item():.6e}")
                        print(f"  |x0 - prev| max:  {dt_prev.abs().max().item():.6e}")
                        print(f"  |next - x0| mean: {dt_next.abs().mean().item():.6e}")
                        print(f"  |next - x0| max:  {dt_next.abs().max().item():.6e}")
                        print(f"  |dtt| mean:       {dtt.abs().mean().item():.6e}")
                        print(f"  |dtt| max:        {dtt.abs().max().item():.6e}")

                        print("=" * 80 + "\n")

                physics_objective = (
                    weighted_phys
                    + lambda_smooth_space * loss_smooth_space
                    + lambda_smooth_time * loss_smooth_time
                )
                loss = loss_diff + physics_objective

                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"Skipping bad batch at batch {batch_idx + 1}")
                    print(f"  Diff: {loss_diff.item()} | Phys: {loss_phys.item()}")
                    continue

            # Compute the two objectives separately so their norms and cosine
            # are observable. GradScaler applies the same scale to both, so
            # their cosine and PCGrad projection are unchanged by AMP.
            data_gradients = torch.autograd.grad(
                self.scaler.scale(loss_diff),
                trainable_parameters,
                retain_graph=True,
                allow_unused=True,
            )
            physics_gradients = torch.autograd.grad(
                self.scaler.scale(physics_objective),
                trainable_parameters,
                allow_unused=True,
            )
            (
                combined_gradients,
                data_grad_norm,
                physics_grad_norm,
                gradient_cosine,
                projection_applied,
            ) = self.combine_data_and_physics_gradients(
                trainable_parameters,
                data_gradients,
                physics_gradients,
                gradient_scale=self.scaler.get_scale(),
                use_pcgrad=self.cfg.use_pcgrad,
            )
            if update_parameters:
                for parameter, combined_gradient in zip(
                    trainable_parameters, combined_gradients
                ):
                    parameter.grad = combined_gradient

                if self.cfg.grad_clip is not None:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()

            total_loss += float(loss.item()) * B
            total_diff_loss += float(loss_diff.item()) * B
            total_phys_loss += float(loss_phys.item()) * B
            total_weighted_phys_loss += float(weighted_phys.item()) * B
            total_phys_scale += float(physics_scale.item()) * B
            total_smooth_space_loss += float(loss_smooth_space.item()) * B
            total_smooth_time_loss += float(loss_smooth_time.item()) * B
            total_data_grad_norm += data_grad_norm * B
            total_physics_grad_norm += physics_grad_norm * B
            total_gradient_cosine += gradient_cosine * B
            total_pcgrad_projection += float(projection_applied) * B
            n += B

            if update_parameters and (
                (batch_idx + 1) % max(1, num_batches // 10) == 0 or (batch_idx + 1) % 10 == 0
            ):
                current_avg_loss = total_loss / max(n, 1)
                current_avg_diff = total_diff_loss / max(n, 1)
                current_avg_phys = total_phys_loss / max(n, 1)
                current_avg_weighted_phys = total_weighted_phys_loss / max(n, 1)
                print(
                        f"    Batch {batch_idx + 1}/{num_batches} | "
                        f"Loss: {loss.item():.6f} | "
                        f"Diff: {loss_diff.item():.6f} | "
                        f"WeightedPhys: {weighted_phys.item():.6f} | "
                        f"PhysScale: {physics_scale.item():.2e} | "
                        f"Space: {loss_smooth_space.item():.6f} | "
                        f"TimeAccel: {loss_smooth_time.item():.6f} | "
                        f"GradData: {data_grad_norm:.3e} | "
                        f"GradPhys: {physics_grad_norm:.3e} | "
                        f"GradCos: {gradient_cosine:+.4f} | "
                        f"PCGrad: {'yes' if projection_applied else 'no'} | "
                        #f"Avg Loss: {current_avg_loss:.6f} | "
                        f"Avg Diff: {current_avg_diff:.6f} | "
                        f"Avg Phys: {current_avg_phys:.6f} | "
                        f"Avg WeightedPhys: {current_avg_weighted_phys:.6f}"
                    )

        if not update_parameters and n == 0:
            raise ValueError("Training metrics evaluation produced no valid batches")
        avg_loss = total_loss / max(n, 1)
        avg_diff_loss = total_diff_loss / max(n, 1)
        avg_phys_loss = total_phys_loss / max(n, 1)
        avg_weighted_phys_loss = total_weighted_phys_loss / max(n, 1)
        avg_phys_scale = total_phys_scale / max(n, 1)
        avg_smooth_space_loss = total_smooth_space_loss / max(n, 1)
        avg_smooth_time_loss = total_smooth_time_loss / max(n, 1)
        avg_data_grad_norm = total_data_grad_norm / max(n, 1)
        avg_physics_grad_norm = total_physics_grad_norm / max(n, 1)
        avg_gradient_cosine = total_gradient_cosine / max(n, 1)
        pcgrad_projection_fraction = total_pcgrad_projection / max(n, 1)
        if update_parameters:
            print(
                f"  Epoch {epoch} complete | Average Loss: {avg_loss:.6f} | "
                f"Average Diff: {avg_diff_loss:.6f} | Average Phys: {avg_phys_loss:.6f} | "
                f"Average Weighted Phys: {avg_weighted_phys_loss:.6f} | "
                f"Average Phys Scale: {avg_phys_scale:.6e} | "
                f"Spatial nonsmoothness: {avg_smooth_space_loss:.6f} | "
                f"Time acceleration: {avg_smooth_time_loss:.6f}"
            )
            print(
                "  Gradient diagnostics | "
                f"Data norm: {avg_data_grad_norm:.6e} | "
                f"Physics norm: {avg_physics_grad_norm:.6e} | "
                f"Pre-projection cosine: {avg_gradient_cosine:+.6f} | "
                f"PCGrad projection fraction: {pcgrad_projection_fraction:.3f}"
            )
        return TrainingEpochMetrics(
            avg_loss,
            avg_diff_loss,
            avg_phys_loss,
            avg_weighted_phys_loss,
            avg_phys_scale,
            avg_smooth_space_loss,
            avg_smooth_time_loss,
            avg_data_grad_norm,
            avg_physics_grad_norm,
            avg_gradient_cosine,
            pcgrad_projection_fraction,
        )

    @torch.no_grad()
    def eval_physics_loss(
        self, loader: DataLoader, num_batches: Optional[int] = None
    ) -> float:
        """Estimate the raw MLflow train_loss_physics at fixed model weights."""
        self.model.eval()
        total_loss = 0.0
        total_examples = 0
        for batch_idx, batch in enumerate(loader):
            if num_batches is not None and batch_idx >= num_batches:
                break
            batch_size = batch[1].size(0)
            n_phys = min(batch_size, self.cfg.physics_examples_per_batch)
            with torch.autocast("cuda", enabled=self.cfg.use_amp and self.device.type == "cuda"):
                fields = self._predict_physics_fields(batch, n_phys)
                _, loss = self._physics_residual_and_loss(fields)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

        if total_examples == 0:
            raise ValueError("Physics loss evaluation produced no examples")
        return total_loss / total_examples

    def eval_data_loss(
        self,
        loader: DataLoader,
        seed: int,
        num_batches: Optional[int],
    ) -> float:
        """Evaluate canonical conditional noise-prediction MSE."""
        loss, _ = self.eval_data_loss_with_timestep_mse(loader, seed, num_batches)
        return loss

    @torch.no_grad()
    def eval_data_loss_with_timestep_mse(
        self,
        loader: DataLoader,
        seed: int,
        num_batches: Optional[int],
    ) -> Tuple[float, Dict[str, float]]:
        """Evaluate canonical noise-prediction MSE overall and by timestep.

        This is the cross-stage MLflow ``data_loss`` metric. It intentionally
        uses an ordered loader and a private CPU RNG, so evaluating it does not
        perturb training randomness and a loaded checkpoint reproduces the
        same value at PIDM epoch 0.
        """
        if num_batches is not None and num_batches <= 0:
            raise ValueError("num_batches must be positive or None")

        self.model.eval()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        squared_error = 0.0
        elements = 0
        timestep_ranges = torch.tensor(DATA_MSE_TIMESTEP_RANGES, device=self.device)
        num_ranges = len(DATA_MSE_TIMESTEP_RANGES)
        mse_sums = torch.zeros(num_ranges, dtype=torch.float32, device=self.device)
        sample_counts = torch.zeros(num_ranges, dtype=torch.long, device=self.device)

        for batch_idx, (_, x0, _, _, cond, _) in enumerate(loader):
            if num_batches is not None and batch_idx >= num_batches:
                break

            x0 = x0.to(self.device)
            cond = cond.to(self.device)
            batch_size = x0.size(0)
            t = torch.randint(
                0,
                self.cfg.T,
                (batch_size,),
                generator=generator,
                device="cpu",
                dtype=torch.long,
            ).to(self.device)
            noise = torch.randn(
                x0.shape,
                generator=generator,
                device="cpu",
                dtype=x0.dtype,
            ).to(self.device)
            x_t = self.q_sample(x0, t, noise)
            eps_pred = self.model(x_t, t, cond)
            squared_error += float(
                F.mse_loss(eps_pred, noise, reduction="sum").item()
            )
            elements += noise.numel()

            per_sample_mse = F.mse_loss(eps_pred, noise, reduction="none").flatten(1).mean(dim=1)
            in_range = (t >= timestep_ranges[:, 0, None]) & (t <= timestep_ranges[:, 1, None])
            mse_sums += torch.where(in_range, per_sample_mse, 0.0).sum(dim=1)
            sample_counts += in_range.sum(dim=1)

        if elements == 0:
            raise ValueError("data-loss evaluation loader produced no examples")
        # A range with no sampled examples has an undefined MSE.
        timestep_mse = {
            f"data_mse_t_{start}_{end}": mse
            for (start, end), mse in zip(DATA_MSE_TIMESTEP_RANGES, (mse_sums / sample_counts).tolist())
        }
        return squared_error / elements, timestep_mse

    @torch.no_grad()
    def eval_recon_mse(self, loader: DataLoader, num_batches: int = 2) -> float:
        """
        Quick eval: sample reconstructions with CFG and compute MSE vs ground truth in normalized space.
        Note: DDPM sampling is slow; we only do a few batches.
        """
        self.model.eval()
        mses = []
        for i, (_, x0, _, _, cond, _) in enumerate(loader):
            if i >= num_batches:
                break
            x0 = x0.to(self.device)
            cond = cond.to(self.device)
            B = x0.size(0)
            x_hat = self.sample_cfg(cond=cond, guidance_scale=self.cfg.guidance_scale, shape=(B, 1, 64, 64))
            mse = F.mse_loss(x_hat, x0).item()
            mses.append(mse)
        return float(np.mean(mses)) if mses else float("nan")


def _save_epoch_checkpoint(checkpoint: Dict[str, Any], out_dir: str) -> None:
    """Keep a separate snapshot for each completed epoch in this MLflow run."""
    checkpoint_dir = os.path.join(out_dir, "checkpoints", checkpoint["mlflow_run_id"])
    os.makedirs(checkpoint_dir, exist_ok=True)
    filename = f"epoch_{checkpoint['last_epoch']:04d}.pt"
    checkpoint_path = os.path.join(checkpoint_dir, filename)
    with tempfile.TemporaryDirectory(dir=checkpoint_dir) as staging_dir:
        staged_path = os.path.join(staging_dir, filename)
        torch.save(checkpoint, staged_path)
        os.replace(staged_path, checkpoint_path)
    print(f"Saved epoch checkpoint: {os.path.abspath(checkpoint_path)}")


# -------------------------
# Main: build loaders, train, test sample
# -------------------------
def run_training(
    data,  # np.ndarray or torch.Tensor of shape (N,64,64)
    out_dir: str = "/content/drive/MyDrive/Lab/CondDiff",
    seed: int = 0,
):
    os.makedirs(out_dir, exist_ok=True)
    seed_everything(seed)
    device = default_device()
    print("Device:", device)
    
    # Show checkpoint location clearly
    ckpt_path = os.path.join(out_dir, "best.pt")
    print(f"\n{'='*60}")
    print(f"CHECKPOINT LOCATION")
    print(f"{'='*60}")
    print(f"Checkpoint directory: {os.path.abspath(out_dir)}")
    print(f"Checkpoint file: {os.path.abspath(ckpt_path)}")
    print(f"{'='*60}\n")

    # Convert data to torch
    if isinstance(data, np.ndarray):
        data_t = torch.from_numpy(data)
    elif torch.is_tensor(data):
        data_t = data
    else:
        raise TypeError("data must be a numpy array or torch tensor")

    assert data_t.ndim == 3 and data_t.shape[1:] == (64, 64), f"Expected (N,64,64), got {data_t.shape}"
    N = data_t.shape[0]
    n_train = int(0.8 * N)

    train_full = data_t[:n_train]
    test_full = data_t[n_train:]

    # Compute normalization stats from TRAIN ONLY
    train_mean = train_full.float().mean().item()
    train_std = train_full.float().std().item()
    print(f"Train mean={train_mean:.6f}, std={train_std:.6f}")

    train_ds = NavierStokesSparseDataset(train_full, mean=train_mean, std=train_std, sensor_stride=8)
    test_ds = NavierStokesSparseDataset(test_full, mean=train_mean, std=train_std, sensor_stride=8)

    cfg = DiffusionConfig()

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    data_loss_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = ConditionalDDPM(T=cfg.T, emb_dim=cfg.emb_dim, base_ch=cfg.base_ch)
    trainer = DDPMTrainer(model, cfg, device, data_mean=train_mean, data_std=train_std)

    ckpt_path = os.path.join(out_dir, "best.pt")
    
    print(f"\n{'='*60}")
    print(f"Starting Training")
    print(f"{'='*60}")
    print(f"Dataset: {N} samples ({n_train} train, {N - n_train} test)")
    print(f"Batch size: {cfg.batch_size}")
    print(f"Epochs: {cfg.epochs}")
    print(f"Physics dt_phys: {cfg.dt_phys}")
    print(f"Device: {device}")
    print(f"Checkpoint directory: {os.path.abspath(out_dir)}")
    print(f"Checkpoint will be saved to: {os.path.abspath(ckpt_path)}")
    print(f"{'='*60}\n")

    best_test = float("inf")

    # ---- MLflow setup ----
    mlflow.set_tracking_uri(
        f"file:{os.path.abspath(os.path.join(out_dir, 'mlruns'))}"
    )
    mlflow.set_experiment("pidm_2dns")

    with mlflow.start_run(run_name="pidm_sparse_conditional_ddpm"):
        run_id = mlflow.active_run().info.run_id
        # log hyperparameters
        mlflow.log_params(cfg.__dict__)
        mlflow.log_param("seed", seed)
        mlflow.log_param("train_mean", train_mean)
        mlflow.log_param("train_std", train_std)
        log_physics_mlflow_params(
            grid_size=64,
            dt_phys=cfg.dt_phys,
            reynolds_number=cfg.reynolds_number,
            viscosity=cfg.viscosity,
            forcing_wavenumber=cfg.forcing_wavenumber,
        )

        data_loss = trainer.eval_data_loss(
            data_loss_loader,
            seed=cfg.data_loss_eval_seed,
            num_batches=cfg.data_loss_eval_batches,
        )
        mlflow.log_metric("data_loss", float(data_loss), step=0)
        mlflow.log_metric("train_loss_data", float(data_loss), step=0)
        print(f"PIDM epoch 0 | data_loss={data_loss:.6f}")

        best_test = float("inf")

        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            (
                train_loss,
                train_loss_data,
                train_loss_physics,
                train_loss_physics_weighted,
                train_loss_physics_scale,
                train_loss_spatial_nonsmoothness,
                train_loss_time_acceleration,
                train_grad_data_norm,
                train_grad_physics_norm,
                train_grad_cosine,
                train_pcgrad_projection_fraction,
            ) = trainer.train_one_epoch(train_loader, epoch)
            data_loss, timestep_mse = trainer.eval_data_loss_with_timestep_mse(
                data_loss_loader,
                seed=cfg.data_loss_eval_seed,
                num_batches=cfg.data_loss_eval_batches,
            )

            ckpt = {
                "model": trainer.model.state_dict(),
                "cfg": cfg.__dict__,
                "train_mean": train_mean,
                "train_std": train_std,
                "last_epoch": epoch,
                "optimizer": trainer.opt.state_dict(),
                "scaler": trainer.scaler.state_dict(),
                "best_test_recon_mse": best_test,
                "mlflow_run_id": run_id,
                "data_loss": data_loss,
            }
            _save_epoch_checkpoint(ckpt, out_dir)
            torch.save(ckpt, os.path.join(out_dir, "conditional.pt"))
            print("Saved conditional.pt (pre-eval).")

            test_mse = trainer.eval_recon_mse(test_loader, num_batches=2)
            dt = time.time() - t0

            mlflow.log_metric("train_loss", float(train_loss), step=epoch)
            mlflow.log_metric("optimization_data_loss", float(train_loss_data), step=epoch)
            mlflow.log_metric("train_loss_data", float(data_loss), step=epoch)
            mlflow.log_metric("data_loss", float(data_loss), step=epoch)
            mlflow.log_metrics(timestep_mse, step=epoch)
            mlflow.log_metric("train_loss_physics", float(train_loss_physics), step=epoch)
            mlflow.log_metric("train_loss_physics_weighted", float(train_loss_physics_weighted), step=epoch)
            mlflow.log_metric("train_loss_physics_scale", float(train_loss_physics_scale), step=epoch)
            mlflow.log_metric(
                "physics_loss_target_ratio",
                trainer.get_physics_target_ratio(
                    epoch=epoch,
                    total_epochs=cfg.epochs,
                    max_target_ratio=cfg.physics_loss_target_ratio,
                    warmup_ratio=cfg.physics_loss_target_warmup_ratio,
                ),
                step=epoch,
            )
            mlflow.log_metric("train_loss_spatial_nonsmoothness", float(train_loss_spatial_nonsmoothness), step=epoch)
            mlflow.log_metric("train_loss_time_acceleration", float(train_loss_time_acceleration), step=epoch)
            mlflow.log_metric("train_grad_data_norm", float(train_grad_data_norm), step=epoch)
            mlflow.log_metric("train_grad_physics_norm", float(train_grad_physics_norm), step=epoch)
            mlflow.log_metric("train_grad_cosine", float(train_grad_cosine), step=epoch)
            mlflow.log_metric(
                "train_pcgrad_projection_fraction",
                float(train_pcgrad_projection_fraction),
                step=epoch,
            )
            mlflow.log_metric("test_recon_mse", float(test_mse), step=epoch)

            print(
                f"Epoch {epoch:03d} | train_loss={train_loss:.6f} "
                f"(stochastic_data={train_loss_data:.6f}, phys={train_loss_physics:.6f}, "
                f"weighted_phys={train_loss_physics_weighted:.6f}, "
                f"phys_scale={train_loss_physics_scale:.2e}, "
                f"space={train_loss_spatial_nonsmoothness:.6f}, "
                f"time_accel={train_loss_time_acceleration:.6f}, "
                f"grad_data={train_grad_data_norm:.3e}, "
                f"grad_phys={train_grad_physics_norm:.3e}, "
                f"grad_cos={train_grad_cosine:+.4f}, "
                f"pcgrad_frac={train_pcgrad_projection_fraction:.3f}) | "
                f"data_loss={data_loss:.6f} | "
                f"test_recon_mse~={test_mse:.6f} | {dt:.1f}s"
            )

            if math.isnan(test_mse):
                print("WARNING: test_mse is NaN; saving anyway.")
                test_mse = float("inf")  # keep best logic sane

            # save best
            if epoch ==1 or test_mse < best_test:
                old_best = best_test
                best_test = test_mse
                ckpt = {
                    "model": trainer.model.state_dict(),
                    "cfg": cfg.__dict__,
                    "train_mean": train_mean,
                    "train_std": train_std,
                    "last_epoch": epoch,
                    "optimizer": trainer.opt.state_dict(),
                    "scaler": trainer.scaler.state_dict(),
                    "best_test_recon_mse": best_test,
                    "mlflow_run_id": run_id,
                    "data_loss": data_loss,
                }
                ckpt_path = os.path.join(out_dir, "best.pt")
                
                # Save checkpoint
                torch.save(ckpt, ckpt_path)
                mlflow.log_artifact(os.path.join(out_dir, "conditional.pt"), artifact_path="checkpoints")
                # when best:
                mlflow.log_artifact(ckpt_path, artifact_path="checkpoints")
                
                # Verify checkpoint was saved
                if os.path.exists(ckpt_path):
                    file_size = os.path.getsize(ckpt_path) / (1024 * 1024)  # Size in MB
                    print(f"  ✓ NEW BEST! Checkpoint saved: {os.path.abspath(ckpt_path)} ({file_size:.2f} MB)")
                    print(f"    Test MSE improved: {old_best:.6f} → {best_test:.6f}")
                else:
                    print(f"  ✗ WARNING: Checkpoint file not found after saving!")
                

    print("Done. Best approx test recon MSE:", best_test)
    final_ckpt_path = os.path.join(out_dir, "best.pt")
    last_ckpt_path = os.path.join(out_dir, "conditional.pt")

    # Save final checkpoint (last epoch, regardless of whether it's best)
    torch.save(
        {
            "model": trainer.model.state_dict(),
            "cfg": cfg.__dict__,
            "train_mean": train_mean,
            "train_std": train_std,
            "last_epoch": cfg.epochs,
            "optimizer": trainer.opt.state_dict(),
            "scaler": trainer.scaler.state_dict(),
            "best_test_recon_mse": best_test,
            "mlflow_run_id": run_id,
            "data_loss": data_loss,
        },
        last_ckpt_path,
    )
    
    # Verify both checkpoints
    if os.path.exists(final_ckpt_path):
        file_size = os.path.getsize(final_ckpt_path) / (1024 * 1024)
        print(f"Best checkpoint: {os.path.abspath(final_ckpt_path)} ({file_size:.2f} MB)")
    else:
        print(f"WARNING: Best checkpoint not found at {final_ckpt_path}")
    
    if os.path.exists(last_ckpt_path):
        file_size = os.path.getsize(last_ckpt_path) / (1024 * 1024)
        print(f"Last checkpoint: {os.path.abspath(last_ckpt_path)} ({file_size:.2f} MB)")
    else:
        print(f"WARNING: Last checkpoint not found at {last_ckpt_path}")
    
    return final_ckpt_path, (train_mean, train_std), cfg


def _diffusion_config_from_ckpt(cfg_dict: Dict[str, Any]) -> DiffusionConfig:
    if not isinstance(cfg_dict, dict):
        raise TypeError(f"Checkpoint cfg must be a dictionary, got {type(cfg_dict).__name__}")
    fields = set(DiffusionConfig.__dataclass_fields__.keys())
    return DiffusionConfig(**{k: v for k, v in cfg_dict.items() if k in fields})


def _cfgconditional_resume_config(
    cfg_dict: Dict[str, Any],
    additional_epochs: Optional[int] = None,
    dt_phys: Optional[float] = None,
    reynolds_number: Optional[float] = None,
    viscosity: Optional[float] = None,
    forcing_wavenumber: Optional[int] = None,
    auto_scale_physics: Optional[bool] = None,
    physics_loss_target_ratio: Optional[float] = None,
    physics_loss_target_warmup_ratio: Optional[float] = None,
    physics_examples_per_batch: Optional[int] = None,
    physics_t_max: Optional[int] = None,
    use_checkpoint_config: bool = False,
) -> DiffusionConfig:
    """Build the continuation config and apply any explicit overrides."""
    checkpoint_cfg = _diffusion_config_from_ckpt(cfg_dict)
    if use_checkpoint_config:
        cfg = checkpoint_cfg
        # Pure-diffusion checkpoints can omit PIDM settings whose defaults
        # depend on the saved batch size or diffusion schedule.
        if "physics_examples_per_batch" not in cfg_dict:
            cfg.physics_examples_per_batch = min(cfg.physics_examples_per_batch, cfg.batch_size)
        if "physics_t_max" not in cfg_dict:
            cfg.physics_t_max = min(cfg.physics_t_max, cfg.T)
        # Some legacy checkpoints stored just one of these related values.
        if "reynolds_number" not in cfg_dict and "viscosity" in cfg_dict and cfg.viscosity > 0:
            cfg.reynolds_number = 1.0 / cfg.viscosity
        elif "viscosity" not in cfg_dict and "reynolds_number" in cfg_dict and cfg.reynolds_number > 0:
            cfg.viscosity = 1.0 / cfg.reynolds_number
    else:
        cfg = DiffusionConfig(emb_dim=checkpoint_cfg.emb_dim, base_ch=checkpoint_cfg.base_ch)

    cfg.epochs = (
        cfg.epochs
        if additional_epochs is None
        else int(additional_epochs)
    )
    overrides = {
        "dt_phys": dt_phys,
        "reynolds_number": reynolds_number,
        "viscosity": viscosity,
        "forcing_wavenumber": forcing_wavenumber,
        "auto_scale_physics": auto_scale_physics,
        "physics_loss_target_ratio": physics_loss_target_ratio,
        "physics_loss_target_warmup_ratio": physics_loss_target_warmup_ratio,
        "physics_examples_per_batch": physics_examples_per_batch,
        "physics_t_max": physics_t_max,
    }
    for field_name, value in overrides.items():
        if value is not None:
            setattr(cfg, field_name, value)

    if cfg.epochs <= 0:
        raise ValueError("epochs must be positive")
    if cfg.dt_phys <= 0:
        raise ValueError("dt_phys must be positive")
    if cfg.reynolds_number <= 0:
        raise ValueError("reynolds_number must be positive")
    if not math.isclose(
        cfg.viscosity,
        1.0 / cfg.reynolds_number,
        rel_tol=1e-7,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "viscosity must equal 1 / reynolds_number; "
            f"got viscosity={cfg.viscosity}, "
            f"reynolds_number={cfg.reynolds_number}"
        )
    if cfg.forcing_wavenumber <= 0:
        raise ValueError("forcing_wavenumber must be positive")
    if cfg.physics_loss_target_ratio < 0:
        raise ValueError("physics_loss_target_ratio must be nonnegative")
    if not 0 < cfg.physics_loss_target_warmup_ratio <= 1:
        raise ValueError(
            "physics_loss_target_warmup_ratio must be in (0, 1]"
        )
    if cfg.physics_examples_per_batch <= 0:
        raise ValueError("physics_examples_per_batch must be positive")
    if cfg.physics_examples_per_batch > cfg.batch_size:
        raise ValueError(
            "physics_examples_per_batch cannot exceed batch_size; "
            f"got {cfg.physics_examples_per_batch} and {cfg.batch_size}"
        )
    if cfg.physics_t_max <= 0:
        raise ValueError("physics_t_max must be positive")
    return cfg


def mlflow_last_logged_step(tracking_uri: str, run_id: str, metric_name: str = "train_loss") -> int:
    """Largest `step` seen for `metric_name` in the given run (0 if none)."""
    client = MlflowClient(tracking_uri)
    history = client.get_metric_history(run_id, metric_name)
    if not history:
        return 0
    return max(h.step for h in history)


def run_training_resume(
    data,
    ckpt_path: str,
    out_dir: str,
    additional_epochs: Optional[int] = None,
    mlflow_run_id: Optional[str] = None,
    seed: int = 0,
    epoch_offset: Optional[int] = None,
    restore_optimizer: bool = True,
    dt_phys: Optional[float] = None,
    reynolds_number: Optional[float] = None,
    viscosity: Optional[float] = None,
    forcing_wavenumber: Optional[int] = None,
    auto_scale_physics: Optional[bool] = None,
    physics_loss_target_ratio: Optional[float] = None,
    physics_loss_target_warmup_ratio: Optional[float] = None,
    physics_examples_per_batch: Optional[int] = None,
    physics_t_max: Optional[int] = None,
    mlflow_dir: Optional[str] = None,
    use_checkpoint_config: bool = False,
):
    """
    Extend training from a compatible conditional diffusion checkpoint.

    - Reloads the compatible ConditionalDDPM model weights.
    - Reloads optimizer and GradScaler state when requested and compatible.
    - Uses `train_mean` / `train_std` from the checkpoint (same normalization as original run).
    - Uses the saved training settings when ``use_checkpoint_config`` is true.
      ``DiffusionConfig`` supplies defaults for settings the checkpoint lacks.
    - The saved or default ``epochs`` sets the continuation length unless
      ``additional_epochs`` is passed. Explicit overrides take precedence.
    - Writes checkpoints to `out_dir` and MLflow tracking data to `mlflow_dir`.
      If `mlflow_dir` is omitted, it defaults to `out_dir/mlruns`.
    - Recomputes and verifies the checkpoint's canonical data loss, then logs
      it at PIDM epoch 0 before any physics-informed optimizer update.
    - If `mlflow_run_id` is set, continues that MLflow run and logs metrics with `step` after the
      last logged `train_loss` step (or `epoch_offset` if you pass it explicitly).
    - If `mlflow_run_id` is None, starts a new MLflow continuation run whose
      steps are local PIDM epochs 0 through `additional_epochs`.

    Returns:
        (best_ckpt_path, (train_mean, train_std), cfg)
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    os.makedirs(out_dir, exist_ok=True)
    resolved_mlflow_dir = os.path.abspath(
        mlflow_dir if mlflow_dir is not None else os.path.join(out_dir, "mlruns")
    )
    os.makedirs(resolved_mlflow_dir, exist_ok=True)
    seed_everything(seed)
    device = default_device()
    print("Device:", device)
    print(f"Resuming from checkpoint: {os.path.abspath(ckpt_path)}")

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    required_keys = {"model", "cfg", "train_mean", "train_std"}
    missing_keys = sorted(required_keys.difference(ckpt))
    if missing_keys:
        raise KeyError(f"Checkpoint is missing required keys: {missing_keys}")
    if ckpt.get("checkpoint_kind") == "best":
        raise ValueError(
            "PIDM continuation requires cfgConditional.py's final "
            "conditional.pt checkpoint, not best.pt, because best.pt may "
            "come from an epoch before the end of pure-diffusion training."
        )

    train_mean = float(ckpt["train_mean"])
    train_std = float(ckpt["train_std"])
    if not math.isfinite(train_std) or train_std <= 0:
        raise ValueError(f"Checkpoint train_std must be positive, got {train_std}")

    legacy_cfg = ckpt["cfg"]
    cfg = _cfgconditional_resume_config(
        legacy_cfg,
        additional_epochs=additional_epochs,
        dt_phys=dt_phys,
        reynolds_number=reynolds_number,
        viscosity=viscosity,
        forcing_wavenumber=forcing_wavenumber,
        auto_scale_physics=auto_scale_physics,
        physics_loss_target_ratio=physics_loss_target_ratio,
        physics_loss_target_warmup_ratio=physics_loss_target_warmup_ratio,
        physics_examples_per_batch=physics_examples_per_batch,
        physics_t_max=physics_t_max,
        use_checkpoint_config=use_checkpoint_config,
    )
    additional_epochs = cfg.epochs
    config_source = "saved checkpoint settings" if use_checkpoint_config else "DiffusionConfig defaults"
    print(f"Continuation config source: {config_source}")
    print(
        "Continuation training: "
        f"epochs={cfg.epochs}, batch_size={cfg.batch_size}, lr={cfg.lr}, "
        f"T={cfg.T}, beta_schedule={cfg.beta_schedule}"
    )
    print(
        "Continuation physics: "
        f"dt={cfg.dt_phys}, Re={cfg.reynolds_number}, nu={cfg.viscosity}, "
        f"forcing k={cfg.forcing_wavenumber}, "
        f"auto_scale={cfg.auto_scale_physics}, "
        f"target_ratio_max={cfg.physics_loss_target_ratio}, "
        f"target_warmup={cfg.physics_loss_target_warmup_ratio}, "
        f"PCGrad={'enabled' if cfg.use_pcgrad else 'disabled'}, "
        f"physics_examples/batch={cfg.physics_examples_per_batch}, "
        f"t_phys=[0,{cfg.physics_t_max})"
    )

    if isinstance(data, np.ndarray):
        data_t = torch.from_numpy(data)
    elif torch.is_tensor(data):
        data_t = data
    else:
        raise TypeError("data must be a numpy array or torch tensor")

    if data_t.ndim != 3 or data_t.shape[1:] != (64, 64):
        raise ValueError(f"Expected real physical vorticity with shape (N,64,64), got {data_t.shape}")
    if torch.is_complex(data_t):
        raise ValueError("Expected real physical-space vorticity, got complex data")
    N = data_t.shape[0]
    n_train = int(0.8 * N)
    train_full = data_t[:n_train]
    test_full = data_t[n_train:]

    train_ds = NavierStokesSparseDataset(train_full, mean=train_mean, std=train_std, sensor_stride=8)
    test_ds = NavierStokesSparseDataset(test_full, mean=train_mean, std=train_std, sensor_stride=8)
    if len(train_ds) < cfg.batch_size:
        raise ValueError(
            "Training split is too small for drop_last=True: "
            f"{len(train_ds)} windows for batch_size={cfg.batch_size}"
        )
    if len(test_ds) == 0:
        raise ValueError("Test split must contain at least five consecutive frames")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    data_loss_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = ConditionalDDPM(T=cfg.T, emb_dim=cfg.emb_dim, base_ch=cfg.base_ch)
    try:
        model.load_state_dict(ckpt["model"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "The checkpoint model is not architecture-compatible with "
            "ddpm_sparse_cfg/cfgConditional.py and the current ConditionalDDPM"
        ) from exc
    trainer = DDPMTrainer(model, cfg, device, data_mean=train_mean, data_std=train_std)

    if restore_optimizer and ckpt.get("optimizer") is not None:
        try:
            trainer.opt.load_state_dict(ckpt["optimizer"])
            # Optimizer state restoration also restores its old learning rate.
            # Reapply DiffusionConfig.lr so the centralized continuation
            # default (or a future explicit override) remains authoritative.
            for parameter_group in trainer.opt.param_groups:
                parameter_group["lr"] = cfg.lr
            print(
                "Loaded optimizer state from checkpoint and applied "
                f"continuation lr={cfg.lr}."
            )
        except (ValueError, RuntimeError) as exc:
            trainer.opt = torch.optim.AdamW(trainer.model.parameters(), lr=cfg.lr)
            print(f"Could not load optimizer state; using a fresh AdamW optimizer: {exc}")
    elif restore_optimizer:
        print("No optimizer state in checkpoint; optimizer reinitialized.")
    else:
        print("Optimizer restoration disabled; optimizer reinitialized.")

    if restore_optimizer and ckpt.get("scaler") is not None:
        try:
            trainer.scaler.load_state_dict(ckpt["scaler"])
            print("Loaded GradScaler state from checkpoint.")
        except Exception as e:
            print(f"Could not load GradScaler state: {e}")

    epoch_zero_data_loss = trainer.eval_data_loss(
        data_loss_loader,
        seed=cfg.data_loss_eval_seed,
        num_batches=cfg.data_loss_eval_batches,
    )
    expected_data_loss = ckpt.get("data_loss")
    if expected_data_loss is not None:
        expected_data_loss = float(expected_data_loss)
        handoff_abs_error = abs(epoch_zero_data_loss - expected_data_loss)
        print(
            "Data-loss handoff check | "
            f"checkpoint={expected_data_loss:.10g} | "
            f"PIDM recomputed={epoch_zero_data_loss:.10g} | "
            f"abs_error={handoff_abs_error:.3e}"
        )
        if not math.isclose(
            epoch_zero_data_loss,
            expected_data_loss,
            rel_tol=1e-5,
            abs_tol=1e-7,
        ):
            raise ValueError(
                "PIDM epoch-0 data_loss does not match the source checkpoint. "
                "Use the same data/order and the final cfgConditional "
                "conditional.pt checkpoint."
            )
    else:
        handoff_abs_error = None
        print(
            "Data-loss handoff check | checkpoint has no stored data_loss | "
            f"PIDM recomputed={epoch_zero_data_loss:.10g}"
        )

    mlflow_uri = f"file:{resolved_mlflow_dir}"
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("pidm_2dns")
    print(f"Checkpoint output directory: {os.path.abspath(out_dir)}")
    print(f"MLflow tracking directory:   {resolved_mlflow_dir}")

    if mlflow_run_id:
        if epoch_offset is not None:
            start_step = int(epoch_offset)
        else:
            start_step = mlflow_last_logged_step(mlflow_uri, mlflow_run_id, "train_loss")
            if start_step == 0:
                start_step = int(ckpt.get("last_epoch", 0))
        print(f"MLflow run {mlflow_run_id}: logging new epochs at step > {start_step} (next step = {start_step + 1})")
    else:
        start_step = int(ckpt.get("last_epoch", 0))
        print(
            "Starting new MLflow run; PIDM-local metric steps are 0 through "
            f"{additional_epochs} (source checkpoint global epoch={start_step})."
        )

    # A new PIDM run has its own local epoch axis. When appending to the CFG
    # run, retain the global epoch axis to avoid metric-step collisions.
    metric_start_step = start_step if mlflow_run_id else 0

    ckpt_best_path = os.path.join(out_dir, "best.pt")
    # Treat the physics-enabled continuation as a new selection phase. This
    # guarantees that out_dir/best.pt is created even when the legacy checkpoint
    # did not store a comparable best-test metric.
    best_test = float("inf")

    run_ctx = (
        mlflow.start_run(run_id=mlflow_run_id)
        if mlflow_run_id
        else mlflow.start_run(run_name="pidm_sparse_conditional_ddpm_resume")
    )

    with run_ctx:
        active_run_id = mlflow.active_run().info.run_id
        if not mlflow_run_id:
            mlflow.log_param("resumed_from_ckpt", os.path.abspath(ckpt_path))
            mlflow.log_param("seed", seed)
            mlflow.log_param("train_mean", train_mean)
            mlflow.log_param("train_std", train_std)
            mlflow.log_param("additional_epochs", additional_epochs)
            mlflow.log_param("source_global_epoch", start_step)
            mlflow.log_param("data_loss_eval_seed", cfg.data_loss_eval_seed)
            mlflow.log_param(
                "data_loss_eval_batches", cfg.data_loss_eval_batches
            )
            mlflow.log_param(
                "physics_examples_per_batch", cfg.physics_examples_per_batch
            )
            mlflow.log_param("physics_t_max", cfg.physics_t_max)
            mlflow.log_param(
                "physics_loss_target_ratio_max",
                cfg.physics_loss_target_ratio,
            )
            mlflow.log_param(
                "physics_loss_target_warmup_ratio",
                cfg.physics_loss_target_warmup_ratio,
            )
            mlflow.log_param("use_pcgrad", cfg.use_pcgrad)
            log_physics_mlflow_params(
                grid_size=64,
                dt_phys=cfg.dt_phys,
                reynolds_number=cfg.reynolds_number,
                viscosity=cfg.viscosity,
                forcing_wavenumber=cfg.forcing_wavenumber,
            )

        # Epoch 0 always reports PIDM's independent calculation. The stored
        # checkpoint value is only a reference for the handoff check above.
        data_loss = epoch_zero_data_loss
        mlflow.log_metric(
            "data_loss", float(data_loss), step=metric_start_step
        )
        mlflow.log_metric(
            "train_loss_data", float(data_loss), step=metric_start_step
        )
        mlflow.log_metric("pidm_epoch", 0.0, step=metric_start_step)
        mlflow.log_metric(
            "data_loss_recomputed",
            float(epoch_zero_data_loss),
            step=metric_start_step,
        )
        if expected_data_loss is not None:
            mlflow.log_metric(
                "data_loss_checkpoint",
                expected_data_loss,
                step=metric_start_step,
            )
            mlflow.log_metric(
                "data_loss_handoff_abs_error",
                handoff_abs_error,
                step=metric_start_step,
            )
        print(
            f"PIDM epoch 0 | global_epoch={start_step} | "
            f"data_loss={data_loss:.6f}"
        )

        for i in range(1, additional_epochs + 1):
            global_step = start_step + i
            metric_step = metric_start_step + i
            t0 = time.time()
            (
                train_loss,
                train_loss_data,
                train_loss_physics,
                train_loss_physics_weighted,
                train_loss_physics_scale,
                train_loss_spatial_nonsmoothness,
                train_loss_time_acceleration,
                train_grad_data_norm,
                train_grad_physics_norm,
                train_grad_cosine,
                train_pcgrad_projection_fraction,
            ) = trainer.train_one_epoch(train_loader, i)
            data_loss, timestep_mse = trainer.eval_data_loss_with_timestep_mse(
                data_loss_loader,
                seed=cfg.data_loss_eval_seed,
                num_batches=cfg.data_loss_eval_batches,
            )

            payload = {
                "model": trainer.model.state_dict(),
                "cfg": cfg.__dict__,
                "train_mean": train_mean,
                "train_std": train_std,
                "last_epoch": global_step,
                "pidm_epoch": i,
                "optimizer": trainer.opt.state_dict(),
                "scaler": trainer.scaler.state_dict() if hasattr(trainer.scaler, "state_dict") else None,
                "best_test_recon_mse": best_test,
                "mlflow_run_id": active_run_id,
                "resumed_from_ckpt": os.path.abspath(ckpt_path),
                "data_loss": data_loss,
            }
            _save_epoch_checkpoint(payload, out_dir)
            torch.save(payload, os.path.join(out_dir, "conditional.pt"))

            test_mse = trainer.eval_recon_mse(test_loader, num_batches=2)
            dt = time.time() - t0

            mlflow.log_metric("train_loss", float(train_loss), step=metric_step)
            mlflow.log_metric("optimization_data_loss", float(train_loss_data), step=metric_step)
            mlflow.log_metric("train_loss_data", float(data_loss), step=metric_step)
            mlflow.log_metric("data_loss", float(data_loss), step=metric_step)
            mlflow.log_metrics(timestep_mse, step=metric_step)
            mlflow.log_metric("train_loss_physics", float(train_loss_physics), step=metric_step)
            mlflow.log_metric("train_loss_physics_weighted", float(train_loss_physics_weighted), step=metric_step)
            mlflow.log_metric("train_loss_physics_scale", float(train_loss_physics_scale), step=metric_step)
            mlflow.log_metric(
                "physics_loss_target_ratio",
                trainer.get_physics_target_ratio(
                    epoch=i,
                    total_epochs=cfg.epochs,
                    max_target_ratio=cfg.physics_loss_target_ratio,
                    warmup_ratio=cfg.physics_loss_target_warmup_ratio,
                ),
                step=metric_step,
            )
            mlflow.log_metric("train_loss_spatial_nonsmoothness", float(train_loss_spatial_nonsmoothness), step=metric_step)
            mlflow.log_metric("train_loss_time_acceleration", float(train_loss_time_acceleration), step=metric_step)
            mlflow.log_metric("train_grad_data_norm", float(train_grad_data_norm), step=metric_step)
            mlflow.log_metric("train_grad_physics_norm", float(train_grad_physics_norm), step=metric_step)
            mlflow.log_metric("train_grad_cosine", float(train_grad_cosine), step=metric_step)
            mlflow.log_metric(
                "train_pcgrad_projection_fraction",
                float(train_pcgrad_projection_fraction),
                step=metric_step,
            )
            mlflow.log_metric("test_recon_mse", float(test_mse), step=metric_step)
            mlflow.log_metric("pidm_epoch", float(i), step=metric_step)

            print(
                f"Epoch (resume {i}/{additional_epochs}) global_epoch={global_step} "
                f"mlflow_step={metric_step} | "
                f"train_loss={train_loss:.6f} (stochastic_data={train_loss_data:.6f}, phys={train_loss_physics:.6f}, "
                f"weighted_phys={train_loss_physics_weighted:.6f}, "
                f"phys_scale={train_loss_physics_scale:.2e}, "
                f"space={train_loss_spatial_nonsmoothness:.6f}, "
                f"time_accel={train_loss_time_acceleration:.6f}, "
                f"grad_data={train_grad_data_norm:.3e}, "
                f"grad_phys={train_grad_physics_norm:.3e}, "
                f"grad_cos={train_grad_cosine:+.4f}, "
                f"pcgrad_frac={train_pcgrad_projection_fraction:.3f}) | "
                f"data_loss={data_loss:.6f} | "
                f"test_recon_mse~={test_mse:.6f} | {dt:.1f}s"
            )

            if math.isnan(test_mse):
                test_mse = float("inf")

            if i == 1 or test_mse < best_test:
                best_test = test_mse
                payload["best_test_recon_mse"] = best_test
                torch.save(payload, ckpt_best_path)
                mlflow.log_artifact(os.path.join(out_dir, "conditional.pt"), artifact_path="checkpoints")
                mlflow.log_artifact(ckpt_best_path, artifact_path="checkpoints")
                print(f"  ✓ NEW BEST: {os.path.abspath(ckpt_best_path)}")

    torch.save(
        {
            "model": trainer.model.state_dict(),
            "cfg": cfg.__dict__,
            "train_mean": train_mean,
            "train_std": train_std,
            "last_epoch": start_step + additional_epochs,
            "pidm_epoch": additional_epochs,
            "optimizer": trainer.opt.state_dict(),
            "scaler": trainer.scaler.state_dict() if hasattr(trainer.scaler, "state_dict") else None,
            "best_test_recon_mse": best_test,
            "mlflow_run_id": active_run_id,
            "resumed_from_ckpt": os.path.abspath(ckpt_path),
            "data_loss": data_loss,
        },
        os.path.join(out_dir, "conditional.pt"),
    )

    return ckpt_best_path, (train_mean, train_std), cfg


# -------------------------
# Example usage:
# After importing your data into variable `data` with shape (100000,64,64)
# -------------------------
# ckpt_path, (mean, std), cfg = run_training(data)


# -------------------------
# Loading + sampling example (reconstruct full field from 64x64 y on test)
# -------------------------
@torch.no_grad()
def load_and_sample(
    ckpt_path: str,
    data,
    num_samples: int = 8,
    guidance_scale: float = 1.0,
    sensor_stride: int = 8,
):
    device = default_device()

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_dict = ckpt["cfg"]
    T = cfg_dict["T"]

    cfg = _diffusion_config_from_ckpt(cfg_dict)
    model = ConditionalDDPM(
        T=T,
        emb_dim=cfg.emb_dim,
        base_ch=cfg.base_ch,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    trainer = DDPMTrainer(
        model, cfg, device,
        data_mean=float(ckpt["train_mean"]),
        data_std=float(ckpt["train_std"]),
    )

    if isinstance(data, np.ndarray):
        data_t = torch.from_numpy(data)
    else:
        data_t = data

    N = data_t.shape[0]
    n_train = int(0.8 * N)
    test_full = data_t[n_train:].float()

    mean = ckpt["train_mean"]
    std = ckpt["train_std"]

    # pick center indices k with neighbors available in test split
    max_k = test_full.shape[0] - 2
    k_idx = torch.randint(1, max_k + 1, (num_samples,))
    x0 = test_full[k_idx]                        # (B,64,64)
    x0n = (x0 - mean) / (std + 1e-8)          # normalized

    mask = torch.zeros_like(x0n)
    mask[:, ::sensor_stride, ::sensor_stride] = 1.0   # 8x8 lattice if stride=8

    y_sparse = x0n * mask
    cond = torch.stack([y_sparse, mask], dim=1)       # (B,2,64,64)

    xhat = trainer.sample_cfg(cond=cond.to(device),
                              guidance_scale=guidance_scale,
                              shape=(num_samples, 1, 64, 64))

    xhat = xhat.squeeze(1) * (std + 1e-8) + mean

    # optional: return sparse observation on original scale for plotting
    y_sparse_denorm = y_sparse * (std + 1e-8) + mean * mask

    return x0.cpu(), xhat.cpu(), y_sparse_denorm.cpu(), mask.cpu()


# Example:
# x_true, x_pred, y_sparse = load_and_sample("./ddpm_sparse_cfg/best.pt", data, num_samples=4, guidance_scale=4.0)
# print(x_true.shape, x_pred.shape, y_sparse.shape)
