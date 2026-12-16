#!/usr/bin/env python3
"""action_denoiser.py — ε-prediction denoiser for action-chunk latents.

Purpose: project an arbitrary point in chunk-latent space (e.g. produced by
gradient descent through the world model) back onto the manifold of REAL
action-chunk latents produced by ActionChunkEncoder. Trained post-hoc on a
frozen checkpoint's encoder outputs (see extract_action_latents.py). The
world model itself stays pure JEPA — no reconstruction anywhere; this module
is an inference-time prior.

Design (decided 2026-10-21):
  - ε-prediction (standard diffusion): predict the noise, recover the clean
    latent by subtraction:  x0_hat = z_t - sigma * eps_hat.
  - Continuous noise level sigma (EDM-style), NOT discrete timesteps. At
    inference the solver picks sigma to match the magnitude of the SGD
    displacement it just made ("treat the gradient step as noise").
  - UNCONDITIONAL: no length/gap/duration conditioning. Duration lives inside
    the latent for time-free models, and an off-manifold latent has no
    trustworthy side-channel to condition on anyway. The denoiser's only job
    is "nearest real latent" projection.
  - All hyperparameters come from the hydra config (config/denoiser/).

Inference API (what the solver loop will use tomorrow):
    denoiser.denoise(z, sigma)   -> x0_hat   # one posterior-mean projection
    denoiser.sample(shape, ...)  -> z0       # full ancestral/Euler sampling

Both work under torch.no_grad() or with grads flowing into z (the solver
needs ∂cost/∂z through the WORLD MODEL, not through the denoiser — but we do
not block gradients here; that choice is the caller's).
"""

import math
import os
from pathlib import Path

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# path resolution — relative paths anchor at the stable-wm workdir
# --------------------------------------------------------------------------- #

def workdir():
    """Base directory for relative paths: $STABLEWM_HOME, else
    swm.data.utils.get_cache_dir(), else cwd."""
    base = os.environ.get("STABLEWM_HOME")
    if base:
        return Path(base)
    try:
        import stable_worldmodel as swm
        return Path(swm.data.utils.get_cache_dir())
    except Exception:
        return Path.cwd()


def resolve_path(p):
    """Absolute paths pass through; relative paths anchor at workdir()."""
    p = Path(p)
    return p if p.is_absolute() else workdir() / p


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #

def sinusoidal_embedding(x, dim):
    """x: (B,) -> (B, dim) sinusoidal embedding of x (used on log-sigma)."""
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=x.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(half - 1, 1))
    )
    args = x.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


class ResBlock(nn.Module):
    """Pre-norm MLP residual block: x + Linear(SiLU(LN(x)))."""

    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(torch.nn.functional.silu(self.norm(x)))
        h = self.drop(torch.nn.functional.silu(h))
        return x + self.fc2(h)


# --------------------------------------------------------------------------- #
# denoiser
# --------------------------------------------------------------------------- #

class ActionLatentDenoiser(nn.Module):
    """MLP ε-predictor over 192-d (configurable) action-chunk latents.

    Input:  noised latent z_t and noise level sigma (>0).
    Output: predicted noise eps_hat, same shape as z_t.

    Optional EDM-style input preconditioning (precondition=True): the network
    sees c_in(sigma) * z_t with c_in = 1/sqrt(sigma^2 + sigma_data^2), keeping
    the input scale ~constant across the sigma ladder. eps is still predicted
    in the ORIGINAL units (we divide c_in back out of the identity path is
    not needed for ε-prediction — the net output is used directly).
    """

    def __init__(
        self,
        latent_dim=192,
        hidden_dim=1024,
        depth=3,
        t_emb_dim=128,
        dropout=0.0,
        sigma_min=0.002,
        sigma_max=None,        # None -> set from data by the trainer
        sigma_data=1.0,        # latent scale reference for preconditioning
        precondition=True,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.sigma_min = float(sigma_min)
        self.sigma_max = None if sigma_max is None else float(sigma_max)
        self.sigma_data = float(sigma_data)
        self.precondition = bool(precondition)

        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.t_proj = nn.Sequential(
            nn.Linear(t_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [ResBlock(hidden_dim, dropout=dropout) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.t_emb_dim = t_emb_dim

    # ----- internal ----- #

    def _c_in(self, sigma):
        if not self.precondition:
            return torch.ones_like(sigma)
        return 1.0 / torch.sqrt(sigma**2 + self.sigma_data**2)

    def forward(self, z_t, sigma):
        """z_t: (B, D) noised latent; sigma: (B,) or scalar > 0.
        Returns predicted noise eps_hat: (B, D)."""
        if isinstance(sigma, (int, float)):
            sigma = torch.full(
                (z_t.size(0),), float(sigma), device=z_t.device, dtype=z_t.dtype
            )
        if sigma.dim() == 0:
            sigma = sigma.expand(z_t.size(0))
        sigma = sigma.to(z_t.dtype).clamp(min=1e-8)
        c_in = self._c_in(sigma).unsqueeze(1)              # (B,1)
        h = self.in_proj(c_in * z_t)
        t_emb = sinusoidal_embedding(torch.log(sigma), self.t_emb_dim)
        h = h + self.t_proj(t_emb.to(h.dtype))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(torch.nn.functional.silu(self.out_norm(h)))

    # ----- inference API ----- #

    def denoise(self, z_t, sigma):
        """One posterior-mean projection: x0_hat = z_t - sigma * eps_hat."""
        eps_hat = self.forward(z_t, sigma)
        if isinstance(sigma, (int, float)):
            sigma = torch.full(
                (z_t.size(0),), float(sigma), device=z_t.device, dtype=z_t.dtype
            )
        if sigma.dim() == 0:
            sigma = sigma.expand(z_t.size(0))
        return z_t - sigma.to(z_t.dtype).unsqueeze(1) * eps_hat

    @torch.no_grad()
    def sample(self, shape, steps=32, device="cuda", sigma_max=None,
               sigma_min=None, generator=None):
        """Euler ancestral sampling from N(0, sigma_max^2 I) down to sigma_min,
        final posterior-mean step at sigma_min. Returns (shape) latents."""
        smax = float(sigma_max or self.sigma_max or self.sigma_data * 80.0)
        smin = float(sigma_min or self.sigma_min)
        z = torch.randn(shape, device=device, generator=generator) * smax
        # geometric sigma ladder
        sigmas = torch.exp(
            torch.linspace(math.log(smax), math.log(smin), steps, device=device)
        )
        for i, s in enumerate(sigmas):
            x0 = self.denoise(z, s)
            if i < len(sigmas) - 1:
                s_next = sigmas[i + 1]
                # renoise to the next level (stochastic sampler, gamma=1)
                z = x0 + torch.randn_like(z) * s_next
            else:
                z = x0
        return z

    # ----- checkpointing ----- #

    def config_dict(self):
        return {
            "latent_dim": self.latent_dim,
            "t_emb_dim": self.t_emb_dim,
            "sigma_min": self.sigma_min,
            "sigma_max": self.sigma_max,
            "sigma_data": self.sigma_data,
            "precondition": self.precondition,
            # hidden_dim/depth recovered from module shapes on load
            "hidden_dim": self.in_proj.out_features,
            "depth": len(self.blocks),
        }

    @classmethod
    def from_checkpoint(cls, path, device="cpu", **overrides):
        """Load from a trainer checkpoint. Accepts either the full format
        ({'model_config', 'state_dict', ...}) or a bare state_dict — in the
        latter case architecture is inferred from tensor shapes (t_emb_dim
        and non-shape params via overrides/defaults)."""
        ckpt = torch.load(path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model_config" in ckpt:
            cfg = dict(ckpt["model_config"])
            state = ckpt["state_dict"]
        else:
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) \
                else ckpt
            # normalize keys: find the prefix under which the model's own
            # key names live (handles 'ema.', 'module.', 'model.', etc.)
            def strip_prefix(sd, prefix):
                return {k[len(prefix):]: v for k, v in sd.items()
                        if k.startswith(prefix)}
            candidates = [""] + sorted({
                k.split("in_proj.weight")[0] for k in state
                if k.endswith("in_proj.weight")
            })
            state_n = None
            for pre in candidates:
                s = strip_prefix(state, pre) if pre else dict(state)
                if "in_proj.weight" in s and "out_proj.weight" in s:
                    state_n = s
                    break
            if state_n is None:
                raise KeyError(
                    "could not locate denoiser weights; top-level keys: "
                    + ", ".join(list(state.keys())[:8])
                )
            state = state_n
            n_blocks = len({k.split(".")[1] for k in state
                            if k.startswith("blocks.")})
            cfg = {
                "latent_dim": state["in_proj.weight"].shape[1],
                "hidden_dim": state["in_proj.weight"].shape[0],
                "depth": n_blocks,
                "t_emb_dim": state["t_proj.0.weight"].shape[1],
            }
        cfg.update(overrides)
        model = cls(**cfg).to(device)
        model.load_state_dict(state)
        model.eval()
        return model
