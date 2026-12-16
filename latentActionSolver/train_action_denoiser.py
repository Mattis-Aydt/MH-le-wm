#!/usr/bin/env python3
"""train_action_denoiser.py — train the action-chunk latent denoiser.

Input:  a latent cache from extract_action_latents.py (real encoder outputs).
Output: checkpoints/action_denoiser/<run>/{last.pt, config.yaml} + W&B.

Objective: ε-prediction, continuous sigma (EDM-style):
    eps ~ N(0, I);  z_t = z + sigma * eps
    loss = || eps_hat(z_t, sigma) - eps ||^2
The clean latent is recovered by subtraction: x0_hat = z_t - sigma * eps_hat.

Validation metrics (the ones that matter, per 2026-10-21 design):
  - eps-MSE per sigma on held-out latents
  - NN-distance: denoise val latents noised at each val sigma, then distance
    of x0_hat to the nearest cache latent = on-manifold proxy. Should collapse
    toward meta.nn_dist_mean of the cache.

Run (from repo root):
  python latentActionSolver/train_action_denoiser.py data.latents=/path/to/<run>_g1.pt

Everything tunable is in config/denoiser/denoiser.yaml.
"""

import copy
import math
import os
import time

import hydra
import torch
from omegaconf import OmegaConf

from action_denoiser import ActionLatentDenoiser, resolve_path


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def load_cache(path, cfg):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    z = ck["z"].float()
    meta = ck["meta"]
    g = torch.Generator().manual_seed(cfg.data.seed)
    perm = torch.randperm(z.size(0), generator=g)
    n_val = min(cfg.data.val_max,
                max(1, int(z.size(0) * cfg.data.val_fraction)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    ref_idx = train_idx[torch.randperm(train_idx.size(0), generator=g)
                        [: cfg.data.nn_ref_size]]
    return {
        "train": z[train_idx],
        "val": z[val_idx],
        "nn_ref": z[ref_idx],          # NN reference subset (on GPU at val)
        "meta": meta,
    }


# --------------------------------------------------------------------------- #
# noise sampling + loss
# --------------------------------------------------------------------------- #

def sample_sigma(bs, cfg, device):
    n = cfg.noise
    if n.sampling == "lognormal":
        sigma = torch.exp(
            torch.randn(bs, device=device) * n.lognormal_std + n.lognormal_mean
        )
    elif n.sampling == "uniform_log":
        lo, hi = math.log(cfg.model.sigma_min), math.log(cfg.model.sigma_max)
        sigma = torch.exp(torch.rand(bs, device=device) * (hi - lo) + lo)
    else:
        raise ValueError(f"unknown noise.sampling: {n.sampling}")
    return sigma.clamp(cfg.model.sigma_min, cfg.model.sigma_max)


def loss_fn(model, z, sigma):
    eps = torch.randn_like(z)
    z_t = z + sigma.unsqueeze(1) * eps
    eps_hat = model(z_t, sigma)
    return torch.nn.functional.mse_loss(eps_hat, eps)


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #

@torch.no_grad()
def validate(model, data, cfg, device):
    model.eval()
    out = {}
    val = data["val"][: cfg.val.n_val_batch].to(device)
    ref = data["nn_ref"].to(device)
    for s in cfg.val.sigmas:
        sigma = torch.full((val.size(0),), float(s), device=device)
        eps = torch.randn_like(val)
        z_t = val + sigma.unsqueeze(1) * eps
        eps_hat = model(z_t, sigma)
        mse = torch.nn.functional.mse_loss(eps_hat, eps).item()
        x0 = z_t - sigma.unsqueeze(1) * eps_hat
        # NN distance to cache (chunked cdist to bound memory)
        nn = torch.cat([
            torch.cdist(x0[i:i + 256], ref).min(dim=1).values
            for i in range(0, x0.size(0), 256)
        ])
        out[f"val/eps_mse@s{s}"] = mse
        out[f"val/nn_dist@s{s}"] = nn.mean().item()
    model.train()
    return out


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #

@hydra.main(version_base=None, config_path="./config/denoiser",
            config_name="denoiser")
def main(cfg):
    print("FULL CONFIG:\n" + OmegaConf.to_yaml(cfg), flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.data.seed)

    data = load_cache(str(resolve_path(cfg.data.latents)), cfg)
    meta = data["meta"]
    print(f"cache: {cfg.data.latents}\n  meta: {meta}", flush=True)

    # resolve data-dependent defaults
    # NOTE units: sigma_data must be the PER-DIMENSION std of the data
    # (EDM convention), not the vector norm. meta.norm_mean is ||z||, so
    # divide by sqrt(D). (c_in = 1/sqrt(sigma^2 + sigma_data^2) would crush
    # inputs to ~0 if sigma_data were the vector norm.)
    if cfg.model.sigma_data is None:
        OmegaConf.update(
            cfg, "model.sigma_data",
            float(meta["norm_mean"]) / math.sqrt(int(meta["latent_dim"])),
            force_add=True)
    if cfg.model.sigma_max is None:
        OmegaConf.update(cfg, "model.sigma_max",
                         80.0 * cfg.model.sigma_data, force_add=True)
    nn_ref = meta.get("nn_dist_mean_subsample", meta.get("nn_dist_mean"))
    print(f"sigma_data={cfg.model.sigma_data:.4f} (per-dim) "
          f"sigma_max={cfg.model.sigma_max:.2f} "
          f"(norm_mean={float(meta.get('norm_mean')):.3f} "
          f"nn_dist={float(nn_ref) if nn_ref is not None else float('nan'):.4f})",
          flush=True)

    model = ActionLatentDenoiser(**cfg.model).to(device)
    model.train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay, betas=list(cfg.optim.betas),
    )
    warmup, total = cfg.optim.warmup_steps, cfg.optim.steps
    lr_lambda = lambda step: min(  # noqa: E731
        (step + 1) / max(warmup, 1),
        0.5 * (1 + math.cos(math.pi * min(step / max(total, 1), 1.0))),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # logging setup
    run_name = cfg.logging.run_name or (
        os.path.splitext(os.path.basename(cfg.data.latents))[0]
        + "_" + time.strftime("%m%d_%H%M")
    )
    run_dir = os.path.join(str(resolve_path(cfg.logging.out_dir)), run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg))
    logger = None
    if cfg.logging.wandb:
        import wandb
        logger = wandb.init(project=cfg.logging.project,
                            entity=cfg.logging.entity,
                            name=run_name, config=OmegaConf.to_container(cfg))

    train_z = data["train"].to(device)
    g = torch.Generator(device=device).manual_seed(cfg.data.seed + 1)

    def save(name):
        torch.save({"model_config": ema.config_dict(),
                    "state_dict": ema.state_dict(),
                    "meta": meta,
                    "cfg": OmegaConf.to_container(cfg)},
                   os.path.join(run_dir, name))

    t0 = time.time()
    for step in range(total):
        idx = torch.randint(0, train_z.size(0), (cfg.optim.batch_size,),
                            device=device, generator=g)
        z = train_z[idx]
        sigma = sample_sigma(z.size(0), cfg, device)
        loss = loss_fn(model, z, sigma)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
        opt.step()
        sched.step()

        with torch.no_grad():
            d = cfg.optim.ema_decay
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        if step % cfg.logging.log_every == 0:
            msg = {"train/loss": loss.item(),
                   "train/lr": sched.get_last_lr()[0],
                   "train/sigma_mean": sigma.mean().item(),
                   "train/step": step}
            if logger:
                logger.log(msg, step=step)
            print(f"step {step} loss {loss.item():.5f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

        if (step + 1) % cfg.val.every == 0 or step + 1 == total:
            metrics = validate(ema, data, cfg, device)
            if logger:
                logger.log(metrics, step=step)
            print(f"[val @ {step+1}] " + " ".join(
                f"{k.split('/')[-1]}={v:.4f}" for k, v in metrics.items()),
                flush=True)
            save("last.pt")
        if (step + 1) % cfg.logging.ckpt_every == 0:
            save(f"step{step+1}.pt")

    save("last.pt")
    print(f"done -> {run_dir}/last.pt", flush=True)
    if logger:
        logger.finish()


if __name__ == "__main__":
    main()
