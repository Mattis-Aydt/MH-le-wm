#!/usr/bin/env python3
"""calibrate_denoiser.py — offline calibration of the inference-time sigma rule.

Stage 1 of the alpha-calibration protocol (2026-10-21): measure how well the
trained denoiser recovers REAL latents from synthetic perturbations of KNOWN
magnitude, across a sigma grid. No world model needed. The output answers:
"if the optimizer displaced a latent by delta, which sigma should denoise()
be told?" — i.e. the empirical sigma*(delta) curve and its slope alpha.

Protocol per (delta, sigma) cell:
  1. Sample n held-out latents z0 from the cache's val slice (same split as
     training — val_fraction/split_seed must match denoiser.yaml).
  2. Perturb with a unit Gaussian direction u: z = z0 + delta * u.
  3. x0_hat = denoiser.denoise(z, sigma).
  4. Metrics: recovery error ||x0_hat - z0||  (primary criterion),
     NN-distance of x0_hat to the cache      (on-manifold proxy),
     gap-agreement of the NN chunk           (duration preservation).

Outputs: calibration.csv (one row per cell) + alpha.txt (best sigma per
delta + least-squares slope through origin: sigma* = alpha * delta).

All settings live in config/calibrate.yaml. Plain run (from repo root):
  CUDA_VISIBLE_DEVICES=0 python latentActionSolver/calibrate_denoiser.py

Stage 2 (structured WM-gradient perturbations) is NOT here — it needs the
solver's update rule and belongs with the inference work.
"""

import csv
import os

import hydra
import torch
from omegaconf import OmegaConf

from action_denoiser import ActionLatentDenoiser, resolve_path


@hydra.main(version_base=None, config_path="./config", config_name="calibrate")
@torch.no_grad()
def main(cfg):
    print("FULL CONFIG:\n" + OmegaConf.to_yaml(cfg), flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)

    denoiser = ActionLatentDenoiser.from_checkpoint(
        str(resolve_path(cfg.denoiser)), device)

    ck = torch.load(str(resolve_path(cfg.latents)), map_location="cpu",
                    weights_only=False)
    z, lengths, meta = ck["z"].float(), ck["lengths"], ck["meta"]
    assert denoiser.latent_dim == int(meta["latent_dim"]), (
        f"denoiser latent_dim={denoiser.latent_dim} != cache "
        f"latent_dim={meta['latent_dim']} — denoiser and cache come from "
        f"different world models; cache/denoiser/calibrate must always be "
        f"the same-checkpoint triple")
    print(f"cache: {cfg.latents}\n  meta: {meta}", flush=True)

    # reproduce the train/val split so calibration uses held-out latents
    g = torch.Generator().manual_seed(cfg.split_seed)  # == data.seed at training
    perm = torch.randperm(z.size(0), generator=g)
    n_val = min(8192, max(1, int(z.size(0) * cfg.val_fraction)))
    val_z = z[perm[:n_val]]
    val_len = lengths[perm[:n_val]]
    train_idx = perm[n_val:]
    ref_idx = train_idx[torch.randperm(train_idx.size(0), generator=g)
                        [: cfg.nn_ref_size]]
    ref = z[ref_idx].to(device)

    n = min(cfg.n_latents, val_z.size(0))
    base = val_z[:n].to(device)
    base_len = val_len[:n].to(device)

    rows = []
    for delta in cfg.deltas:
        for trial in range(cfg.n_directions):
            u = torch.randn_like(base)
            u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            z_pert = base + delta * u
            for sigma in cfg.sigmas:
                x0 = denoiser.denoise(z_pert, sigma)
                rec = (x0 - base).norm(dim=-1).mean().item()
                # NN distance + gap agreement (chunked cdist to bound memory)
                nn_ds, nn_gap_ok = [], []
                for i in range(0, x0.size(0), 256):
                    d, idx = torch.cdist(x0[i:i + 256], ref).min(dim=1)
                    nn_ds.append(d)
                    nn_gap_ok.append(
                        (lengths[ref_idx[idx.cpu()]].to(device)
                         == base_len[i:i + 256]).float()
                    )
                rows.append({
                    "delta": delta, "sigma": sigma, "trial": trial,
                    "recovery_err": rec,
                    "nn_dist": torch.cat(nn_ds).mean().item(),
                    "gap_agreement": torch.cat(nn_gap_ok).mean().item(),
                })
        best = min((r for r in rows if r["delta"] == delta),
                   key=lambda r: r["recovery_err"])
        print(f"delta={delta:<6} best sigma={best['sigma']:<7} "
              f"rec={best['recovery_err']:.4f} nn={best['nn_dist']:.4f} "
              f"gap={best['gap_agreement']:.3f}", flush=True)

    # best sigma per delta + alpha fit (least squares through origin)
    best_sigma = {}
    for delta in cfg.deltas:
        cells = {}
        for r in rows:
            if r["delta"] == delta:
                cells.setdefault(r["sigma"], []).append(r["recovery_err"])
        best_sigma[delta] = min(cells, key=lambda s: sum(cells[s]) / len(cells[s]))

    num = sum(d * best_sigma[d] for d in cfg.deltas)
    den = sum(d * d for d in cfg.deltas)
    alpha = num / max(den, 1e-12)

    print("\n=== sigma*(delta) ===")
    for d in cfg.deltas:
        print(f"  delta={d:<8} sigma*={best_sigma[d]}")
    nn_ref = meta.get("nn_dist_mean_subsample", meta.get("nn_dist_mean"))
    nn_txt = f"{float(nn_ref):.4f}" if nn_ref is not None else "n/a"
    print(f"\nfitted alpha (sigma* = alpha * delta): {alpha:.3f}")
    print(f"cache reference: nn_dist_mean={nn_txt} "
          f"norm_mean={float(meta.get('norm_mean')):.3f}")

    out_dir = str(resolve_path(cfg.out))
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "calibration.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "alpha.txt"), "w") as f:
        f.write(f"alpha {alpha:.6f}\n")
        for d in cfg.deltas:
            f.write(f"delta {d} best_sigma {best_sigma[d]}\n")
    print(f"\nwrote {csv_path} and alpha.txt", flush=True)


if __name__ == "__main__":
    main()
