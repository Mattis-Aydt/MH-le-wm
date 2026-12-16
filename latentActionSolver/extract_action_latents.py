#!/usr/bin/env python3
"""extract_action_latents.py — build a cache of REAL action-chunk latents.

Reads ONLY the action column of the training lance (no pixels are read,
decoded, or touched): per episode, raw actions -> bundled frameskip blocks
-> StandardScaler -> model._encode_chunks -> chunk latents EXACTLY as the
predictor consumes them (post-LayerNorm; post-horizon-embed for legacy
models; time-free models encode duration inside the latent). These latents
define the manifold the action denoiser (action_denoiser.py) is trained on.

One cache per (checkpoint, gaps) — encoders differ between models, caches are
NOT transferable. Chunks never cross episode boundaries; within an episode
they are non-overlapping (phases are covered across episodes).

All settings live in config/extract.yaml. Plain run (from repo root):
  CUDA_VISIBLE_DEVICES=0 python latentActionSolver/extract_action_latents.py
Occasional overrides on the CLI:
  ... ckpt=/other/ckpt.pt gaps=[1,5]

Outputs a single .pt (torch.save) with:
  z        float32 (N, D)          chunk latents (the diffusion targets)
  actions  float32 (N, L_max, adim) normalized bundled action chunks, padded
  lengths  int64   (N,)            true chunk length in bundled blocks
  meta     dict                    provenance + stats (norms, subsampled NN)

Notes:
  - actions are stored so inference can NN-decode a denoised latent back to
    an EXECUTABLE action chunk (cdist -> argmin -> actions[idx]).
  - frameskip must match the checkpoint's training config.
"""

import os
import sys
import time
from pathlib import Path

# allow `python latentActionSolver/extract_action_latents.py` from repo root:
# the checkpoint's saved hydra config targets `jepa.JEPA` etc., which live at
# the repo root — script dir (not cwd) goes first on sys.path by default.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from action_denoiser import resolve_path


# --------------------------------------------------------------------------- #
# model + action-column access
# --------------------------------------------------------------------------- #

def load_model(ckpt, device, steps_per_chunk=1):
    import stable_worldmodel as swm

    model = swm.wm.utils.load_pretrained(
        ckpt, extra_args={"steps_per_chunk": steps_per_chunk}
    )
    model.steps_per_chunk = steps_per_chunk
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model


def episode_boundaries(lance_path):
    """(starts, ends) per episode from the episode_idx column alone."""
    import lance

    table = lance.dataset(lance_path).to_table(columns=["episode_idx"])
    idx = table["episode_idx"].to_numpy()
    b = np.where(np.diff(idx) != 0)[0] + 1
    return (np.concatenate([[0], b]), np.concatenate([b, [len(idx)]]))


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #

@hydra.main(version_base=None, config_path="./config", config_name="extract")
def main(cfg):
    print("FULL CONFIG:\n" + OmegaConf.to_yaml(cfg), flush=True)
    import lance
    from sklearn import preprocessing

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(str(resolve_path(cfg.ckpt)), device,)

    lance_path = resolve_path(cfg.data) if cfg.data else Path(
        os.environ.get("LOCAL_DATASET_DIR", ".")) / "pusht_expert_train.lance"
    lance_path = str(lance_path)
    ds = lance.dataset(lance_path)
    starts, ends = episode_boundaries(lance_path)
    print(f"{len(starts)} episodes in {lance_path}", flush=True)

    # ---- scaler: identical semantics to train/eval (StandardScaler over
    # bundled frameskip*2 actions, fit on the whole action column) ----
    raw_all = np.stack(ds.to_table(columns=["action"])["action"].to_numpy())
    n = len(raw_all) // cfg.frameskip
    bundled_all = raw_all[: n * cfg.frameskip].reshape(n, cfg.frameskip * 2)
    scaler = preprocessing.StandardScaler().fit(bundled_all)
    del raw_all, bundled_all

    gaps = sorted(set(cfg.gaps))
    max_gap = max(gaps)
    fs = cfg.frameskip

    zs, acts, lens = [], [], []
    n_chunks = 0
    t0 = time.time()

    with torch.no_grad():
        for ep, (s0, s1) in enumerate(zip(starts, ends)):
            table = ds.scanner(offset=int(s0), limit=int(s1 - s0),
                               columns=["action"]).to_table()
            raw = np.stack(table["action"].to_numpy())      # (T_raw, 2)
            nb = len(raw) // fs                              # full blocks only
            if nb < min(gaps):
                continue
            a = scaler.transform(
                raw[: nb * fs].reshape(nb, fs * 2)
            ).astype(np.float32)                             # (nb, 10)
            a_t = torch.from_numpy(a).unsqueeze(0).to(device)

            for g in gaps:
                C = nb // g
                if C == 0:
                    continue
                z = model._encode_chunks(a_t[:, : C * g], g)  # (1, C, D)
                chunks = a_t[0, : C * g].reshape(C, g, -1).cpu()
                if g < max_gap:
                    pad = torch.zeros(C, max_gap - g, chunks.size(-1))
                    chunks = torch.cat([chunks, pad], dim=1)
                zs.append(z[0].float().cpu())
                acts.append(chunks)
                lens.append(torch.full((C,), g, dtype=torch.long))
                n_chunks += C

            if (ep + 1) % cfg.log_every == 0:
                dt = time.time() - t0
                print(f"[ep {ep+1}/{len(starts)}] chunks={n_chunks} "
                      f"({dt:.0f}s)", flush=True)
            if cfg.max_chunks and n_chunks >= cfg.max_chunks:
                break

    z = torch.cat(zs)
    actions = torch.cat(acts)
    lengths = torch.cat(lens)

    # ---- stats: latent norms (exact) + NN distance on a small subsample
    # (calibration anchor only; calibrate_denoiser.py measures this properly)
    norms = z.norm(dim=-1)
    sub = z[torch.randperm(z.size(0))[: min(4096, z.size(0))]]
    nn_dist = torch.cdist(sub, sub).fill_diagonal_(float("inf")) \
        .min(dim=1).values

    meta = {
        "ckpt": str(resolve_path(cfg.ckpt)),
        "gaps": gaps,
        "frameskip": cfg.frameskip,
        "n_episodes_used": int(ep + 1),
        "n_chunks": int(z.size(0)),
        "latent_dim": int(z.size(1)),
        "time_free": bool(getattr(model, "time_free", False)),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "nn_dist_mean_subsample": float(nn_dist.mean()),
        "nn_dist_p90_subsample": float(nn_dist.quantile(0.9)),
        "per_gap_counts": {int(g): int((lengths == g).sum()) for g in gaps},
    }

    out = str(resolve_path(cfg.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"z": z, "actions": actions, "lengths": lengths, "meta": meta},
               out)
    print("saved", out)
    for k, v in meta.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
