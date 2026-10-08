#!/usr/bin/env python3
"""Open-loop latent rollout fidelity evaluation.

Purpose
-------
Assess rollout *quality* (as opposed to task success) of a LeWM/JEPA world
model: take a start state and expert actions from the dataset, roll the
model forward in latent space, and compare each predicted latent against the
encoding of the TRUE future frame at that time. The final-step comparison is
exactly the planning cost (`JEPA.criterion`) of the expert plan w.r.t. the
latent goal — so this measures how much the model's own rollout degrades the
signal the planner relies on, without any env interaction.

This answers: "is a long rollout with a small prediction horizon p better
than a short rollout with a large p?" — e.g. (p=1, R=30) vs (p=5, R=6),
both reaching 30 blocks ahead.

Parallelism: all eval instances are rolled out in ONE batched call to
`model.rollout` (B = num_eval instances, S = 1 sample), mirroring how
eval.py runs all envs in parallel through the solver.

Geometry (same units as eval.py / myCEMSolver.py)
-------------------------------------------------
- Actions are bundled into blocks of `action_block` raw env steps
  (frameskip), each block a flattened (action_block * act_dim) vector,
  normalized with the dataset StandardScaler — exactly what the solver sees.
- p  = prediction_horizon / steps_per_chunk g: blocks per predict() call.
- R  = rollout horizon ("planning horizon"): total expert blocks replayed.
- Requires R % p == 0. The model produces K = R/p predicted latents, at
  s0 + p, s0 + 2p, ..., s0 + R blocks (s0 = start step).
- history: number of context frames given to the model (spaced 1 block
  apart, ending at s0). history=1 reproduces eval-time conditioning (the
  env pool only ever provides the current frame).

Outputs
-------
<out_dir>/rollout_fidelity.csv           — per (model, p, R, step) aggregate metrics
<out_dir>/rollout_fidelity_per_episode.npz — per-instance error arrays
<out_dir>/curves_<model>.png             — latent error vs env-steps-ahead, one curve per (p, R)
<out_dir>/final_vs_horizon_<model>.png   — final-step error vs total horizon, grouped by p

Example
-------
python eval_rollout_fidelity.py \
    --policies models/c1-1/checkpoints/weights_epoch_50.pt \
               models/c5-5/checkpoints/weights_epoch_50.pt \
               models/c1-5/checkpoints/weights_epoch_50.pt \
    --pred-horizons 1 5 \
    --rollout-horizons 5 10 15 20 25 30 \
    --num-eval 100 --action-block 5
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stable_pretraining as spt
import torch
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm


# --------------------------------------------------------------------------
# data helpers (mirrors eval.py)
# --------------------------------------------------------------------------

def img_transform(img_size):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def get_dataset(dataset_name, cache_dir=None, keys_to_cache=("action", "proprio", "state")):
    dataset_path = Path(cache_dir or swm.data.utils.get_cache_dir())
    return swm.data.HDF5Dataset(
        dataset_name, keys_to_cache=list(keys_to_cache), cache_dir=dataset_path
    )


def fit_action_scaler(dataset):
    """StandardScaler on raw (unbundled) actions, NaN rows dropped (eval.py)."""
    col = dataset.get_col_data("action")
    col = col[~np.isnan(col).any(axis=1)]
    scaler = preprocessing.StandardScaler()
    scaler.fit(col)
    return scaler


def sample_starts(dataset, num_eval, hist_blocks, max_rollout_blocks, action_block, seed):
    """Sample (episode, start_step) pairs valid for the LARGEST rollout, so the
    exact same start points are reused across every (model, p, R) combo.

    Mirrors eval.py: start must leave room for the full rollout ahead, and
    (additionally) for `hist_blocks` of context behind.
    """
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    ep_indices = np.unique(episode_idx)

    margin_ahead = max_rollout_blocks * action_block
    margin_behind = hist_blocks * action_block

    ep_len = {ep: np.max(step_idx[episode_idx == ep]) + 1 for ep in ep_indices}
    max_start = np.array([ep_len[ep] - margin_ahead - 1 for ep in episode_idx])
    valid = (step_idx <= max_start) & (step_idx >= margin_behind)
    valid_indices = np.nonzero(valid)[0]
    print(f"{valid.sum()} valid starting points found.")
    assert len(valid_indices) >= num_eval, "not enough valid starting points"

    g = np.random.default_rng(seed)
    chosen = np.sort(valid_indices[g.choice(len(valid_indices) - 1, size=num_eval, replace=False)])
    return episode_idx[chosen].astype(int), step_idx[chosen].astype(int)


# --------------------------------------------------------------------------
# batch construction
# --------------------------------------------------------------------------

def build_batch(dataset, scaler, transform, episodes, starts, p, R, action_block, history):
    """Build one batched rollout call for all instances.

    Returns
    -------
    info : dict with "pixels" (B, 1, H, C, h, w) transformed history frames.
    action_seq : (B, 1, T, action_block*act_dim) normalized bundled actions,
        T = (history - 1) + R  (history actions first, then R future blocks).
    true_pixels : (B, K, C, h, w) transformed TRUE frames at s0 + k*p blocks,
        k = 1..K, K = R // p.
    """
    assert R % p == 0, f"rollout horizon {R} not divisible by p={p}"
    K = R // p
    B = len(episodes)
    back = (history - 1) * action_block
    span = back + R * action_block  # raw steps from first context frame to goal

    # one sequential slice per instance: [s0 - back, s0 + R*ab]
    chunks = dataset.load_chunk(
        np.asarray(episodes), np.asarray(starts) - back, np.asarray(starts) + R * action_block + 1
    )

    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_col = dataset.get_col_data(col_name)
    step_col = dataset.get_col_data("step_idx")
    act_col = dataset.get_col_data("action")
    # global row lookup for raw actions
    row_of = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(ep_col, step_col))}

    hist_frames, true_frames, act_blocks = [], [], []
    for i in range(B):
        ep, s0 = int(episodes[i]), int(starts[i])
        px = chunks[i]["pixels"]  # (span+1, C, H, W)
        if px.shape[-1] in (1, 3) and px.shape[1] not in (1, 3):
            px = px.permute(0, 3, 1, 2)  # HWC -> CHW, just in case

        hist_frames.append(torch.stack([transform(px[j * action_block]) for j in range(history)]))
        true_frames.append(
            torch.stack([transform(px[back + k * p * action_block]) for k in range(1, K + 1)])
        )

        # raw actions [s0 - back, s0 + R*ab) -> normalize -> bundle
        raw = np.stack(
            [act_col[row_of[(ep, s0 - back + t)]] for t in range(span)]
        )
        assert not np.isnan(raw).any(), f"NaN action in ep {ep} around step {s0}"
        normed = scaler.transform(raw)
        act_blocks.append(
            torch.from_numpy(normed.reshape(span // action_block, -1)).float()
        )

    info = {"pixels": torch.stack(hist_frames).unsqueeze(1)}          # (B,1,H,C,h,w)
    action_seq = torch.stack(act_blocks).unsqueeze(1)                 # (B,1,T,D)
    true_pixels = torch.stack(true_frames)                            # (B,K,C,h,w)
    return info, action_seq, true_pixels


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

@torch.inference_mode()
def eval_combo(model, dataset, scaler, transform, episodes, starts,
               p, R, action_block, history, history_size, batch_size, device):
    """One (model, p, R) combo over all instances. Returns per-instance arrays."""
    K = R // p
    mse_all, cos_all, persist_all = [], [], []

    for lo in range(0, len(episodes), batch_size):
        hi = min(lo + batch_size, len(episodes))
        info, action_seq, true_px = build_batch(
            dataset, scaler, transform,
            episodes[lo:hi], starts[lo:hi], p, R, action_block, history,
        )
        info = {k: v.to(device) for k, v in info.items()}
        action_seq = action_seq.to(device)
        true_px = true_px.to(device)

        # encode the true future frames (same path as goal encoding)
        true_enc = model.encode({"pixels": true_px})["emb"]      # (B,K,D)

        # open-loop rollout with expert actions
        out = model.rollout(info, action_seq, history_size=history_size, steps_per_chunk=p)
        pred = out["predicted_emb"][:, 0]                        # (B, M+K, D)

        M = pred.size(1) - K
        assert M >= 1, "rollout returned fewer latents than expected"
        pred = pred[:, M:]                                       # (B,K,D) preds at s0+p..s0+R

        mse = ((pred - true_enc) ** 2).sum(-1)                   # (B,K) — matches criterion
        cos = torch.nn.functional.cosine_similarity(pred, true_enc, dim=-1)

        # persistence baseline: "prediction = stay at start latent"
        start_enc = model.encode({"pixels": info["pixels"][:, 0, -1:]})["emb"]  # (B,1,D)
        persist = ((start_enc - true_enc) ** 2).sum(-1)          # (B,K)

        mse_all.append(mse.cpu().numpy())
        cos_all.append(cos.cpu().numpy())
        persist_all.append(persist.cpu().numpy())

    return np.concatenate(mse_all), np.concatenate(cos_all), np.concatenate(persist_all)


def load_model(policy, p, device):
    model = swm.wm.utils.load_pretrained(policy, extra_args={"steps_per_chunk": p})
    model.steps_per_chunk = p
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", nargs="+", required=True,
                    help="checkpoint .pt paths (or names resolvable by load_pretrained)")
    ap.add_argument("--pred-horizons", nargs="+", type=int, required=True,
                    help="prediction horizons p (blocks per predict call)")
    ap.add_argument("--rollout-horizons", nargs="+", type=int, required=True,
                    help="rollout horizons R in blocks; each must be divisible by each p used")
    ap.add_argument("--num-eval", type=int, default=100)
    ap.add_argument("--action-block", type=int, default=5, help="frameskip / bundle size")
    ap.add_argument("--history", type=int, default=1,
                    help="context frames given to the model (1 = eval-time conditioning)")
    ap.add_argument("--history-size", type=int, default=3,
                    help="predictor window size used inside rollout")
    ap.add_argument("--dataset-name", default="pusht_expert_train")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=100,
                    help="eval instances per batched rollout call")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: <STABLEWM_HOME>/results_rollout_fidelity")
    args = ap.parse_args()

    if args.out_dir is None:
        args.out_dir = Path(swm.data.utils.get_cache_dir()) / "results_rollout_fidelity"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dataset = get_dataset(args.dataset_name, args.cache_dir)
    scaler = fit_action_scaler(dataset)
    transform = img_transform(args.img_size)

    # same start points for every combo (valid for the largest rollout)
    max_R = max(args.rollout_horizons)
    episodes, starts = sample_starts(
        dataset, args.num_eval, args.history - 1, max_R, args.action_block, args.seed
    )

    rows = []          # aggregate CSV rows
    per_episode = {}   # npz arrays

    for policy in args.policies:
        model_name = Path(policy).parent.parent.name if Path(policy).suffix == ".pt" else str(policy)
        model = None
        for p in args.pred_horizons:
            if model is not None:
                del model
            model = load_model(policy, p, device)
            for R in args.rollout_horizons:
                if R % p != 0:
                    print(f"skip p={p}, R={R}: not divisible")
                    continue
                t0 = time.time()
                mse, cos, persist = eval_combo(
                    model, dataset, scaler, transform, episodes, starts,
                    p, R, args.action_block, args.history, args.history_size,
                    args.batch_size, device,
                )
                K = R // p
                key = f"{model_name}__p{p}__R{R}"
                per_episode[f"{key}__mse"] = mse
                per_episode[f"{key}__cos"] = cos
                per_episode[f"{key}__persist"] = persist
                for k in range(K):
                    ratio = mse[:, k] / np.maximum(persist[:, k], 1e-12)
                    rows.append(dict(
                        model=model_name, ckpt=str(policy), p=p, R=R, step=k + 1,
                        blocks_ahead=(k + 1) * p, env_steps_ahead=(k + 1) * p * args.action_block,
                        mse_mean=mse[:, k].mean(), mse_median=np.median(mse[:, k]),
                        mse_std=mse[:, k].std(),
                        cos_mean=cos[:, k].mean(),
                        persist_mean=persist[:, k].mean(),
                        rel_mse_mean=ratio.mean(),   # <1 beats persistence baseline
                        n=len(mse),
                    ))
                print(f"[{model_name}] p={p} R={R}: final mse={mse[:, -1].mean():.4f} "
                      f"(persistence {persist[:, -1].mean():.4f}, "
                      f"ratio {mse[:, -1].mean() / max(persist[:, -1].mean(), 1e-12):.3f}) "
                      f"| {time.time() - t0:.1f}s")
        del model
        torch.cuda.empty_cache() if device == "cuda" else None

    # ---- save ----
    import csv
    csv_path = args.out_dir / "rollout_fidelity.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(args.out_dir / "rollout_fidelity_per_episode.npz", **per_episode)
    print(f"\nsaved {csv_path}")

    # ---- plots ----
    models = sorted({r["model"] for r in rows})
    for m in models:
        mrows = [r for r in rows if r["model"] == m]

        fig, ax = plt.subplots(figsize=(8, 5))
        for (p, R), grp in _groupby(mrows, ("p", "R")).items():
            grp = sorted(grp, key=lambda r: r["step"])
            ax.plot([r["env_steps_ahead"] for r in grp], [r["mse_mean"] for r in grp],
                    marker="o", ms=3, label=f"p={p}, R={R}")
        ax.set_xlabel("env steps ahead")
        ax.set_ylabel("latent MSE (sum over dim)")
        ax.set_title(f"{m} — open-loop rollout fidelity")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.savefig(args.out_dir / f"curves_{m}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for p, grp in _groupby(mrows, ("p",)).items():
            finals = sorted((r for r in grp if r["step"] == r["R"] // r["p"]),
                            key=lambda r: r["R"])
            ax.plot([r["R"] * args.action_block for r in finals],
                    [r["mse_mean"] for r in finals], marker="o", label=f"p={p}")
        ax.set_xlabel("total rollout horizon (env steps)")
        ax.set_ylabel("final-step latent MSE")
        ax.set_title(f"{m} — error at the goal latent vs horizon")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.savefig(args.out_dir / f"final_vs_horizon_{m}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"saved plots for {m}")


def _groupby(rows, keys):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


if __name__ == "__main__":
    main()
