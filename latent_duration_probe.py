#!/usr/bin/env python3
"""latent_duration_probe.py — diagnostic: does SGD into action-chunk LATENTS
preserve meaningful duration information?

Question (2026-10-18): the time-free model's duration head reads chunk length
(in bundled action blocks) from a chunk latent near-perfectly for ENCODED
expert chunks (duration CE ~0 in training). Does a latent obtained by direct
gradient optimization in chunk-latent space (never touching the 10-d actions)
still carry an expert-like duration — or does unconstrained latent GD drift
off-manifold and produce garbage durations?

Protocol per sample:
  1. Sample a gap-1 expert window: context unit-chunks + L unit-chunks
     (L = expert duration, in bundled action blocks).
  2. Encode all observations; target = latent of the window-END observation
     (window-endpoint targeting, per user decision 2026-10-18).
  3. Optimize n_chunks free chunk latents (noise init) with Adam to minimize
     || predicted final latent - target latent ||^2 (criterion-style sum over
     D), model frozen, grads flow into the latents only. Context chunks (expert,
     encoded) may precede the free latents so the predictor sees its usual
     context; free latents themselves are pure noise at init.
  4. Read duration_logits() of the optimized latents -> per-chunk predicted
     duration (argmax over classes 1..max_horizon; class 0 is untrained and
     recorded separately as a garbage indicator). Total predicted duration =
     sum over chunks; compare against expert total L.
  5. Baselines: duration readout + rollout cost of the EXPERT-encoded chunks
     of the same window (should be ~perfect duration per training logs).

Outputs (into --out): samples.csv, summary.txt, duration_bars.png,
confusion.png, cost_vs_err.png, err_hist.png.

Run (cluster, from repo root):
  python latent_duration_probe.py \
      --ckpt /DATA/aydt/stable-wm/models/202610XX_fxc1to5fs5-timefree/checkpoints/weights_epoch_XX.pt \
      --n-samples 200 --window-lengths 1,2,3,4,5 --n-chunks 1

Local plumbing test (no lance / stable_worldmodel / checkpoint needed):
  python latent_duration_probe.py --self-test

NOTES / LIMITS:
  - Per-chunk duration comparison is exact only when L % n_chunks == 0; the
    TOTAL-duration comparison is always valid (expert total = L).
  - n_chunks > L is rejected (zero-length groups are not encodable).
  - Cost is in latent-MSE-sum units of jepa.criterion; compare only within
    one model/checkpoint.
  - Duration head classes: index == length in bundled blocks, class 0 unused
    at training time (see module.ActionChunkEncoder).

NOISE MODE (--mode noise, added 2026-10-18): manifold robustness radius.
No optimization — takes the KNOWN-GOOD expert chunk latents z* and reads
duration + rollout cost of z = z* + sigma*eps over a sigma ladder
(--sigmas, absolute latent units; --n-directions draws per sigma).
Outputs noise_samples.csv + noise_summary.txt + 3 PNGs
(duration exact% vs sigma, |err|/entropy vs sigma, cost vs sigma).
The printed ||z*|| norm and mean pairwise latent distance calibrate sigma.
Run:
  python latent_duration_probe.py --mode noise --ckpt <ckpt> \
      --n-samples 100 --window-lengths 1,2,3,4,5 --n-directions 4
"""

import argparse
import csv
import math
import os
import sys

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def group_sizes(L, n):
    """Split L unit chunks into n contiguous groups, sizes as equal as possible."""
    assert 1 <= n <= L, f"n_chunks={n} must be in [1, L={L}]"
    base, rem = divmod(L, n)
    return [base + (1 if i < rem else 0) for i in range(n)]


def spearman(x, y):
    """Spearman rank correlation without scipy."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def _rank(v):
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v))
        ranks[order] = np.arange(len(v), dtype=np.float64)
        # average ties
        sv = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            if j > i:
                ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
            i = j + 1
        return ranks

    rx, ry = _rank(x), _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


# --------------------------------------------------------------------------- #
# model / data loading (real path — imports kept lazy for --self-test)
# --------------------------------------------------------------------------- #

def load_model(ckpt, device):
    import stable_worldmodel as swm

    model = swm.wm.utils.load_pretrained(ckpt, extra_args={"steps_per_chunk": 1})
    model.steps_per_chunk = 1
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    assert getattr(model, "time_free", False), (
        "model is not time-free (predictor.use_time_embeddings is not False) — "
        "this probe is meant for the time-free chunk-duration model"
    )
    assert getattr(model.action_chunk_encoder, "duration_head", None) is not None, (
        "model has no duration head — train with use_duration_head: true"
    )
    return model


def build_samples(args):
    """Yield decoded gap-1 windows from the lance dataset via the project's
    VariableHorizonDataset (gap 1 => unit chunks, we group them ourselves)."""
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms

    from dataset import VariableHorizonDataset

    max_l = max(args.window_lengths)
    num_steps = args.context + max_l + 1  # obs = chunks + 1

    lance_path = args.data
    if lance_path is None:
        lance_path = os.path.join(os.environ.get("LOCAL_DATASET_DIR", "."),
                                  "pusht_expert_train.lance")

    ds = VariableHorizonDataset(
        lance_path,
        num_steps=num_steps,
        fixed_gaps=[1],
        buffer_size=256,
        frameskip=args.frameskip,
    )

    # action normalizer: StandardScaler over bundled actions, as in train/eval
    scaler = preprocessing.StandardScaler()
    scaler.fit(ds.get_col_data("action"))

    img_tf = transforms.Compose([
        transforms.Resize(size=args.img_size),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    samples = []
    it = iter(ds)
    rng = np.random.default_rng(args.seed)
    while len(samples) < args.n_samples:
        s = next(it)
        # balanced assignment over requested window lengths
        L = args.window_lengths[len(samples) % len(args.window_lengths)]
        if args.n_chunks > L:
            raise ValueError(
                f"n_chunks={args.n_chunks} > L={L}: zero-length groups are not "
                f"encodable; drop short window lengths or lower n_chunks"
            )
        T_need = args.context + L + 1
        pixels = torch.stack([img_tf(p) for p in s["pixels"][:T_need]])
        actions = scaler.transform(
            s["action"][: args.context + L].numpy()
        ).astype(np.float32)
        samples.append({
            "L": L,
            "pixels": pixels,                       # (T, C, H, W) preprocessed
            "actions": torch.from_numpy(actions),   # (context+L, 10) normalized
            "sample_id": len(samples),
            "seed_note": int(rng.integers(0, 2**31)),  # traceability only
        })
    return samples


# --------------------------------------------------------------------------- #
# core rollout with FREE chunk latents (mirrors jepa.latent_rollout's window
# logic, but consumes latents directly — no action encoding in the loop)
# --------------------------------------------------------------------------- #

def rollout_free(model, obs_emb, chunk_latents, n_predict, history_size=3):
    """obs_emb: (B, M, D) initial obs latents (context + start).
    chunk_latents: (B, M-1+n_predict, D) — latent j leaves obs j.
    Returns the growing latent sequence (B, M+n_predict, D)."""
    emb = obs_emb
    for _ in range(n_predict):
        k = min(history_size, emb.size(1))
        x = emb[:, -k:]
        c = chunk_latents[:, emb.size(1) - k: emb.size(1)]
        pred = model.predict(x, c, time_ids=None)[:, -1:]
        emb = torch.cat([emb, pred], dim=1)
    return emb


def encode_unit_chunks(model, actions):
    """actions: (B, T, adim) bundled normalized blocks -> latents (B, T, D),
    each a length-1 chunk."""
    B, T, _ = actions.shape
    emb = model.action_embedder(actions.reshape(B * T, 1, -1))
    lengths = torch.ones(B * T, dtype=torch.long, device=actions.device)
    lat = model.action_chunk_encoder(emb, lengths=lengths)
    return lat.view(B, T, -1)


def encode_group(model, actions, start, size):
    """Encode actions[:, start:start+size] as ONE chunk -> (B, 1, D)."""
    B = actions.size(0)
    grp = actions[:, start:start + size]
    emb = model.action_embedder(grp)
    lengths = torch.full((B,), size, dtype=torch.long, device=actions.device)
    return model.action_chunk_encoder(emb, lengths=lengths)


def duration_readout(model, latents):
    """latents: (B, T, D) -> dict of masked argmax (classes 1..max), raw argmax,
    full masked probs, entropy. Class index == length in bundled blocks."""
    logits = model.action_chunk_encoder.duration_logits(latents)  # (B,T,C)
    max_h = logits.size(-1) - 1
    masked = logits.clone()
    masked[..., 0] = float("-inf")  # class 0 untrained
    probs = torch.softmax(masked, dim=-1)
    pred = probs.argmax(dim=-1)                      # (B,T) in 1..max_h
    raw = logits.argmax(dim=-1)                      # may be 0 -> garbage flag
    ent = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(-1)
    return {
        "pred": pred, "raw": raw, "probs": probs, "entropy": ent,
        "max_h": max_h,
    }


def criterion_cost(pred_final, target):
    """pred_final: (B, D); target: (B, D) -> (B,) sum over D (jepa.criterion style)."""
    return ((pred_final - target) ** 2).sum(dim=-1)


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #

@torch.no_grad()
def _encode_obs(model, pixels):
    return model.encode({"pixels": pixels})["emb"]


def prep_batch(model, batch, sizes, args, device):
    """Shared batch preparation: encode obs, context + expert chunk latents,
    expert rollout cost and duration readout. Returns a dict of tensors."""
    L = sum(sizes)
    B = len(batch)
    pixels = torch.stack([s["pixels"] for s in batch]).to(device)
    actions = torch.stack([s["actions"] for s in batch]).to(device)

    emb_all = _encode_obs(model, pixels)              # (B, T_obs, D)
    obs_emb = emb_all[:, : args.context + 1]          # context + start
    target = emb_all[:, args.context + L]             # window END

    # context latents: expert unit chunks before the window
    if args.context > 0:
        ctx_lat = encode_unit_chunks(model, actions[:, : args.context])
    else:
        ctx_lat = actions.new_zeros(B, 0, emb_all.size(-1))

    # expert window latents: group unit chunks into n chunks
    exp_chunks = []
    off = args.context
    for sz in sizes:
        exp_chunks.append(encode_group(model, actions, off, sz))
        off += sz
    exp_lat = torch.cat(exp_chunks, dim=1)            # (B, n, D)

    with torch.no_grad():
        full_exp = torch.cat([ctx_lat, exp_lat], dim=1)
        emb_exp = rollout_free(model, obs_emb, full_exp,
                               args.n_chunks, args.history_size)
        cost_exp = criterion_cost(emb_exp[:, -1], target)
        read_exp = duration_readout(model, exp_lat)

    return {
        "obs_emb": obs_emb, "target": target, "ctx_lat": ctx_lat,
        "exp_lat": exp_lat, "cost_exp": cost_exp, "read_exp": read_exp,
        "sizes": sizes, "L": L, "B": B,
    }


def run_probe(model, samples, args, device):
    history_size = args.history_size
    rows = []

    # group samples by L so pixel tensors stack
    by_L = {}
    for s in samples:
        by_L.setdefault(s["L"], []).append(s)

    for L in sorted(by_L):
        group = by_L[L]
        sizes = group_sizes(L, args.n_chunks)
        for i0 in range(0, len(group), args.batch_size):
            batch = group[i0:i0 + args.batch_size]
            B = len(batch)
            pb = prep_batch(model, batch, sizes, args, device)
            obs_emb, target = pb["obs_emb"], pb["target"]
            ctx_lat, exp_lat = pb["ctx_lat"], pb["exp_lat"]
            cost_exp, read_exp = pb["cost_exp"], pb["read_exp"]

            # ---- SGD into free chunk latents (noise init) ----
            D = obs_emb.size(-1)
            gen = torch.Generator(device="cpu").manual_seed(args.seed + i0 + L * 100003)
            z = (torch.randn(B, args.n_chunks, D, generator=gen)
                 * args.init_std).to(device).requires_grad_(True)
            opt = torch.optim.Adam([z], lr=args.lr)

            cost_init = None
            for step in range(args.steps):
                full_z = torch.cat([ctx_lat, z], dim=1)
                emb_z = rollout_free(model, obs_emb, full_z,
                                     args.n_chunks, history_size)
                cost = criterion_cost(emb_z[:, -1], target)
                if step == 0:
                    cost_init = cost.detach().clone()
                loss = cost.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

            with torch.no_grad():
                full_z = torch.cat([ctx_lat, z], dim=1)
                emb_z = rollout_free(model, obs_emb, full_z,
                                     args.n_chunks, history_size)
                cost_final = criterion_cost(emb_z[:, -1], target)
                read_z = duration_readout(model, z)

            for b in range(B):
                pred_chunks = read_z["pred"][b].tolist()
                rows.append({
                    "sample_id": batch[b]["sample_id"],
                    "L_expert": L,
                    "n_chunks": args.n_chunks,
                    "expert_group_sizes": ";".join(map(str, sizes)),
                    "pred_chunks": ";".join(map(str, pred_chunks)),
                    "pred_total": int(sum(pred_chunks)),
                    "raw_argmax_any_class0": int(bool((read_z["raw"][b] == 0).any())),
                    "entropy_mean": float(read_z["entropy"][b].mean()),
                    "expert_head_chunks": ";".join(
                        map(str, read_exp["pred"][b].tolist())),
                    "expert_head_total": int(read_exp["pred"][b].sum()),
                    "cost_init": float(cost_init[b]),
                    "cost_final": float(cost_final[b]),
                    "cost_expert": float(cost_exp[b]),
                })
            print(f"[L={L}] batch {i0 // args.batch_size}: "
                  f"cost {cost_init.mean():.3f} -> {cost_final.mean():.3f} "
                  f"(expert {cost_exp.mean():.3f}) | "
                  f"pred_total mean {np.mean([r['pred_total'] for r in rows[-B:]]):.2f} "
                  f"vs L={L}")

    return rows


# --------------------------------------------------------------------------- #
# noise mode: manifold robustness radius — perturb KNOWN-GOOD expert latents
# with growing sigma and watch the duration readout (and rollout cost) break
# --------------------------------------------------------------------------- #

def run_noise(model, samples, args, device):
    """For each expert chunk latent z*: readout + rollout cost of
    z = z* + sigma*eps over a sigma ladder, averaged over n_directions draws.
    Also logs latent-norm scale references so sigma is interpretable."""
    history_size = args.history_size
    sigmas = [float(x) for x in args.sigmas.split(",")]
    rows = []

    by_L = {}
    for s in samples:
        by_L.setdefault(s["L"], []).append(s)

    norms, dists = [], []  # scale calibration: ||z*|| and pairwise distances

    for L in sorted(by_L):
        group = by_L[L]
        sizes = group_sizes(L, args.n_chunks)
        for i0 in range(0, len(group), args.batch_size):
            batch = group[i0:i0 + args.batch_size]
            B = len(batch)
            pb = prep_batch(model, batch, sizes, args, device)
            obs_emb, target = pb["obs_emb"], pb["target"]
            ctx_lat, exp_lat = pb["ctx_lat"], pb["exp_lat"]
            cost_exp, read_exp = pb["cost_exp"], pb["read_exp"]

            norms.append(exp_lat.norm(dim=-1).cpu())          # (B, n)
            if B > 1:
                d = torch.pdist(exp_lat.reshape(B, -1).float()).cpu()
                dists.append(d)

            gen = torch.Generator(device="cpu").manual_seed(
                args.seed + i0 + L * 100003)

            for sigma in sigmas:
                for direction in range(args.n_directions):
                    eps = torch.randn(exp_lat.shape, generator=gen).to(device)
                    z = exp_lat + sigma * eps
                    with torch.no_grad():
                        full_z = torch.cat([ctx_lat, z], dim=1)
                        emb_z = rollout_free(model, obs_emb, full_z,
                                             args.n_chunks, history_size)
                        cost = criterion_cost(emb_z[:, -1], target)
                        read = duration_readout(model, z)
                    for b in range(B):
                        pred_chunks = read["pred"][b].tolist()
                        rows.append({
                            "sample_id": batch[b]["sample_id"],
                            "L_expert": L,
                            "n_chunks": args.n_chunks,
                            "sigma": sigma,
                            "direction": direction,
                            "expert_group_sizes": ";".join(map(str, sizes)),
                            "pred_chunks": ";".join(map(str, pred_chunks)),
                            "pred_total": int(sum(pred_chunks)),
                            "expert_head_total": int(read_exp["pred"][b].sum()),
                            "raw_argmax_any_class0": int(
                                bool((read["raw"][b] == 0).any())),
                            "entropy_mean": float(read["entropy"][b].mean()),
                            "cost": float(cost[b]),
                            "cost_expert": float(cost_exp[b]),
                        })
            print(f"[L={L}] batch {i0 // args.batch_size}: "
                  f"{len(sigmas)} sigmas x {args.n_directions} directions done "
                  f"(sigma=0 exact: "
                  f"{np.mean([r['pred_total'] == r['expert_head_total'] for r in rows if r['sigma'] == 0.0]) * 100:.0f}%)")

    norms = torch.cat(norms).flatten()
    stats = {
        "latent_norm_mean": float(norms.mean()),
        "latent_norm_std": float(norms.std()),
        "pairwise_dist_mean": float(torch.cat(dists).mean()) if dists else float("nan"),
    }
    print(f"latent scale: ||z*|| = {stats['latent_norm_mean']:.2f} "
          f"± {stats['latent_norm_std']:.2f}, "
          f"pairwise dist mean {stats['pairwise_dist_mean']:.2f}")
    return rows, stats


# --------------------------------------------------------------------------- #
# metrics + plots
# --------------------------------------------------------------------------- #

def summarize_and_plot(rows, args, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "samples.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    Ls = sorted({r["L_expert"] for r in rows})
    pred_total = np.array([r["pred_total"] for r in rows], dtype=float)
    exp_total = np.array([r["L_expert"] for r in rows], dtype=float)
    err = pred_total - exp_total
    abs_err = np.abs(err)
    cost_final = np.array([r["cost_final"] for r in rows])
    cost_expert = np.array([r["cost_expert"] for r in rows])
    expert_head_total = np.array([r["expert_head_total"] for r in rows], dtype=float)

    lines = []
    lines.append(f"n_samples={len(rows)}  n_chunks={args.n_chunks}  "
                 f"steps={args.steps}  lr={args.lr}  init_std={args.init_std}  "
                 f"context={args.context}")
    lines.append(f"pearson(pred_total, L)  = {pearson(pred_total, exp_total):.3f}")
    lines.append(f"spearman(pred_total, L) = {spearman(pred_total, exp_total):.3f}")
    lines.append(f"mean|err| total duration = {abs_err.mean():.3f} blocks  "
                 f"(exact match: {(abs_err == 0).mean() * 100:.1f}%)")
    lines.append(f"raw-argmax class-0 (untrained class won): "
                 f"{sum(r['raw_argmax_any_class0'] for r in rows)}/{len(rows)}")
    lines.append(f"expert-head total duration: mean|err| = "
                 f"{np.abs(expert_head_total - exp_total).mean():.3f} "
                 f"(sanity: should be ~0)")
    lines.append("")
    lines.append(f"{'L':>3} | {'pred_total mean±std':>20} | {'expert_head':>11} | "
                 f"{'|err| mean':>9} | {'exact%':>6} | {'cost_final':>10} | "
                 f"{'cost_expert':>11}")
    for L in Ls:
        m = exp_total == L
        lines.append(
            f"{L:>3} | {pred_total[m].mean():>9.2f} ± {pred_total[m].std():>7.2f} | "
            f"{expert_head_total[m].mean():>11.2f} | {abs_err[m].mean():>9.3f} | "
            f"{(abs_err[m] == 0).mean() * 100:>5.1f}% | {cost_final[m].mean():>10.3f} | "
            f"{cost_expert[m].mean():>11.3f}"
        )
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")

    # --- fig 1: predicted vs expert duration per true L (bar graph) ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(Ls))
    pm = [pred_total[exp_total == L].mean() for L in Ls]
    ps = [pred_total[exp_total == L].std() for L in Ls]
    em = [expert_head_total[exp_total == L].mean() for L in Ls]
    ax.bar(x - 0.2, pm, width=0.4, yerr=ps, capsize=4,
           label="optimized latent (SGD)")
    ax.bar(x + 0.2, em, width=0.4, label="expert-encoded latent (sanity)")
    ax.plot(x, Ls, "k--", marker="o", label="true L")
    ax.set_xticks(x, [str(L) for L in Ls])
    ax.set_xlabel("true window length L (blocks)")
    ax.set_ylabel("predicted total duration (blocks)")
    ax.set_title(f"Duration readout of SGD-optimized latents (n_chunks={args.n_chunks})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "duration_bars.png"), dpi=150)
    plt.close(fig)

    # --- fig 2: confusion matrix true L vs predicted total ---
    preds = pred_total.astype(int)
    all_vals = sorted(set(Ls) | set(preds.tolist()))
    idx = {v: i for i, v in enumerate(all_vals)}
    cm = np.zeros((len(all_vals), len(all_vals)), dtype=int)
    for t, p in zip(exp_total.astype(int), preds):
        cm[idx[t], idx[p]] += 1
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="viridis")
    for i in range(len(all_vals)):
        for j in range(len(all_vals)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="w", fontsize=8)
    ax.set_xticks(range(len(all_vals)), all_vals)
    ax.set_yticks(range(len(all_vals)), all_vals)
    ax.set_xlabel("predicted total duration")
    ax.set_ylabel("true L")
    ax.set_title("Confusion: true vs predicted total duration")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion.png"), dpi=150)
    plt.close(fig)

    # --- fig 3: cost vs duration error ---
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for L in Ls:
        m = exp_total == L
        ax.scatter(abs_err[m], cost_final[m], label=f"L={L}", alpha=0.7, s=25)
    ax.axhline(np.mean(cost_expert), color="k", ls="--",
               label="expert-latent cost (mean)")
    ax.set_xlabel("|duration error| (blocks)")
    ax.set_ylabel("final latent cost")
    ax.set_title("Does garbage duration come with bad planning cost?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cost_vs_err.png"), dpi=150)
    plt.close(fig)

    # --- fig 4: error distribution ---
    fig, ax = plt.subplots(figsize=(6, 4))
    vals, counts = np.unique(err.astype(int), return_counts=True)
    ax.bar(vals.astype(str), counts)
    ax.set_xlabel("predicted total − true L (blocks)")
    ax.set_ylabel("count")
    ax.set_title("Duration error distribution (optimized latents)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "err_hist.png"), dpi=150)
    plt.close(fig)

    print(f"\nWrote {csv_path} + summary.txt + 4 PNGs to {out_dir}")


def summarize_noise_and_plot(rows, stats, args, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "noise_samples.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sigmas = sorted({r["sigma"] for r in rows})
    Ls = sorted({r["L_expert"] for r in rows})
    sig_arr = np.array([r["sigma"] for r in rows])
    pred_total = np.array([r["pred_total"] for r in rows], dtype=float)
    # ground truth for duration error: the expert's own chunk lengths (L),
    # NOT the head readout at sigma=0 (which is exact but that's what we're testing)
    err = pred_total - np.array([r["L_expert"] for r in rows], dtype=float)
    abs_err = np.abs(err)
    exact = (abs_err == 0).astype(float)
    cost = np.array([r["cost"] for r in rows])
    entropy = np.array([r["entropy_mean"] for r in rows])

    lines = []
    lines.append(f"NOISE SWEEP  n_windows={len({r['sample_id'] for r in rows})}  "
                 f"n_chunks={args.n_chunks}  directions={args.n_directions}  "
                 f"context={args.context}")
    lines.append(f"latent scale reference: ||z*|| = {stats['latent_norm_mean']:.2f} "
                 f"± {stats['latent_norm_std']:.2f};  mean pairwise distance "
                 f"between chunk latents = {stats['pairwise_dist_mean']:.2f}")
    lines.append("(sigma is absolute; compare against these scales)")
    lines.append("")
    lines.append(f"{'sigma':>8} | {'exact%':>6} | {'mean|err|':>9} | "
                 f"{'med|err|':>8} | {'entropy':>7} | {'cost mean':>9} | "
                 f"{'cost med':>8}")
    for s in sigmas:
        m = sig_arr == s
        lines.append(
            f"{s:>8.3f} | {exact[m].mean() * 100:>5.1f}% | {abs_err[m].mean():>9.3f} | "
            f"{np.median(abs_err[m]):>8.1f} | {entropy[m].mean():>7.3f} | "
            f"{cost[m].mean():>9.3f} | {np.median(cost[m]):>8.3f}"
        )
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(out_dir, "noise_summary.txt"), "w") as f:
        f.write(summary + "\n")

    sig_x = np.array(sigmas)

    # --- fig N1: duration exact% vs sigma, overall + per L ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sig_x, [exact[sig_arr == s].mean() * 100 for s in sig_x],
            "k-o", lw=2, label="all")
    for L in Ls:
        lm = np.array([r["L_expert"] for r in rows]) == L
        ax.plot(sig_x,
                [exact[(sig_arr == s) & lm].mean() * 100 for s in sig_x],
                "--o", ms=4, alpha=0.6, label=f"L={L}")
    ax.set_xscale("symlog", linthresh=min(s for s in sig_x if s > 0))
    ax.set_xlabel("noise sigma (added to expert chunk latent)")
    ax.set_ylabel("duration exact match %")
    ax.set_title("Manifold robustness: when does the duration readout break?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "noise_duration_vs_sigma.png"), dpi=150)
    plt.close(fig)

    # --- fig N2: median |err| and entropy vs sigma ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sig_x, [np.median(abs_err[sig_arr == s]) for s in sig_x],
            "o-", label="median |duration err|")
    ax.plot(sig_x, [abs_err[sig_arr == s].mean() for s in sig_x],
            "s--", alpha=0.6, label="mean |duration err|")
    ax2 = ax.twinx()
    ax2.plot(sig_x, [entropy[sig_arr == s].mean() for s in sig_x],
             ":", color="gray", label="head entropy")
    ax2.set_ylabel("duration-head entropy", color="gray")
    ax.set_xscale("symlog", linthresh=min(s for s in sig_x if s > 0))
    ax.set_xlabel("noise sigma")
    ax.set_ylabel("|duration error| (blocks)")
    ax.set_title("Duration degradation vs perturbation size")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "noise_err_entropy_vs_sigma.png"), dpi=150)
    plt.close(fig)

    # --- fig N3: rollout cost vs sigma (does prediction quality track readout?) ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sig_x, [np.median(cost[sig_arr == s]) for s in sig_x],
            "o-", label="median rollout cost")
    ax.plot(sig_x, [cost[sig_arr == s].mean() for s in sig_x],
            "s--", alpha=0.6, label="mean rollout cost")
    ax.axhline(np.median(cost[sig_arr == sig_x[0]]), color="k", ls=":",
               label=f"sigma={sig_x[0]} reference")
    ax.set_xscale("symlog", linthresh=min(s for s in sig_x if s > 0))
    ax.set_xlabel("noise sigma")
    ax.set_ylabel("rollout cost to window-end latent")
    ax.set_title("Prediction quality vs perturbation size")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "noise_cost_vs_sigma.png"), dpi=150)
    plt.close(fig)

    print(f"\nWrote {csv_path} + noise_summary.txt + 3 PNGs to {out_dir}")


# --------------------------------------------------------------------------- #
# self-test: tiny fake model + synthetic windows, no lance/swm/checkpoint
# --------------------------------------------------------------------------- #

class _FakeChunkEncoder(torch.nn.Module):
    def __init__(self, D=32, max_horizon=8):
        super().__init__()
        self.max_horizon = max_horizon
        self.proj = torch.nn.Linear(D, D)
        self.norm = torch.nn.LayerNorm(D)
        self.duration_head = torch.nn.Sequential(
            torch.nn.LayerNorm(D), torch.nn.Linear(D, max_horizon + 1))

    def forward(self, act_emb, lengths=None):
        return self.norm(self.proj(act_emb.mean(dim=1, keepdim=True)))

    def duration_logits(self, chunk_latent):
        return self.duration_head(chunk_latent)


class _FakeModel(torch.nn.Module):
    """Same call surface as jepa.JEPA (time-free), random weights."""

    def __init__(self, D=32, img=32, adim=10):
        super().__init__()
        self.D = D
        self.time_free = True
        self.enc = torch.nn.Linear(img * img * 3, D)
        self.lin = torch.nn.Linear(D, D)
        self.act = torch.nn.Linear(D, D)
        self.action_embedder = torch.nn.Linear(adim, D)
        self.action_chunk_encoder = _FakeChunkEncoder(D)

    def encode(self, info):
        p = info["pixels"].float()
        B, T = p.shape[:2]
        flat = p.reshape(B * T, -1)
        info["emb"] = self.enc(flat).view(B, T, -1)
        return info

    def predict(self, emb, act_emb, time_ids=None):
        assert time_ids is None, "time-free model received time_ids"
        return self.lin(emb) + 0.1 * self.act(act_emb)


def build_fake_samples(args, device):
    rng = np.random.default_rng(args.seed)
    max_l = max(args.window_lengths)
    T = args.context + max_l + 1
    samples = []
    for i in range(args.n_samples):
        L = args.window_lengths[i % len(args.window_lengths)]
        pixels = torch.from_numpy(
            rng.random((T, 3, 32, 32), dtype=np.float32))
        actions = torch.from_numpy(
            rng.normal(0, 1, (args.context + L, 10)).astype(np.float32))
        samples.append({"L": L, "pixels": pixels, "actions": actions,
                        "sample_id": i, "seed_note": 0})
    return samples


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint path (or name resolvable by load_pretrained)")
    ap.add_argument("--data", default=None,
                    help="lance path (default: $LOCAL_DATASET_DIR/pusht_expert_train.lance)")
    ap.add_argument("--mode", choices=["optimize", "noise"], default="optimize",
                    help="optimize: SGD into free latents. noise: perturb "
                         "expert latents with growing sigma (manifold radius)")
    ap.add_argument("--sigmas", type=str,
                    default="0,0.01,0.03,0.1,0.3,1,3,10",
                    help="noise mode: comma-separated sigma ladder (absolute "
                         "latent units; cf. printed ||z*|| scale)")
    ap.add_argument("--n-directions", type=int, default=4,
                    help="noise mode: fresh noise draws per sigma per sample")
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--window-lengths", type=str, default="1,2,3,4,5",
                    help="comma-separated expert window lengths L in bundled blocks")
    ap.add_argument("--n-chunks", type=int, default=1,
                    help="free chunk latents per plan (adjustable; must be <= min L)")
    ap.add_argument("--context", type=int, default=2,
                    help="expert unit chunks before the window (0 = start-obs only)")
    ap.add_argument("--history-size", type=int, default=3)
    ap.add_argument("--steps", type=int, default=200, help="SGD steps per plan")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--init-std", type=float, default=1.0,
                    help="std of noise init for the free latents")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--frameskip", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/latent_duration_probe")
    ap.add_argument("--self-test", action="store_true",
                    help="tiny fake model + synthetic data; checks plumbing only")
    args = ap.parse_args()
    args.window_lengths = [int(x) for x in args.window_lengths.split(",")]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.self_test:
        args.img_size = 32
        model = _FakeModel().to(args.device).eval()
        model.requires_grad_(False)
        samples = build_fake_samples(args, args.device)
        out = args.out + "_selftest"
    else:
        assert args.ckpt, "--ckpt required (or use --self-test)"
        model = load_model(args.ckpt, args.device)
        samples = build_samples(args)
        out = args.out

    if args.mode == "noise":
        rows, stats = run_noise(model, samples, args, args.device)
        summarize_noise_and_plot(rows, stats, args, out)
    else:
        rows = run_probe(model, samples, args, args.device)
        summarize_and_plot(rows, args, out)


if __name__ == "__main__":
    main()
