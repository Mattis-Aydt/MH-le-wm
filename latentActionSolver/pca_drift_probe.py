#!/usr/bin/env python3
"""pca_drift_probe.py — PCA drift analysis: real action-chunk latents vs the
SAME latents after k Adam steps on the world-model rollout cost.

Thesis question: does GD on the planning cost push latents OFF the data
manifold, monotonically with step count? (Motivation for the denoiser
projection in latentActionSolver.)

Design (single arm, no denoising — the drift we want to expose):
  1. Sample S plans x C chunks of REAL latents from the extract cache.
  2. Run plain Adam on the terminal-MSE rollout cost (latent_rollout_z, same cost_fn
     as LatentGDSolver), snapshotting z at configurable step counts.
  3. Fit PCA on a large subsample of the CACHE ONLY (defines the manifold
     from data), project every snapshot into the same PC space.
  4. Outputs:
       pca_drift.png        PC1-2 or PC1-3 scatter (--pca-dims), one color per snapshot
       pca_residual.png      off-manifold residual ||z - PC_k^-1(PC_k z)||
                             vs GD steps (k = --pca-residual-k), plus the
                             fraction of variance inside top-k PCs
       nn_dist.png           mean NN distance into the cache vs GD steps
                             (same on-manifold metric as graph_latent_gd.py)
       snapshots.pt          raw z per snapshot + step list (replot later)

Obs/goal come from the SAME dataset-replay path as eval_solverdriven.py
(swm.World + 1-frame random-policy probe, dataset start state + goal_offset),
so the cost landscape is the real eval one. TIME-FREE models only
(latent_rollout_z requirement).

Run from repo root (mirror-first: copy to latentActionSolver/ first):
  CUDA_VISIBLE_DEVICES=0 python latentActionSolver/pca_drift_probe.py \
      --ckpt /DATA/aydt/stable-wm/models/<model>/checkpoints/weights_epoch_X.pt \
      --cache /path/to/action_latents_<model>.pt \
      --out   /path/to/pca_drift_<model> \
      --snapshots 0,1,3,10,30,100
"""

import argparse
import sys
from pathlib import Path

# repo root on sys.path (checkpoint hydra config targets jepa.JEPA etc.)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# obs + goal acquisition via the eval dataset-replay path
# --------------------------------------------------------------------------- #

def _img_transform(img_size: int):
    """Same transform as eval_solverdriven.img_transform."""
    import stable_pretraining as spt
    from torchvision.transforms import v2 as transforms

    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def grab_obs_goal(dataset_name: str, goal_offset: int, img_size: int,
                  episode: int, seed: int):
    """Reset swm/PushT-v1 from a dataset start state, snatch the info_dict.

    Returns (pixels, goal) as torch float tensors (1, 1, C, H, W),
    ImageNet-normalized at img_size — exactly what model.encode sees in eval.
    """
    import stable_worldmodel as swm

    class _SnatchPolicy(swm.policy.BasePolicy):
        """Records the first info_dict it sees, then acts zero."""

        def __init__(self):
            super().__init__()
            self.type = "snatch"
            self.info = None

        def set_env(self, env):
            self.env = env

        def get_action(self, info_dict, **kwargs):
            if self.info is None:
                self.info = {
                    k: (v.copy() if hasattr(v, "copy") else v)
                    for k, v in info_dict.items()
                }
            n = getattr(self.env, "num_envs", 1)
            return np.zeros((n, *self.env.action_space.shape[1:]), dtype=np.float32)

    cache_dir = Path(swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=["action", "proprio", "state"],
        cache_dir=cache_dir,
    )

    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_col = dataset.get_col_data(col_name)
    step_col = dataset.get_col_data("step_idx")
    ep_ids, ep_first = np.unique(ep_col, return_index=True)
    ep_lens = np.bincount(ep_col)[ep_ids]

    # episodes long enough for the goal offset
    ok = ep_lens > goal_offset
    ep_pool = ep_ids[ok]
    if episode >= 0:
        assert episode in ep_pool, f"episode {episode} too short for goal_offset {goal_offset}"
        ep_id = episode
    else:
        ep_id = int(np.random.default_rng(seed).choice(ep_pool))
    start_step = int(step_col[ep_first[np.nonzero(ep_ids == ep_id)[0][0]]])
    print(f"[obs] episode {ep_id}, start step {start_step}, goal +{goal_offset} frames")

    world = swm.World(
        env_name="swm/PushT-v1",
        num_envs=1,
        max_episode_steps=4,
        image_shape=(img_size, img_size),
    )
    policy = _SnatchPolicy()
    world.set_policy(policy)
    world.evaluate(
        dataset=dataset,
        start_steps=[start_step],
        goal_offset=goal_offset,
        eval_budget=1,
        episodes_idx=[int(ep_id)],
    )
    assert policy.info is not None, "policy never received an info_dict"
    info = policy.info

    transform = _img_transform(img_size)

    def _prep(x):
        """(B,H,W,C)/(B,C,H,W)/(B,T,...)/... -> (B,1,C,H,W) transformed."""
        x = torch.as_tensor(np.asarray(x))
        if x.dim() == 4:
            x = x.unsqueeze(1)                      # add T
        assert x.dim() == 5, f"unexpected pixel shape {tuple(x.shape)}"
        B, T = x.shape[:2]
        x = x.reshape(B * T, *x.shape[2:])
        if x.shape[-1] in (1, 3):                   # HWC -> CHW
            x = x.permute(0, 3, 1, 2)
        x = transform(x)
        return x.reshape(B, T, *x.shape[1:])[:, :1].float()

    pixels = _prep(info["pixels"])
    goal = _prep(info["goal"])
    return pixels, goal


# --------------------------------------------------------------------------- #
# GD probe
# --------------------------------------------------------------------------- #

def run_probe(model, cache_z, pixels, goal, args, device, denoiser=None):
    """Adam on the latent-rollout cost over cache-initialized latents; snapshot z.
    With a denoiser: interleave one manifold projection every --denoise-every
    GD steps, mirroring LatentGDSolver's cycle semantics exactly (per-flip
    delta -> sigma = mult * delta / calib_divisor; z.data.copy_ so the Adam
    state survives the projection)."""
    S, C = args.n_plans, args.plan_blocks
    D = cache_z.shape[1]

    g = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(cache_z.shape[0], generator=g)[: S * C]
    z0 = cache_z[idx].reshape(1, S, C, D).to(device)

    with torch.no_grad():
        emb_hist = model.encode({"pixels": pixels.to(device)})["emb"]   # (1,1,D)
        goal_emb = model.encode({"pixels": goal.to(device)})["emb"]     # (1,1,D)

    def cost_fn(z):  # identical to LatentGDSolver.solve's cost_fn (terminal MSE)
        preds = model.latent_rollout_z(emb_hist, z, history_size=3)     # (B,S,L,D)
        g = goal_emb[..., -1:, :].unsqueeze(1).expand_as(preds)
        return torch.nn.functional.mse_loss(
            preds[..., -1:, :], g[..., -1:, :].detach(), reduction="none"
        ).sum(dim=tuple(range(2, preds.ndim)))                          # (B, S)

    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=args.lr)
    z_flip_start = z.detach().clone()   # movement reference for sigma

    snap_at = sorted(set(args.snapshots) | {0})
    assert snap_at[-1] <= args.steps
    snaps = {0: z0.detach().cpu()}
    cost_log = []

    for step in range(1, args.steps + 1):
        z_prev = z.detach().clone()
        cost = cost_fn(z).mean()
        opt.zero_grad()
        cost.backward()
        opt.step()

        if args.step_clamp is not None:  # per-chunk ||dz|| cap (solver rule)
            with torch.no_grad():
                dz = z - z_prev
                n = dz.norm(dim=-1, keepdim=True)
                z.data = z_prev + dz * (args.step_clamp / n.clamp(min=1e-9)).clamp(max=1.0)

        if denoiser is not None and step % args.denoise_every == 0:
            with torch.no_grad():
                delta = (z - z_flip_start).norm(dim=-1)             # (B,S,C)
                sigma = args.sigma_mult * delta / args.calib_divisor
                flat = z.reshape(-1, z.size(-1))
                z.data.copy_(
                    denoiser.denoise(flat, sigma.reshape(-1)).view_as(z))
                z_flip_start = z.detach().clone()

        cost_log.append(float(cost.detach().cpu()))
        if step in snap_at:
            snaps[step] = z.detach().cpu()
            print(f"[gd] step {step:4d}  cost {cost_log[-1]:.4f}")

    return snaps, cost_log


# --------------------------------------------------------------------------- #
# PCA + plots
# --------------------------------------------------------------------------- #

def analyze(snaps, args, out_dir, cache_z=None, precomp=None):
    """Plot drift. Either fits PCA on cache_z (fresh run) or reuses the
    stored PCA from a snapshots.pt via precomp (--replay mode)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k_res = args.pca_residual_k

    if precomp is None:
        from sklearn.decomposition import PCA

        D = cache_z.shape[1]
        g = np.random.default_rng(args.seed)
        fit_idx = g.choice(cache_z.shape[0],
                           size=min(args.pca_fit_n, cache_z.shape[0]), replace=False)
        fit = cache_z[fit_idx].numpy()

        pca = PCA(n_components=max(3, k_res)).fit(fit)
        ev = pca.explained_variance_ratio_
        mean = torch.as_tensor(pca.mean_, dtype=torch.float32)
        comps = torch.as_tensor(pca.components_, dtype=torch.float32)  # (n_pc, D)

        real_bg = cache_z[g.choice(cache_z.shape[0], size=min(5000, cache_z.shape[0]),
                                   replace=False)]
    else:
        D = precomp["pca_components"].shape[1]
        ev = precomp["explained_variance"]
        mean = precomp["pca_mean"]
        comps = precomp["pca_components"]
        real_bg = precomp.get("real_bg")

    print(f"[pca] explained variance PC1-3: {ev[:3].round(4)} (cum {ev[:3].sum():.3f}); "
          f"top-{k_res} cum {ev[:k_res].sum():.3f}")

    def project(x):                                                     # (M,D)->(M,n_pc)
        return (x - mean) @ comps.T

    def residual(x, k):                                                 # off-manifold norm
        coef = (x - mean) @ comps[:k].T
        recon = coef @ comps[:k] + mean
        return (x - recon).norm(dim=-1)

    real_pc = project(real_bg).numpy() if real_bg is not None else None
    real_res = residual(real_bg, k_res) if real_bg is not None else None

    steps = sorted(snaps)
    snap_pc = {}
    if precomp is None:
        g = np.random.default_rng(args.seed)
        snap_res, snap_nn = {}, {}
        for s in steps:
            flat = snaps[s].reshape(-1, D).float()
            snap_pc[s] = project(flat).numpy()
            snap_res[s] = residual(flat, k_res).mean().item()
            # cache NN distance (subsampled cache, chunked cdist)
            sub = cache_z[g.choice(cache_z.shape[0], size=min(10000, cache_z.shape[0]),
                                   replace=False)]
            d = torch.cdist(flat.unsqueeze(0), sub.unsqueeze(0)).squeeze(0)
            snap_nn[s] = d.min(dim=1).values.mean().item()
            print(f"[pca] step {s:4d}  residual(k={k_res}) {snap_res[s]:.4f} "
                  f"(real {real_res.mean():.4f})  nn_dist {snap_nn[s]:.4f}")
    else:
        for s in steps:
            snap_pc[s] = project(snaps[s].reshape(-1, D).float()).numpy()
        snap_res = precomp["residual"]
        snap_nn = precomp["nn_dist"]

    # ---- scatter (2D or 3D) ----
    dims = args.pca_dims
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d" if dims == 3 else None)
    kw = {} if dims == 3 else {"zorder": 1}
    if real_pc is not None:
        ax.scatter(real_pc[:, 0], real_pc[:, 1],
                   *([real_pc[:, 2]] if dims == 3 else []),
                   s=2, c="0.75", alpha=0.3, label="cache (real)", **kw)
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(vmin=0, vmax=max(np.log1p(steps[-1]), 1.0))
    for s in steps:
        p = snap_pc[s]
        ax.scatter(p[:, 0], p[:, 1], *([p[:, 2]] if dims == 3 else []),
                   s=6, alpha=0.7, color=cmap(norm(np.log1p(s))),
                   label=f"GD step {s}", **({"zorder": 2} if dims == 2 else {}))
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    if dims == 3:
        ax.set_zlabel("PC3")
    ax.set_title(f"latent drift under cost GD — PCA fit on real cache\n"
                 f"PC1-{dims} cum. var {ev[:dims].sum():.2f}")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "pca_drift.png", dpi=180)
    plt.close(fig)

    # ---- drift-axis projection: x = mean-drift direction, y = PC1 ⟂ drift ----
    first, last = steps[0], steps[-1]
    mu0 = snaps[first].reshape(-1, D).float().mean(0)
    mu1 = snaps[last].reshape(-1, D).float().mean(0)
    d_hat = (mu1 - mu0)
    d_hat = d_hat / d_hat.norm().clamp(min=1e-9)
    y_ax = comps[0] - (comps[0] @ d_hat) * d_hat
    y_ax = y_ax / y_ax.norm().clamp(min=1e-9)

    def drift_proj(x):
        xc = x - mean
        return torch.stack([xc @ d_hat, xc @ y_ax], dim=1).numpy()

    fig, ax = plt.subplots(figsize=(8, 6))
    if real_bg is not None:
        rp = drift_proj(real_bg)
        ax.scatter(rp[:, 0], rp[:, 1], s=2, c="0.75", alpha=0.3,
                   label="cache (real)", zorder=1)
    for s in steps:
        p = drift_proj(snaps[s].reshape(-1, D).float())
        ax.scatter(p[:, 0], p[:, 1], s=6, alpha=0.7,
                   color=cmap(norm(np.log1p(s))), label=f"GD step {s}", zorder=2)
    ax.set_xlabel("mean drift direction (step 0 → step max)")
    ax.set_ylabel("cache PC1, orthogonalized to drift")
    ax.set_title("drift-axis projection (supervised axis, not PCA-found)")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "drift_axis.png", dpi=180)
    plt.close(fig)

    # ---- LDA (split-half): fit on 50% of each class, plot the HELD-OUT half.
    # Separation on held-out data is the defensible claim; fitted-data
    # separation alone can be memorized chance structure in high-d. ----
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    rng = np.random.default_rng(args.seed)
    n_ld = min(2, len(steps) - 1)
    lda = LinearDiscriminantAnalysis(n_components=n_ld)
    Xtr = {s: snaps[s].reshape(-1, D).float().numpy() for s in steps}
    fit_X, fit_y, held = [], [], {}
    for i, s in enumerate(steps):
        Xs = Xtr[s]
        perm = rng.permutation(len(Xs))
        half = len(Xs) // 2
        fit_X.append(Xs[perm[:half]])
        fit_y.append(np.full(half, i))
        held[s] = Xs[perm[half:]]
    lda.fit(np.concatenate(fit_X), np.concatenate(fit_y))

    fig, ax = plt.subplots(figsize=(8, 6))
    # held-out half only — fitted half and cache background intentionally
    # omitted: the plot shows purely unseen data
    for i, s in enumerate(steps):
        p = lda.transform(held[s])
        ax.scatter(p[:, 0], p[:, 1] if n_ld > 1 else np.zeros(len(p)),
                   s=14, alpha=0.9, edgecolors="none",
                   color=cmap(norm(np.log1p(s))),
                   label=f"held-out GD step {s}", zorder=2)
    ax.set_xlabel("LD1")
    ax.set_ylabel("LD2" if n_ld > 1 else "")
    ev_ld = lda.explained_variance_ratio_
    ax.set_title(f"LDA split-half, held-out half only (fit on other 50%) — "
                 f"LD1 var share {ev_ld[0]:.2f}")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "lda.png", dpi=180)
    plt.close(fig)

    # ---- residual + nn_dist vs steps ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.array(steps)
    axes[0].plot(xs, [snap_res[s] for s in steps], "o-")
    if real_res is not None:
        axes[0].axhline(real_res.mean().item(), color="0.5", ls="--",
                        label=f"real (k={k_res})")
        axes[0].legend()
    axes[0].set_xscale("symlog", linthresh=1)
    axes[0].set_xlabel("GD steps"); axes[0].set_ylabel("off-manifold residual")
    axes[0].set_title(f"residual outside top-{k_res} PCs "
                      f"(top-{k_res} var {ev[:k_res].sum():.2f})")
    if real_res is not None:
        axes[0].legend()
    axes[1].plot(xs, [snap_nn[s] for s in steps], "o-")
    axes[1].set_xscale("symlog", linthresh=1)
    axes[1].set_xlabel("GD steps"); axes[1].set_ylabel("cache NN distance")
    axes[1].set_title("on-manifold metric (compare per-model floor)")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_residual.png", dpi=180)
    plt.close(fig)

    torch.save({"steps": steps,
                "snaps": {s: snaps[s] for s in steps},
                "real_bg": real_bg,
                "pca_mean": mean, "pca_components": comps,
                "explained_variance": ev,
                "residual": snap_res, "nn_dist": snap_nn},
               out_dir / "snapshots.pt")
    print(f"[out] {out_dir}/pca_drift.png, pca_residual.png, snapshots.pt")


# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=False, help="model checkpoint .pt (time-free)")
    p.add_argument("--cache", required=False, help="extract_action_latents cache .pt")
    p.add_argument("--replay", default=None,
                   help="path to a saved snapshots.pt: skip model+GD, redo plots only "
                        "(uses stored PCA; --ckpt/--cache not needed)")
    p.add_argument("--out", required=True, help="output dir")
    p.add_argument("--n-plans", type=int, default=128,
                   help="plans (samples) optimized jointly; chunks = n_plans x plan_blocks")
    p.add_argument("--plan-blocks", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.1, help="Adam lr (solver default 0.1)")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--snapshots", type=str, default="0,1,3,10,30,100",
                   help="comma-separated GD step counts to snapshot (0 = real)")
    p.add_argument("--step-clamp", type=float, default=1.0,
                   help="per-chunk ||dz|| cap per step (solver rule); <=0 disables")
    p.add_argument("--denoiser", default=None,
                   help="denoiser checkpoint .pt: interleave manifold projections "
                        "(denoised arm; omit for the pure-GD arm)")
    p.add_argument("--denoise-every", type=int, default=10,
                   help="GD steps between projections (solver: gd_steps_per_cycle)")
    p.add_argument("--calib-divisor", type=float, default=10.0,
                   help="sigma = ||delta|| / divisor; PER-MODEL (c1-1: 10.0, c1-5: 13.9)")
    p.add_argument("--sigma-mult", type=float, default=1.0,
                   help="intent multiplier on sigma (1.0 = calibrated truth)")
    p.add_argument("--goal-offset", type=int, default=50)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--episode", type=int, default=-1, help="-1 = random (seeded)")
    p.add_argument("--dataset", type=str, default="pusht_expert_train")
    p.add_argument("--pca-fit-n", type=int, default=50000)
    p.add_argument("--pca-dims", type=int, default=3, choices=[2, 3],
                   help="scatter plot dimensionality (PC1-2 or PC1-3)")
    p.add_argument("--pca-residual-k", type=int, default=32,
                   help="PC count for the residual curve (3D plot uses PC1-3)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    args.snapshots = [int(s) for s in args.snapshots.split(",")]
    if args.step_clamp is not None and args.step_clamp <= 0:
        args.step_clamp = None
    if not args.replay:
        assert args.ckpt and args.cache, "--ckpt and --cache are required (unless --replay)"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.replay:
        saved = torch.load(args.replay, map_location="cpu", weights_only=False)
        print(f"[replay] {args.replay} — skipping model load + GD")
        analyze({s: saved["snaps"][s] for s in saved["steps"]}, args, out_dir,
                precomp=saved)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    import stable_worldmodel as swm
    model = swm.wm.utils.load_pretrained(args.ckpt).to(device).eval()
    model.requires_grad_(False)
    assert getattr(model, "time_free", False), "probe needs a TIME-FREE model (latent_rollout_z)"

    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    cache_z = cache["z"].float()
    print(f"[cache] {tuple(cache_z.shape)} latents from {args.cache}")

    pixels, goal = grab_obs_goal(args.dataset, args.goal_offset,
                                 args.img_size, args.episode, args.seed)

    denoiser = None
    if args.denoiser:
        from action_denoiser import ActionLatentDenoiser
        denoiser = ActionLatentDenoiser.from_checkpoint(args.denoiser, device=device)
        denoiser.eval().requires_grad_(False)
        print(f"[denoiser] {args.denoiser} — projecting every "
              f"{args.denoise_every} GD steps, sigma = ||delta||/{args.calib_divisor}"
              f" x {args.sigma_mult}")

    snaps, cost_log = run_probe(model, cache_z, pixels, goal, args, device,
                                denoiser=denoiser)
    np.save(out_dir / "cost_log.npy", np.asarray(cost_log))
    analyze(snaps, args, out_dir, cache_z=cache_z)


if __name__ == "__main__":
    main()
