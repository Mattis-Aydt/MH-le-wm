#!/usr/bin/env python3
"""Sweep driver for eval_rollout_fidelity.py.

Pairs each --policy with the --pred-horizons list that FOLLOWS it, crosses
that with the shared --rollout-horizons list, and runs
eval_rollout_fidelity.py once per policy (it batches all its p x R combos
internally). Afterwards all per-policy CSVs are merged and plotted together.

Runs executed:
    1 policy x 2 pred horizons x 2 rollout horizons  ->  4 combos
    2 policies x 1 pred horizon x 2 rollout horizons ->  4 combos

Example
-------
python sweep_rollout_fidelity.py \
    --policy /DATA/models/c1-1/checkpoints/weights_epoch_50.pt --pred-horizons 1 \
    --policy /DATA/models/c5-5/checkpoints/weights_epoch_50.pt --pred-horizons 5 \
    --policy /DATA/models/c1-5/checkpoints/weights_epoch_50.pt --pred-horizons 1 5 \
    --rollout-horizons 5 10 15 20 25 30 \
    --num-eval 100 --seed 42 --action-block 5
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--policy", action="append", required=True,
                    help="checkpoint path; repeat per model. Each --policy consumes "
                         "the --pred-horizons that follows it.")
    ap.add_argument("--pred-horizons", action="append", nargs="+", type=int, required=True,
                    help="p values for the PRECEDING --policy; repeat per policy.")
    ap.add_argument("--rollout-horizons", nargs="+", type=int, required=True,
                    help="shared rollout horizons R (blocks); combos with R % p != 0 are skipped.")
    ap.add_argument("--num-eval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--action-block", type=int, default=5)
    ap.add_argument("--history", type=int, default=1)
    ap.add_argument("--dataset-name", default="pusht_expert_train")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--eval-script", type=Path,
                    default=Path(__file__).with_name("eval_rollout_fidelity.py"))
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: <STABLEWM_HOME>/results_rollout_fidelity_sweep")
    ap.add_argument("--force", action="store_true", help="re-run even if a CSV exists")
    ap.add_argument("--plot-only", action="store_true",
                    help="skip runs, just re-plot from existing CSVs")
    args = ap.parse_args()

    assert len(args.policy) == len(args.pred_horizons), (
        f"need one --pred-horizons per --policy "
        f"({len(args.policy)} policies, {len(args.pred_horizons)} p-lists)"
    )
    return args


def model_name(policy):
    p = Path(policy)
    return p.parent.parent.name if p.suffix == ".pt" else p.stem


def run_one(args, policy, p_list):
    name = model_name(policy)
    out_dir = args.out_dir / name
    csv_path = out_dir / "rollout_fidelity.csv"

    n_combos = sum(1 for p in p_list for R in args.rollout_horizons if R % p == 0)
    skipped = len(p_list) * len(args.rollout_horizons) - n_combos
    print(f"\n=== {name}: p={p_list} x R={args.rollout_horizons} "
          f"-> {n_combos} combos" + (f" ({skipped} skipped, R % p != 0)" if skipped else ""))

    if csv_path.exists() and not args.force:
        print(f"  cached: {csv_path}")
        return csv_path

    cmd = [
        sys.executable, str(args.eval_script),
        "--policies", str(policy),
        "--pred-horizons", *map(str, p_list),
        "--rollout-horizons", *map(str, args.rollout_horizons),
        "--num-eval", str(args.num_eval),
        "--seed", str(args.seed),
        "--action-block", str(args.action_block),
        "--history", str(args.history),
        "--dataset-name", args.dataset_name,
        "--img-size", str(args.img_size),
        "--batch-size", str(args.batch_size),
        "--out-dir", str(out_dir),
    ]
    if args.cache_dir:
        cmd += ["--cache-dir", args.cache_dir]

    subprocess.run(cmd, check=True)
    return csv_path


def load_rows(csv_paths):
    rows = []
    for path in csv_paths:
        with path.open() as f:
            for r in csv.DictReader(f):
                for k in ("p", "R", "step", "blocks_ahead", "env_steps_ahead", "n"):
                    r[k] = int(r[k])
                for k in ("mse_mean", "mse_median", "mse_std", "cos_mean",
                          "persist_mean", "rel_mse_mean"):
                    r[k] = float(r[k])
                rows.append(r)
    return rows


def groupby(rows, keys):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def plot_combined(rows, args):
    models = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])

    # ---- 1. one subplot per policy: error-vs-distance curves per (p, R) ----
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        mrows = [r for r in rows if r["model"] == m]
        for (p, R), grp in sorted(groupby(mrows, ("p", "R")).items()):
            grp = sorted(grp, key=lambda r: r["step"])
            ax.plot([r["env_steps_ahead"] for r in grp], [r["mse_mean"] for r in grp],
                    marker="o", ms=3, label=f"p={p}, R={R}")
        ax.set_title(m)
        ax.set_xlabel("env steps ahead")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("latent MSE (sum over dim)")
    fig.suptitle("open-loop rollout fidelity — full curves")
    fig.savefig(args.out_dir / "curves_all_models.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 2. final-step error vs total horizon, one curve per (policy, p) ----
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("tab10")
    for i, ((m, p), grp) in enumerate(sorted(groupby(rows, ("model", "p")).items())):
        finals = sorted((r for r in grp if r["step"] == r["R"] // r["p"]),
                        key=lambda r: r["R"])
        if not finals:
            continue
        ax.plot([r["R"] * args.action_block for r in finals],
                [r["mse_mean"] for r in finals],
                marker="o", color=cmap(i % 10),
                linestyle="-" if p == 1 else "--",
                label=f"{m} (p={p})")
    ax.set_xlabel("total rollout horizon (env steps)")
    ax.set_ylabel("final-step latent MSE")
    ax.set_title("error at the goal latent vs rollout horizon")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(args.out_dir / "final_vs_horizon_all_models.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 3. same as 2 but persistence-normalized (fair across models) ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, ((m, p), grp) in enumerate(sorted(groupby(rows, ("model", "p")).items())):
        finals = sorted((r for r in grp if r["step"] == r["R"] // r["p"]),
                        key=lambda r: r["R"])
        if not finals:
            continue
        ax.plot([r["R"] * args.action_block for r in finals],
                [r["rel_mse_mean"] for r in finals],
                marker="o", color=cmap(i % 10),
                linestyle="-" if p == 1 else "--",
                label=f"{m} (p={p})")
    ax.axhline(1.0, color="k", lw=0.8, ls=":", label="persistence baseline")
    ax.set_xlabel("total rollout horizon (env steps)")
    ax.set_ylabel("final-step MSE / persistence MSE")
    ax.set_title("normalized goal-latent error vs rollout horizon (<1 beats persistence)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(args.out_dir / "final_vs_horizon_normalized.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nplots saved to {args.out_dir}/")


def print_summary(rows, action_block):
    print("\nfinal-step MSE for every (policy, p, R):")
    print(f"  {'policy':20s} {'p':>3s} {'R':>4s} {'env steps':>9s} "
          f"{'mse':>10s} {'rel':>6s} {'cos':>6s}")
    for (m, p, R), grp in sorted(groupby(rows, ("model", "p", "R")).items()):
        finals = [r for r in grp if r["step"] == R // p]
        for r in finals:
            print(f"  {m:20s} {p:3d} {R:4d} {R * action_block:9d} "
                  f"{r['mse_mean']:10.4f} {r['rel_mse_mean']:6.3f} {r['cos_mean']:6.3f}")

    print("\nbest p per policy at each horizon:")
    for (m, R), grp in sorted(groupby(rows, ("model", "R")).items()):
        finals = [r for r in grp if r["step"] == r["R"] // r["p"]]
        if not finals:
            continue
        best = min(finals, key=lambda r: r["mse_mean"])
        print(f"  {m:20s} R={R:3d} ({R * action_block:4d} env steps): "
              f"p={best['p']}  mse={best['mse_mean']:.4f}  rel={best['rel_mse_mean']:.3f}")


def main():
    args = parse_args()

    if args.out_dir is None:
        import stable_worldmodel as swm
        args.out_dir = Path(swm.data.utils.get_cache_dir()) / "results_rollout_fidelity_sweep"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = [args.out_dir / model_name(pol) / "rollout_fidelity.csv"
                 for pol in args.policy]

    if not args.plot_only:
        csv_paths = [run_one(args, pol, ps) for pol, ps in
                     zip(args.policy, args.pred_horizons)]

    missing = [p for p in csv_paths if not p.exists()]
    assert not missing, f"missing CSVs (run without --plot-only first): {missing}"

    rows = load_rows(csv_paths)
    print_summary(rows, args.action_block)
    plot_combined(rows, args)


if __name__ == "__main__":
    main()
