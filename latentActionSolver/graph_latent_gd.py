#!/usr/bin/env python3
"""graph_latent_gd.py — plots for LatentGDSolver diagnostic runs.

Usage:
    python latentActionSolver/graph_latent_gd.py <path> [--out <dir>]

<path> can be:
  - the latent_gd log dir itself (contains latent_gd_steps.csv)
  - a single run dir  solvers/<solver>/runs/<stamp>__<ckpt>/
      (auto-appends latent_gd/)
  - the runs root   solvers/<solver>/runs/  (or solvers/<solver>/)
      (auto-picks the newest run by mtime, then appends latent_gd/)
Plots + summary.txt are written to <resolved log_dir>/graphs/ (or --out).

Plots (per env as thin lines, median as thick line; denoise steps marked):
  1. cost_min vs gd step          — does GD through the WM descend?
  2. goal_dist_min vs gd step     — plan's final latent vs goal latent
  3. nn_dist vs step (both phases)— on-manifold tracking: GD pushes off,
                                    denoise pulls back
  4. delta/sigma ladder           — GD step sizes (vs r*) + declared sigma
  5. z_norm vs step               — explosion/collapse sanity check
Per env (from latent_gd_env*.pt, up to 3 envs, default): per_sample/
optimization_samples_<env>.png — ALL sample cost traces faint + winner
solid/star; second panel: all polish candidates
when polish ran. Requires solver >= 2026-11-08 (sample_costs /
winner_sample / polish_sample_costs in .pt).
If latent_gd_env*.pt files exist, summary.txt also lists per-env final
winner cost / goal dist / nn dist / decoded chunk durations.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _plot_phase_lines(ax, df, ycol, envs, median=True):
    """Thin per-env lines + thick median over envs, x = running row order.
    With <=10 envs each env gets a fixed colour + legend entry."""
    import matplotlib.pyplot as plt
    colors = (plt.cm.tab10(np.arange(len(envs)) % 10)
              if len(envs) <= 10 else [None] * len(envs))
    for e, c in zip(envs, colors):
        sub = df[df.env == e]
        ax.plot(np.arange(len(sub)), _num(sub[ycol]), alpha=0.6 if c is not None else 0.25,
                lw=0.8, color=c, label=f"env {int(e)}" if c is not None else None)
    if median and len(envs) > 1:
        piv = df.assign(y=_num(df[ycol])).pivot_table(
            index=df.groupby("env").cumcount(), columns="env", values="y")
        ax.plot(np.arange(len(piv)), piv.median(axis=1), color="black",
                lw=2.0, label="median")
    if len(envs) <= 10 or (median and len(envs) > 1):
        ax.legend(fontsize=7)


def _resolve_log_dir(p: Path) -> Path:
    """Accept log dir, run dir, runs root, or solver dir; return the dir
    that contains latent_gd_steps.csv."""
    if (p / "latent_gd_steps.csv").exists():
        return p
    if (p / "latent_gd" / "latent_gd_steps.csv").exists():
        return p / "latent_gd"
    # treat as runs root (or solver dir containing runs/): newest run
    root = p / "runs" if (p / "runs").is_dir() else p
    runs = [d for d in root.iterdir() if d.is_dir()]
    assert runs, f"no run dirs found under {root}"
    latest = max(runs, key=lambda d: d.stat().st_mtime)
    cand = latest / "latent_gd"
    assert (cand / "latent_gd_steps.csv").exists(), (
        f"newest run {latest} has no latent_gd/latent_gd_steps.csv")
    print(f"[graph_latent_gd] auto-selected latest run: {latest.name}")
    return cand


def _plot_interleaved(ax, df, ycol, envs):
    """gd+denoise rows in log order; denoise steps marked with red ticks.
    With <=10 envs each env gets a fixed colour + legend entry."""
    import matplotlib.pyplot as plt
    seq = df[df.phase.isin(["gd", "denoise", "final_denoise"])]
    colors = (plt.cm.tab10(np.arange(len(envs)) % 10)
              if len(envs) <= 10 else [None] * len(envs))
    for e, c in zip(envs, colors):
        sub = seq[seq.env == e].reset_index(drop=True)
        ax.plot(np.arange(len(sub)), _num(sub[ycol]), alpha=0.6 if c is not None else 0.25,
                lw=0.8, color=c, label=f"env {int(e)}" if c is not None else None)
    sub0 = seq[seq.env == envs[0]].reset_index(drop=True)
    for i in np.where(np.isin(sub0.phase.values,
                              ["denoise", "final_denoise"]))[0]:
        ax.axvline(i, color="red", alpha=0.15, lw=0.8)
    if len(envs) <= 10:
        ax.legend(fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir", type=Path,
                    help="latent_gd dir, run dir, runs root, or solver dir")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    log_dir = _resolve_log_dir(args.log_dir)
    out = args.out or (log_dir / "graphs")
    out.mkdir(parents=True, exist_ok=True)

    csv_path = log_dir / "latent_gd_steps.csv"
    assert csv_path.exists(), f"not found: {csv_path}"
    df = pd.read_csv(csv_path)
    envs = sorted(df.env.unique())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gd = df[df.phase == "gd"]
    dn = df[df.phase == "denoise"]

    # ---- 1: cost curve (GD steps; final post-snap winner + decoded cost
    #         appended as endpoint markers — these live in the "final" row) ----
    fig, ax = plt.subplots(figsize=(7, 4))
    fin = df[df.phase == "final"]
    pol = df[df.phase == "polish"]
    if len(fin):
        import matplotlib.pyplot as _plt
        colors = (_plt.cm.tab10(np.arange(len(envs)) % 10)
                  if len(envs) <= 10 else [None] * len(envs))
        n_gd = max((df[df.env == e].phase == "gd").sum() for e in envs)
        x_end = n_gd  # one past the last gd step
        for e, c in zip(envs, colors):
            sub = gd[gd.env == e]
            x = list(np.arange(len(sub)))
            y = list(_num(sub["cost_min"]))
            r = fin[fin.env == e]
            if len(r):
                x.append(x_end)
                y.append(float(r.cost_min.iloc[0]))
            ax.plot(x, y, alpha=0.6 if c is not None else 0.25, lw=0.8,
                    color=c, label=f"env {int(e)}" if c is not None else None)
            if len(r):
                ax.plot(x_end, float(r.cost_min.iloc[0]), "*", color=c,
                        markersize=10)
                # snap marker: PRE-polish cost when polish ran (polish row
                # cost_mean), else the plain decoded cost
                pr = pol[pol.env == e] if len(pol) else pol
                if len(pr):
                    snap = float(pr.cost_mean.iloc[0])
                else:
                    snap = pd.to_numeric(r.decoded_cost,
                                         errors="coerce").iloc[0]
                if pd.notna(snap):
                    ax.plot(x_end, snap, "D", color=c, markersize=6,
                            markerfacecolor="none")
        # median LAST so it stays on top of the per-env lines
        if len(envs) > 1:
            piv = gd.assign(y=_num(gd["cost_min"])).pivot_table(
                index=gd.groupby("env").cumcount(), columns="env",
                values="y")
            ax.plot(np.arange(len(piv)), piv.median(axis=1), color="black",
                    lw=2.0, label="median")
        ax.plot([], [], "*", color="gray", markersize=10,
                label="final winner (post-snap)")
        ax.plot([], [], "D", color="gray", markersize=6,
                markerfacecolor="none",
                label="snap/decode cost (pre-polish)")
        # legend outside the axes so it can't cover the endpoint markers
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  borderaxespad=0.0)
    else:
        _plot_phase_lines(ax, gd, "cost_min", envs)
    ax.set_yscale("log")
    ax.set_xlabel("gd step (+ endpoint: final after last denoise)")
    ax.set_ylabel("cost (min over samples, log)")
    ax.set_title("Rollout cost vs GD step")
    fig.tight_layout()
    fig.savefig(out / "cost_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 1b: cost decomposition (total = goal + duration), GD steps ----
    # Requires solver >= 2026-11-13 (goal_cost_min / dur_cost_min columns);
    # silently skipped for older runs.
    if ("goal_cost_min" in gd.columns and "dur_cost_min" in gd.columns
            and _num(gd["goal_cost_min"]).notna().any()):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        series = [
            ("cost_min", "black", "total (goal + duration)"),
            ("goal_cost_min", "tab:blue", "goal (terminal MSE)"),
            ("dur_cost_min", "tab:red", "duration (lambda x E[dur])"),
        ]
        for col, color, label in series:
            y_all = _num(gd[col])
            piv = gd.assign(y=y_all).pivot_table(
                index=gd.groupby("env").cumcount(), columns="env",
                values="y")
            # faint per-env traces
            for e in piv.columns:
                ax.plot(np.arange(len(piv)), piv[e], color=color,
                        alpha=0.15, lw=0.7)
            ax.plot(np.arange(len(piv)), piv.median(axis=1), color=color,
                    lw=2.0, label=label + (" (median)" if len(envs) > 1
                                           else ""))
        ax.set_yscale("log")
        ax.set_xlabel("gd step")
        ax.set_ylabel("cost component (min over samples, log)")
        ax.set_title("Cost decomposition: total = goal + duration")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "cost_components.png", dpi=150)
        plt.close(fig)

    # ---- 2: goal distance (interleaved gd+denoise; denoise rows marked) ----
    fig, ax = plt.subplots(figsize=(8, 4))
    _plot_interleaved(ax, df, "goal_dist_mean", envs)
    ax.set_xlabel("logged step (red ticks = denoise steps)")
    ax.set_ylabel("||z_T - z_goal|| (mean over samples)")
    ax.set_title("Goal-latent distance — denoise spikes included")
    fig.tight_layout()
    fig.savefig(out / "goal_dist.png", dpi=150)
    plt.close(fig)

    # ---- 3: on-manifold tracking (gd + denoise interleaved) ----
    fig, ax = plt.subplots(figsize=(8, 4))
    _plot_interleaved(ax, df, "nn_dist_mean", envs)
    ax.set_xlabel("logged step (red ticks = denoise steps)")
    ax.set_ylabel("NN distance to real-latent cache")
    ax.set_title("On-manifold tracking")
    fig.tight_layout()
    fig.savefig(out / "on_manifold.png", dpi=150)
    plt.close(fig)

    # ---- 4: delta / sigma ladder ----
    fig, ax = plt.subplots(figsize=(7, 4))
    _plot_phase_lines(ax, gd, "delta_mean", envs)
    ax.axhline(0.4, color="orange", ls="--", lw=1, label="r* ~0.4 (probe)")
    ax.axhline(1.0, color="red", ls="--", lw=1, label="step_clamp / blowup ~1-2")
    ax.set_xlabel("gd step")
    ax.set_ylabel("||dz|| per GD step (mean)")
    ax.set_title("GD step size vs manifold-robustness boundaries")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "delta_ladder.png", dpi=150)
    plt.close(fig)

    if len(dn):
        fig, ax = plt.subplots(figsize=(7, 4))
        _plot_phase_lines(ax, dn, "sigma_mean", envs)
        ax.set_xlabel("denoise step")
        ax.set_ylabel("declared sigma")
        ax.set_title("Sigma ladder (= ||dz_flip|| / 13.9 x mult x decay^i)")
        fig.tight_layout()
        fig.savefig(out / "sigma_ladder.png", dpi=150)
        plt.close(fig)

    # ---- 5: z norm sanity ----
    fig, ax = plt.subplots(figsize=(7, 4))
    _plot_phase_lines(ax, gd, "z_norm_mean", envs)
    ax.set_xlabel("gd step")
    ax.set_ylabel("mean ||z||")
    ax.set_title("Latent norm (explosion/collapse check)")
    fig.tight_layout()
    fig.savefig(out / "z_norm.png", dpi=150)
    plt.close(fig)

    # ---- 6: polish trajectory (snap -> ... -> executed) ----
    ps = df[df.phase == "polish_step"]
    if len(ps):
        fig, ax = plt.subplots(figsize=(7, 4))
        _plot_phase_lines(ax, ps, "cost_min", envs)
        ax.set_yscale("log")
        ax.set_xlabel("polish step (action space, warm-started at snap)")
        ax.set_ylabel("cost (min over polish candidates, log)")
        ax.set_title("Polish trajectory — start = snap cost, end = executed")
        fig.tight_layout()
        fig.savefig(out / "polish_curve.png", dpi=150)
        plt.close(fig)

    # ---- 7: per-sample optimization, up to 3 envs (default, no flag) ----
    # One figure per env: all S sample cost traces faint + winner solid/star,
    # panel for the latent GD phase and, when it
    # ran, a panel for polish (all candidates). This is the raw-Adam-vs-
    # action-latent-Adam comparison view: how many samples converge.
    # Reads per-env .pt files (sample_costs / winner_sample /
    # polish_sample_costs; solver >= 2026-11-08). Output: graphs/per_sample/.
    pts = sorted(log_dir.glob("latent_gd_env*_solve*.pt"))[:3]
    if pts:
        import torch
        ps_dir = out / "per_sample"
        ps_dir.mkdir(parents=True, exist_ok=True)
        for p in pts:
            d = torch.load(p, map_location="cpu", weights_only=False)
            sc = d.get("sample_costs")                 # (n_gd, S) or None
            psc = d.get("polish_sample_costs")         # (n_pol, S) or None
            if sc is None and psc is None:
                continue
            win = d.get("winner_sample")
            n_panels = int(sc is not None) + int(psc is not None)
            fig, axes = plt.subplots(
                1, n_panels, figsize=(7 * n_panels, 4.5), squeeze=False)
            axes = axes[0]
            col = 0

            def _traces(ax, mat, color, winner_idx, title):
                n, S = mat.shape
                xs = np.arange(n)
                ax.plot(xs, mat.numpy(), color="0.6", alpha=0.25, lw=0.6)
                if winner_idx is not None:
                    ax.plot(xs, mat[:, winner_idx].numpy(), color=color,
                            lw=1.6, label=f"winner ({winner_idx})")
                    ax.plot(n - 1, mat[-1, winner_idx], marker="*",
                            color=color, ms=12)
                    ax.legend(fontsize=8)
                ax.set_yscale("log")
                ax.set_ylabel("rollout cost (log)")
                ax.set_title(title)

            if sc is not None:
                ax = axes[col]; col += 1
                _traces(ax, sc, "tab:blue", win,
                        f"latent GD — all {sc.shape[1]} samples")
                ax.set_xlabel("GD step")
            if psc is not None:
                ax = axes[col]
                _traces(ax, psc, "tab:green",
                        int(psc[-1].argmin().item()),
                        f"polish — all {psc.shape[1]} candidates")
                ax.set_xlabel("polish step (action space)")
            env_tag = p.stem.replace("latent_gd_", "")
            fig.suptitle(f"per-sample optimization — {env_tag}")
            fig.tight_layout()
            fig.savefig(ps_dir / f"optimization_samples_{env_tag}.png", dpi=150)
            plt.close(fig)

    # ---- summary ----
    lines = [f"log_dir: {log_dir}", f"envs: {len(envs)}",
             f"rows: {len(df)} (gd {len(gd)}, denoise {len(dn)})", ""]
    fin = df[df.phase == "final"]
    if len(fin):
        lines.append("final rows (per env):")
        for _, r in fin.iterrows():
            dec = getattr(r, "decoded_cost", float("nan"))
            dec = float(dec) if pd.notna(dec) and str(dec) != "" else float("nan")
            lines.append(
                f"  env {int(r.env):03d}: winner_cost={_num(pd.Series([r.cost_min])).iloc[0]:.4f} "
                f"goal_dist={float(r.goal_dist_min):.4f} "
                f"nn_dist_winner={float(r.nn_dist_winner):.4f} "
                f"decoded_cost={dec:.4f}"
            )
        lines.append("")
    pol = df[df.phase == "polish"]
    if len(pol):
        lines.append("polish rows (snap -> polished, executed):")
        for _, r in pol.iterrows():
            lines.append(
                f"  env {int(r.env):03d}: {float(r.cost_mean):.4f} -> "
                f"{float(r.cost_min):.4f}"
            )
        lines.append("")
    pts = sorted(log_dir.glob("latent_gd_env*.pt"))
    if pts:
        import torch
        lines.append("per-env finals (.pt):")
        for p in pts:
            d = torch.load(p, map_location="cpu", weights_only=False)
            # decoded_lengths = POST-SNAP (NN cache-chunk lengths);
            # duration_pred = PRE-SNAP duration-head readout on z_winner
            # (absent in .pt files saved before 2026-11-13).
            dur = d.get("duration_pred")
            dur_str = (
                "duration_pred=n/a" if dur is None else
                f"duration_pred={dur.tolist()} "
                f"(sum={int(dur.sum())} vs snapped={int(d['decoded_lengths'].sum())})"
            )
            cost_split = ""
            if "winner_goal_cost" in d:
                cost_split = (f"(goal={d['winner_goal_cost']:.4f} "
                              f"+ time={d['winner_time_cost']:.4f}) ")
            lines.append(
                f"  {p.name}: winner_cost={d['winner_cost']:.4f} "
                f"{cost_split}"
                f"goal_dist={d['goal_latent_dist']:.4f} "
                f"nn_dist={d['nn_dist']:.4f} "
                f"decoded_lengths={d['decoded_lengths'].tolist()} "
                f"{dur_str}"
            )
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\ngraphs written to {out}")


if __name__ == "__main__":
    main()
