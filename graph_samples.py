"""graph_samples.py — derive diagnostic graphs from a run's samples/ folder.

Reads the raw per-sample CSVs written by sampleLogger.py during a solver eval
and produces graphs — per sample and aggregated over cohorts. Distances are
derived HERE, post-hoc, from raw latents/states (never during the run), so new
distance questions don't need re-runs.

Usage:
    python graph_samples.py <run_dir> [--metric {sq_l2,cosine}]

Per sample (-> <run_dir>/samples/ep_XXX/graphs/):
    latent_to_goal_<level>.png   per level model: REAL trajectory (encoded obs
                                 at each replan, big markers) vs PLANNED
                                 trajectories (winner-rollout latents per
                                 replan, thin lines, one per replan k). y =
                                 distance to the encoded goal in that level's
                                 latent space (default sq-L2 = the planning
                                 criterion).
    drift_<level>.png            planned-vs-actual: ||planned latent @ replan
                                 boundary - encode(actual obs) at next replan||
                                 per replan k; plus ||planned final - goal||
                                 per k. "If the low-level planner worked,
                                 these should be close."
    state_to_goal.png            ||state - goal_state|| over env frames, with
                                 replan boundaries marked.

Aggregates (-> <run_dir>/aggregates/):
    obs_to_goal_by_replan.png    real distance-to-goal per replan k, mean+-sem
                                 for all / successful / failed cohorts.
    planned_vs_real_<level>.png  cohort-mean planned trajectories vs the real
                                 obs curve, aligned by replan k.
    drift_by_replan.png          boundary-drift distributions per k per level,
                                 split by success.
    state_to_goal_progress.png   state distance vs normalized episode progress.
    summary.csv                  per-sample scalar table (joinable).

Deps: numpy + matplotlib only (cluster-safe; no pandas).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def _read_csv(path: Path):
    if not path.exists():
        return None, None
    with path.open() as f:
        rows = list(csv.reader(f))
    if not rows:
        return None, None
    return rows[0], rows[1:]


def load_latents(ep_dir: Path):
    """-> list of dicts {kind, level, node, k, t, vec}."""
    header, rows = _read_csv(ep_dir / "latents.csv")
    if header is None:
        return []
    out = []
    for r in rows:
        out.append({
            "kind": r[0],
            "level": r[1],
            "node": int(r[2]),
            "k": int(r[3]),
            "t": int(r[4]),
            "vec": np.array([float(v) for v in r[5:]], dtype=np.float64),
        })
    return out


def load_steps(ep_dir: Path):
    header, rows = _read_csv(ep_dir / "steps.csv")
    if header is None:
        return None
    cols = {name: i for i, name in enumerate(header)}
    n_state = sum(1 for h in header if h.startswith("s"))
    data = {h: [] for h in header}
    for r in rows:
        for h, v in zip(header, r):
            try:
                data[h].append(float(v))
            except ValueError:  # NaN action on terminal rows
                data[h].append(np.nan)
    return {
        "t": np.array(data["t"], dtype=int),
        "terminated": np.array(data["terminated"], dtype=bool),
        "state": np.stack([np.array(data[f"s{i}"]) for i in range(n_state)], -1)
        if n_state else None,
        "action": np.stack([np.array(data[h]) for h in header if h.startswith("a")], -1),
    }


def load_replans(ep_dir: Path):
    header, rows = _read_csv(ep_dir / "replans.csv")
    if header is None:
        return []
    out = []
    for r in rows:
        d = {h: v for h, v in zip(header, r)}
        out.append({
            "k": int(d["replan_k"]), "t_block": int(d["t_block"]),
            "H_k": int(d["H_k"]), "n_fine": int(d["n_fine"]),
            "wall_s": float(d["wall_s"]),
            "costs": {h: float(d[h]) for h in header if h.startswith("cost_L")},
        })
    return out


def dist(a, b, metric):
    if metric == "cosine":
        return 1.0 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return float(((a - b) ** 2).sum())          # sq-L2 = JEPA planning criterion


# ---------------------------------------------------------------------------
# per-sample graphs
# ---------------------------------------------------------------------------


def sample_figures(ep_dir: Path, metric: str):
    meta = json.loads((ep_dir / "meta.json").read_text())
    lat = load_latents(ep_dir)
    steps = load_steps(ep_dir)
    replans = load_replans(ep_dir)
    if not lat:
        return
    gdir = ep_dir / "graphs"
    gdir.mkdir(exist_ok=True)

    levels = sorted({r["level"] for r in lat})
    success = meta.get("success", "?")
    rb = None
    run_meta_path = ep_dir.parent / "run_meta.json"
    action_block = 5
    if run_meta_path.exists():
        rm = json.loads(run_meta_path.read_text())
        rb = rm.get("return_blocks")
        action_block = rm.get("action_block") or 5

    for level in levels:
        goal = next((r["vec"] for r in lat
                     if r["kind"] == "goal" and r["level"] == level), None)
        if goal is None:
            continue
        obs = sorted((r for r in lat
                      if r["kind"] == "obs" and r["level"] == level),
                     key=lambda r: r["t"])
        ks = sorted({r["k"] for r in lat
                     if r["kind"] == "plan" and r["level"] == level})

        # ---- latent-to-goal: real vs planned ----
        fig, ax = plt.subplots(figsize=(8, 5))
        cmap = plt.get_cmap("viridis")
        for i, k in enumerate(ks):
            rows = sorted((r for r in lat if r["kind"] == "plan"
                           and r["level"] == level and r["k"] == k),
                          key=lambda r: (r["t"], r["node"]))
            if not rows:
                continue
            ts = [r["t"] for r in rows]
            ds = [dist(r["vec"], goal, metric) for r in rows]
            # prepend the real start point of this replan
            start = next((o for o in obs if o["k"] == k), None)
            if start is not None:
                ts = [start["t"]] + ts
                ds = [dist(start["vec"], goal, metric)] + ds
            ax.plot(ts, ds, color=cmap(i / max(len(ks) - 1, 1)), lw=1.2,
                    alpha=0.75, label=f"plan k={k}")
        ax.plot([o["t"] for o in obs],
                [dist(o["vec"], goal, metric) for o in obs],
                "ko-", lw=2.5, ms=7, label="real (encoded obs)")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xlabel("episode block")
        ax.set_ylabel(f"dist to goal [{metric}]")
        ax.set_title(f"{ep_dir.name} — {level} — success={success}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(gdir / f"latent_to_goal_{level.replace(':', '_')}.png",
                    dpi=130)
        plt.close(fig)

        # ---- drift: planned@boundary vs actual, planned-final vs goal ----
        drift_k, drift_v = [], []
        final_k, final_v = [], []
        obs_by_t = {o["t"]: o["vec"] for o in obs}
        for k in ks:
            rows = [r for r in lat if r["kind"] == "plan"
                    and r["level"] == level and r["k"] == k]
            if not rows:
                continue
            t_end = max(r["t"] for r in rows)
            final_k.append(k)
            final_v.append(dist(next(r["vec"] for r in rows
                                     if r["t"] == t_end), goal, metric))
            if rb is None:
                continue
            boundary = (k + 1) * rb
            nxt = obs_by_t.get(boundary)
            if nxt is None:
                continue                # env terminated before next replan
            at_b = [r for r in rows if r["t"] == boundary]
            if at_b:
                at_b.sort(key=lambda r: r["node"])   # leftmost executed node
                drift_k.append(k)
                drift_v.append(dist(at_b[0]["vec"], nxt, metric))
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(drift_k, drift_v, "rs-", lw=1.8, ms=7,
                label="planned@boundary vs actual (drift)")
        ax.plot(final_k, final_v, "b^--", lw=1.4, ms=7,
                label="planned final vs goal (imagined cost)")
        ax.set_xlabel("replan k")
        ax.set_ylabel(f"dist [{metric}]")
        ax.set_title(f"{ep_dir.name} — {level} — drift")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(gdir / f"drift_{level.replace(':', '_')}.png", dpi=130)
        plt.close(fig)

    # ---- state-space distance to goal over frames ----
    if steps is not None and steps["state"] is not None and meta.get("goal_state"):
        goal_s = np.array(meta["goal_state"], dtype=np.float64)
        goal_s = goal_s[: steps["state"].shape[1]]
        d = np.linalg.norm(steps["state"] - goal_s[None, :], axis=1)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(steps["t"], d, "k-", lw=1.8)
        if rb is not None:
            k_max = int(steps["t"].max() // (rb * action_block)) + 1
            for k in range(1, k_max + 1):
                ax.axvline(k * rb * action_block, color="tab:red",
                           lw=0.8, alpha=0.5)
        term = steps["terminated"]
        if term.any():
            ax.axvline(steps["t"][term][0], color="tab:green", lw=1.5,
                       label="terminated")
            ax.legend(fontsize=8)
        ax.set_xlabel("env frame")
        ax.set_ylabel("||state - goal_state||")
        ax.set_title(f"{ep_dir.name} — state distance — success={success}")
        fig.tight_layout()
        fig.savefig(gdir / "state_to_goal.png", dpi=130)
        plt.close(fig)

    # ---- scalars for summary.csv ----
    row = {"env": meta.get("env_idx"), "success": success,
           "dataset_ep": meta.get("dataset_ep"),
           "n_replans": meta.get("n_replans"),
           "cost_first": meta.get("cost_first"),
           "cost_last": meta.get("cost_last")}
    for level in levels:
        goal = next((r["vec"] for r in lat
                     if r["kind"] == "goal" and r["level"] == level), None)
        obs = [r for r in lat if r["kind"] == "obs" and r["level"] == level]
        if goal is None or not obs:
            continue
        tag = level.replace(":", "_")
        row[f"obs_goal_k0_{tag}"] = dist(obs[0]["vec"], goal, metric)
        row[f"obs_goal_klast_{tag}"] = dist(obs[-1]["vec"], goal, metric)
        drifts = []
        obs_by_t = {o["t"]: o["vec"] for o in obs}
        ks = sorted({r["k"] for r in lat
                     if r["kind"] == "plan" and r["level"] == level})
        if rb is not None:
            for k in ks:
                boundary = (k + 1) * rb
                nxt = obs_by_t.get(boundary)
                at_b = [r for r in lat if r["kind"] == "plan"
                        and r["level"] == level and r["k"] == k
                        and r["t"] == boundary]
                if nxt is not None and at_b:
                    at_b.sort(key=lambda r: r["node"])
                    drifts.append(dist(at_b[0]["vec"], nxt, metric))
        row[f"mean_drift_{tag}"] = float(np.mean(drifts)) if drifts else None
    return row


# ---------------------------------------------------------------------------
# aggregates
# ---------------------------------------------------------------------------


def aggregates(run_dir: Path, sample_rows: list, metric: str):
    eps = sorted((run_dir / "samples").glob("ep_*"))
    if not eps:
        return
    agg = run_dir / "aggregates"
    agg.mkdir(exist_ok=True)

    cohorts = {"all": lambda s: True,
               "success": lambda s: s is True,
               "fail": lambda s: s is False}
    colors = {"all": "gray", "success": "tab:green", "fail": "tab:red"}

    # collect per-sample real obs-to-goal series per level
    per_level = {}
    state_series = {}
    for ep in eps:
        try:
            meta = json.loads((ep / "meta.json").read_text())
        except FileNotFoundError:
            continue
        lat = load_latents(ep)
        for level in sorted({r["level"] for r in lat}):
            goal = next((r["vec"] for r in lat if r["kind"] == "goal"
                         and r["level"] == level), None)
            if goal is None:
                continue
            obs = sorted((r for r in lat if r["kind"] == "obs"
                          and r["level"] == level), key=lambda r: r["t"])
            series = {o["k"]: dist(o["vec"], goal, metric) for o in obs}
            per_level.setdefault(level, []).append((meta.get("success"), series))
        steps = load_steps(ep)
        if steps is not None and steps["state"] is not None and meta.get("goal_state"):
            goal_s = np.array(meta["goal_state"])[: steps["state"].shape[1]]
            d = np.linalg.norm(steps["state"] - goal_s[None, :], axis=1)
            prog = steps["t"] / max(steps["t"].max(), 1)
            state_series.setdefault("state", []).append(
                (meta.get("success"), prog, d))

    # real obs-to-goal per replan k, cohort means
    n_levels = len(per_level)
    if n_levels:
        fig, axes = plt.subplots(1, n_levels, figsize=(6 * n_levels, 4.5),
                                 squeeze=False)
        for ax, (level, entries) in zip(axes[0], per_level.items()):
            for cname, cfilt in cohorts.items():
                series = [s for s_ok, s in entries if cfilt(s_ok)]
                if not series:
                    continue
                ks = sorted({k for s in series for k in s})
                means, sems, ns = [], [], []
                for k in ks:
                    vals = [s[k] for s in series if k in s]
                    means.append(np.mean(vals))
                    sems.append(np.std(vals) / max(np.sqrt(len(vals)), 1))
                    ns.append(len(vals))
                ax.errorbar(ks, means, yerr=sems, color=colors[cname],
                            marker="o", lw=1.6, capsize=3,
                            label=f"{cname} (n={max(ns)})")
            ax.set_xlabel("replan k")
            ax.set_ylabel(f"real dist to goal [{metric}]")
            ax.set_title(level)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(agg / "obs_to_goal_by_replan.png", dpi=130)
        plt.close(fig)

    # state distance vs normalized progress
    if state_series:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        bins = np.linspace(0, 1, 21)
        for cname, cfilt in cohorts.items():
            entries = [(p, d) for s_ok, p, d in state_series["state"]
                       if cfilt(s_ok)]
            if not entries:
                continue
            means = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                vals = [np.interp(np.linspace(lo, hi, 3), p, d)
                        for p, d in entries if p[-1] >= lo and p[0] <= hi]
                means.append(np.mean(np.concatenate(vals)) if vals else np.nan)
            ax.plot((bins[:-1] + bins[1:]) / 2, means, color=colors[cname],
                    lw=1.8, label=cname)
        ax.set_xlabel("normalized episode progress")
        ax.set_ylabel("||state - goal_state||")
        ax.set_title("state distance over episode — cohorts")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(agg / "state_to_goal_progress.png", dpi=130)
        plt.close(fig)

    # summary table
    if sample_rows:
        keys = sorted({k for r in sample_rows for k in r})
        with (agg / "summary.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for r in sample_rows:
                w.writerow([r.get(k) for k in keys])


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--metric", choices=["sq_l2", "cosine"], default="sq_l2")
    args = ap.parse_args()

    sample_rows = []
    for ep in sorted((args.run_dir / "samples").glob("ep_*")):
        if not (ep / "meta.json").exists():
            print(f"skip {ep.name}: no meta.json")
            continue
        row = sample_figures(ep, args.metric)
        if row:
            sample_rows.append(row)
    aggregates(args.run_dir, sample_rows, args.metric)
    print(f"graphs: per-sample in samples/ep_*/graphs/, "
          f"aggregates in {args.run_dir / 'aggregates'}")


if __name__ == "__main__":
    main()
