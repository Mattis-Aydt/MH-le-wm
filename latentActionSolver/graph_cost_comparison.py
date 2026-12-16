"""graph_cost_comparison.py — per-env FINAL imagined-cost comparison across
solvers / eval budgets, TERMINAL-TEXT output (mirror 2026-11-09).

Motivation (c5-5 arm): chunk latents are too far apart for NN snapping, so
success rate is ~0 for latentGD regardless of optimization quality — delivery,
not search, fails. The meaningful cross-solver comparison is the final
IMAGINED (pre-snap, pre-decode) world-model cost of each env's last solve:

  - MyAdamSolver:   myadam/myadam_envXXX_solveK.pt -> final_sample_costs (S,)
                    -> min over samples of the LAST solve
  - LatentGDSolver: latent_gd/latent_gd_steps.csv, rows phase=="final"
                    -> cost_min of the LAST solve per env (post-snap winner
                    re-eval in latent space, i.e. still pre-decode)

Prints a plain table per budget (envs x solver labels) to stdout; paste it
back for downstream plotting. No matplotlib.

Usage:
  python latentActionSolver/graph_cost_comparison.py \
      adam@50=<run_dir> lagd@50=<run_dir> \
      adam@75=<run_dir> lagd@75=<run_dir> \
      adam@100=<run_dir> lagd@100=<run_dir>

<label>@<budget>=<run dir or runs root> — a runs root resolves to its newest
run. Labels become column names; the part after '@' becomes the table title.
Any number of entries, in any order.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _resolve_run_dir(p: Path) -> Path:
    """Accept a run dir, a latent_gd/myadam subdir, or a runs root."""
    if (p / "latent_gd" / "latent_gd_steps.csv").exists() or \
       (p / "myadam").is_dir():
        return p
    if (p / "latent_gd_steps.csv").exists() or p.name == "myadam":
        return p.parent
    root = p / "runs" if (p / "runs").is_dir() else p
    runs = [d for d in root.iterdir() if d.is_dir()]
    assert runs, f"no run dirs found under {root}"
    latest = max(runs, key=lambda d: d.stat().st_mtime)
    print(f"[cost_compare] {p}: auto-selected latest run: {latest.name}",
          file=sys.stderr)
    return latest


def _final_costs_latentgd(run: Path) -> dict[int, float]:
    csv = run / "latent_gd" / "latent_gd_steps.csv"
    assert csv.exists(), f"not found: {csv}"
    df = pd.read_csv(csv)
    fin = df[df.phase == "final"]
    assert len(fin), f"{csv}: no 'final' rows"
    solve_col = "solve" if "solve" in fin.columns else None
    out = {}
    for e, sub in fin.groupby("env"):
        last = (sub.loc[pd.to_numeric(sub[solve_col]).idxmax()]
                if solve_col else sub.iloc[-1])
        out[int(e)] = float(last["cost_min"])
    return out


def _final_costs_myadam(run: Path) -> dict[int, float]:
    import torch
    pts = sorted((run / "myadam").glob("myadam_env*_solve*.pt"))
    assert pts, f"no myadam/*.pt under {run}"
    out = {}
    for p in pts:
        m = re.match(r"myadam_env(\d+)_solve(\d+)\.pt", p.name)
        e, sv = int(m.group(1)), int(m.group(2))
        if e in out and out[e][0] >= sv:
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        costs = d["final_sample_costs"]
        out[e] = (sv, float(costs.min()))
    return {e: v for e, (sv, v) in out.items()}


def _final_costs(run: Path) -> tuple[str, dict[int, float]]:
    if (run / "latent_gd" / "latent_gd_steps.csv").exists():
        return "latentgd", _final_costs_latentgd(run)
    if (run / "myadam").is_dir():
        return "myadam", _final_costs_myadam(run)
    raise AssertionError(
        f"{run}: found neither latent_gd/latent_gd_steps.csv nor myadam/ "
        "— point me at a run dir (or runs root)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("entries", nargs="+",
                    help="label@budget=<run dir or runs root>")
    args = ap.parse_args()

    # entries -> {budget: {label: {env: cost}}}
    by_budget: dict[str, dict[str, dict[int, float]]] = {}
    kinds = {}
    for raw in args.entries:
        lhs, _, path = raw.partition("=")
        label, _, budget = lhs.partition("@")
        assert path, f"bad entry (want label@budget=path): {raw}"
        kind, costs = _final_costs(_resolve_run_dir(Path(path)))
        by_budget.setdefault(budget or "run", {})[label] = costs
        kinds[label] = kind
        print(f"[cost_compare] {lhs}: detected {kind}, {len(costs)} envs, "
              f"min={min(costs.values()):.3g} max={max(costs.values()):.3g}",
              file=sys.stderr)

    budgets = sorted(by_budget, key=lambda b: (not b.isdigit(),
                                               int(b) if b.isdigit() else b))
    print("# Final imagined cost per env — last solve, pre-snap/pre-decode")
    for budget in budgets:
        groups = by_budget[budget]
        labels = list(groups)
        envs = sorted({e for g in groups.values() for e in g})
        print(f"\n## budget {budget}" if budget != "run" else "\n## run")
        header = "env\t" + "\t".join(f"{l}({kinds[l]})" for l in labels)
        print(header)
        for e in envs:
            cells = [f"{groups[l][e]:.6g}" if e in groups[l] else "NA"
                     for l in labels]
            print(f"{e}\t" + "\t".join(cells))
        # median as a robust one-liner summary (mean is skew-dominated)
        med = [f"{np.median(list(groups[l].values())):.6g}" for l in labels]
        print("median\t" + "\t".join(med))


if __name__ == "__main__":
    sys.exit(main())
