"""Dump per-sample final imagined costs to CSV for distribution plots.

For each env and arm, extracts EVERY sample's final cost (not just a
threshold count), so we can draw per-env distributions (box/strip plots)
in pgfplots.

Usage:
    python collect_sample_dist.py --log-dir <run_dir> [--arm gd myadam] [--out dist.csv]

Expects logs from:
    latentGDSolver  -> latent_gd_env*_solve*.pt   (key: final_sample_costs)
    myAdamSolver    -> myadam_env*_solve*.pt      (key: final_sample_costs)

CSV columns: env,solve,sample,arm,cost
"""

import argparse
import csv
import re
from pathlib import Path

import torch

ARM = {
    "gd": ("latent_gd", "final_sample_costs"),
    "myadam": ("myadam", "final_sample_costs"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True, type=Path,
                    help="dir containing the .pt logs (or a parent to search recursively)")
    ap.add_argument("--arm", nargs="+", default=["gd", "myadam"], choices=list(ARM))
    ap.add_argument("--out", type=Path, default=None,
                    help="CSV path (default: <log-dir>/sample_dist.csv)")
    args = ap.parse_args()

    out = args.out or (args.log_dir / "sample_dist.csv")
    rows = 0
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "solve", "sample", "arm", "cost"])
        for arm in args.arm:
            prefix, key = ARM[arm]
            pts = sorted(args.log_dir.rglob(f"{prefix}_env*_solve*.pt"))
            if not pts:
                print(f"[warn] no {prefix}_env*_solve*.pt under {args.log_dir}")
                continue
            for pt in pts:
                m = re.search(rf"{prefix}_env(\d+)_solve(\d+)", pt.name)
                env_idx, solve_idx = int(m.group(1)), int(m.group(2))
                d = torch.load(pt, map_location="cpu", weights_only=False)
                costs = d.get(key)
                if costs is None:
                    print(f"[warn] {pt.name}: missing '{key}', skipped")
                    continue
                costs = costs.flatten().tolist()
                for s, c in enumerate(costs):
                    w.writerow([env_idx, solve_idx, s, arm, f"{float(c):.6f}"])
                    rows += 1
    print(f"wrote {rows} rows -> {out}")


if __name__ == "__main__":
    main()
