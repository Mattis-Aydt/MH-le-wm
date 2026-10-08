#!/usr/bin/env python3
"""Sweep eval.py over all epoch checkpoints x all eval configs.

Usage:
    python sweep_eval.py --checkpoints /DATA/aydt/stable-wm/models/<name>/checkpoints \
                         --configs ./eval_configs
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf


def flatten(cfg, prefix=""):
    """Nested dict -> dotted hydra overrides."""
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from flatten(v, key + ".")
        else:
            yield key, v


def run_tag(cfg):
    """MUST match the run_tag in eval.py exactly."""
    pc, ev = cfg["plan_config"], cfg["eval"]
    return (
        f"p{pc.get('prediction_horizon', 1)}"
        f"_h{pc['horizon']}"
        f"_rec{pc['receding_horizon']}"
        f"_ab{pc['action_block']}"
        f"_warm{int(pc.get('warm_start', True))}"
        f"_go{ev['goal_offset_steps']}"
        f"_eb{ev['eval_budget']}"
        f"_n{ev['num_eval']}"
        f"_s{cfg['seed']}"
    )


def epoch_of(path):
    return int(re.findall(r"\d+", path.stem)[-1])


def parse_success_rate(results_txt):
    """Success rate from the LAST results section of an eval output file."""
    if not results_txt.exists():
        return None
    section = results_txt.read_text().rsplit("==== RESULTS ====", 1)[-1]
    ok = len(re.findall(r"\| SUCCESS", section))
    bad = len(re.findall(r"\| FAIL", section))
    return ok / (ok + bad) if (ok + bad) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True, type=Path,
                    help="folder with weights_epoch_*.pt + config.json")
    ap.add_argument("--configs", required=True, type=Path,
                    help="folder of eval config yamls")
    ap.add_argument("--eval-script", default="eval.py", type=Path)
    ap.add_argument("--force", action="store_true",
                    help="re-run even if results already exist")
    args = ap.parse_args()

    ckpts = sorted(args.checkpoints.glob("*.pt"), key=epoch_of)
    assert ckpts, f"no .pt checkpoints in {args.checkpoints}"
    cfg_files = sorted(args.configs.glob("*.yaml")) + sorted(
        args.configs.glob("*.yml"))
    assert cfg_files, f"no config yamls in {args.configs}"

    results_root = args.checkpoints.parent / "results"
    model_name = args.checkpoints.parent.name
    print(f"{len(ckpts)} checkpoints x {len(cfg_files)} configs, "
          f"results under {results_root}")

    summary = {}  # tag -> (epochs, rates)

    for cfg_file in cfg_files:
        cfg = OmegaConf.to_container(OmegaConf.load(cfg_file), resolve=True)
        tag = run_tag(cfg)
        overrides = [f"{k}={v}" for k, v in flatten(cfg)]
        print(f"\n=== config {cfg_file.name} -> {tag} ===")

        epochs, rates = [], []
        for ckpt in ckpts:
            ep = epoch_of(ckpt)
            out_file = results_root / tag / ckpt.stem / "pusht_results.txt"

            if out_file.exists() and not args.force:
                rate = parse_success_rate(out_file)
                print(f"  epoch {ep}: cached, success={rate:.2f}")
            else:
                print(f"  epoch {ep}: running eval ...")
                cmd = [sys.executable, str(args.eval_script),
                       f"policy={ckpt}", *overrides]
                try:
                    subprocess.run(cmd, check=True)
                except subprocess.CalledProcessError:
                    print(f"  epoch {ep}: EVAL FAILED, skipping")
                    continue
                rate = parse_success_rate(out_file)

            if rate is not None:
                epochs.append(ep)
                rates.append(rate)

        # -- per-config progression plot --
        if epochs:
            fig, ax = plt.subplots()
            ax.plot(epochs, rates, marker="o")
            ax.set_xlabel("epoch")
            ax.set_ylabel("success rate")
            ax.set_ylim(0, 1)
            ax.set_title(f"{model_name} — {tag}")
            ax.grid(True, alpha=0.3)
            out = results_root / tag / "success_over_epochs.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  -> {out}")
            summary[tag] = (epochs, rates)

    # -- best-epoch-per-config plot --
    if summary:
        tags, bests, best_eps = [], [], []
        for tag, (epochs, rates) in summary.items():
            i = max(range(len(rates)), key=lambda i: rates[i])
            tags.append(tag)
            bests.append(rates[i])
            best_eps.append(epochs[i])

        fig, ax = plt.subplots(figsize=(max(6, len(tags) * 1.5), 4))
        bars = ax.bar(range(len(tags)), bests)
        for bar, ep in zip(bars, best_eps):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"ep{ep}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels(tags, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("best success rate")
        ax.set_ylim(0, 1)
        ax.set_title(f"{model_name} — best epoch per config")
        ax.grid(True, axis="y", alpha=0.3)
        out = results_root / "best_per_config.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n-> {out}")

        print("\nbest per config:")
        for tag, rate, ep in zip(tags, bests, best_eps):
            print(f"  {tag}: {rate:.2f} (epoch {ep})")


if __name__ == "__main__":
    main()