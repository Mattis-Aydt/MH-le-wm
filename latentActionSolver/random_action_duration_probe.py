#!/usr/bin/env python3
"""random_action_duration_probe.py

Encode random raw PushT action chunks of every C1-5 length and check whether
the time-free duration head recovers the chunk duration.

C1-5 geometry: gaps 1..5 bundled blocks, frameskip=5 raw env actions/block,
hence raw lengths 5, 10, 15, 20, 25. Raw actions are sampled uniformly within
the per-coordinate min/max observed in the dataset. The exact training-style
StandardScaler is fitted on bundled, flattened raw actions before encoding.

Run from the repo root, for example:
  python latentActionSolver/random_action_duration_probe.py \
      --ckpt /DATA/aydt/stable-wm/models/<timefree-c1to5>/checkpoints/weights_epoch_X.pt \
      --n-per-length 1000 --out results/random_action_duration

Outputs:
  <out>/tikz_summary.json  compact aggregate results; paste/upload this for TikZ
  <out>/samples.csv        one row per random chunk
The aggregate JSON is also printed between TIKZ_JSON_BEGIN/END markers.

Offline plumbing check (no checkpoint, lance, or stable_worldmodel needed):
  python latentActionSolver/random_action_duration_probe.py --self-test
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

# The checkpoint config refers to repo-root modules such as jepa.JEPA.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, help="Time-free C1-5 checkpoint (.pt)")
    p.add_argument("--data", type=Path,
                   help="PushT lance dataset; default: $LOCAL_DATASET_DIR/datasets/pusht_expert_train.lance")
    p.add_argument("--out", type=Path, default=Path("random_action_duration"),
                   help="Output directory (default: random_action_duration)")
    p.add_argument("--gaps", default="1,2,3,4,5",
                   help="Comma-separated chunk lengths in bundled blocks")
    p.add_argument("--frameskip", type=int, default=5,
                   help="Raw env actions per bundled block (default: 5)")
    p.add_argument("--n-per-length", type=int, default=1000,
                   help="Independent random chunks per length (default: 1000)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    p.add_argument("--action-low", type=float, nargs="+", default=None,
                   help="Optional raw lower bound: one value or one per action dimension")
    p.add_argument("--action-high", type=float, nargs="+", default=None,
                   help="Optional raw upper bound: one value or one per action dimension")
    p.add_argument("--self-test", action="store_true",
                   help="Test batching/readout/output with a perfect synthetic duration head")
    return p.parse_args()


def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"--device {name} requested, but CUDA is unavailable")
    return name


def broadcast_bound(values, action_dim, name):
    if values is None:
        return None
    a = np.asarray(values, dtype=np.float32)
    if a.size == 1:
        return np.full(action_dim, float(a[0]), dtype=np.float32)
    if a.size != action_dim:
        raise ValueError(f"{name} needs 1 or {action_dim} values, got {a.size}")
    return a


def load_raw_actions(data_path):
    import lance
    table = lance.dataset(str(data_path)).to_table(columns=["action"])
    return np.stack(table["action"].to_numpy()).astype(np.float32)  # (T_raw, A)


def make_scaler_and_bounds(raw, frameskip, action_low, action_high):
    """Mirror extract_action_latents.py, except drop NaN rows before fitting."""
    from sklearn.preprocessing import StandardScaler

    n = len(raw) // frameskip
    bundled = raw[:n * frameskip].reshape(n, frameskip * raw.shape[1])
    bundled = bundled[~np.isnan(bundled).any(axis=1)]
    if len(bundled) == 0:
        raise ValueError("No finite bundled actions available for StandardScaler")
    scaler = StandardScaler().fit(bundled)

    finite = raw[np.isfinite(raw).all(axis=1)]
    if len(finite) == 0:
        raise ValueError("No finite raw actions available for sampling bounds")
    low = broadcast_bound(action_low, raw.shape[1], "--action-low")
    high = broadcast_bound(action_high, raw.shape[1], "--action-high")
    if low is None:
        low = finite.min(axis=0).astype(np.float32)
    if high is None:
        high = finite.max(axis=0).astype(np.float32)
    if np.any(high <= low):
        raise ValueError(f"Every action-high must exceed action-low; got {low=} {high=}")
    return scaler, low, high


def load_model(ckpt, device):
    import stable_worldmodel as swm

    # load_pretrained re-anchors relative paths, so pass a resolved absolute path.
    model = swm.wm.utils.load_pretrained(
        str(ckpt.expanduser().resolve()), extra_args={"steps_per_chunk": 1})
    model.steps_per_chunk = 1
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    if not getattr(model, "time_free", False):
        raise ValueError("Checkpoint is not time-free; this probe expects the time-free C1-5 model")
    if getattr(model.action_chunk_encoder, "duration_head", None) is None:
        raise ValueError("Checkpoint has no action-chunk duration head")
    return model


@torch.no_grad()
def encode_and_decode(model, normalized_bundled, gap, device):
    """normalized_bundled: (B, gap, frameskip*A), already StandardScaled."""
    actions = torch.from_numpy(normalized_bundled).float().to(device)
    z = model._encode_chunks(actions, gap)             # (B, 1, D)
    logits = model.action_chunk_encoder.duration_logits(z)  # (B, 1, C)
    if logits.shape[:2] != (len(actions), 1):
        raise RuntimeError(f"Unexpected duration-logit shape: {tuple(logits.shape)}")

    masked = logits.clone()
    masked[..., 0] = float("-inf")  # class 0 is untrained; class k means k blocks
    probs = torch.softmax(masked[:, 0], dim=-1)
    pred = probs.argmax(dim=-1)
    confidence = probs.gather(1, pred[:, None]).squeeze(1)
    raw_argmax = logits[:, 0].argmax(dim=-1)
    return {
        "pred": pred.cpu().numpy(),
        "confidence": confidence.cpu().numpy(),
        "raw_argmax": raw_argmax.cpu().numpy(),
        "latent_norm": z[:, 0].norm(dim=-1).cpu().numpy(),
        "n_classes": logits.size(-1),
    }


def aggregate_rows(rows, gaps, frameskip):
    lengths = []
    all_correct = []
    for gap in gaps:
        group = [r for r in rows if r["true_gap"] == gap]
        true_raw = gap * frameskip
        pred = np.asarray([r["pred_gap"] for r in group], dtype=np.int64)
        conf = np.asarray([r["confidence"] for r in group], dtype=np.float64)
        correct = pred == gap
        all_correct.extend(correct.tolist())
        confusion = {
            str(predicted_gap): int((pred == predicted_gap).sum())
            for predicted_gap in sorted(set(pred.tolist()))
        }
        lengths.append({
            "true_gap": gap,
            "true_raw_length": true_raw,
            "n": len(group),
            "exact_matches": int(correct.sum()),
            "accuracy": float(correct.mean()),
            "mean_predicted_gap": float(pred.mean()),
            "mean_predicted_raw_length": float(pred.mean() * frameskip),
            "mean_error_blocks": float((pred - gap).mean()),
            "mean_abs_error_blocks": float(np.abs(pred - gap).mean()),
            "mean_confidence": float(conf.mean()),
            "raw_class0_count": sum(r["raw_argmax"] == 0 for r in group),
            "confusion": confusion,
        })
    return {
        "n": len(rows),
        "accuracy": float(np.mean(all_correct)),
        "exact_matches": int(np.sum(all_correct)),
        "lengths": lengths,
    }


def write_outputs(rows, summary, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "samples.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_dir / "tikz_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print("TIKZ_JSON_BEGIN")
    print(json.dumps(summary, indent=2))
    print("TIKZ_JSON_END")


def run(args):
    gaps = sorted(set(int(x) for x in args.gaps.split(",")))
    if not gaps or gaps[0] < 1:
        raise ValueError(f"Invalid --gaps: {gaps}")
    if args.frameskip < 1 or args.n_per_length < 1 or args.batch_size < 1:
        raise ValueError("frameskip, n-per-length, and batch-size must all be >= 1")

    data_path = args.data
    if data_path is None:
        data_path = (Path(os.environ.get("LOCAL_DATASET_DIR", "."))
                 / "datasets" / "pusht_expert_train.lance")
    raw = load_raw_actions(data_path.expanduser())
    scaler, low, high = make_scaler_and_bounds(
        raw, args.frameskip, args.action_low, args.action_high)
    action_dim = raw.shape[1]
    device = resolve_device(args.device)
    model = load_model(args.ckpt, device)
    rng = np.random.default_rng(args.seed)
    rows = []

    print(f"device={device} action_dim={action_dim}")
    print(f"raw sampling low={low.tolist()} high={high.tolist()}")
    print(f"testing raw lengths={[g * args.frameskip for g in gaps]}")
    for gap in gaps:
        for start in range(0, args.n_per_length, args.batch_size):
            n = min(args.batch_size, args.n_per_length - start)
            random_raw = rng.uniform(low, high, size=(n, gap * args.frameskip, action_dim))
            bundled = random_raw.reshape(n, gap, args.frameskip * action_dim)
            normalized = scaler.transform(
                bundled.reshape(n * gap, args.frameskip * action_dim)
            ).reshape(n, gap, args.frameskip * action_dim).astype(np.float32)
            decoded = encode_and_decode(model, normalized, gap, device)
            if gap + 1 > decoded["n_classes"]:
                raise ValueError(
                    f"Duration head has classes 0..{decoded['n_classes'] - 1}, cannot predict gap {gap}")
            for i in range(n):
                pred_gap = int(decoded["pred"][i])
                rows.append({
                    "sample_id": len(rows),
                    "true_gap": gap,
                    "true_raw_length": gap * args.frameskip,
                    "pred_gap": pred_gap,
                    "pred_raw_length": pred_gap * args.frameskip,
                    "correct": int(pred_gap == gap),
                    "confidence": float(decoded["confidence"][i]),
                    "raw_argmax": int(decoded["raw_argmax"][i]),
                    "latent_norm": float(decoded["latent_norm"][i]),
                })
            print(f"gap={gap} raw={gap * args.frameskip}: "
                  f"{start + n}/{args.n_per_length}", flush=True)

    summary = {
        "experiment": "random_action_duration_recovery",
        "checkpoint": str(args.ckpt.expanduser().resolve()),
        "dataset": str(data_path.expanduser()),
        "seed": args.seed,
        "frameskip": args.frameskip,
        "action_sampling": "independent uniform per raw step and coordinate",
        "action_low": low.tolist(),
        "action_high": high.tolist(),
        "duration_decoding": "argmax over classes 1..max; class 0 masked",
        **aggregate_rows(rows, gaps, args.frameskip),
    }
    write_outputs(rows, summary, args.out)
    print(f"Overall exact duration recovery: {summary['accuracy'] * 100:.2f}%")


def self_test(args):
    """Exercise generation, encoding shape, duration readout, and output files."""
    class SyntheticEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.duration_head = torch.nn.Identity()

        def duration_logits(self, z):
            # z[..., 0] is the true gap; produce a confident matching class.
            gap = z[..., 0].long()
            logits = torch.full((*gap.shape, 6), -20.0, device=z.device)
            logits.scatter_(-1, gap[..., None], 20.0)
            return logits

    class SyntheticModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.action_chunk_encoder = SyntheticEncoder()

        def _encode_chunks(self, actions, gap):
            z = actions.new_zeros(len(actions), 1, 4)
            z[:, 0, 0] = gap
            return z

    class SyntheticScaler:
        def transform(self, x):
            return x

    args.ckpt = Path("synthetic.pt")
    args.data = Path("synthetic.lance")
    args.out = args.out / "self_test"
    args.gaps = "1,2,3,4,5"
    args.frameskip = 5
    args.n_per_length = 7
    args.batch_size = 3
    rng = np.random.default_rng(args.seed)
    model = SyntheticModel()
    rows = []
    for gap in (1, 2, 3, 4, 5):
        random_raw = rng.uniform(0, 512, size=(7, gap * 5, 2)).astype(np.float32)
        bundled = random_raw.reshape(7, gap, 10)
        decoded = encode_and_decode(model, SyntheticScaler().transform(bundled), gap, "cpu")
        for i in range(7):
            pred = int(decoded["pred"][i])
            rows.append({"sample_id": len(rows), "true_gap": gap,
                         "true_raw_length": gap * 5, "pred_gap": pred,
                         "pred_raw_length": pred * 5, "correct": int(pred == gap),
                         "confidence": float(decoded["confidence"][i]),
                         "raw_argmax": int(decoded["raw_argmax"][i]),
                         "latent_norm": float(decoded["latent_norm"][i])})
    summary = {"experiment": "self_test", "frameskip": 5,
               **aggregate_rows(rows, (1, 2, 3, 4, 5), 5)}
    write_outputs(rows, summary, args.out)
    assert summary["accuracy"] == 1.0 and summary["n"] == 35
    print("SELF-TEST PASSED")


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.self_test:
        self_test(cli_args)
    else:
        if cli_args.ckpt is None:
            raise SystemExit("--ckpt is required unless --self-test is used")
        run(cli_args)
