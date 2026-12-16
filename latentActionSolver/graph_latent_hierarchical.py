#!/usr/bin/env python3
"""Plain-text and PNG diagnostics for LatentHierarchicalSolver.

Usage:
    python latentActionSolver/graph_latent_hierarchical.py <run-or-log-dir> [--out DIR]

Input directory contains hierarchy_events.csv and optionally the optimization,
polish, plan, node, state, and per-candidate CSVs. Run dirs and runs roots are
also accepted; the newest run is selected in the latter case.

Besides the original cohort overviews, writes env_N/closed_loop.png,
env_N/polishing/action_N/polish.png, and recursive per-plan folders containing
final_plan_goal_cost.png, optimization_goal_cost.png, on_manifold.png,
optimization_total_cost.png, cost_components.png, delta_ladder.png,
sigma_ladder.png, z_norm.png, and plan.txt. Detailed plan folders require the
newer detailed CSV logs; older logs skip unsupported component plots. All
goal/subgoal error plots use the optimized summed latent MSE (stored_L2 ** 2);
on-manifold plots intentionally retain nearest-cache distance.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _cost(s):
    """Convert stored endpoint L2 to the optimized summed latent MSE."""
    return np.square(_num(s))


def _resolve(path: Path) -> Path:
    if (path / "hierarchy_events.csv").exists():
        return path
    if (path / "latent_hierarchical" / "hierarchy_events.csv").exists():
        return path / "latent_hierarchical"
    root = path / "runs" if (path / "runs").is_dir() else path
    runs = [d for d in root.iterdir() if d.is_dir()]
    assert runs, f"no run directories under {root}"
    latest = max(runs, key=lambda p: p.stat().st_mtime)
    result = latest / "latent_hierarchical"
    assert (result / "hierarchy_events.csv").exists(), (
        f"newest run {latest} has no latent_hierarchical/hierarchy_events.csv"
    )
    print(f"[graph_latent_hierarchical] selected {latest.name}")
    return result


def _median_curve(ax, df, xcol, ycol, label, color, marker="o"):
    d = df.assign(x=_num(df[xcol]), y=_num(df[ycol])).dropna(subset=["x", "y"])
    if not len(d):
        return
    grouped = d.groupby("x").y
    x = grouped.median().index.to_numpy()
    y = grouped.median().to_numpy()
    ax.plot(x, y, label=label, color=color, lw=2, marker=marker, ms=3)


def _env_lines(ax, df, xcol, ycol, envs):
    if len(envs) > 10:
        return
    import matplotlib.pyplot as plt
    for i, env in enumerate(envs):
        d = df[df.env == env]
        ax.plot(_num(d[xcol]), _num(d[ycol]), lw=0.7, alpha=0.28,
                color=plt.cm.tab10(i % 10))


def _stats(s):
    x = _num(s).dropna().to_numpy()
    if not len(x):
        return "n=0"
    return (
        f"n={len(x)} median={np.median(x):.4f} "
        f"mean={np.mean(x):.4f} p90={np.quantile(x, 0.9):.4f}"
    )


def _read_optional(path):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _truthy(value):
    if isinstance(value, str):
        return value.lower() == "true"
    return bool(value)


def _log_if_positive(ax, values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) and np.all(values > 0):
        ax.set_yscale("log")


def _empty_plot(ax, message):
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def _candidate_plot(ax, data, winner, ycol, title, ylabel):
    """Every candidate, with the eventually selected candidate emphasized."""
    d = data.copy()
    if not len(d) or ycol not in d or "gd_step" not in d:
        _empty_plot(ax, "No logged values for this plot")
        ax.set_title(title)
        return
    d["gd_step"] = _num(d["gd_step"])
    d[ycol] = _num(d[ycol])
    d = d.dropna(subset=["gd_step", ycol])
    if not len(d):
        _empty_plot(ax, "No logged values for this plot")
        return
    import matplotlib.pyplot as plt
    samples = sorted(d["sample"].astype(int).unique())
    for sample in samples:
        curve = d[d["sample"].astype(int) == sample].sort_values("gd_step")
        is_winner = sample == winner
        ax.plot(
            curve["gd_step"], curve[ycol],
            color="black" if is_winner else plt.cm.tab20(sample % 20),
            lw=2.3 if is_winner else 0.8,
            alpha=1.0 if is_winner else 0.48,
            marker="o" if len(curve) == 1 else None,
            ms=3,
            label=(f"winner: candidate {sample}" if is_winner
                   else f"candidate {sample}" if len(samples) <= 12 else None),
            zorder=5 if is_winner else 2,
        )
        final = curve[curve["phase"] == "final"]
        if is_winner and len(final):
            ax.scatter(
                final["gd_step"], final[ycol], marker="*", s=130,
                color="black", zorder=7, label="winner final re-evaluation",
            )
    _log_if_positive(ax, d[ycol])
    ax.set_xlabel("GD step (last point = final re-evaluation)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(samples) <= 12 or winner in samples:
        ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.2)


def _component_plot(ax, data, title):
    """Median candidate cost decomposition, matching graph_latent_gd."""
    columns = [
        ("total_cost", "black", "total"),
        ("goal_cost", "tab:blue", "goal_weight x terminal MSE"),
        ("time_cost", "tab:red", "time_penalty x E[duration]"),
        ("duration_ce_cost", "tab:orange", "child duration-1 CE"),
    ]
    available = [c for c in columns if c[0] in data and _num(data[c[0]]).notna().any()]
    if not available:
        _empty_plot(ax, "Cost-component columns are absent (older log)")
        ax.set_title(title)
        return
    d = data[data.phase == "gd"].copy() if "phase" in data else data.copy()
    d["gd_step"] = _num(d["gd_step"])
    for col, color, label in available:
        d[col] = _num(d[col])
        curve = d.dropna(subset=["gd_step", col]).groupby("gd_step")[col].median()
        if len(curve):
            ax.plot(curve.index, curve.values, color=color, lw=1.8, label=label)
    positive = pd.concat([_num(d[c]) for c, _, _ in available]).dropna()
    _log_if_positive(ax, positive)
    ax.set_xlabel("GD step")
    ax.set_ylabel("cost component (median over candidates)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)


def _recursive_plan_dirs(plans, nodes, env_dir):
    """Map (env, plan_id) to its actual parent-segment folder hierarchy."""
    plan_lookup = {
        (int(r.env), int(r.plan_id)): r for r in plans.itertuples()
    }
    node_lookup = {
        (int(r.env), int(r.node_id)): r for r in nodes.itertuples()
    }
    resolved = {}

    def resolve(env, plan_id):
        key = (env, plan_id)
        if key in resolved:
            return resolved[key]
        plan = plan_lookup[key]
        if pd.isna(plan.parent_id):
            result = env_dir
        else:
            parent = node_lookup[(env, int(plan.parent_id))]
            parent_dir = resolve(env, int(parent.plan_id))
            index = int(parent.state_index)
            end = "fin" if _truthy(parent.is_final) else str(index + 1)
            segment = f"{int(parent.depth)}_Z{index}-{int(parent.depth)}_Z{end}"
            result = parent_dir / segment
        resolved[key] = result
        return result

    for env, plan_id in plan_lookup:
        resolve(env, plan_id)
    return resolved


def _write_plan_graphs(env, plan, directory, states, opt, nodes, plt):
    directory.mkdir(parents=True, exist_ok=True)
    env_states = states[(states.env == env) & (states.plan_id == plan.plan_id)].copy()
    env_states = env_states.sort_values("state_index")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if len(env_states):
        labels = env_states["state_name"].tolist()
        costs = _cost(env_states["goal_l2"]).to_numpy()
        x = np.arange(len(labels))
        ax.plot(x, costs, color="tab:blue", marker="o", lw=2)
        for xi, yi in zip(x, costs):
            ax.annotate(f"{yi:.3g}", (xi, yi), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(x, labels)
        ax.set_ylabel("cost to hierarchy goal (summed latent MSE)")
        ax.set_xlabel("winning plan's predicted state chain")
        ax.grid(alpha=0.2)
    else:
        _empty_plot(ax, "No final state-chain rows")
    depth = int(plan.depth)
    ax.set_title(f"Plan {int(plan.plan_id)}: predicted-state cost to {depth}_Zgoal")
    fig.tight_layout()
    fig.savefig(directory / "final_plan_goal_cost.png", dpi=150)
    # Remove our superseded L2-named output on regeneration, avoiding stale
    # graphs that appear to contradict the cost-based readout.
    (directory / "final_plan_goal_distances.png").unlink(missing_ok=True)
    plt.close(fig)

    plan_opt = opt[(opt.env == env) & (opt.plan_id == plan.plan_id)].copy() if len(opt) else opt
    winner = int(plan.winner_sample)
    for filename, column, title, ylabel in [
        (
            "optimization_goal_cost.png", "goal_cost",
            f"Plan {int(plan.plan_id)}: every candidate's terminal-goal optimization",
            "terminal cost: summed latent MSE (log when positive)",
        ),
        (
            "on_manifold.png", "nn_dist",
            f"Plan {int(plan.plan_id)}: full-cache NN distance",
            "mean nearest-cache L2 over plan chunks",
        ),
        (
            "optimization_total_cost.png", "total_cost",
            f"Plan {int(plan.plan_id)}: every candidate's total optimization cost",
            "goal + expected-duration + child CE cost",
        ),
        (
            "delta_ladder.png", "delta",
            f"Plan {int(plan.plan_id)}: GD update sizes",
            "mean per-chunk ||dz|| after step clamp",
        ),
        (
            "sigma_ladder.png", "sigma",
            f"Plan {int(plan.plan_id)}: declared denoiser sigma",
            "sigma_mult x ||dz_flip|| / calib_divisor",
        ),
        (
            "z_norm.png", "z_norm",
            f"Plan {int(plan.plan_id)}: latent-norm sanity check",
            "mean per-chunk ||z||",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        _candidate_plot(ax, plan_opt, winner, column, title, ylabel)
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=150)
        plt.close(fig)
    (directory / "optimization_goal_distance.png").unlink(missing_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    _component_plot(
        ax, plan_opt,
        f"Plan {int(plan.plan_id)}: optimization cost decomposition",
    )
    fig.tight_layout()
    fig.savefig(directory / "cost_components.png", dpi=150)
    plt.close(fig)

    plan_nodes = nodes[(nodes.env == env) & (nodes.plan_id == plan.plan_id)].copy()
    plan_nodes = plan_nodes.sort_values("state_index")
    parent = "root / final task goal"
    parent_duration_lines = [
        "previous-layer predicted duration: N/A (root has no parent segment)",
    ]
    if not pd.isna(plan.parent_id):
        parent = f"refinement of parent node {int(plan.parent_id)}"
        parent_rows = nodes[
            (nodes.env == env) & (_num(nodes["node_id"]) == int(plan.parent_id))
        ]
        if len(parent_rows):
            p = parent_rows.iloc[0]
            parent_index = int(p["state_index"])
            parent_end = "fin" if _truthy(p["is_final"]) else str(parent_index + 1)
            parent = (
                f"{p['action_name']} (node {int(p['node_id'])}, "
                f"plan {int(p['plan_id'])}), "
                f"{int(p['depth'])}_Z{parent_index} → "
                f"{int(p['depth'])}_Z{parent_end}"
            )
            parent_duration_lines = [
                (
                    "previous-layer predicted duration for this ENTIRE subgoal: "
                    f"{int(p['duration'])} bundled action blocks"
                ),
                f"previous-layer raw duration argmax: {int(p['raw_duration'])}",
                f"previous-layer duration confidence: {float(p['duration_conf']):.6f}",
                (
                    "previous-layer expected duration: "
                    f"{float(p['expected_duration']):.6f} blocks"
                ),
                "the child nodes below refine that one parent segment",
            ]
    cost_split = "n/a (older log)"
    if hasattr(plan, "winner_total_cost"):
        cost_split = (
            f"{float(plan.winner_total_cost):.6g} = "
            f"goal {float(plan.winner_goal_cost):.6g} + "
            f"time {float(plan.winner_time_cost):.6g} + "
            f"duration-1 CE {float(plan.winner_duration_ce_cost):.6g}"
        )
    lines = [
        f"env: {env}", f"plan_id: {int(plan.plan_id)}", f"depth: {depth}",
        f"origin: {parent}", *parent_duration_lines,
        f"winner_sample: {winner}", f"candidates: {int(plan.num_samples)}",
        f"start_goal_cost: {float(plan.start_goal_dist) ** 2:.6g}",
        f"winner_terminal_cost: {float(plan.terminal_l2) ** 2:.6g}",
        f"winner_total_cost: {cost_split}",
        "", "winning nodes (durations predicted by THIS layer):",
    ]
    for node in plan_nodes.itertuples():
        lines.append(
            f"  {node.action_name} (#{int(node.node_id)}): "
            f"duration={int(node.duration)} raw={int(node.raw_duration)} "
            f"confidence={float(node.duration_conf):.3f} "
            f"expected={float(node.expected_duration):.3f} "
            f"nn={float(node.nn_dist):.4f} end_goal_cost={float(node.end_goal_dist) ** 2:.4f}"
        )
    (directory / "plan.txt").write_text("\n".join(lines) + "\n")


def _write_execution_graph(env, data, directory, plt):
    directory.mkdir(parents=True, exist_ok=True)
    d = data.sort_values("exec_step")
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(
        _num(d["exec_step"]), _num(d["executed_pred_cost"]),
        marker="o", label="predicted after executed block", color="tab:blue",
    )
    realized_x = _num(d["exec_step"]) - 1
    axes[0].plot(
        realized_x, _num(d["realized_prev_cost"]), marker="o",
        label="realized at next actual observation", color="tab:orange",
    )
    axes[0].set_ylabel("cost to each action's saved subgoal (summed latent MSE)")
    axes[0].set_title(f"env {env}: predicted versus realized local-subgoal cost")
    axes[0].legend(fontsize=8)
    _log_if_positive(axes[0], pd.concat([
        _num(d["executed_pred_cost"]), _num(d["realized_prev_cost"])
    ]).dropna())
    axes[0].grid(alpha=0.2)

    axes[1].plot(
        _num(d["exec_step"]), _num(d["start_subgoal_cost"]),
        marker="o", label="before action", color="gray",
    )
    axes[1].plot(
        _num(d["exec_step"]), _num(d["executed_pred_cost"]),
        marker="o", label="after action (model prediction)", color="black",
    )
    axes[1].set_ylabel("cost to current local subgoal (summed latent MSE)")
    axes[1].set_xlabel("executed action-block index")
    axes[1].set_title("Was the action predicted to approach its own subgoal?")
    axes[1].legend(fontsize=8)
    _log_if_positive(axes[1], pd.concat([
        _num(d["start_subgoal_cost"]), _num(d["executed_pred_cost"])
    ]).dropna())
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(directory / "closed_loop.png", dpi=150)
    plt.close(fig)


def _write_polish_graph(env, action, all_actions, polish, polish_samples, directory, plt):
    directory.mkdir(parents=True, exist_ok=True)
    p = polish[
        (polish.env == env)
        & (_num(polish["node_id"]) == int(action.node_id))
        & (_num(polish["exec_step"]) == int(action.exec_step))
    ].copy() if len(polish) else polish
    ps = polish_samples[
        (polish_samples.env == env)
        & (_num(polish_samples["node_id"]) == int(action.node_id))
        & (_num(polish_samples["exec_step"]) == int(action.exec_step))
    ].copy() if len(polish_samples) else polish_samples
    fig, axes = plt.subplots(2, 1, figsize=(9, 8))
    ax = axes[0]
    ax.scatter([-2], [action.latent_cost], marker="s", s=80,
               color="tab:blue", label="optimized saved latent", zorder=5)
    ax.scatter([-1], [action.decode_cost], marker="D", s=60,
               color="tab:red", label="NN-snapped decode", zorder=5)
    final_x = 0
    if len(p):
        p["step"] = _num(p["step"])
        p["polish_cost"] = _num(p["cost_min"]).clip(lower=0)
        p = p.dropna(subset=["step", "polish_cost"]).sort_values("step")
    if len(ps):
        ps["step"] = _num(ps["step"])
        ps["cost"] = _num(ps["cost"])
        for sample, curve in ps.groupby("sample"):
            ax.plot(curve["step"], curve["cost"], color="0.6", alpha=0.3,
                    lw=0.7, label="all polish candidates" if sample == 0 else None)
    if len(p):
        ax.plot(p["step"], p["polish_cost"], marker="o", ms=3,
                color="tab:green", label="best polish candidate")
        final_x = float(p["step"].max()) + 1
    ax.scatter([final_x], [action.polished_cost], marker="*", s=140,
               color="tab:green", label="full polished chunk", zorder=6)
    ax.scatter([final_x], [action.executed_pred_cost], marker="o", s=60,
               facecolors="none", edgecolors="black", linewidths=2,
               label="executed one-block prefix", zorder=6)
    _log_if_positive(ax, np.concatenate([
        np.asarray([action.latent_cost, action.decode_cost,
                    action.polished_cost, action.executed_pred_cost], dtype=float),
        p["polish_cost"].to_numpy() if len(p) else np.asarray([]),
    ]))
    ax.set_xlabel("local raw-action polish step")
    ax.set_ylabel("cost to saved local subgoal (summed latent MSE)")
    ax.set_title(
        f"action {int(action.exec_step)} / node {int(action.node_id)}: "
        "latent → NN → polish"
    )
    # legend outside the axes so it can't cover the snap/polish markers
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5),
              borderaxespad=0.0)
    ax.grid(alpha=0.2)

    # The current row's realized_prev_cost belongs to the PREVIOUS action.
    # Find the later row explicitly attributed to this node instead.
    next_rows = all_actions[_num(all_actions["realized_for_node"]) == int(action.node_id)]
    realized = (
        float(next_rows.iloc[0]["realized_prev_cost"]) if len(next_rows) else np.nan
    )
    labels = ["before action", "predicted after\nexecuted prefix"]
    values = [float(action.start_subgoal_cost), float(action.executed_pred_cost)]
    colors = ["gray", "black"]
    if np.isfinite(realized):
        labels.append("realized at next\nactual observation")
        values.append(realized)
        colors.append("tab:orange")
    axes[1].bar(labels, values, color=colors)
    for i, value in enumerate(values):
        axes[1].annotate(f"{value:.4g}", (i, value), ha="center", va="bottom")
    axes[1].set_ylabel("cost to this action's saved subgoal (summed latent MSE)")
    axes[1].set_title("Local progress and closed-loop model error")
    _log_if_positive(axes[1], values)
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(directory / "polish.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _detailed_graphs(log_dir, out, events, execute, plt):
    """Per-env closed-loop, recursive plan, and per-action polish graphs."""
    plans = _read_optional(log_dir / "plans.csv")
    nodes = _read_optional(log_dir / "plan_nodes.csv")
    states = _read_optional(log_dir / "plan_states.csv")
    opt = _read_optional(log_dir / "optimization_samples.csv")
    polish = _read_optional(log_dir / "polish_steps.csv")
    polish_samples = _read_optional(log_dir / "polish_samples.csv")
    if len(opt):
        opt["goal_cost"] = _cost(opt["goal_l2"])
    detailed_ready = all(len(x) for x in (plans, nodes, states))
    if not detailed_ready:
        print(
            "[graph_latent_hierarchical] detailed plan CSVs absent; "
            "writing per-env execution/polish graphs only"
        )

    for env in sorted(execute.env.unique()):
        env = int(env)
        env_dir = out / f"env_{env}"
        env_execute = execute[execute.env == env].copy()
        _write_execution_graph(env, env_execute, env_dir, plt)
        for action in env_execute.itertuples():
            _write_polish_graph(
                env, action, env_execute, polish, polish_samples,
                env_dir / "polishing" / f"action_{int(action.exec_step)}", plt,
            )
        if not detailed_ready:
            continue
        env_plans = plans[plans.env == env]
        env_nodes = nodes[nodes.env == env]
        directories = _recursive_plan_dirs(env_plans, env_nodes, env_dir)
        for plan in env_plans.itertuples():
            _write_plan_graphs(
                env, plan, directories[(env, int(plan.plan_id))],
                states, opt, nodes, plt,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    log_dir = _resolve(args.log_dir)
    out = args.out or log_dir / "graphs"
    out.mkdir(parents=True, exist_ok=True)

    events = pd.read_csv(log_dir / "hierarchy_events.csv")
    execute = events[events.event.isin(["execute", "execute_fallback"])].copy()
    envs = sorted(execute.env.unique())
    assert len(execute), "log contains no executed action blocks"
    # CSV schemas stay backward-compatible; every goal/subgoal graph uses the
    # actual planning objective, summed latent MSE == squared endpoint L2.
    for distance, cost in [
        ("start_subgoal_dist", "start_subgoal_cost"),
        ("latent_dist", "latent_cost"),
        ("decode_dist", "decode_cost"),
        ("polished_dist", "polished_cost"),
        ("executed_pred_dist", "executed_pred_cost"),
        ("realized_prev_dist", "realized_prev_cost"),
    ]:
        execute[cost] = _cost(execute[distance])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. The key closed-loop check: model-predicted error immediately after the
    # action versus realized error at the next actual observation. Realized row
    # k describes action k-1, hence the x shift.
    fig, ax = plt.subplots(figsize=(8, 4))
    _env_lines(ax, execute, "exec_step", "executed_pred_cost", envs)
    _median_curve(ax, execute, "exec_step", "executed_pred_cost",
                  "predicted after executed block", "tab:blue")
    realized = execute.copy()
    realized["exec_step"] = _num(realized["exec_step"]) - 1
    _median_curve(ax, realized, "exec_step", "realized_prev_cost",
                  "realized at next real observation", "tab:orange")
    ax.set_yscale("log")
    ax.set_xlabel("executed action-block index")
    ax.set_ylabel("cost to saved subgoal (summed latent MSE, log)")
    ax.set_title("Subgoal cost: predicted versus realized")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "subgoal_error.png", dpi=150)
    plt.close(fig)

    # 1b. Pooled local-progress/accuracy summary across every environment and
    # executed leaf. Realized values arrive on the following event row, but as
    # a marginal distribution they can be pooled directly; paired ratios below
    # explicitly shift them back to the action they belong to.
    stage_series = [
        ("before action", _num(execute["start_subgoal_cost"])),
        ("imagined after\nexecuted block", _num(execute["executed_pred_cost"])),
        ("realized after\nexecuted block", _num(execute["realized_prev_cost"])),
    ]
    stage_values = []
    stage_labels = []
    for label, series in stage_series:
        values = series.to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        if len(values):
            stage_values.append(values)
            stage_labels.append(f"{label}\nn={len(values)}")
    if stage_values:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.boxplot(stage_values, showmeans=True)
        ax.set_xticks(np.arange(1, len(stage_labels) + 1), stage_labels)
        ax.set_yscale("log")
        ax.set_ylabel("cost to each action's saved local subgoal (summed latent MSE, log)")
        ax.set_title("Local progress and closed-loop accuracy — all envs and leaf blocks")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "local_progress_accuracy.png", dpi=150)
        plt.close(fig)

    # 2. Delivery decomposition from the actual start state. All four curves
    # are model predictions; only subgoal_error.png contains realized error.
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, label, color in [
        ("latent_cost", "saved latent", "tab:blue"),
        ("decode_cost", "NN decode", "tab:red"),
        ("polished_cost", "full polished chunk", "tab:green"),
        ("executed_pred_cost", "executed one-block prefix", "black"),
    ]:
        _median_curve(ax, execute, "exec_step", col, label, color)
    ax.set_yscale("log")
    ax.set_xlabel("executed action-block index")
    ax.set_ylabel("cost to saved subgoal (summed latent MSE, log)")
    ax.set_title("Latent -> snap -> polish delivery cost (median across envs)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "decode_polish_error.png", dpi=150)
    plt.close(fig)

    # 3. Duration and depth are discrete execution metadata, not distances.
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    _median_curve(ax=axes[0], df=execute, xcol="exec_step", ycol="duration",
                  label="latent-head duration", color="tab:blue")
    _median_curve(ax=axes[0], df=execute, xcol="exec_step", ycol="decoded_length",
                  label="decoded chunk length", color="tab:red")
    axes[0].axhline(1, color="gray", ls="--", lw=1, label="duration 1")
    axes[0].set_ylabel("blocks")
    axes[0].set_title("Executed-leaf duration")
    axes[0].legend(fontsize=8)
    _env_lines(axes[1], execute, "exec_step", "depth", envs)
    _median_curve(axes[1], execute, "exec_step", "depth", "median depth", "black")
    axes[1].set_ylabel("hierarchy depth")
    axes[1].set_xlabel("executed action-block index")
    axes[1].set_title("Depth of the segment supplying each action")
    fig.tight_layout()
    fig.savefig(out / "duration_depth.png", dpi=150)
    plt.close(fig)

    # 4. Optimization behavior by depth, without adding diagnostic rollouts.
    opt_path = log_dir / "optimization_steps.csv"
    if opt_path.exists():
        opt = pd.read_csv(opt_path)
        gd = opt[opt.phase == "gd"]
        if len(gd):
            fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
            for depth, d in gd.groupby("depth"):
                _median_curve(axes[0], d, "gd_step", "terminal_min",
                              f"depth {int(depth)}", plt.cm.tab10(int(depth) % 10))
                _median_curve(axes[1], d, "gd_step", "expected_duration",
                              f"depth {int(depth)}", plt.cm.tab10(int(depth) % 10))
            axes[0].set_yscale("log")
            axes[0].set_ylabel("terminal cost: summed latent MSE (log)")
            axes[0].set_title("Latent optimization by hierarchy depth")
            axes[0].legend(fontsize=8)
            axes[1].axhline(1, color="gray", ls="--", lw=1)
            axes[1].set_ylabel("mean expected duration")
            axes[1].set_xlabel("GD step within each cached plan")
            fig.tight_layout()
            fig.savefig(out / "refinement_optimization.png", dpi=150)
            plt.close(fig)

        # Cohort versions of the flat latent-GD diagnostics. Per-candidate
        # counterparts live in each recursive plan directory.
        component_cols = [
            c for c in ("total_mean", "goal_mean", "time_mean")
            if c in gd and _num(gd[c]).notna().any()
        ]
        if component_cols:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for col, color, label in [
                ("total_mean", "black", "total"),
                ("goal_mean", "tab:blue", "goal"),
                ("time_mean", "tab:red", "expected-duration penalty"),
            ]:
                if col in component_cols:
                    _median_curve(ax, gd, "gd_step", col, label, color, marker="")
            ax.set_yscale("log")
            ax.set_xlabel("GD step within each cached plan")
            ax.set_ylabel("mean cost component (median across plans)")
            ax.set_title("Hierarchical optimization cost decomposition")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / "cost_components.png", dpi=150)
            plt.close(fig)

        for filename, phase, col, ylabel, title in [
            ("delta_ladder.png", "gd", "delta_mean",
             "mean per-chunk ||dz|| after step clamp", "GD update sizes"),
            ("sigma_ladder.png", "denoise", "sigma",
             "declared sigma", "Denoiser sigma ladder"),
            ("z_norm.png", "gd", "z_norm_mean",
             "mean per-chunk ||z||", "Latent-norm sanity check"),
        ]:
            if col not in opt:
                continue
            d = opt[(opt.phase == phase) & _num(opt[col]).notna()]
            if not len(d):
                continue
            fig, ax = plt.subplots(figsize=(8, 4))
            for depth, group in d.groupby("depth"):
                _median_curve(
                    ax, group, "gd_step", col, f"depth {int(depth)}",
                    plt.cm.tab10(int(depth) % 10), marker="",
                )
            if filename == "delta_ladder.png":
                ax.axhline(0.4, color="orange", ls="--", lw=1, label="r* ~0.4")
            ax.set_xlabel("optimization step within each cached plan")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / filename, dpi=150)
            plt.close(fig)

    polish_path = log_dir / "polish_steps.csv"
    if polish_path.exists():
        polish = pd.read_csv(polish_path)
        if len(polish):
            fig, ax = plt.subplots(figsize=(8, 4))
            for depth, d in polish.groupby("depth"):
                _median_curve(ax, d, "step", "cost_min", f"depth {int(depth)}",
                              plt.cm.tab10(int(depth) % 10))
            ax.set_yscale("log")
            ax.set_xlabel("local action-polish step")
            ax.set_ylabel("local-subgoal cost, best candidate (summed latent MSE, log)")
            ax.set_title("Local polish trajectories")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out / "polish_curve.png", dpi=150)
            plt.close(fig)

    # Deeply navigable per-environment views. Existing aggregate plots above
    # remain useful for cohort comparisons; these expose the actual tree.
    _detailed_graphs(log_dir, out, events, execute, plt)

    fallback = execute[execute.event == "execute_fallback"]
    realized_pairs = execute[["env", "exec_step", "realized_prev_cost"]].copy()
    realized_pairs["exec_step"] = _num(realized_pairs["exec_step"]) - 1
    realized_pairs = realized_pairs.rename(
        columns={"realized_prev_cost": "paired_realized_cost"}
    )
    paired = execute[["env", "exec_step", "executed_pred_cost"]].merge(
        realized_pairs, on=["env", "exec_step"], how="inner"
    )
    paired["executed_pred_cost"] = _num(paired["executed_pred_cost"])
    paired["paired_realized_cost"] = _num(paired["paired_realized_cost"])
    paired = paired[
        np.isfinite(paired["paired_realized_cost"])
        & np.isfinite(paired["executed_pred_cost"])
        & (paired["executed_pred_cost"] > 0)
    ]
    accuracy_ratio = (
        paired["paired_realized_cost"] / paired["executed_pred_cost"]
    )
    lines = [
        f"log_dir: {log_dir}",
        f"environments: {len(envs)}",
        f"executed blocks: {len(execute)}",
        f"coarse plans: {(events.event == 'coarse_plan').sum()}",
        f"cached refinement plans: {(events.event == 'refine_plan').sum()}",
        f"duration-1 executions: {(execute.event == 'execute').sum()}",
        f"max-depth fallbacks: {len(fallback)} ({100 * len(fallback) / len(execute):.1f}%)",
        f"hierarchies exhausted: {int(execute.done.astype(bool).sum())}",
        "detailed views: env_N/closed_loop.png, env_N/polishing/action_N/polish.png",
        "recursive plans: env_N/<parent_Zi-parent_Zj>/... (root plans in env_N/)",
        "",
        "Subgoal cost (summed latent MSE):",
        f"  predicted executed prefix: {_stats(execute.executed_pred_cost)}",
        f"  realized next observation: {_stats(execute.realized_prev_cost)}",
        f"  saved latent from actual start: {_stats(execute.latent_cost)}",
        f"  NN decode: {_stats(execute.decode_cost)}",
        f"  full polished chunk: {_stats(execute.polished_cost)}",
        "",
        "Local progress / accuracy (pooled; see local_progress_accuracy.png):",
        f"  before action: {_stats(execute.start_subgoal_cost)}",
        f"  imagined after executed block: {_stats(execute.executed_pred_cost)}",
        f"  realized after executed block: {_stats(execute.realized_prev_cost)}",
        f"  paired realized / imagined cost ratio: {_stats(accuracy_ratio)}",
        "",
        "Local subgoal MSE:",
        f"  pre-polish: {_stats(execute.cost_pre)}",
        f"  post-polish: {_stats(execute.cost_post)}",
        "",
        "Per environment:",
    ]
    for env in envs:
        d = execute[execute.env == env]
        lines.append(
            f"  env {int(env):03d}: blocks={len(d)} max_depth={int(d.depth.max())} "
            f"fallbacks={(d.event == 'execute_fallback').sum()} "
            f"median_pred_cost={_num(d.executed_pred_cost).median():.4f} "
            f"last_realized_cost={_num(d.realized_prev_cost).dropna().iloc[-1] if d.realized_prev_cost.notna().any() else float('nan'):.4f}"
        )
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\ngraphs written to {out}")


if __name__ == "__main__":
    main()
