"""sampleLogger.py — per-sample diagnostic capture for solver evals.

Streams raw per-sample data to disk WHILE the run is going (append-per-event,
crash-safe), one folder per eval sample:

    <run_dir>/samples/
        run_meta.json                 action_block, return_blocks, level table
        ep_000/
            meta.json                 dataset_ep, start_idx, goal state, success, ...
            video.mp4                 copied here by the eval after the run
            steps.csv                 one row per executed env frame:
                                      t, terminated, raw action, raw state/proprio
            replans.csv               one row per solve() call:
                                      replan_k, t_block, H_k, n_fine, wall_s,
                                      per-level elite costs (level_costs, previously
                                      returned by the solver but DROPPED by the eval)
            plans.csv                 the FULL winner plan per replan (incl. the
                                      never-executed tail): replan_k, t_block, dims
            latents.csv               one row per latent vector:
                                      kind (goal|obs|plan), level, node, replan_k,
                                      t_block, d0..d191
            graphs/                   filled by graph_samples.py after the run

Design rules:
  - RAW values only. Distances (to goal, planned-vs-actual drift, ...) are
    derived post-hoc by graph_samples.py, so new questions don't need re-runs.
  - kind='obs'  : encode(fresh observation) at a replan — the REAL trajectory.
    kind='plan' : winner-rollout latents from the current replan — the IMAGINED
                  trajectory (per level model, per node, block-stamped).
    kind='goal' : encode(goal) per level model (logged once per sample).
  - All block times are absolute episode blocks: replan k starts at block
    k * return_blocks; a plan latent j chunks in sits at t_block + (j+1)*g.

The capture function mirrors hierarchicalSolver/costs.py preprocessing
(expand_info / encode_obs / encode_goal / node_latents) but re-implements the
five lines inline — deliberately NO import of the hierarchicalSolver package
(cluster import incident 2026-10-10; the logger must stay dependency-light).
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

FLOAT_FMT = "%.6e"


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------


class SampleLogger:
    """Append-only per-sample CSV writer. Construct once per run."""

    def __init__(self, root, action_block: int, return_blocks: int | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.action_block = int(action_block)
        self.return_blocks = return_blocks
        self._goal_logged = set()       # (env, level) already have a goal row
        self._meta = {}                 # env -> dict (written at finalize)
        self._header_written = set()    # file paths with header written
        run_meta = {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "action_block": self.action_block,
            "return_blocks": return_blocks,
        }
        (self.root / "run_meta.json").write_text(json.dumps(run_meta, indent=2))

    # -- static run info --

    def set_levels(self, levels):
        """levels: list of dicts {level, name, model_tag, g} — the hierarchy."""
        rm = json.loads((self.root / "run_meta.json").read_text())
        rm["levels"] = levels
        (self.root / "run_meta.json").write_text(json.dumps(rm, indent=2))

    def set_episode_meta(self, env: int, dataset_ep, start_idx):
        self._dir(env)
        self._meta.setdefault(env, {}).update(
            {"env_idx": int(env), "dataset_ep": int(dataset_ep),
             "start_idx": int(start_idx)}
        )

    # -- streaming writers --

    def _dir(self, env: int) -> Path:
        d = self.root / f"ep_{int(env):03d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _append(self, path: Path, header: list[str], row: list):
        with path.open("a", newline="") as f:
            w = csv.writer(f)
            if path not in self._header_written:
                if path.stat().st_size == 0:
                    w.writerow(header)
                self._header_written.add(path)
            w.writerow(row)

    def log_goal_state(self, env: int, goal_state=None, goal_proprio=None):
        """Called by the policy on the first step of each env."""
        m = self._meta.setdefault(env, {})
        if goal_state is not None:
            m["goal_state"] = _to_list(goal_state)
        if goal_proprio is not None:
            m["goal_proprio"] = _to_list(goal_proprio)

    def log_step(self, env: int, t: int, action, state=None, proprio=None,
                 terminated: bool = False):
        """One row per env frame: raw action + raw state/proprio."""
        a = _to_list(action)
        s = _to_list(state) if state is not None else []
        p = _to_list(proprio) if proprio is not None else []
        header = (["t", "terminated"] + [f"a{i}" for i in range(len(a))]
                  + [f"s{i}" for i in range(len(s))]
                  + [f"p{i}" for i in range(len(p))])
        self._append(self._dir(env) / "steps.csv", header,
                     [int(t), int(bool(terminated))] + a + s + p)

    def log_replan(self, env: int, k: int, t_block: int, H_k: int,
                   n_fine: int, wall_s: float, level_costs: dict):
        keys = sorted(level_costs)
        header = (["replan_k", "t_block", "H_k", "n_fine", "wall_s"]
                  + [f"cost_L{d}" for d in keys])
        self._append(self._dir(env) / "replans.csv", header,
                     [int(k), int(t_block), int(H_k), int(n_fine),
                      FLOAT_FMT % wall_s]
                     + [FLOAT_FMT % float(level_costs[d]) for d in keys])

    def log_plan(self, env: int, k: int, t_block: int, actions: np.ndarray):
        """Full winner plan (T, A) in blocks — incl. the unexecuted tail."""
        actions = np.asarray(actions, dtype=np.float32)
        header = (["replan_k", "t_block"]
                  + [f"a{i}" for i in range(actions.shape[-1])])
        path = self._dir(env) / "plans.csv"
        with path.open("a", newline="") as f:
            w = csv.writer(f)
            if path not in self._header_written:
                if path.stat().st_size == 0:
                    w.writerow(header)
                self._header_written.add(path)
            for j in range(actions.shape[0]):
                w.writerow([int(k), int(t_block) + j]
                           + [FLOAT_FMT % v for v in actions[j]])

    def log_goal_latent(self, env: int, level: int, level_tag: str, vec):
        """encode(goal) — logged once per (env, level)."""
        if (env, level) in self._goal_logged:
            return
        self._goal_logged.add((env, level))
        self._write_latents(env, "goal", level, level_tag, k=-1, node=-1,
                            t_block=-1, stride=0,
                            mat=np.asarray(vec, dtype=np.float32)[None, :])

    def log_latents(self, env: int, kind: str, level: int, level_tag: str,
                    k: int, node: int, t_block: int, stride: int, mat):
        """mat: (M, D) latents at blocks t_block + (j+1)*stride, j = 0..M-1.

        For kind='obs' pass stride=0, t_block=block of the observation and a
        (1, D) matrix. kind in {'obs', 'plan'} (goals go via log_goal_latent).
        """
        self._write_latents(env, kind, level, level_tag, k, node, t_block,
                            stride, np.asarray(mat, dtype=np.float32))

    def _write_latents(self, env, kind, level, level_tag, k, node, t_block,
                       stride, mat):
        assert mat.ndim == 2, f"latents must be (M, D), got {mat.shape}"
        M, D = mat.shape
        header = (["kind", "level", "node", "replan_k", "t_block"]
                  + [f"d{i}" for i in range(D)])
        path = self._dir(env) / "latents.csv"
        with path.open("a", newline="") as f:
            w = csv.writer(f)
            if path not in self._header_written:
                if path.stat().st_size == 0:
                    w.writerow(header)
                self._header_written.add(path)
            for j in range(M):
                tj = int(t_block) if stride == 0 else int(t_block) + (j + 1) * stride
                w.writerow([kind, level_tag, int(node), int(k), tj]
                           + [FLOAT_FMT % v for v in mat[j]])

    # -- finalize --

    def finalize(self, env: int, success: bool, extra: dict | None = None):
        m = self._meta.setdefault(env, {})
        m["success"] = bool(success)
        if extra:
            m.update(extra)
        (self._dir(env) / "meta.json").write_text(json.dumps(m, indent=2))


def _to_list(x) -> list:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1).tolist()


# ---------------------------------------------------------------------------
# model-facing capture (SelfPaced wrapper hook)
# ---------------------------------------------------------------------------
# The five helpers below mirror hierarchicalSolver/costs.py EXACTLY
# (expand_info / encode_obs / encode_goal / node_latents). Re-implemented
# inline on purpose: no package import.


def _move_info(info: dict, model) -> dict:
    """Solver-style device/dtype move; drops private ('_...') keys."""
    try:
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
    except StopIteration:
        device, dtype = "cpu", torch.float32
    out = {}
    for key, value in info.items():
        if str(key).startswith("_"):
            continue
        if torch.is_tensor(value):
            out[key] = value.to(
                device=device,
                dtype=dtype if value.is_floating_point() else None,
            )
        else:
            out[key] = value
    return out


def _expand_info(info: dict, N: int, S: int) -> dict:
    out = {}
    for key, value in info.items():
        if torch.is_tensor(value):
            assert value.shape[0] == N
            out[key] = value.unsqueeze(1).expand(N, S, *value.shape[1:])
        else:
            out[key] = value
    return out


def _encode_obs(model, info: dict, N: int) -> torch.Tensor:
    expanded = _expand_info(info, N, 1)
    initial = {k: v[:, 0] for k, v in expanded.items() if torch.is_tensor(v)}
    initial.pop("action", None)
    encoded = model.encode(initial)
    return encoded["emb"][:, -1, :]                              # (N, D)


def _encode_goal(model, info: dict, N: int) -> torch.Tensor:
    expanded = _expand_info(info, N, 1)
    goal = {k: v[:, 0] for k, v in expanded.items() if torch.is_tensor(v)}
    goal["pixels"] = goal["goal"]
    for key in list(goal.keys()):
        if key.startswith("goal_"):
            goal[key[len("goal_"):]] = goal.pop(key)
    goal.pop("action", None)
    encoded = model.encode(goal)
    return encoded["emb"][:, -1, :]                              # (N, D)


def _roll_latents(model, info: dict, actions: torch.Tensor, g: int):
    """Roll actions (N, T, A) from the encoded obs; (N, T//g, D) latents."""
    full = actions.unsqueeze(1)                                  # (N,1,T,A)
    out = model.rollout(_expand_info(info, actions.shape[0], 1),
                        full, steps_per_chunk=g)
    return out["predicted_emb"][:, 0]                            # (N,T//g,D)


def capture_selfpaced_replan(logger: SampleLogger, wrapper, info: dict,
                             env_idx: list, full: torch.Tensor, k: int,
                             n_fine: int, out: dict, wall_s: float) -> None:
    """Capture one SelfPaced replan: encodes + winner-rollout latents.

    Called from SelfPacedHierarchicalSolver.solve AFTER inner.solve and BEFORE
    the plan is truncated to return_blocks — `full` (B, H_k, adim) still holds
    the unexecuted tail. Re-rolls the winner plan per node through each
    level's own model (S=1 — negligible next to CEM's num_samples x n_steps),
    reproducing exactly what each node optimized (obs conditioning: node i at
    depth d rolled [prefix | winner] = full[:, :i*commit[d] + plan[d]]).

    Logs per env: obs + goal encodes per level, per-node plan latents
    (block-stamped), the full plan actions, and the per-level elite costs
    (level_costs — computed by the solver but previously dropped).
    """
    inner = wrapper._inner
    rb = int(wrapper.return_blocks)
    t0 = int(k) * rb                          # absolute episode block
    B = full.shape[0]
    assert B == len(env_idx)

    with torch.no_grad():
        for d in range(inner.n_levels):
            model = inner.level_models[d]
            g = int(inner.g[d])
            name = inner.names[d] if hasattr(inner, "names") else f"L{d}"
            level_tag = f"L{d}:{name}"
            infom = _move_info(info, model)

            z_obs = _encode_obs(model, infom, B)                # (B,D)
            z_goal = _encode_goal(model, infom, B)              # (B,D)
            for r, e in enumerate(env_idx):
                logger.log_latents(e, "obs", d, level_tag, k=k, node=-1,
                                   t_block=t0, stride=0,
                                   mat=z_obs[r : r + 1].float().cpu().numpy())
                logger.log_goal_latent(e, d, level_tag,
                                       z_goal[r].float().cpu().numpy())

            # winner rollout per node (prefix = previous nodes' commits)
            C, P = int(inner.commit[d]), int(inner.plan[d])
            for i in range(int(inner.n_nodes[d])):
                start = i * C
                seg = full[:, : start + P].to(
                    device=z_obs.device, dtype=z_obs.dtype
                )
                lat = _roll_latents(model, infom, seg, g)       # (B,(start+P)//g,D)
                own = lat[:, start // g :]                      # this node's latents
                for r, e in enumerate(env_idx):
                    logger.log_latents(e, "plan", d, level_tag, k=k, node=i,
                                       t_block=t0 + start, stride=g,
                                       mat=own[r].float().cpu().numpy())

    # replan row + full plan (CPU, no model work)
    level_costs = out.get("level_costs", {})
    for r, e in enumerate(env_idx):
        per_level = {d: level_costs[d][r] for d in sorted(level_costs)}
        logger.log_replan(e, k, t0, H_k=int(inner.planning_horizon),
                          n_fine=int(n_fine), wall_s=wall_s,
                          level_costs=per_level)
        logger.log_plan(e, k, t0, full[r].float().cpu().numpy())
