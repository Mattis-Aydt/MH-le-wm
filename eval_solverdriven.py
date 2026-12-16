"""eval_solverdriven.py — solver-driven replanning eval (solver decides plan length + done).

Identical harness to eval_solver.py (dataset replay, callables, per-step success
check via env termination, panel videos, run dirs, cost logging) — the ONLY
change is WHO owns the replanning schedule:

  eval_solver.py:  PlanConfig fixes horizon + receding_horizon; WorldModelPolicy
                   slices every plan to receding_horizon blocks.
  here:            no planning horizon in the eval at all. The solver gets only
                   the EVAL BUDGET (max env steps). Each solve() call returns as
                   many blocks as the SOLVER decides; the policy queues ALL of
                   them (flattened x action_block into env frames), and the next
                   solve() happens — from the actual fresh observation — when a
                   buffer runs empty. Loop ends when the budget is exhausted
                   (world.evaluate max_steps) or every env terminated.
                   Success is checked per env step exactly as before
                   (episode_successes |= terminateds inside world.evaluate).

ASSUMED SOLVER INTERFACE ("SelfPaced"; implemented by selfPacedHierarchicalCEM.py,
which wraps the UNCHANGED HierarchicalCEM):

  configure(action_space, n_envs, config)
      config = SolverDrivenConfig: eval_budget (frames), budget_blocks,
      action_block — the ONLY hard limit. `horizon` exists solely so current
      solvers (which read config.horizon) can still attach for smoke tests.
  solve(info_dict, init_action=None) -> dict with
      'actions': (B, T_k, action_block*act_dim) CPU — T_k is CHOSEN BY THE
                 SOLVER (SelfPaced wrapper: its config's `return_blocks`).
                 This script does not care about the value.
      'costs':   per-env list (logging, as before).
  info_dict carries `_env_idx` (long tensor of pool env indices) so solvers
  can keep per-env state (replan counters, plan caches, frozen-level subgoal
  caches) across calls even after envs drop out of the replan batch.

  DONE = the env's own success metric (terminated), checked continuously by
  the world loop — exactly like the normal eval. There is deliberately NO
  solver/model-side done check; the solver just plans. (The policy still
  honors an optional 'done' key for future use, default: never set.)

Diagnostics added to the report: per-episode replan count + plan lengths
(blocks) and solver-done flag; summary with replan-count stats and the
done x success crosstab (premature-done claims vs silent successes).

Hookup: configs live in config/eval_selfPaced/ (own config root):
pusht.yaml, solver in
config/eval_selfPaced/solver/ (selfPacedHier.yaml).
The `horizon` field of SolverDrivenConfig is a compatibility shim for
old-interface solvers: plan_config.horizon (blocks) is forwarded so their
configure() finds its usual mandate; the SelfPaced wrapper ignores it.
"""

import os

os.environ["MUJOCO_GL"] = "egl"

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm
from stable_worldmodel.solver import Solver


# ---------------------------------------------------------------------------
# config + policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SolverDrivenConfig:
    """What the solver sees. No planning horizon, no receding horizon — only
    the budget. `horizon` is a compatibility shim for current solvers."""

    eval_budget: int          # FRAMES — the only hard limit
    action_block: int = 5     # frameskip (env frames per action block)
    horizon: int | None = None  # blocks; read by CURRENT solvers (smoke tests)
    history_len: int = 1

    @property
    def budget_blocks(self) -> int:
        """Budget in action blocks (ceil)."""
        return -(-self.eval_budget // self.action_block)


def _row(x, i):
    """Row i of a (B, ...) tensor/ndarray, or None."""
    if x is None:
        return None
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x)[i]


class SolverDrivenPolicy(swm.policy.BasePolicy):
    """WorldModelPolicy without the fixed receding schedule.

    Queues the solver's ENTIRE returned plan (whatever length the solver
    chose), replans an env from the fresh observation when its buffer runs
    empty, and stops replanning envs the solver flagged done (holds their
    last action). Never warm-starts (init_action=None): every solve() is a
    clean read of the actual state.
    """

    def __init__(self, solver, config: SolverDrivenConfig,
                 process=None, transform=None, sample_logger=None,
                 dense_obs=False, **kwargs):
        super().__init__(**kwargs)
        self.type = "solver_driven"
        self.cfg = config
        self.solver = solver
        self.process = process or {}
        self.transform = transform or {}
        self.sample_logger = sample_logger  # SampleLogger | None (per-sample CSVs)
        self.dense_obs = dense_obs   # encode obs at block boundaries + arrivals
        self._buffers = None      # per-env deque of env-frame actions (normalized)
        self._done = None         # per-env bool: solver claimed goal reached
        self._last = None         # per-env last executed action (hold for done envs)
        self.replan_log = None    # per-env list of plan lengths in BLOCKS
        self._t = None            # per-env executed-frame counter (logging)
        self._dead_logged = None  # per-env: terminal row already logged
        self._goal_logged = None  # per-env: goal state already logged

    def _dense_levels(self):
        """(level, tag, model) triples for dense obs encodes — the hierarchy's
        per-level models if present, else the solver's single model."""
        inner = getattr(self.solver, "_inner", None)
        if inner is not None and hasattr(inner, "level_models"):
            names = getattr(inner, "names", None) or [
                f"L{d}" for d in range(inner.n_levels)
            ]
            return [
                (d, f"L{d}:{names[d]}", inner.level_models[d])
                for d in range(inner.n_levels)
            ]
        model = getattr(self.solver, "model", None)
        return [(0, "L0:model", model)] if model is not None else []

    def set_env(self, env):
        self.env = env
        n_envs = getattr(env, "num_envs", 1)
        self.solver.configure(
            action_space=env.action_space, n_envs=n_envs, config=self.cfg
        )
        self._buffers = [deque() for _ in range(n_envs)]
        self._done = np.zeros(n_envs, dtype=bool)
        self._last = [None] * n_envs
        self.replan_log = [[] for _ in range(n_envs)]
        self._t = np.zeros(n_envs, dtype=int)
        self._dead_logged = np.zeros(n_envs, dtype=bool)
        self._goal_logged = np.zeros(n_envs, dtype=bool)
        assert isinstance(self.solver, Solver), (
            "Solver must implement the Solver protocol"
        )

    def get_action(self, info_dict, **kwargs):
        assert hasattr(self, "env"), "Environment not set for the policy"

        info_dict = self._prepare_info(info_dict)
        n_envs = self.env.num_envs

        needs_flush = info_dict.pop("_needs_flush", None)
        if needs_flush is not None:  # episodic mode only; dataset eval is 'wait'
            reset_idx = [i for i in range(n_envs) if needs_flush[i]]
            for i in reset_idx:
                self._buffers[i].clear()
                self._done[i] = False
                self._last[i] = None
            # Optional solver hook for persistent per-episode state. Existing
            # solvers do not implement it and keep their previous behavior.
            reset = getattr(self.solver, "reset", None)
            if reset_idx and callable(reset):
                reset(reset_idx)

        terminated = info_dict.get("terminated")
        dead = (
            np.asarray(terminated, dtype=bool)
            if terminated is not None
            else np.zeros(n_envs, dtype=bool)
        )

        # replan = buffer empty AND alive AND not solver-done
        replan_idx = [
            i
            for i in range(n_envs)
            if len(self._buffers[i]) == 0 and not dead[i] and not self._done[i]
        ]

        if replan_idx:
            idx_tensor = torch.as_tensor(replan_idx, dtype=torch.long)
            sliced = {}
            for k, v in info_dict.items():
                if torch.is_tensor(v):
                    sliced[k] = v[idx_tensor]
                elif isinstance(v, np.ndarray):
                    sliced[k] = v[replan_idx]
                elif isinstance(v, list):
                    sliced[k] = [v[i] for i in replan_idx]
                else:
                    sliced[k] = v

            # env identity for solver-side per-env state (replan counters,
            # plan caches, future frozen-level subgoal caches). SelfPaced
            # wrappers pop it before touching the model; old-interface solvers
            # simply carry it along harmlessly.
            sliced["_env_idx"] = idx_tensor

            outputs = self.solver(sliced)  # no init_action: no warm start
            actions = outputs["actions"]          # (B, T_k, block_adim) — T_k = solver's choice
            B, T_k = actions.shape[0], actions.shape[1]
            assert B == len(replan_idx)
            done = outputs.get("done")
            done = (
                np.asarray(done, dtype=bool)
                if done is not None
                else np.zeros(B, dtype=bool)
            )
            assert done.shape == (B,)

            plan = actions.reshape(B, T_k * self.cfg.action_block, -1)
            assert plan.shape[-1] == self.env.single_action_space.shape[-1], (
                f'solver block action dim {actions.shape[-1]} != action_block '
                f'{self.cfg.action_block} x raw action dim '
                f'{self.env.single_action_space.shape[-1]}'
            )
            for row, env_i in enumerate(replan_idx):
                self._buffers[env_i].extend(plan[row])
                self.replan_log[env_i].append(T_k)
                if done[row]:
                    self._done[env_i] = True    # final plan still executes; no more replans

        action_dim = self.env.single_action_space.shape[-1]
        action = torch.full((n_envs, action_dim), float("nan"))
        for i in range(n_envs):
            if dead[i]:
                continue                        # masked by EnvPool; NaN unused
            if len(self._buffers[i]) > 0:
                action[i] = self._buffers[i].popleft()
            elif self._last[i] is not None:
                action[i] = self._last[i]       # solver-done: hold last action
            else:
                action[i] = torch.zeros(action_dim)
            self._last[i] = action[i].clone()

        action = action.reshape(*self.env.action_space.shape)
        action = action.float().numpy()

        if "action" in self.process:
            action = self.process["action"].inverse_transform(action)

        # -- per-sample step logging (raw state/proprio + executed action) --
        # (t, obs_t, action_taken_at_t): logged pre-step; a terminated env's
        # terminal observation is logged once (with NaN action — nothing was
        # executed after termination), then the env stops logging.
        if self.sample_logger is not None:
            newly_dead = [
                i for i in range(n_envs) if dead[i] and not self._dead_logged[i]
            ]

            # -- dense real-trajectory latent encodes (opt-in) --
            # Uses PRE-increment self._t (== frames executed so far == the
            # frame index of the current obs). Block boundaries (integer
            # t_block) for alive envs that did NOT just replan (a replan
            # already encodes that same obs), plus terminal arrivals
            # (kind='term', float t_block — the ONE final observation the
            # policy ever sees; the post-last-frame obs of budget-exhausted
            # envs is never visible here).
            if self.dense_obs:
                from sampleLogger import capture_obs_encodes

                levels = self._dense_levels()
                ab = self.cfg.action_block

                def _slice(idx):
                    out = {}
                    for k_, v in info_dict.items():
                        if torch.is_tensor(v):
                            out[k_] = v[torch.as_tensor(idx, dtype=torch.long)]
                        elif isinstance(v, np.ndarray):
                            out[k_] = v[idx]
                        elif isinstance(v, list):
                            out[k_] = [v[i] for i in idx]
                        else:
                            out[k_] = v
                    return out

                if newly_dead:
                    t_term = float(self._t[newly_dead[0]]) / ab
                    capture_obs_encodes(
                        self.sample_logger, levels, _slice(newly_dead),
                        newly_dead, t_block=t_term, kind="term",
                    )
                boundary = [
                    i for i in range(n_envs)
                    if not dead[i] and i not in replan_idx
                    and self._t[i] > 0 and self._t[i] % ab == 0
                ]
                if boundary:
                    capture_obs_encodes(
                        self.sample_logger, levels, _slice(boundary),
                        boundary, t_block=int(self._t[boundary[0]]) // ab,
                        kind="obs",
                    )

            states = info_dict.get("state")
            proprios = info_dict.get("proprio")
            goal_states = info_dict.get("goal_state")
            goal_proprios = info_dict.get("goal_proprio")
            for i in range(n_envs):
                if not self._goal_logged[i]:
                    self.sample_logger.log_goal_state(
                        i,
                        goal_state=_row(goal_states, i),
                        goal_proprio=_row(goal_proprios, i),
                    )
                    self._goal_logged[i] = True
                if dead[i] and self._dead_logged[i]:
                    continue
                self.sample_logger.log_step(
                    i, int(self._t[i]),
                    action=action[i].reshape(-1),
                    state=_row(states, i),
                    proprio=_row(proprios, i),
                    terminated=bool(dead[i]),
                )
                if dead[i]:
                    self._dead_logged[i] = True
                else:
                    self._t[i] += 1

        return action


# ---------------------------------------------------------------------------
# harness (identical to eval_solver.py unless noted)
# ---------------------------------------------------------------------------


def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


@hydra.main(version_base=None, config_path="./config/eval_selfPaced", config_name="pusht")
def run(cfg: DictConfig):
    """Solver-driven evaluation: solver decides plan length per replan."""

    # -- model stride (blocks per predict chunk); NO planning-horizon machinery --
    plan_cfg = OmegaConf.to_container(cfg.plan_config, resolve=True)
    p = int(plan_cfg.pop("prediction_horizon", 1))
    assert p >= 1, f"prediction_horizon must be >= 1, got {p}"

    config = SolverDrivenConfig(
        eval_budget=int(cfg.eval.eval_budget),
        **plan_cfg,  # action_block (+ optional horizon shim for current solvers)
    )
    if cfg.eval.eval_budget % config.action_block != 0:
        print(
            f"WARNING: eval_budget {cfg.eval.eval_budget} is not a multiple of "
            f"action_block {config.action_block} — the last block may be cut mid-way."
        )
    print(
        f"Solver-driven eval: budget={config.eval_budget} frames "
        f"({config.budget_blocks} blocks @ action_block={config.action_block}), "
        f"prediction_horizon={p}, horizon shim={config.horizon} "
        f"(plan length per replan is the SOLVER's choice)"
    )

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    cost_log = []  # one (goal_keys, costs) entry per solve() call
    policy = cfg.get("policy", "random")
    policy_obj = None

    if policy != "random":
        model = swm.wm.utils.load_pretrained(
            cfg.policy, extra_args={"steps_per_chunk": p}
        )
        model.steps_per_chunk = p
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True

        solver = hydra.utils.instantiate(cfg.solver, model=model)

        # -- log solver costs per replan (wrapper only, package untouched) --
        _orig_solve = solver.solve

        def _logged_solve(info_dict, init_action=None):
            out = _orig_solve(info_dict, init_action=init_action)
            if "costs" not in out:
                return out

            key = info_dict.get("goal_proprio", info_dict.get("goal_state"))
            if torch.is_tensor(key):
                key = key.detach().cpu().numpy()
            key = np.asarray(key, dtype=np.float64).reshape(len(key), -1)
            cost_log.append((key, np.asarray(out["costs"], dtype=np.float64)))
            return out

        solver.solve = _logged_solve

        policy_obj = SolverDrivenPolicy(
            solver=solver, config=config, process=process, transform=transform,
            dense_obs=bool(cfg.eval.get("sample_log_dense_obs", False)),
        )

    else:
        policy_obj = swm.policy.RandomPolicy()

    # -- run dir: <runs_root>/<solver>/runs/<timestamp>__<model__ckpt>/ --
    if cfg.output.get("run_dir"):
        results_path = Path(cfg.output.run_dir)
    else:
        solver_name = (
            "random"
            if cfg.policy == "random"
            else HydraConfig.get().runtime.choices.get("solver", "solver")
        )
        if cfg.policy != "random":
            policy_path = Path(cfg.policy)
            if not policy_path.is_absolute():
                policy_path = Path(swm.data.utils.get_cache_dir()) / policy_path
            assert policy_path.suffix == ".pt", f"policy must be a .pt file, got: {cfg.policy}"
            slug = f"{policy_path.parent.parent.name}__{policy_path.stem}"
        else:
            slug = "random"
        runs_root = Path(
            cfg.output.get("runs_root")
            or Path(swm.data.utils.get_cache_dir()) / "solvers"
        )
        stamp = time.strftime("%Y%m%d_%H%M%S")
        results_path = runs_root / solver_name / "runs" / f"{stamp}__{slug}"
        k = 1
        while results_path.exists():  # guard against same-second runs
            k += 1
            results_path = results_path.with_name(f"{stamp}__{slug}_{k}")

    # -- per-sample diagnostic logging (opt-in via eval.sample_logging) --
    # Streams per-sample CSVs into <run_dir>/samples/ep_XXX/ while the run
    # goes; raw latents/states only — graphs are derived post-hoc by
    # graph_samples.py. No-op for random policy.
    sample_logger = None
    if cfg.eval.get("sample_logging", False) and policy != "random":
        from sampleLogger import SampleLogger

        sample_logger = SampleLogger(
            results_path / "samples",
            action_block=config.action_block,
            return_blocks=getattr(solver, "return_blocks", None),
        )
        solver.sample_logger = sample_logger   # wrapper capture hook
        policy_obj.sample_logger = sample_logger
        try:
            from hierarchicalSolver.models import path_tag

            inner = solver._inner
            sample_logger.set_levels([
                {
                    "level": d,
                    "name": inner.names[d] if hasattr(inner, "names") else f"L{d}",
                    "model_tag": path_tag(inner._model_specs[d]),
                    "g": int(inner.g[d]),
                }
                for d in range(inner.n_levels)
            ])
        except Exception as exc:
            print(f"sample logging: level table unavailable ({exc})")

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    if sample_logger is not None:
        for i in range(len(eval_episodes)):
            sample_logger.set_episode_meta(i, eval_episodes[i], eval_start_idx[i])

    world.set_policy(policy_obj)

    results_path.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, results_path / "config.yaml")
    print(f"Results and videos will be saved to: {results_path}")

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=results_path,
    )
    end_time = time.time()

    print(metrics)

    # -- per-episode report --
    successes = np.asarray(metrics["episode_successes"], dtype=bool)
    n = len(successes)
    cost_p1 = np.full(n, np.nan)
    cost_p2 = np.full(n, np.nan)

    if cost_log:
        keys0, cost_p1[:] = cost_log[0]
        assert len(keys0) == n, "first replan should cover all envs"
        for keys_k, costs_k in cost_log[1:]:
            d = ((keys_k[:, None, :] - keys0[None, :, :]) ** 2).sum(-1)
            match = d.argmin(1)
            if d.min(1).max() > 1e-8:
                print("WARNING: inexact goal-key match in cost log")
            cost_p2[match] = costs_k

    # solver-driven diagnostics: replans per env, plan lengths, done claims
    if policy_obj is not None and policy_obj.replan_log is not None:
        n_replans = np.array([len(l) for l in policy_obj.replan_log])
        plan_lens = [list(l) for l in policy_obj.replan_log]
        solver_done = np.asarray(policy_obj._done, dtype=bool)
    else:
        n_replans = np.zeros(n, dtype=int)
        plan_lens = [[] for _ in range(n)]
        solver_done = np.zeros(n, dtype=bool)

    report_lines = []
    for i in range(n):
        s = "SUCCESS" if successes[i] else "FAIL   "
        c1 = f"{cost_p1[i]:.3f}" if not np.isnan(cost_p1[i]) else " — "
        c2 = f"{cost_p2[i]:.3f}" if not np.isnan(cost_p2[i]) else " — "
        d = "done-claim" if solver_done[i] else "          "
        report_lines.append(
            f"ep {i:03d} | {s} | {d} | replans={n_replans[i]:02d} "
            f"| plan_blocks={plan_lens[i]} | cost_first={c1} | cost_last={c2} "
            f"| dataset_ep={eval_episodes[i]} | video=env_{i}.mp4"
        )
    report = "\n".join(report_lines)
    print(report)

    early = successes & np.isnan(cost_p2)   # done before 2nd replan
    late = successes & ~np.isnan(cost_p2)
    fail = ~successes

    def _stat(a):
        a = a[~np.isnan(a)]
        return f"mean={a.mean():.3f} median={np.median(a):.3f} (n={len(a)})" if len(a) else "n/a"

    # done-claim calibration: does "planner says finished" mean actual success?
    xtab = {
        "done & success (calibrated claim)": int((solver_done & successes).sum()),
        "done & FAIL (premature claim)": int((solver_done & fail).sum()),
        "no claim & success (silent success)": int((~solver_done & successes).sum()),
        "no claim & FAIL (never arrived)": int((~solver_done & fail).sum()),
    }

    summary = "\n".join([
        f"prediction_horizon:          {p}",
        f"eval budget:                 {config.eval_budget} frames ({config.budget_blocks} blocks)",
        f"success before 2nd replan: {early.sum()}",
        f"success after 2nd replan:  {late.sum()}",
        f"failures:                  {fail.sum()}",
        f"cost_last | late success:  {_stat(cost_p2[late])}",
        f"cost_last | failures:      {_stat(cost_p2[fail])}",
        f"replans per episode:       mean={n_replans.mean():.1f} "
        f"min={n_replans.min()} max={n_replans.max()}",
        f"solver done-claims:        {solver_done.sum()}/{n}",
        *[f"  {k}: {v}" for k, v in xtab.items()],
    ])
    print(summary)

    # -- sort videos into per-sample folders + finalize sample meta --
    if sample_logger is not None:
        import shutil

        for i in range(n):
            ep_dir = results_path / "samples" / f"ep_{i:03d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            src = results_path / f"env_{i}.mp4"
            if src.exists():
                shutil.copy2(src, ep_dir / "video.mp4")
            sample_logger.finalize(
                i,
                bool(successes[i]),
                extra={
                    "n_replans": int(n_replans[i]),
                    "cost_first": None if np.isnan(cost_p1[i]) else float(cost_p1[i]),
                    "cost_last": None if np.isnan(cost_p2[i]) else float(cost_p2[i]),
                    "video": "video.mp4",
                },
            )
        print(f"Per-sample diagnostics: {results_path / 'samples'}")
        print(f"(derive graphs with: python graph_samples.py {results_path})")

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"per-episode:\n{report}\n")
        f.write(f"summary:\n{summary}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


if __name__ == "__main__":
    run()
