"""SelfPacedHierarchicalSolver — SelfPaced-interface wrapper around HierarchicalSolver.

Interface ("SelfPaced"): the SOLVER owns the execution pacing. Unlike the
standard stablewm solver protocol (eval fixes horizon + receding_horizon),
configure() here receives only the EVAL BUDGET (SolverDrivenConfig from
eval_solverdriven.py: eval_budget / budget_blocks / action_block). Each
solve() plans the full hierarchy internally but returns exactly
`return_blocks` action blocks; the eval executes them and calls solve()
again from the fresh observation. There is NO solver-side done check:
done == the env's own success metric (terminated), checked continuously by
the world loop, exactly like the normal eval. The solver just plans.

MANUAL LEVELS, DERIVED SHRINK:
The hierarchy is defined ONCE (manual `levels` list: models, strides,
plan_blocks, budgets — nothing about the tree is auto-derived). The SHRINK
is then mechanical: replan k of an env plans with

    H_k = planning_horizon - k * return_blocks      (floored at one fine plan)

i.e. the horizon ticks down on the expert clock and the tree re-tiles per
replan (fine solvers = H_k // fine plan_blocks; the single-solver phase
repeats once the shrink bottoms out).

Grid constraint (validated at init): return_blocks must be a multiple of the
fine level's plan_blocks, so the shrink stays on the low-level grid.
Everything else about the tree is exactly what the `levels` list says.

Validation at init (fail fast, before any model/env work): exactly 2 levels,
top n_subgoals == 1, p_h | plan_blocks per level, spacing on both chunk
grids, fine plan_blocks >= spacing, assembled == planning_horizon exactly,
return_blocks % fine plan_blocks == 0. hierarchy_mode must be "manual".

Implementation strategy — ZERO changes to the hierarchicalSolver package:
ONE HierarchicalSolver instance is kept; on a phase change the wrapper sets
its writable `planning_horizon` / `levels` attributes and re-calls its public
configure() (configure() only reads config.horizon, so the budget config is
forwarded with horizon = H_k). The constructor is seeded with phase 0's tree
because the package asserts non-empty levels at init. The full plan is
truncated to return_blocks on return. Note: a manual multi-model tree
reloads the coarse checkpoint on each phase change (once per phase, all envs
in lockstep) — the model cache is extension E1, only if it actually hurts.

Efficiency extensions for the hierarchicalSolver package (DESCRIBED, not
implemented — the stablewm interface stays intact):
  E1  model cache in models.load_level_model (keyed by ckpt path) +
      verbose=False on configure.
  E2  return_blocks-aware partial expansion ("lazy spine"): engines.plan_obs
      stops the sibling loop after the children needed for the first
      return_blocks (leftmost tree edge; parents always expand — the top
      level must keep full-horizon vision), skips the tail, and returns the
      prefix natively. Latent mode is batched — slice only, no savings.
  E4  per-level replan flags (replan_levels with False entries): freezing a
      level means caching that level's winner rollout / subgoal latents per
      env inside the solver and re-planning only deeper levels from the fresh
      obs against the cached subgoals. Needs per-env identity — the eval
      policy injects `_env_idx` into info_dict for exactly this purpose.
      Until E4 exists, any False in replan_levels raises at wrapper init.

Warm injection (default OFF): the wrapper caches each env's full plan and
passes the shifted remainder (plan[return_blocks:]) as init_action next call.
Only used if the env is still in the SAME phase as the cached plan (a plan
from a different horizon is no valid warm start — that env gets a fresh
read instead). Requires `_env_idx` in info_dict (SolverDrivenPolicy injects
it). Off = every replan is a clean read of the actual state — the right
default for the hypothesis test.

Config: the wrapper has its OWN solver yaml (config/eval_selfPaced/solver/
selfPacedHier.yaml) — fully self-contained, no reference to
hierarchicalSolver.yaml.

Hookup: this file at the repo root next to eval_solverdriven.py (the package
import below matches the rewritten layout: hierarchicalSolver/ package with
HierarchicalSolver exported at the root).
"""

import copy
import dataclasses
import time
from typing import Any

import numpy as np
import torch

from hierarchicalSolver import HierarchicalSolver

try:
    # optional per-sample diagnostics (eval attaches a SampleLogger as
    # `solver.sample_logger`); absent -> capture is a no-op
    from sampleLogger import capture_selfpaced_replan as _capture_replan
except ImportError:
    _capture_replan = None

# required keys per manual level (mirrors geometry._SHARED_KEYS + structure keys)
_LEVEL_REQUIRED = ('plan_blocks', 'p_h', 'n_subgoals',
                   'num_samples', 'n_steps', 'var_scale')


def _to_plain(obj: Any) -> Any:
    """OmegaConf nodes -> plain python containers (hydra passes DictConfig)."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf
        if isinstance(obj, (DictConfig, ListConfig)):
            return OmegaConf.to_container(obj, resolve=True)
    except ImportError:
        pass
    return obj


class SelfPacedHierarchicalSolver:
    """SelfPaced wrapper around HierarchicalSolver. See module docstring."""

    def __init__(
        self,
        model,
        return_blocks: int,
        planning_horizon: int,
        levels: list,
        replan_levels: list | None = None,
        warm_start_from_previous: bool = False,
        **solver_kwargs,
    ) -> None:
        self.model = model
        self.return_blocks = int(return_blocks)
        self.planning_horizon = int(planning_horizon)
        self.levels = [dict(lv) for lv in _to_plain(levels)]
        self.replan_levels = None if replan_levels is None else [bool(x) for x in _to_plain(replan_levels)]
        self.warm_start_from_previous = bool(warm_start_from_previous)
        self._solver_kwargs = solver_kwargs

        assert self.return_blocks >= 1
        assert solver_kwargs.get('hierarchy_mode', 'manual') == 'manual', (
            'hierarchy_mode must be "manual": the levels are the fixed tree '
            'you define; only the shrink is derived (one fine solver peeled '
            'per replan).'
        )
        if self.replan_levels is not None and not all(self.replan_levels):
            raise NotImplementedError(
                'replan_levels with False entries needs solver extension E4 '
                '(per-level subgoal caching keyed by _env_idx) — not yet '
                'implemented in HierarchicalSolver. Keep all True for now.'
            )
        self._validate_base_tree()

        self._inner = None          # the single HierarchicalSolver instance
        self._phase = None          # how many fine solvers it is configured for

    # ---------------- base-tree validation + phase derivation ----------------

    def _validate_base_tree(self) -> None:
        """Fail fast at init: the entered tree must tile exactly and be
        shrinkable on the fine level's own grid."""
        levels = self.levels
        H = self.planning_horizon
        assert len(levels) == 2, (
            f'auto-shrink derivation supports exactly 2 levels, got '
            f'{len(levels)} — for deeper trees use the inner solver directly'
        )
        names = [str(lv.get('name', f'L{d}')) for d, lv in enumerate(levels)]
        for d, lv in enumerate(levels):
            for key in _LEVEL_REQUIRED:
                assert key in lv, (
                    f"level {d} ('{names[d]}') missing required key '{key}'"
                )
            assert int(lv['plan_blocks']) % int(lv['p_h']) == 0, (
                f"level {d} ('{names[d]}'): p_h={lv['p_h']} must divide "
                f"plan_blocks={lv['plan_blocks']}"
            )
        top, fine = levels
        assert int(top['n_subgoals']) == 1, (
            "top level must have n_subgoals: 1 — its single target is the "
            'true goal'
        )
        n0 = int(fine['n_subgoals'])
        f = int(fine['plan_blocks'])
        assert n0 >= 1, 'fine level: n_subgoals must be >= 1'
        s = int(top['plan_blocks']) // n0
        assert int(top['plan_blocks']) % n0 == 0, (
            f"top plan_blocks {top['plan_blocks']} not divisible by fine "
            f'n_subgoals {n0} — subgoal spacing must be a whole number'
        )
        assert s % int(top['p_h']) == 0 and s % int(fine['p_h']) == 0, (
            f'spacing {s} must lie on both chunk grids (top p_h='
            f"{top['p_h']}, fine p_h={fine['p_h']})"
        )
        assert f >= s, (
            f'fine plan_blocks {f} < spacing {s} — solver 0 could not '
            f'reach its subgoal'
        )
        assert n0 * f == H, (
            f'levels assemble {n0 * f} blocks ({n0} fine solver(s) x '
            f'plan_blocks={f}) != planning_horizon {H} — the tree must '
            f'tile the horizon EXACTLY'
        )
        assert self.return_blocks % f == 0, (
            f'return_blocks {self.return_blocks} is not a multiple of the '
            f'fine plan_blocks {f} — the shrink (H_k = H - k*return_blocks) '
            f'must stay on the low-level grid so the tree re-tiles'
        )
        self._n0 = n0               # fine solvers at phase 0
        self._s = s                 # subgoal spacing (blocks)

    def _n_fine_for(self, k: int) -> int:
        """Fine solver count at replan k: H_k = H0 - k*return_blocks, floored
        at the smallest tree that can still cover one return; that floor
        phase repeats once the shrink bottoms out."""
        f = int(self.levels[1]['plan_blocks'])
        floor = self.return_blocks // f      # fine plans per solve
        H_k = self.planning_horizon - k * self.return_blocks
        return max(H_k // f, floor)

    def _phase_levels(self, n_fine: int) -> tuple[int, list]:
        """Tree with n_fine fine solvers: top plan = n_fine * spacing,
        H = n_fine * fine plan_blocks."""
        top = dict(self.levels[0])
        fine = dict(self.levels[1])
        top['plan_blocks'] = n_fine * self._s
        fine['n_subgoals'] = n_fine
        H = n_fine * int(fine['plan_blocks'])
        return H, [top, fine]

    # ---------------- solver protocol ----------------

    def configure(self, *, action_space: Any, n_envs: int, config: Any) -> None:
        """config = SolverDrivenConfig (budget only; no planning horizon)."""
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._k = np.zeros(n_envs, dtype=int)          # replans per env
        self._k_global = 0                             # fallback without _env_idx
        self._plan_cache = [None] * n_envs             # (n_fine, plan) per env
        self._make_inner(self._n0)
        sched = [self._phase_levels(n)[0]
                 for n in range(self._n0, 0, -1)]
        print(
            f'SelfPacedHierarchicalSolver: budget={config.budget_blocks} blocks, '
            f'return_blocks={self.return_blocks}, planning_horizon='
            f'{self.planning_horizon} -> derived H schedule {sched} '
            f'(fine solvers {self._n0}->1, last phase repeats)'
        )

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._inner.action_dim

    @property
    def horizon(self) -> int:
        return self.return_blocks

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    # ---------------- internals ----------------

    def _config_with_H(self, H: int):
        """The budget config with horizon=H for the inner (old-interface) solver."""
        try:
            if dataclasses.is_dataclass(self._config):
                return dataclasses.replace(self._config, horizon=H)
        except TypeError:
            pass
        cfg = copy.copy(self._config)
        cfg.horizon = H
        return cfg

    def _apply_phase(self, inner, n_fine: int) -> None:
        H, levels = self._phase_levels(n_fine)
        inner.planning_horizon = H
        inner.levels = levels
        inner.configure(
            action_space=self._action_space,
            n_envs=self._n_envs,
            config=self._config_with_H(H),
        )

    def _make_inner(self, n_fine: int) -> None:
        # HierarchicalSolver asserts non-empty levels/planning_horizon at
        # CONSTRUCTION (manual mode) — seed the constructor with phase 0's
        # tree; _apply_phase then re-sets the same attrs and configures.
        H, levels = self._phase_levels(n_fine)
        kwargs = dict(self._solver_kwargs)
        kwargs['planning_horizon'] = H
        kwargs['levels'] = levels
        self._inner = HierarchicalSolver(model=self.model, **kwargs)
        self._apply_phase(self._inner, n_fine)
        self._phase = n_fine

    def _maybe_reconfigure(self, n_fine: int) -> None:
        if self._inner is None:
            self._make_inner(n_fine)
            return
        if n_fine == self._phase:
            return
        H = self._phase_levels(n_fine)[0]
        print(
            f'SelfPacedHierarchicalSolver: shrink — fine solvers '
            f'{self._phase} -> {n_fine} (H={H})'
        )
        self._apply_phase(self._inner, n_fine)
        self._phase = n_fine

    # ---------------- solve ----------------

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        info_dict = dict(info_dict)
        env_idx_t = info_dict.pop('_env_idx', None)
        env_idx = (
            env_idx_t.tolist()
            if env_idx_t is not None
            else None
        )

        # replan index for this batch (lockstep execution => uniform in
        # practice; if mixed, plan with the most-shrunk tree and say so)
        if env_idx is not None:
            ks = self._k[env_idx]
            k = int(ks.max())
            if int(ks.min()) != k:
                print(
                    f'SelfPacedHierarchicalSolver: mixed replan indices '
                    f'{sorted(set(ks.tolist()))} in one batch — using k={k}'
                )
        else:
            k = self._k_global

        n_fine = self._n_fine_for(k)                # derived shrink: H_k = H0 - k*return_blocks
        self._maybe_reconfigure(n_fine)

        warm = None
        if self.warm_start_from_previous:
            assert env_idx is not None, (
                'warm_start_from_previous needs _env_idx in info_dict '
                '(SolverDrivenPolicy injects it)'
            )
            adim = self._inner.action_dim
            rows = []
            any_cached = False
            for e in env_idx:
                cached = self._plan_cache[e]               # (n_fine, (1, H, adim)) | None
                if cached is None or cached[0] != n_fine:
                    # first replan of this env, or cached plan from another
                    # phase (different horizon) -> fresh read
                    rows.append(torch.zeros(1, 1, adim))
                else:
                    any_cached = True
                    r = cached[1][:, self.return_blocks :]  # shifted remainder
                    rows.append(r if r.shape[1] > 0 else cached[1][:, -1:])
            # no usable cache anywhere in the batch -> no warm start at all
            warm = torch.cat(rows, dim=0) if any_cached else None
            # inner _fit_length truncates/zero-pads to the top plan length
        elif init_action is not None:
            warm = init_action    # pass-through (SolverDrivenPolicy sends None)

        t_solve = time.time()
        out = self._inner.solve(info_dict, init_action=warm)
        wall_s = time.time() - t_solve
        full = out['actions']                                # (B, H_k, adim)
        assert full.shape[1] >= self.return_blocks

        # -- per-sample diagnostics (obs/goal encodes + winner-rollout
        # latents per level, full plan, level costs) — BEFORE truncation,
        # while the unexecuted tail is still available. No-op unless the
        # eval attached a SampleLogger as `self.sample_logger`.
        if _capture_replan is not None and env_idx is not None:
            logger = getattr(self, 'sample_logger', None)
            if logger is not None:
                _capture_replan(
                    logger, self, info_dict, env_idx, full,
                    k=k, n_fine=n_fine, out=out, wall_s=wall_s,
                )

        # cache full plans per env for warm injection
        if env_idx is not None:
            for row, e in enumerate(env_idx):
                self._plan_cache[e] = (n_fine, full[row : row + 1])

        out = dict(out)
        out['actions'] = full[:, : self.return_blocks].contiguous()

        if env_idx is not None:
            self._k[env_idx] += 1
        else:
            self._k_global += 1
        return out
