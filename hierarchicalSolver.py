"""HierarchicalSolver — recursive multi-level planner with per-level optimizer
choice (CEM sampling or Adam gradient descent) for MH-le-wm.

Generalizes HierarchicalCEM: identical hierarchy machinery (geometry, subgoal
chaining, spacing/drift guards, tail fill, warm starts, conditioning modes,
diagnostics) but every level carries a `strategy` tag — 'cem' (sampling, as
before) or 'adam' (gradient-based, MyAdamSolver semantics). HierarchicalCEM is
the special case "all levels CEM": an all-CEM config run through
HierarchicalSolver reproduces HierarchicalCEM bit-for-bit at the same seed
(flat twin AND multi-level), so existing hierarchicalCEM configs port 1:1 by
simply not setting any strategy tags.

One solve() call plans H action blocks (plan_config.horizon = the solver's
total mandate, decoupled from the actual goal distance) by recursive subgoal
refinement, entirely in latent space — no env interaction mid-plan:

  level 0:  plan over H0 blocks toward the TRUE goal embedding. The winner is
            rolled out once; latents at spacing s0 are the subgoals for
            level 1.
  level d:  each planner owns a segment and plans plan_blocks[d] actions
            toward its subgoal; cost = min latent-MSE over its arrival
            window. The rightmost edge of the tree inherits the TRUE goal
            embedding instead of the parent's predicted latent.
  bottom:   level L-1 planners commit their blocks; concatenated they form
            the assembled plan.
  tail:     the H - H0 remainder is filled per tail_mode ("cem": an optimizer
            tail — WHICH optimizer is set by tail_strategy — from the
            assembled plan's end to the true goal at g=1 | "repeat" |
            "zeros").

Geometry modes (hierarchy_mode) — IDENTICAL to HierarchicalCEM:
  "auto":   geometry derives from n_levels (L) + bonus_fraction (f):
            B = floor(f*H) slack pool, base = H - B, branching
            n = floor(base ** (1/L)), coarse plan H0 = n**L, bonus split
            equally per level below top, floored per planner. Rounding
            leftovers land in the tail. All levels stride g = 1
            (prediction_horizon asserted 1).
  "manual": planning_horizon (asserted == plan_config.horizon), tail_model
            (.pt path or null = eval model; a p_h-1 model that pads
            undershoot at g=1) plus levels: [{name, strategy, model, p_h,
            plan_blocks, n_subgoals, <budget keys>}, ...] spelling the tree
            out literally. Level 0 is ONE solver aiming at the true goal
            (n_subgoals: 1). n_subgoals[d] = subgoals EACH parent solver
            hands down, so solver counts multiply: n_nodes[d] =
            prod(n_subgoals[1..d]). spacing[d] = plan_blocks[d-1] /
            n_subgoals[d] — must be a whole number of blocks on BOTH the
            parent's p_h grid AND this level's p_h grid. FULL COMMIT: every
            solver commits all its plan_blocks; the assembled plan =
            bottom-level total = n_nodes[-1] * plan_blocks[-1]. Total >
            planning_horizon -> hard error; < -> tail fills the rest at g=1.
            Drift guard: solver i at level d starts at global block
            i*plan_blocks[d]; its subgoal G must satisfy
            start < G <= start + plan_blocks (the rightmost-edge solver of
            each level aims at the true goal with a final-step window
            instead). plan_blocks[d] < spacing[d] -> hard error (empty cost
            window). Per-level model: null = the eval policy model, or a .pt
            path loaded via swm.wm.utils.load_pretrained. Different models
            per level need OBS conditioning (each child re-encodes subgoals
            with its OWN model). Latent conditioning requires all levels to
            share one model (asserted) and plan_blocks == spacing below top.
            EVERY p_h MUST be a gap that level's model was trained on.

Per-level strategy (the one new concept vs HierarchicalCEM)
-----------------------------------------------------------
Manual mode: each level dict gets an optional `strategy` key, default 'cem'.
Budget keys are shared where the semantics match, strategy-specific where not:

  key          CEM level                     Adam level
  num_samples  candidates per iteration      parallel GD candidates (best wins)
  n_steps      CEM iterations                gradient steps
  var_scale    init distribution std         init noise on all candidates but #0
  topk         elites per refit              — (must NOT be set)
  lr           — (must NOT be set)           Adam lr (default 0.1 = MyAdamSolver)
  action_noise — (must NOT be set)           noise after each GD step (default 0.0)
  grad_clip    — (must NOT be set)           grad-norm clip (default null)

A cem level carrying lr/action_noise/grad_clip, or an adam level carrying
topk, is a HARD ERROR — the strategy tag and its budget keys must agree
(one quantity, one config node; a stray lr on a cem level means you forgot
the strategy tag).

Auto mode: three tags — top_strategy (level 0), fine_strategy (all deeper
levels), tail_strategy (the optimizer tail). All default 'cem'. Budgets come
from the existing top/fine key groups: num_samples / n_steps / var_scale are
shared; topk (CEM) vs lr / action_noise / grad_clip (Adam) apply per group as
that group's strategy requires (fine_* variants serve the fine group and the
tail).

Adam core (_gd) notes:
- Mirrors MyAdamSolver/GradientSolver semantics: candidate 0 starts clean at
  the warm start (or zeros), the rest get var_scale init noise; n_steps Adam
  steps on the summed candidate cost; optional action_noise after each step.
- Two intentional deviations from the package GradientSolver: (1) the winner
  is picked by a FRESH cost evaluation after the final optimizer step (the
  package ranks candidates by the last pre-update cost); (2) action_noise is
  drawn on the correct device/dtype. Both are strict, cheap improvements.
- Gradients flow into the ACTIONS only — all level models are frozen
  (eval + requires_grad_(False), like any eval solver). The cost windows
  (min over arrival window of summed squared latent error) are
  differentiable.
- inference_mode: an all-CEM solve runs under torch.inference_mode() exactly
  like HierarchicalCEM. The moment any level (or the tail) is adam, the
  global inference wrapper is dropped (inference tensors cannot require
  grad) and CEM units run under plain no_grad — frozen model + non-requiring
  inputs record nothing either way, so CEM numerics are unaffected.
- Memory: a GD level backprops through num_samples x N rollouts of the level
  model. The MyAdamSolver-proven regime is num_samples ~10; solver-level
  batch_size still chunks envs before any of this.

Conditioning modes (how a lower-level planner's rollout starts) — unchanged:
  "obs":    from the real current observation with the already-committed
            actions as frozen prefix. Sequential over siblings, re-anchored
            to the true current state every segment. Multi-model OK.
  "latent": from the parent's predicted latent at the segment start. All
            siblings of a level are independent -> the whole level is ONE
            batched call (parallelized). Requires the refactored jepa.py
            exposing latent_rollout(emb, action_sequence, steps_per_chunk)
            (see HierarchicalCEM docstring for the exact contract) and a
            single shared model. Adam levels work in latent mode too
            (latent_rollout is differentiable w.r.t. the actions).

Solver protocol (stable_worldmodel): configure(action_space, n_envs, config);
solve(info_dict, init_action=None) -> dict with 'actions' (B, H, adim) CPU
and 'costs' (per-env top-level cost — keeps eval_solver's cost_plan1/2
logging comparable to flat runs; note the raw package GradientSolver returns
'cost' not 'costs' — HierarchicalSolver always returns 'costs'). Per-level
mean costs land in outputs['level_costs'].

Hookup: config/eval/solver/hierarchicalSolver.yaml with
_target_: hierarchicalSolver.HierarchicalSolver (case-sensitive), this file
next to eval_solver.py.
"""

import contextlib
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box
from loguru import logger as logging


def _iroot_floor(x: int, L: int) -> int:
    """Largest integer r with r**L <= x."""
    r = int(round(x ** (1.0 / L)))
    while (r + 1) ** L <= x:
        r += 1
    while r > 0 and r ** L > x:
        r -= 1
    return r


class HierarchicalSolver:
    """Recursive planner with per-level optimizer strategy. See module docstring."""

    def __init__(
        self,
        model,
        batch_size: int = 1,
        device: str | torch.device = 'cpu',
        seed: int = 1234,
        hierarchy_mode: str = 'auto',
        n_levels: int = 2,
        bonus_fraction: float = 0.3,
        planning_horizon: int | None = None,
        levels: list | None = None,
        tail_model: str | None = None,
        conditioning: str = 'obs',
        tail_mode: str = 'cem',
        prediction_horizon: int = 1,
        # optimizer strategy tags (auto mode; manual mode sets per-level tags)
        top_strategy: str = 'cem',
        fine_strategy: str = 'cem',
        tail_strategy: str = 'cem',
        # budget: top level (auto mode). num_samples/n_steps/var_scale are
        # shared by both strategies; topk is CEM-only; lr/action_noise/
        # grad_clip are Adam-only.
        num_samples: int = 300,
        n_steps: int = 30,
        var_scale: float = 1.0,
        topk: int = 30,
        lr: float = 0.1,
        action_noise: float = 0.0,
        grad_clip: float | None = None,
        # budget: all deeper levels (auto mode) + the optimizer tail (both modes)
        fine_num_samples: int = 128,
        fine_n_steps: int = 10,
        fine_var_scale: float = 1.0,
        fine_topk: int = 16,
        fine_lr: float = 0.1,
        fine_action_noise: float = 0.0,
        fine_grad_clip: float | None = None,
        callbacks: list | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.device = device
        self.torch_gen = torch.Generator(device=device).manual_seed(seed)

        self.hierarchy_mode = str(hierarchy_mode)
        self.n_levels = int(n_levels)
        self.bonus_fraction = float(bonus_fraction)
        self.planning_horizon = None if planning_horizon is None else int(planning_horizon)
        self.levels = [dict(lv) for lv in levels] if levels is not None else None
        self.tail_model_spec = tail_model
        self.conditioning = conditioning
        self.tail_mode = tail_mode
        self.prediction_horizon = int(prediction_horizon)

        self.top_strategy = str(top_strategy)
        self.fine_strategy = str(fine_strategy)
        self.tail_strategy = str(tail_strategy)
        for tag, s in (('top_strategy', self.top_strategy),
                       ('fine_strategy', self.fine_strategy),
                       ('tail_strategy', self.tail_strategy)):
            assert s in ('cem', 'adam'), f"{tag} must be 'cem' or 'adam', got {s!r}"

        self.coarse_budget = {
            'num_samples': int(num_samples), 'n_steps': int(n_steps),
            'var_scale': float(var_scale), 'topk': int(topk),
            'lr': float(lr), 'action_noise': float(action_noise),
            'grad_clip': None if grad_clip is None else float(grad_clip),
        }
        self.fine_budget = {
            'num_samples': int(fine_num_samples), 'n_steps': int(fine_n_steps),
            'var_scale': float(fine_var_scale), 'topk': int(fine_topk),
            'lr': float(fine_lr), 'action_noise': float(fine_action_noise),
            'grad_clip': None if fine_grad_clip is None else float(fine_grad_clip),
        }
        self.callbacks = list(callbacks) if callbacks else []

        assert self.hierarchy_mode in ('auto', 'manual'), (
            f'unknown hierarchy_mode: {self.hierarchy_mode}'
        )
        if self.hierarchy_mode == 'auto':
            assert self.n_levels >= 1
            assert 0.0 <= self.bonus_fraction < 1.0
            assert self.prediction_horizon == 1, (
                "hierarchy_mode='auto' assumes g=1 at every level (fxc1-1fs5). "
                "For multi-gap models use hierarchy_mode='manual' with "
                'per-level g — see module docstring.'
            )
        else:
            assert self.levels, "hierarchy_mode='manual' needs a non-empty levels: list"
        assert conditioning in ('obs', 'latent'), f'unknown conditioning: {conditioning}'
        assert tail_mode in ('cem', 'repeat', 'zeros'), (
            f"unknown tail_mode: {tail_mode} ('cem' = optimizer tail; which "
            'optimizer is set by tail_strategy)'
        )
        if conditioning == 'latent':
            assert hasattr(model, 'latent_rollout'), (
                "conditioning='latent' needs the refactored jepa.py exposing "
                'latent_rollout() — see HierarchicalCEM module docstring for '
                'the contract.'
            )

        try:
            self._dtype = next(model.parameters()).dtype
        except (AttributeError, StopIteration):
            self._dtype = torch.float32

    # ---------------- solver protocol ----------------

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))

        H = int(config.horizon)
        assert H >= 1

        if self.hierarchy_mode == 'manual':
            self._derive_manual(H)
        else:
            self._derive_auto(H)

        self.tail = H - self.H0
        assert self.tail >= 0, (
            f'assembled plan H0={self.H0} blocks > horizon H={H}'
        )
        # tail model: pads the plan to H at g=1 (must be a p_h-1 model);
        # only loaded when an optimizer tail actually runs
        self._tail_model = (
            self._load_level_model({'model': self.tail_model_spec}, 1)
            if (self.tail > 0 and self.tail_mode == 'cem')
            else self.model
        )
        if self.conditioning == 'latent':
            assert all(m is self.level_models[0] for m in self.level_models), (
                "conditioning='latent' chains latents parent -> child, which "
                'is only meaningful within ONE latent space: all levels must '
                'share the same model. Use obs conditioning for multi-model '
                'hierarchies (each level re-encodes subgoals with its own model).'
            )
            if self.hierarchy_mode == 'manual':
                for d in range(1, self.n_levels):
                    assert self.plan[d] == self.spacing[d], (
                        f"conditioning='latent' + manual mode: level {d} "
                        f"('{self.names[d]}') has plan_blocks {self.plan[d]} "
                        f'!= spacing {self.spacing[d]} — latent chaining '
                        'reads child starts on the subgoal grid, so the '
                        'assembled plan only stays temporally coherent when '
                        'children tile the parent exactly (plan_blocks == '
                        'spacing). Use obs conditioning for drifted layouts.'
                    )

        # gradient hygiene: any adam unit forbids the global inference_mode
        self._mixed = (
            any(s == 'adam' for s in self.strategies)
            or (self.tail > 0 and self.tail_mode == 'cem'
                and self.tail_strategy == 'adam')
        )

        if not isinstance(action_space, Box):
            logging.warning(
                f'Action space is discrete, got {type(action_space)}. '
                'HierarchicalSolver may not work as expected.'
            )

        # full resolved-structure overview, printed once at attach
        print(self._describe(H))

    def _derive_auto(self, H: int) -> None:
        """Auto mode: depth L (+ bonus fraction) -> balanced geometric tree.

        n = floor((H - B) ** (1/L)), H0 = n**L, T[d] = n**(L-d), bonus pool
        B = floor(f*H) split equally per level below top, floored per
        planner: b[d] = (B // (L-1)) // n**d, P[d] = T[d] + b[d]. All g = 1.
        Strategy per level: top_strategy for d=0, fine_strategy below.
        """
        L = self.n_levels
        g = self.prediction_horizon

        if L == 1:
            T, P, b = [H], [H], [0]
            n_children = []
        else:
            self.bonus_blocks = int(self.bonus_fraction * H + 1e-6)  # round down
            base = H - self.bonus_blocks  # what the first level works with
            n = _iroot_floor(base, L)
            assert n >= 2, (
                f'first-level budget (1-f)*H = {base} too small for L={L} '
                f'levels (integer {L}-th root < 2) — reduce n_levels or '
                f'bonus_fraction, or raise horizon'
            )
            H0 = n ** L
            per_level_bonus = self.bonus_blocks // (L - 1)
            T, P, b = [H0], [H0], [0]
            for d in range(1, L):
                b_d = per_level_bonus // (n ** d)
                T_d = n ** (L - d)
                T.append(T_d)
                b.append(b_d)
                P.append(T_d + b_d)
            # fits by construction (H0 <= base, b[1] <= bonus pool); make it loud
            assert H0 + b[1] <= H
            n_children = [n] * (L - 1)
            self._n_branch = n  # for _describe's auto text

        self.n_levels = L
        self.commit = list(T)                                # cover-commit
        self.plan = list(P)
        self.b = list(b)
        self.g = [g] * L
        self.spacing = [None] + [T[d] for d in range(1, L)]  # child cover
        self.n_children = n_children
        self.n_nodes = [1]
        for d in range(1, L):
            self.n_nodes.append(self.n_nodes[-1] * n_children[d - 1])
        self.strategies = [self.top_strategy] + [self.fine_strategy] * (L - 1)
        self.budgets = [self.coarse_budget] + [self.fine_budget] * (L - 1)
        # assembled plan length: L=1 -> the whole horizon; else bottom-level total
        self.H0 = T[0] if L == 1 else self.n_nodes[-1] * self.commit[-1]
        if L == 1:
            self.bonus_blocks = 0
        self.names = [f'L{d}' for d in range(L)]
        self.level_models = [self.model] * L
        self._model_specs = [None] * L

    def _load_level_model(self, spec: dict, g: int):
        """Per-level model: 'model: null' -> the eval's policy model;
        a path -> loaded like eval_solver loads the policy."""
        path = spec.get('model')
        if path is None:
            return self.model
        import stable_worldmodel as swm
        m = swm.wm.utils.load_pretrained(path, extra_args={'steps_per_chunk': g})
        m.steps_per_chunk = g
        m = m.to(self.device).eval()
        m.requires_grad_(False)
        m.interpolate_pos_encoding = True
        return m

    # strategy-specific budget keys (manual mode validation)
    _SHARED_KEYS = ('plan_blocks', 'p_h', 'num_samples', 'n_steps', 'var_scale')
    _CEM_ONLY = ('topk',)
    _ADAM_ONLY = ('lr', 'action_noise', 'grad_clip')

    def _derive_manual(self, H: int) -> None:
        """Manual mode: levels: [{name, strategy, model, p_h, plan_blocks,
        n_subgoals, <budget keys>}].

        Semantics (agreed spec, identical to HierarchicalCEM + strategy):
          - planning_horizon asserted == eval plan_config.horizon.
          - Level 0 has exactly 1 solver targeting the true goal
            (n_subgoals: 1). n_subgoals[d] = subgoals EACH parent solver
            hands down -> solver counts multiply: n_nodes[d] =
            prod(n_subgoals[1..d]).
          - spacing[d] = plan_blocks[d-1] / n_subgoals[d] — integer, on the
            parent's chunk grid (% p_h[d-1]) AND on this level's grid
            (% p_h[d]).
          - FULL COMMIT: every solver commits all plan_blocks; assembled
            plan = bottom-level total = n_nodes[-1] * plan_blocks[-1].
            Total > planning_horizon -> error; < -> tail model fills the
            rest at g=1.
          - Solver i at level d starts at global block i*plan_blocks[d];
            subgoal-aimed solvers must satisfy start < G <= start+plan —
            subgoal behind the start or beyond the plan -> hard error. The
            rightmost-edge solver of each level aims at the true goal
            instead (final-step window).
          - plan_blocks[d] < spacing[d] -> hard error (solver 0's subgoal
            would sit beyond its plan — empty cost window).
          - strategy per level: 'cem' (default) or 'adam'. Budget keys must
            match the tag: cem needs topk and forbids lr/action_noise/
            grad_clip; adam forbids topk and defaults lr=0.1,
            action_noise=0.0, grad_clip=None.
        """
        assert self.planning_horizon is not None, (
            "hierarchy_mode='manual' needs planning_horizon in the solver "
            'config (blocks) — it is asserted against plan_config.horizon'
        )
        assert self.planning_horizon == H, (
            f'solver planning_horizon {self.planning_horizon} != eval '
            f'plan_config.horizon {H} — set the layers to tile exactly the '
            f'eval horizon'
        )
        L = len(self.levels)
        self.n_levels = L
        self.names = [str(lv.get('name', f'L{d}')) for d, lv in enumerate(self.levels)]

        self.strategies = []
        self.budgets = []
        for d, lv in enumerate(self.levels):
            for k in self._SHARED_KEYS:
                assert k in lv, (
                    f"level {d} ('{self.names[d]}') missing required key "
                    f"'{k}' — manual levels need plan_blocks, p_h, "
                    f'n_subgoals and a budget (num_samples, n_steps, '
                    f'var_scale, + topk for cem / lr for adam)'
                )
            strat = str(lv.get('strategy', 'cem'))
            assert strat in ('cem', 'adam'), (
                f"level {d} ('{self.names[d]}'): unknown strategy "
                f'{strat!r} — must be cem or adam'
            )
            if strat == 'cem':
                assert 'topk' in lv, (
                    f"level {d} ('{self.names[d]}') is cem but missing "
                    f"'topk' (CEM elites per refit)"
                )
                stray = [k for k in self._ADAM_ONLY if k in lv]
                assert not stray, (
                    f"level {d} ('{self.names[d]}') is cem but sets "
                    f'adam-only key(s) {stray} — did you forget '
                    f'strategy: adam? (one quantity, one config node)'
                )
                budget = {
                    'num_samples': int(lv['num_samples']),
                    'n_steps': int(lv['n_steps']),
                    'var_scale': float(lv['var_scale']),
                    'topk': int(lv['topk']),
                    'lr': None, 'action_noise': None, 'grad_clip': None,
                }
            else:
                assert 'topk' not in lv, (
                    f"level {d} ('{self.names[d]}') is adam but sets "
                    f"'topk' (CEM-only) — drop it or set strategy: cem"
                )
                budget = {
                    'num_samples': int(lv['num_samples']),
                    'n_steps': int(lv['n_steps']),
                    'var_scale': float(lv['var_scale']),
                    'topk': None,
                    'lr': float(lv.get('lr', 0.1)),
                    'action_noise': float(lv.get('action_noise', 0.0)),
                    'grad_clip': (None if lv.get('grad_clip') is None
                                  else float(lv['grad_clip'])),
                }
                assert budget['num_samples'] >= 1 and budget['n_steps'] >= 1
                assert budget['lr'] > 0, f"level {d}: lr must be > 0"
            self.strategies.append(strat)
            self.budgets.append(budget)

        n_sub = [int(lv.get('n_subgoals', 1)) for lv in self.levels]
        assert n_sub[0] == 1, (
            f"top level ('{self.names[0]}') must have n_subgoals: 1 — "
            'its single target is the true goal'
        )
        for d in range(1, L):
            assert 'n_subgoals' in self.levels[d], (
                f"level {d} ('{self.names[d]}') needs n_subgoals "
                '(subgoals per parent solver)'
            )
            assert n_sub[d] >= 1, f'level {d}: n_subgoals must be >= 1'

        self.g = [int(lv['p_h']) for lv in self.levels]
        self.plan = [int(lv['plan_blocks']) for lv in self.levels]
        self.commit = list(self.plan)                        # FULL commit
        for d in range(L):
            assert self.g[d] >= 1 and self.plan[d] >= 1
            assert self.plan[d] % self.g[d] == 0, (
                f"level {d} ('{self.names[d]}'): p_h={self.g[d]} must divide "
                f'plan_blocks={self.plan[d]} (rollout chunk alignment)'
            )

        # solver counts multiply per parent
        self.n_nodes = [1]
        for d in range(1, L):
            self.n_nodes.append(self.n_nodes[-1] * n_sub[d])
        self.n_children = n_sub[1:]

        # subgoal spacing per level + grid checks
        self.spacing = [None]
        for d in range(1, L):
            PB_prev, n = self.plan[d - 1], n_sub[d]
            assert PB_prev % n == 0, (
                f"level {d} ('{self.names[d]}'): parent plan_blocks "
                f'{PB_prev} not divisible by n_subgoals {n} — subgoal '
                f'spacing must be a whole number of blocks'
            )
            s = PB_prev // n
            assert s % self.g[d - 1] == 0, (
                f"level {d}: spacing {s} not on the parent's p_h="
                f'{self.g[d - 1]} chunk grid — the parent never predicted '
                f'intermediate states there (adjust n_subgoals)'
            )
            assert s % self.g[d] == 0, (
                f"level {d}: spacing {s} not on this level's p_h="
                f'{self.g[d]} chunk grid — cannot slice/score subgoal '
                f'latents at those blocks'
            )
            self.spacing.append(s)
            assert self.plan[d] >= s, (
                f"level {d} ('{self.names[d]}') plans {self.plan[d]} blocks "
                f'but its subgoals sit {s} blocks apart — solvers would have '
                f'fewer actions than their subgoal distance (solver 0 could '
                f'not even reach its subgoal: empty cost window). Raise '
                f'plan_blocks to at least the spacing.'
            )

        # geometry validity per solver (drift check): every subgoal-aimed
        # solver needs start < G <= start + plan_blocks
        for d in range(1, L):
            PB, s = self.plan[d], self.spacing[d]
            for i in range(self.n_nodes[d] - 1):  # last solver = rightmost edge
                start = i * PB
                j, m = divmod(i, self.n_children[d - 1])
                G = j * self.plan[d - 1] + (m + 1) * s
                assert start < G, (
                    f"level {d} ('{self.names[d]}') solver {i}: subgoal at "
                    f'block {G} is not ahead of its start at {start} — '
                    f'plan_blocks {PB} > spacing {s} drifts siblings past '
                    f'the subgoal grid; reduce plan_blocks or n_subgoals'
                )
                assert G <= start + PB, (
                    f"level {d} ('{self.names[d]}') solver {i}: subgoal at "
                    f'block {G} beyond its plan end {start + PB} — increase '
                    f'plan_blocks'
                )

        # assembled plan = bottom-level total; must fit the planning horizon
        self.H0 = self.n_nodes[-1] * self.commit[-1]
        assert self.H0 <= H, (
            f'hierarchy assembles {self.H0} blocks '
            f'({self.n_nodes[-1]} bottom solvers x {self.commit[-1]}) > '
            f'planning_horizon {H} — total length surpasses the planning '
            f'horizon'
        )
        self.b = [0] + [self.plan[d] - self.spacing[d] for d in range(1, L)]
        self.bonus_blocks = 0  # not meaningful in manual mode
        self._model_specs = [lv.get('model') for lv in self.levels]
        self.level_models = [
            self._load_level_model(lv, self.g[d]) for d, lv in enumerate(self.levels)
        ]

    # ---------------- resolved-structure dump ----------------

    @staticmethod
    def _budget_tag(strat: str, b: dict) -> str:
        if strat == 'cem':
            return (f"CEM {b['num_samples']}x{b['n_steps']} "
                    f"topk={b['topk']} var={b['var_scale']}")
        return (f"ADAM {b['num_samples']} cand x {b['n_steps']} steps "
                f"lr={b['lr']} var={b['var_scale']} "
                f"noise={b['action_noise']} clip={b['grad_clip']}")

    def _describe(self, H: int) -> str:
        """Full human-readable dump of what the config resolves to."""
        L = self.n_levels
        ab = self._config.action_block
        rec = getattr(self._config, 'receding_horizon', '?')
        w = 78
        lines = [
            '=' * w,
            'HierarchicalSolver — resolved planning structure'.center(w),
            '=' * w,
            f'inputs:   H={H} blocks (x action_block={ab} = {H * ab} env frames), '
            f'receding={rec} blocks',
            f'          mode={self.hierarchy_mode}, n_levels={L}'
            + (f', bonus_fraction={self.bonus_fraction}'
               if self.hierarchy_mode == 'auto' else ' (levels given explicitly)')
            + f', conditioning={self.conditioning}, tail_mode={self.tail_mode}',
        ]
        if self.hierarchy_mode == 'auto':
            lines.append(
                'budgets:  top:  '
                + self._budget_tag(self.top_strategy, self.coarse_budget)
            )
            lines.append(
                '          deep: '
                + self._budget_tag(self.fine_strategy, self.fine_budget)
                + '  (all levels below top)'
            )
            if self.tail > 0 and self.tail_mode == 'cem':
                lines.append(
                    '          tail: '
                    + self._budget_tag(self.tail_strategy, self.fine_budget)
                    + '  @ g=1'
                )
            if L == 1:
                lines.append(
                    f'derived:  L=1 -> flat {self.top_strategy} over all {H} '
                    f'blocks toward the true goal, g={self.g[0]} '
                    '(baseline-equivalent)'
                )
            else:
                n = self.n_children[0]
                consumed = sum(
                    int(np.prod(self.n_children[:d])) * self.b[d]
                    for d in range(1, L)
                )
                lines.append(
                    f'derived:  bonus pool B={self.bonus_blocks} blocks '
                    f'({self.bonus_fraction:.0%} of H) -> first-level base='
                    f'{H - self.bonus_blocks} -> branching n={n}, H0={self.H0}'
                )
                lines.append(
                    f'          assembled plan={self.H0} blocks ({self.H0 * ab} frames), '
                    f'pad={self.tail} blocks ({self.tail * ab} frames) -> '
                    f'{self.tail_mode}; bonus consumed={consumed}/'
                    f'{self.bonus_blocks}, rounding leftover={H - self.H0 - consumed}'
                )
        else:
            tail_note = ''
            if self.tail > 0 and self.tail_mode == 'cem':
                tail_note = (
                    f' [tail: {self._tail_tag()} @ g=1, '
                    + self._budget_tag(self.tail_strategy, self.fine_budget) + ']'
                )
            lines.append(
                f'derived:  manual levels (full commit) -> assembled plan='
                f'{self.H0} blocks ({self.H0 * ab} frames), tail={self.tail} '
                f'blocks ({self.tail * ab} frames) -> {self.tail_mode}'
                + tail_note
            )
            lines.append('budgets:  per level (see tree)')
        if L > 1 or self.hierarchy_mode == 'manual':
            lines.append('tree:')
            total_planners = 0
            n_cem = n_adam = 0
            for d in range(L):
                P, C, g = self.plan[d], self.commit[d], self.g[d]
                tag = 'top' if d == 0 else ('bottom' if d == L - 1 else 'mid')
                name = self.names[d] if hasattr(self, 'names') else f'L{d}'
                mdl = self._model_tag(d)
                seg = (
                    f'plan_blocks={P} ({P // g} chunks @ p_h={g}), commits {C}, '
                    f'model={mdl}, {self._budget_tag(self.strategies[d], self.budgets[d])}'
                )
                if d == 0:
                    if self.hierarchy_mode == 'manual':
                        win = f'cost window final step (+{P})'
                    else:
                        win = f'cost window [{C},{P}]'
                elif self.hierarchy_mode == 'manual':
                    win = (f'arrival window [subgoal, +{P}] '
                           f'(spacing {self.spacing[d]})')
                else:
                    win = f'arrival window [{C},{P}]'
                tgt = 'target: TRUE GOAL' if d == 0 else 'target: parent subgoal'
                if d < L - 1:
                    children = (
                        f'-> {self.n_children[d]} children each, spacing '
                        f'{self.spacing[d + 1]} blocks'
                    )
                else:
                    children = f'-> commits {C} blocks each'
                lines.append(
                    f'  L{d} "{name}" ({tag}) [{self.strategies[d]}]: '
                    f'{self.n_nodes[d]} planner(s) | {seg} | {win} | '
                    f'{tgt} {children}'
                )
                total_planners += self.n_nodes[d]
                n_cem += self.n_nodes[d] * (self.strategies[d] == 'cem')
                n_adam += self.n_nodes[d] * (self.strategies[d] == 'adam')
            solves = total_planners + (
                1 if (self.tail and self.tail_mode == 'cem') else 0
            )
            mix = f' ({n_cem} cem, {n_adam} adam)' if n_adam else ''
            lines.append(
                f'totals:   {total_planners} planners{mix} -> {solves} solves '
                f'per replan; rightmost edge always targets the true goal'
            )
        lines.append('=' * w)
        return '\n'.join(lines)

    def _tail_tag(self) -> str:
        if self.tail_model_spec is None:
            return 'eval-model'
        parts = str(self.tail_model_spec).replace('\\', '/').split('/')
        return '/'.join(parts[-2:])

    def _model_tag(self, d: int) -> str:
        """'eval-model' for the default policy model, else the ckpt tail."""
        spec = self._model_specs[d]
        if spec is None:
            return 'eval-model'
        parts = str(spec).replace('\\', '/').split('/')
        return '/'.join(parts[-2:])

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim * self._config.action_block

    @property
    def horizon(self) -> int:
        return self._config.horizon

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    # ---------------- small helpers ----------------

    def _expand_info(self, info: dict, N: int, S: int) -> dict:
        """(N, ...) -> (N, S, ...) sample-expanded views for model.rollout.

        N is passed explicitly (from the action candidates), never inferred
        from info — info can contain non-tensor metadata whose len() is NOT
        the chunk's env batch (silent broadcast bug, 2026-10-05).
        """
        out = {}
        for k, v in info.items():
            if torch.is_tensor(v):
                assert v.shape[0] == N, (
                    f'info[{k!r}] batch {v.shape[0]} != candidates batch {N}'
                )
                out[k] = v.unsqueeze(1).expand(N, S, *v.shape[1:])
            else:
                out[k] = v
        return out

    @staticmethod
    def _window_cost(pred: torch.Tensor, target: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
        """Min over latent window [lo, hi] of summed squared error to target.

        pred: (N, S, C, D); target: (N, D). Sum over D matches jepa.criterion.
        Differentiable w.r.t. pred (min picks a per-sample winner index).
        Returns (N, S).
        """
        win = pred[:, :, lo : hi + 1, :]                                   # (N,S,W,D)
        tgt = target.reshape(target.shape[0], 1, 1, target.shape[-1])      # (N,1,1,D)
        d = ((win - tgt) ** 2).sum(-1)                                     # (N,S,W)
        return d.min(dim=2).values

    def _obs_node_cost(self, model, info: dict, prefix: torch.Tensor,
                       target: torch.Tensor, lo: int, hi: int, g: int):
        """Cost fn for obs conditioning: roll from current obs with frozen prefix.

        model: THIS level's world model (targets live in its latent space).
        prefix: (N, prefix_len, adim) on device. lo/hi are rollout CHUNK
        indices at stride g (rollout index i = latent after i*g blocks,
        index 0 = obs); callers pass block indices already divided by g.
        Differentiable w.r.t. the candidates (frozen prefix, frozen model).
        """

        def cost_fn(cand: torch.Tensor) -> torch.Tensor:
            N, S = cand.shape[:2]
            full = torch.cat([prefix.unsqueeze(1).expand(N, S, -1, -1), cand], dim=2)
            out = model.rollout(self._expand_info(info, N, S), full, steps_per_chunk=g)
            return self._window_cost(out['predicted_emb'], target, lo, hi)

        return cost_fn

    def _latent_node_cost(self, model, starts: torch.Tensor, targets: torch.Tensor,
                          Tc: int, Pc: int, P: int, g: int):
        """Cost fn for latent conditioning: roll from the start latents.

        starts/targets: (N, D) in model's latent space. Window [Tc, Pc] is
        in CHUNK units relative to the node start (latent_rollout index i =
        after i chunks = i*g blocks). P = plan length in BLOCKS (candidates
        carry raw actions). Differentiable w.r.t. the candidates.
        """
        def cost_fn(cand: torch.Tensor) -> torch.Tensor:
            N, S = cand.shape[:2]
            # latent_rollout contract: emb (B', M, D), actions (B', S', T, A).
            # Flatten candidates into the batch dim; M=1 (single start latent).
            se = starts.unsqueeze(1).expand(N, S, -1).reshape(N * S, 1, -1)
            acts = cand.reshape(N * S, 1, P, -1)
            pred = model.latent_rollout(se, acts, steps_per_chunk=g)  # (N*S, 1, Pc+1, D)
            pred = pred.reshape(N, S, Pc + 1, -1)
            return self._window_cost(pred, targets, Tc, Pc)

        return cost_fn

    def _node_latents(self, model, info: dict, prefix: torch.Tensor,
                      winner: torch.Tensor, g: int) -> torch.Tensor:
        """Roll out [prefix | winner] once (S=1) at stride g with `model`.

        Returns (N, (prefix_len+P)//g + 1, D); index i = latent after i*g
        blocks, so block m sits at index m // g (m must be divisible).
        Never needs gradients (post-optimization subgoal extraction).
        """
        full = torch.cat([prefix, winner], dim=1).unsqueeze(1)             # (N,1,len,A)
        out = model.rollout(self._expand_info(info, winner.shape[0], 1), full,
                            steps_per_chunk=g)
        return out['predicted_emb'][:, 0]

    def _encode_goal(self, model, info: dict, N: int) -> torch.Tensor:
        """True goal embedding (N, D) — replicates get_cost's goal path."""
        exp = self._expand_info(info, N, 1)
        goal = {k: v[:, 0] for k, v in exp.items() if torch.is_tensor(v)}
        goal['pixels'] = goal['goal']
        for k in list(goal.keys()):
            if k.startswith('goal_'):
                goal[k[len('goal_'):]] = goal.pop(k)
        goal.pop('action', None)
        goal = model.encode(goal)
        return goal['emb'][:, -1, :]

    def _encode_obs(self, model, info: dict, N: int) -> torch.Tensor:
        """Current-frame latent (N, D) — start latent for latent conditioning."""
        exp = self._expand_info(info, N, 1)
        init = {k: v[:, 0] for k, v in exp.items() if torch.is_tensor(v)}
        init.pop('action', None)
        enc = model.encode(init)
        return enc['emb'][:, -1, :]

    @staticmethod
    def _fit_length(w: torch.Tensor, P: int) -> torch.Tensor:
        """Truncate, or zero-pad (MyCEM convention for policy warm starts)."""
        if w.shape[1] >= P:
            return w[:, :P].contiguous()
        pad = torch.zeros(w.shape[0], P - w.shape[1], w.shape[2],
                          device=w.device, dtype=w.dtype)
        return torch.cat([w, pad], dim=1)

    @staticmethod
    def _child_warm(winner: torch.Tensor, start: int, length: int) -> torch.Tensor:
        """Winner slice [start : start+length], repeat-last padded if short.

        start can land beyond the parent's winner entirely (full-commit
        drift: children tile at commit offsets that may pass the parent's
        plan end) — then warm = repeat the parent's last action.
        """
        if start >= winner.shape[1]:
            return winner[:, -1:].expand(-1, length, -1).contiguous()
        avail = winner[:, start:]
        if avail.shape[1] >= length:
            return avail[:, :length]
        pad = avail[:, -1:].expand(-1, length - avail.shape[1], -1)
        return torch.cat([avail, pad], dim=1)

    def _child_warms_batched(self, winners: torch.Tensor, P_next: int, s: int,
                             n: int) -> torch.Tensor:
        """Batched child warm starts for latent mode.

        winners: (N, P, A) -> (N*n, P_next, A); child k starts at k*s,
        indices clamped to P-1 (= repeat-last padding for the top level
        whose winner has no bonus overhang).
        """
        N, P, A = winners.shape
        starts = torch.arange(n, device=winners.device) * s                # (n,)
        idx = starts.view(1, n, 1) + torch.arange(P_next, device=winners.device).view(1, 1, P_next)
        idx = idx.clamp(max=P - 1)                                         # (1, n, P_next)
        w = winners.unsqueeze(1).expand(N, n, P, A)
        warm = torch.gather(
            w, 2, idx.unsqueeze(-1).expand(N, n, P_next, A)
        )                                                                  # (N,n,P_next,A)
        return warm.reshape(N * n, P_next, A)

    # ---------------- optimizer cores (shared by all levels) ----------------

    def _cem(self, cost_fn, N: int, P: int, budget: dict, init_mean: torch.Tensor | None):
        """Standard CEM over P-step action sequences for N nodes.

        cost_fn: (N, S, P, adim) -> (N, S). Returns (winner mean (N,P,adim),
        elite-mean cost (N,)). Identical numerics to HierarchicalCEM._cem.
        """
        num_samples, n_steps = budget['num_samples'], budget['n_steps']
        topk, var_scale = budget['topk'], budget['var_scale']
        var = var_scale * torch.ones(N, P, self.action_dim,
                                     dtype=self.dtype, device=self.device)
        if init_mean is None:
            mean = torch.zeros(N, P, self.action_dim,
                               dtype=self.dtype, device=self.device)
        else:
            mean = init_mean.to(device=self.device, dtype=self.dtype)
            assert mean.shape == (N, P, self.action_dim), (
                f'warm start shape {mean.shape} != {(N, P, self.action_dim)}'
            )

        elite_cost = None
        for _ in range(n_steps):
            cand = torch.randn(N, num_samples, P, self.action_dim,
                               generator=self.torch_gen, device=self.device,
                               dtype=self.dtype)
            cand = cand * var.unsqueeze(1) + mean.unsqueeze(1)
            cand[:, 0] = mean                                            # force current mean

            costs = cost_fn(cand)                                        # (N,S)
            assert costs.shape == (N, num_samples), (
                f'cost shape {costs.shape} != {(N, num_samples)}'
            )

            vals, inds = torch.topk(costs, k=topk, dim=1, largest=False)
            bidx = torch.arange(N, device=self.device).unsqueeze(1).expand(-1, topk)
            elites = cand[bidx, inds]                                    # (N,K,P,A)
            mean = elites.mean(dim=1)
            var = elites.std(dim=1)
            elite_cost = vals.mean(dim=1)                                # (N,)

        return mean, elite_cost

    def _gd(self, cost_fn, N: int, P: int, budget: dict, init_mean: torch.Tensor | None):
        """Adam GD over P-step action sequences for N nodes (MyAdamSolver semantics).

        cost_fn: (N, S, P, adim) -> (N, S), differentiable w.r.t. the
        candidates (GD levels never run under inference_mode; models are
        frozen, grads flow into the actions only).

        num_samples parallel candidates per node: candidate 0 starts clean
        at the warm start (or zeros), the rest get var_scale init noise
        (GradientSolver convention). n_steps Adam steps on the summed cost;
        optional grad_clip and per-step action_noise. The winner is picked
        by a FRESH cost evaluation after the final step — the package
        GradientSolver ranks by the last pre-update cost instead; the
        re-evaluation is strictly more correct and costs one extra rollout.

        Returns (winner (N,P,adim) detached, best cost (N,)).
        """
        n_steps, S = budget['n_steps'], budget['num_samples']
        var_scale = budget['var_scale']
        lr, action_noise, grad_clip = (
            budget['lr'], budget['action_noise'], budget['grad_clip']
        )

        if init_mean is None:
            mean = torch.zeros(N, P, self.action_dim,
                               dtype=self.dtype, device=self.device)
        else:
            # detach+clone: sever any autograd/inference ties from the parent
            mean = init_mean.detach().clone().to(device=self.device, dtype=self.dtype)
            assert mean.shape == (N, P, self.action_dim), (
                f'warm start shape {mean.shape} != {(N, P, self.action_dim)}'
            )

        x = mean.unsqueeze(1).repeat_interleave(S, dim=1)                # (N,S,P,A)
        x[:, 1:] += (                                                    # noise all but #0
            torch.randn(x[:, 1:].shape, generator=self.torch_gen,
                        device=self.device, dtype=self.dtype)
            * var_scale
        )
        x = x.detach().requires_grad_(True)                              # leaf

        optim = torch.optim.Adam([x], lr=lr)
        for _ in range(n_steps):
            costs = cost_fn(x)                                           # (N,S)
            assert costs.shape == (N, S), (
                f'cost shape {costs.shape} != {(N, S)}'
            )
            assert costs.requires_grad, (
                'adam level: costs must require grad — GD levels must not '
                'run under torch.inference_mode/no_grad and the level '
                "model's rollout must be differentiable w.r.t. actions"
            )
            costs.sum().backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_([x], grad_clip)
            optim.step()
            optim.zero_grad(set_to_none=True)
            if action_noise > 0:
                with torch.no_grad():
                    x += torch.randn(x.shape, generator=self.torch_gen,
                                     device=self.device,
                                     dtype=self.dtype) * action_noise

        with torch.no_grad():
            final_costs = cost_fn(x)                                     # (N,S)
        top = final_costs.argmin(dim=1)                                  # (N,)
        rows = torch.arange(N, device=self.device)
        return x.detach()[rows, top].contiguous(), final_costs[rows, top]

    def _no_grad_if_mixed(self):
        """CEM units in a mixed (any-adam) solve run under plain no_grad —
        the global inference_mode wrapper is dropped so GD levels can
        backprop. Frozen model + non-requiring inputs record nothing either
        way, so CEM numerics are identical. All-CEM solves keep the global
        inference_mode instead (nullcontext here)."""
        return torch.no_grad() if self._mixed else contextlib.nullcontext()

    def _run_strategy(self, strategy: str, cost_fn, N: int, P: int,
                      budget: dict, warm: torch.Tensor | None):
        """Dispatch one optimization unit to its strategy core."""
        if strategy == 'cem':
            with self._no_grad_if_mixed():
                return self._cem(cost_fn, N, P, budget, warm)
        return self._gd(cost_fn, N, P, budget, warm)

    def _optimize(self, depth: int, cost_fn, N: int, P: int,
                  warm: torch.Tensor | None):
        return self._run_strategy(
            self.strategies[depth], cost_fn, N, P, self.budgets[depth], warm
        )

    def _acc_cost(self, depth: int, elite: torch.Tensor, B: int) -> None:
        """Accumulate per-env mean elite cost for a depth (B = envs in chunk)."""
        per_env = elite.reshape(B, -1).mean(dim=1)
        s, c = self._acc[depth]
        self._acc[depth] = (s + per_env, c + 1)

    # ---------------- obs conditioning: sequential recursion ----------------

    def _plan_obs(self, info: dict, depth: int, prefix: torch.Tensor,
                  target: torch.Tensor, is_final: bool,
                  warm: torch.Tensor | None,
                  goal_block: int | None = None) -> torch.Tensor:
        """Plan one node; returns its committed commit[depth] actions.

        goal_block: global block index of this node's subgoal target
        (manual mode); None = goal-aimed (rightmost edge / top).
        """
        B, prefix_len = prefix.shape[0], prefix.shape[1]
        P, C, g = self.plan[depth], self.commit[depth], self.g[depth]
        model = self.level_models[depth]
        budget = self.budgets[depth]

        # cost window in chunk units at stride g (prefix_len is g-aligned:
        # g[d] | plan[d]/commit[d] and prefix_len is a multiple of commit[d])
        if self.hierarchy_mode == 'manual':
            if goal_block is None:          # goal-aimed: final step of the plan
                lo = hi = (prefix_len + P) // g
            else:                           # subgoal-aimed: [G, plan end]
                lo, hi = goal_block // g, (prefix_len + P) // g
        else:                               # auto: arrival window [cover, plan]
            lo, hi = (prefix_len + C) // g, (prefix_len + P) // g
        cost_fn = self._obs_node_cost(model, info, prefix, target, lo, hi, g)
        winner, elite = self._optimize(depth, cost_fn, B, P, warm)
        self._acc_cost(depth, elite, B)

        if depth == self.n_levels - 1:
            return winner[:, :C]

        n = self.n_children[depth]
        s = self.spacing[depth + 1]                                      # subgoal spacing (blocks)
        child_model, child_g = self.level_models[depth + 1], self.g[depth + 1]

        # Subgoal latents must live in the CHILD model's latent space.
        # Same model + same stride: reuse the parent's winner rollout.
        # Otherwise: roll the child model over [prefix | winner] once
        # (subgoals = states along the parent's plan, re-encoded).
        if child_model is model and child_g == g:
            sub_lats = self._node_latents(model, info, prefix, winner, g)
            sub_stride = g
        else:
            sub_lats = self._node_latents(child_model, info, prefix, winner, child_g)
            sub_stride = child_g

        commits = []
        for k in range(n):
            child_is_final = is_final and (k == n - 1)
            child_G = prefix_len + (k + 1) * s
            child_target = (
                self._goal_latents[depth + 1] if child_is_final
                else sub_lats[:, child_G // sub_stride]
            )
            child_warm = self._child_warm(
                winner, k * self.commit[depth + 1], self.plan[depth + 1])
            child_prefix = torch.cat([prefix] + commits, dim=1) if commits else prefix
            commits.append(
                self._plan_obs(info, depth + 1, child_prefix, child_target,
                               child_is_final, child_warm,
                               None if child_is_final else child_G)
            )
        return torch.cat(commits, dim=1)

    # ---------------- latent conditioning: level-batched (parallel) ----------------

    def _plan_latent(self, info: dict, warm_top: torch.Tensor | None, B: int) -> torch.Tensor:
        """BFS over levels; every level is ONE batched optimizer call."""
        # latent mode: all levels share one model/latent space (asserted)
        model = self.level_models[0]
        starts = self._encode_obs(model, info, B)                        # (B, D)
        targets = self._goal_latents[0]                                  # (B, D)
        node_final = torch.ones(B, dtype=torch.bool, device=self.device)
        warms = warm_top                                                 # (B, H0, A) | None

        for d in range(self.n_levels):
            P, C, g = self.plan[d], self.commit[d], self.g[d]
            n_nodes = self.n_nodes[d]
            N = B * n_nodes
            budget = self.budgets[d]

            # window (chunk units): top = final step; below = [spacing, plan]
            # relative to the node start (latent starts sit ON the subgoal
            # grid — no prefix drift in latent chaining)
            lo = (C if d == 0 else self.spacing[d]) // g
            cost_fn = self._latent_node_cost(model, starts, targets, lo, P // g, P, g)
            winners, elite = self._optimize(d, cost_fn, N, P, warms)     # (N,P,A)
            self._acc_cost(d, elite, B)

            if d == self.n_levels - 1:
                return winners[:, :C].reshape(B, n_nodes * C, -1)        # assembled H0

            # subgoal extraction: post-optimization rollout, never needs grad
            with self._no_grad_if_mixed():
                lats = model.latent_rollout(
                    starts.unsqueeze(1), winners.unsqueeze(1), steps_per_chunk=g
                )[:, 0]                                                  # (N, P//g+1, D)
            # index 0 = node start latent; index i = after i chunks = i*g blocks
            n = self.n_children[d]
            s = self.spacing[d + 1]                                      # subgoal spacing (blocks)
            assert s % g == 0, 'subgoal spacing must align with stride g'
            k_idx = torch.arange(n, device=self.device)

            starts = lats[:, k_idx * (s // g), :].reshape(N * n, -1)     # child starts
            targets = lats[:, (k_idx + 1) * (s // g), :].reshape(N * n, -1)  # child targets

            # rightmost edge inherits the true goal (shared latent space)
            goal_per_child = self._goal_latents[d + 1].repeat_interleave(n_nodes * n, dim=0)
            use_goal = node_final.repeat_interleave(n) & (k_idx.repeat(N) == n - 1)
            targets[use_goal] = goal_per_child[use_goal]
            node_final = node_final.repeat_interleave(n) & (k_idx.repeat(N) == n - 1)

            warms = self._child_warms_batched(winners, self.plan[d + 1],
                                              s, n)

        raise AssertionError('unreachable')

    # ---------------- tail ----------------

    def _make_tail(self, info: dict, assembled: torch.Tensor) -> torch.Tensor:
        """Append H - H0 tail blocks to the assembled plan."""
        if self.tail == 0:
            return assembled
        B, _, A = assembled.shape

        if self.tail_mode == 'zeros':
            tail = torch.zeros(B, self.tail, A, device=self.device, dtype=self.dtype)
        elif self.tail_mode == 'repeat':
            tail = assembled[:, -1:].expand(B, self.tail, A).contiguous()
        else:  # 'cem': optimizer tail from the assembled end-state to the
            # true goal; the optimizer is tail_strategy, the model always
            # rolls at g=1 (it must be a p_h-1 model)
            H = self.horizon
            warm = assembled[:, -1:].expand(B, self.tail, A).contiguous()
            cost_fn = self._obs_node_cost(
                self._tail_model, info, assembled,
                self._goal_latent_tail, H, H, 1,
            )
            tail, elite = self._run_strategy(
                self.tail_strategy, cost_fn, B, self.tail, self.fine_budget, warm
            )
            self._acc_cost(self.n_levels - 1, elite, B)  # log with bottom level
        return torch.cat([assembled, tail], dim=1)

    # ---------------- solve ----------------

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        if self._mixed:
            # GD units need autograd: no global inference_mode. CEM units
            # and subgoal rollouts run under plain no_grad instead.
            return self._solve_impl(info_dict, init_action)
        # all-CEM: identical to HierarchicalCEM (inference_mode incl. RNG path)
        with torch.inference_mode():
            return self._solve_impl(info_dict, init_action)

    def _solve_impl(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        start_time = time.time()
        total_envs = len(next(iter(info_dict.values())))

        outputs = {'costs': [], 'level_costs': {}}
        all_actions = torch.zeros(total_envs, self.horizon, self.action_dim)

        for start_idx in range(0, total_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, total_envs)
            B = end_idx - start_idx

            # slice + move + cast this chunk
            info = {}
            for k, v in info_dict.items():
                if torch.is_tensor(v):
                    v = v[start_idx:end_idx]
                    info[k] = v.to(
                        device=self.device,
                        dtype=self.dtype if v.is_floating_point() else None,
                    )
                elif isinstance(v, np.ndarray):
                    info[k] = v[start_idx:end_idx]
                else:
                    info[k] = v

            # true-goal embedding per level, in each level model's own latent
            # space (encoded once per distinct model)
            goal_by_model = {}
            self._goal_latents = []
            for d in range(self.n_levels):
                m = self.level_models[d]
                if id(m) not in goal_by_model:
                    goal_by_model[id(m)] = self._encode_goal(m, info, B)
                self._goal_latents.append(goal_by_model[id(m)])
            # tail model goal embedding (same latent space logic; the tail
            # model may coincide with a level model -> reuse the cache)
            self._goal_latent_tail = None
            if self.tail > 0 and self.tail_mode == 'cem':
                tm = self._tail_model
                if id(tm) not in goal_by_model:
                    goal_by_model[id(tm)] = self._encode_goal(tm, info, B)
                self._goal_latent_tail = goal_by_model[id(tm)]

            self._acc = {d: (torch.zeros(B, device=self.device), 0)
                         for d in range(self.n_levels)}

            warm_top = None
            if init_action is not None:
                w = init_action[start_idx:end_idx].to(device=self.device, dtype=self.dtype)
                warm_top = self._fit_length(w, self.plan[0])

            if self.conditioning == 'obs':
                prefix = torch.zeros(B, 0, self.action_dim,
                                     device=self.device, dtype=self.dtype)
                assembled = self._plan_obs(info, 0, prefix, self._goal_latents[0], True, warm_top)
            else:
                assembled = self._plan_latent(info, warm_top, B)

            plan = self._make_tail(info, assembled)
            assert plan.shape == (B, self.horizon, self.action_dim), (
                f'assembled plan {plan.shape} != {(B, self.horizon, self.action_dim)}'
            )
            all_actions[start_idx:end_idx] = plan.detach().cpu()

            for d in range(self.n_levels):
                s, c = self._acc[d]
                outputs['level_costs'].setdefault(d, []).extend((s / max(c, 1)).tolist())
            outputs['costs'].extend(outputs['level_costs'][0][-B:])

        outputs['actions'] = all_actions

        lvl = ' | '.join(
            f'L{d}: {np.mean(outputs["level_costs"][d]):.4f}'
            for d in sorted(outputs['level_costs'])
        )
        print(
            f'HierarchicalSolver solve time: {time.time() - start_time:.4f}s '
            f'(L={self.n_levels}, {self.conditioning}, '
            f'strategies={"/".join(self.strategies)}) — {lvl}'
        )
        return outputs
