"""HierarchicalCEM — recursive multi-level CEM planner for MH-le-wm.

One solve() call plans H action blocks (plan_config.horizon = the solver's
total mandate, decoupled from the actual goal distance) by recursive subgoal
refinement, entirely in latent space — no env interaction mid-plan:

  level 0:  flat CEM over H0 = n**L blocks toward the TRUE goal embedding.
            The winner is rolled out once; latents at spacing s0 = H0/n are
            the subgoals for level 1.
  level d:  each planner owns a segment of T[d] = n**(L-d) blocks but plans
            P[d] = T[d] + b[d] actions ("a couple more than necessary").
            Cost = min latent-MSE to its subgoal over the arrival window
            [T[d], P[d]] — arrive any time within budget; slack unused if
            the subgoal is reachable in T[d]. Commits its first T[d] blocks.
            The rightmost edge of the tree inherits the TRUE goal embedding
            instead of the parent's predicted latent (last segment aims at
            the real goal).
  bottom:   level L-1 planners commit n blocks each; concatenated they form
            the assembled plan (length H0).
  tail:     the H - H0 remainder (geometry rounding + the bonus region)
            is filled per tail_mode
            ("cem": flat CEM from the assembled plan's end to the true goal
            over the remaining blocks | "repeat" | "zeros").

Geometry comes in two modes (hierarchy_mode):
  "auto":   geometry derives from TWO knobs — subgoal distances are never
            set by hand:
              n_levels    = L  ->  first level works with base = H - B blocks;
                                   branching n = floor(base ** (1/L)), coarse
                                   plan H0 = n**L (round down to nearest
                                   clean geometry)
              bonus_fraction = f -> B = floor(f * H) blocks of slack for the
                                   lower levels, split equally per LEVEL:
                                   B // (L-1) each, per planner at depth d:
                                   b[d] = (B//(L-1)) // n**d. Rounding
                                   leftovers land in the tail. Everything
                                   stays within H by construction.
            All levels use stride g = prediction_horizon (asserted 1).
  "manual": tail_model (.pt path or null = eval model) — a p_h-1 model
            that pads the assembled plan to the horizon at g=1 — plus
            levels: [{name, model, p_h, plan_blocks, n_subgoals,
            num_samples, n_steps, topk, var_scale}, ...] spelling the tree
            out literally. planning_horizon (blocks) is REQUIRED and
            asserted == plan_config.horizon — the solver's mandate and
            the eval horizon must match.
            Level 0 is ONE solver aiming at the true goal (n_subgoals: 1).
            n_subgoals[d] = subgoals EACH parent solver hands down, so
            solver counts multiply: n_nodes[d] = prod(n_subgoals[1..d]).
            spacing[d] = plan_blocks[d-1] / n_subgoals[d] — must be a
            whole number of blocks on BOTH the parent's p_h grid (the
            parent must have predicted an intermediate state there) AND
            this level's p_h grid (to slice/score subgoal latents).
            FULL COMMIT: every solver commits all its plan_blocks; the
            assembled plan = bottom-level total =
            n_nodes[-1] * plan_blocks[-1]. Total > planning_horizon ->
            hard error; < -> tail_model fills the rest at g=1.
            Drift guard: solver i at level d starts at global block
            i*plan_blocks[d]; its subgoal G = parent_start +
            (m+1)*spacing[d] must satisfy start < G <= start+plan_blocks
            (the rightmost-edge solver of each level aims at the true
            goal with a final-step window instead). plan_blocks[d] <
            spacing[d] -> hard error (fewer actions than the subgoal
            distance: solver 0's subgoal would sit beyond its plan, an
            empty cost window). Rollout steps (plan_blocks/p_h) are
            printed per level in the resolved-structure dump.
            Per-level model: null = the eval policy model, or a .pt path
            loaded via swm.wm.utils.load_pretrained. Different models per
            level are supported in OBS conditioning: each child re-encodes
            its subgoals with its OWN model (rolling the real obs along
            the parent winner's actions) — no cross-latent-space transfer.
            Latent conditioning requires all levels to share one model
            (asserted). EVERY p_h MUST be a gap that level's model was
            trained on (e.g. coarse top at p_h=5 with a c1-1+c5-5
            checkpoint, fine bottom at p_h=1).

L = 1 degenerates to flat CEM over the top level's cover blocks (baseline
reproduction check; manual L=1 also gives flat CEM at any trained stride g).

Conditioning modes (how a lower-level planner's rollout starts):
  "obs":    from the real current observation with the already-committed
            actions as frozen prefix. Sequential over siblings (each prefix
            depends on the previous sibling's commit), but re-anchored to
            the true current state every segment. Works with today's jepa.py
            (uses model.rollout with sample-expanded info).
  "latent": from the parent's predicted latent at the segment start. All
            siblings of a level are independent -> the whole level is ONE
            batched CEM call (parallelized). Requires the refactored jepa.py
            exposing:

    latent_rollout(emb, action_sequence, steps_per_chunk=None)
        emb:             (B, M, D) start-latent history shared across samples,
                         or (B, S, M, D) per-sample history. M = history_len
                         (1 for a hist1 model — then no history actions needed).
        action_sequence: (B, S, T, action_dim) raw actions. For M > 1 the
                         first M-1 length-g chunks are treated as history.
        returns:         (B, S, C+1, D) latents — index 0 = start latent,
                         index i = after i chunks, C = T // g.
        (The B,S sample expansion happens inside latent_rollout; callers may
        flatten candidates into B with S=1 and reshape the result back.)

Solver protocol (stable_worldmodel): configure(action_space, n_envs, config);
solve(info_dict, init_action=None) -> dict with 'actions' (B, H, adim) CPU
and 'costs' (per-env top-level elite mean — keeps eval_solver's
cost_plan1/cost_plan2 logging comparable to flat MyCEM runs). Per-level
mean costs land in outputs['level_costs'].

prediction_horizon g: auto mode asserts g == 1 (fxc1-1fs5 is a gap-1
model). Per-level strides come with hierarchy_mode='manual'. The tail CEM
always rolls at g=1.

Hookup: config/eval/solver/hierarchicalCEM.yaml with
_target_: hierarchicalCEM.HierarchicalCEM (case-sensitive), this file next
to eval_solver.py.
"""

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


class HierarchicalCEM:
    """Recursive CEM planner. See module docstring for the scheme."""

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
        # CEM budget: top level
        num_samples: int = 300,
        n_steps: int = 30,
        topk: int = 30,
        var_scale: float = 1.0,
        # CEM budget: all deeper levels (+ tail CEM)
        fine_num_samples: int = 128,
        fine_n_steps: int = 10,
        fine_topk: int = 16,
        fine_var_scale: float = 1.0,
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

        self.coarse_budget = (int(num_samples), int(n_steps), int(topk), float(var_scale))
        self.fine_budget = (int(fine_num_samples), int(fine_n_steps), int(fine_topk), float(fine_var_scale))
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
        assert tail_mode in ('cem', 'repeat', 'zeros'), f'unknown tail_mode: {tail_mode}'
        if conditioning == 'latent':
            assert hasattr(model, 'latent_rollout'), (
                "conditioning='latent' needs the refactored jepa.py exposing "
                'latent_rollout() — see module docstring for the contract.'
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
        # only loaded when a CEM tail actually runs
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

        if not isinstance(action_space, Box):
            logging.warning(
                f'Action space is discrete, got {type(action_space)}. '
                'HierarchicalCEM may not work as expected.'
            )

        # full resolved-structure overview, printed once at attach
        print(self._describe(H))

    def _derive_auto(self, H: int) -> None:
        """Auto mode: depth L (+ bonus fraction) -> balanced geometric tree.

        n = floor((H - B) ** (1/L)), H0 = n**L, T[d] = n**(L-d), bonus pool
        B = floor(f*H) split equally per level below top, floored per
        planner: b[d] = (B // (L-1)) // n**d, P[d] = T[d] + b[d]. All g = 1.
        Maps onto the unified runtime fields: commit = cover T (slack is
        window-only), plan = P, spacing = child cover.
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

    def _derive_manual(self, H: int) -> None:
        """Manual mode: levels: [{name, model, p_h, plan_blocks, n_subgoals,
        num_samples, n_steps, topk, var_scale}].

        Semantics (agreed spec):
          - planning_horizon asserted == eval plan_config.horizon.
          - Level 0 has exactly 1 solver targeting the true goal
            (n_subgoals: 1). n_subgoals[d] = subgoals EACH parent solver
            hands down -> solver counts multiply: n_nodes[d] =
            prod(n_subgoals[1..d]).
          - spacing[d] = plan_blocks[d-1] / n_subgoals[d] — integer, on the
            parent's chunk grid (% p_h[d-1]) AND on this level's grid
            (% p_h[d], needed to slice/score the subgoal at its block).
          - FULL COMMIT: every solver commits all plan_blocks; assembled
            plan = bottom-level total = n_nodes[-1] * plan_blocks[-1].
            Total > planning_horizon -> error; < -> tail model fills the
            rest at g=1.
          - Solver i at level d starts at global block i*plan_blocks[d];
            subgoal-aimed solvers must satisfy start < G <= start+plan
            (G = parent_start + (m+1)*spacing) — subgoal behind the start
            or beyond the plan -> hard error. The rightmost-edge solver of
            each level aims at the true goal instead (final-step window).
          - plan_blocks[d] < spacing[d] -> hard error (solver 0's subgoal
            would sit beyond its plan — empty cost window).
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

        req = ('plan_blocks', 'p_h', 'num_samples', 'n_steps', 'topk', 'var_scale')
        for d, lv in enumerate(self.levels):
            for k in req:
                assert k in lv, (
                    f"level {d} ('{self.names[d]}') missing required key "
                    f"'{k}' — manual levels need plan_blocks, p_h, "
                    f'n_subgoals and a full CEM budget'
                )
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
        self.budgets = [
            (int(lv['num_samples']), int(lv['n_steps']),
             int(lv['topk']), float(lv['var_scale']))
            for lv in self.levels
        ]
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

    def _describe(self, H: int) -> str:
        """Full human-readable dump of what the config resolves to."""
        L = self.n_levels
        ab = self._config.action_block
        rec = getattr(self._config, 'receding_horizon', '?')
        w = 78
        lines = [
            '=' * w,
            'HierarchicalCEM — resolved planning structure'.center(w),
            '=' * w,
            f'inputs:   H={H} blocks (x action_block={ab} = {H * ab} env frames), '
            f'receding={rec} blocks',
            f'          mode={self.hierarchy_mode}, n_levels={L}'
            + (f', bonus_fraction={self.bonus_fraction}'
               if self.hierarchy_mode == 'auto' else ' (levels given explicitly)')
            + f', conditioning={self.conditioning}, tail_mode={self.tail_mode}',
        ]
        if self.hierarchy_mode == 'auto':
            cb, fb = self.coarse_budget, self.fine_budget
            lines.append(
                f'budgets:  top CEM:  {cb[0]} samples x {cb[1]} iters, '
                f'topk={cb[2]}, var={cb[3]}'
            )
            lines.append(
                f'          deep CEM: {fb[0]} samples x {fb[1]} iters, '
                f'topk={fb[2]}, var={fb[3]}  (all levels below top, + tail)'
            )
            if L == 1:
                lines.append(
                    f'derived:  L=1 -> flat CEM over all {H} blocks toward the '
                    f'true goal, g={self.g[0]} (baseline-equivalent)'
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
            tail_note = (
                f' [tail model: {self._tail_tag()} @ g=1]'
                if (self.tail > 0 and self.tail_mode == 'cem') else ''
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
            for d in range(L):
                P, C, g = self.plan[d], self.commit[d], self.g[d]
                tag = 'top' if d == 0 else ('bottom' if d == L - 1 else 'mid')
                name = self.names[d] if hasattr(self, 'names') else f'L{d}'
                mdl = self._model_tag(d)
                bud = self.budgets[d]
                seg = (
                    f'plan_blocks={P} ({P // g} chunks @ p_h={g}), commits {C}, '
                    f'model={mdl}, CEM {bud[0]}x{bud[1]} topk={bud[2]} var={bud[3]}'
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
                    f'  L{d} "{name}" ({tag}): {self.n_nodes[d]} planner(s) | '
                    f'{seg} | {win} | {tgt} {children}'
                )
                total_planners += self.n_nodes[d]
            cem_calls = total_planners + (
                1 if (self.tail and self.tail_mode == 'cem') else 0
            )
            lines.append(
                f'totals:   {total_planners} planners -> {cem_calls} CEM solves '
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
        carry raw actions).
        """
        def cost_fn(cand: torch.Tensor) -> torch.Tensor:
            N, S = cand.shape[:2]
            # latent_rollout contract: emb (B', M, D), actions (B', S', T, A).
            # Flatten CEM samples into the batch dim; M=1 (single start latent).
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

    # ---------------- CEM core (shared by all levels) ----------------

    def _cem(self, cost_fn, N: int, P: int, budget, init_mean: torch.Tensor | None):
        """Standard CEM over P-step action sequences for N nodes.

        cost_fn: (N, S, P, adim) -> (N, S). Returns (winner mean (N,P,adim),
        elite-mean cost (N,)).
        """
        num_samples, n_steps, topk, var_scale = budget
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
        winner, elite = self._cem(cost_fn, B, P, budget, warm)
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
        """BFS over levels; every level is ONE batched CEM call."""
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
            winners, elite = self._cem(cost_fn, N, P, budget, warms)     # (N,P,A)
            self._acc_cost(d, elite, B)

            if d == self.n_levels - 1:
                return winners[:, :C].reshape(B, n_nodes * C, -1)        # assembled H0

            lats = model.latent_rollout(
                starts.unsqueeze(1), winners.unsqueeze(1), steps_per_chunk=g
            )[:, 0]                                                    # (N, P//g+1, D)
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
        else:  # 'cem': flat CEM from the assembled end-state to the true goal
            # tail model is always rolled at g=1 (it must be a p_h-1 model)
            H = self.horizon
            warm = assembled[:, -1:].expand(B, self.tail, A).contiguous()
            cost_fn = self._obs_node_cost(
                self._tail_model, info, assembled,
                self._goal_latent_tail, H, H, 1,
            )
            tail, elite = self._cem(cost_fn, B, self.tail, self.fine_budget, warm)
            self._acc_cost(self.n_levels - 1, elite, B)  # log with bottom level
        return torch.cat([assembled, tail], dim=1)

    # ---------------- solve ----------------

    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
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
            f'HierarchicalCEM solve time: {time.time() - start_time:.4f}s '
            f'(L={self.n_levels}, {self.conditioning}) — {lvl}'
        )
        return outputs
