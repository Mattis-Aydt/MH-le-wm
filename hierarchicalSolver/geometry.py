"""Hierarchy geometry resolution and validation.

This module owns the two ways of constructing a hierarchy: the compact
``auto`` geometry and the explicit ``manual`` tree. Its output is a resolved
``HierarchyPlan``; no planning-time code needs to reinterpret raw level
configuration dictionaries.
"""

from __future__ import annotations

from typing import Any

from .models import load_level_model
from .types import HierarchyPlan, LevelSpec


_SHARED_KEYS = ('plan_blocks', 'p_h', 'num_samples', 'n_steps', 'var_scale')
_CEM_ONLY = ('topk',)
_ADAM_ONLY = ('lr', 'action_noise', 'grad_clip')


def iroot_floor(x: int, L: int) -> int:
    """Largest integer ``r`` with ``r**L <= x``."""
    r = int(round(x ** (1.0 / L)))
    while (r + 1) ** L <= x:
        r += 1
    while r > 0 and r ** L > x:
        r -= 1
    return r


def derive_auto(
    *,
    model: Any,
    H: int,
    n_levels: int,
    bonus_fraction: float,
    prediction_horizon: int,
    top_strategy: str,
    fine_strategy: str,
    coarse_budget: dict[str, Any],
    fine_budget: dict[str, Any],
) -> HierarchyPlan:
    """Resolve depth + bonus fraction into a balanced geometric tree."""
    L = n_levels
    g = prediction_horizon

    if L == 1:
        T, P, bonus = [H], [H], [0]
        n_children = []
        n_branch = None
        bonus_blocks = 0
    else:
        bonus_blocks = int(bonus_fraction * H + 1e-6)  # round down
        base = H - bonus_blocks
        n = iroot_floor(base, L)
        assert n >= 2, (
            f'first-level budget (1-f)*H = {base} too small for L={L} '
            f'levels (integer {L}-th root < 2) — reduce n_levels or '
            f'bonus_fraction, or raise horizon'
        )
        H0_top = n ** L
        per_level_bonus = bonus_blocks // (L - 1)
        T, P, bonus = [H0_top], [H0_top], [0]
        for d in range(1, L):
            b_d = per_level_bonus // (n ** d)
            T_d = n ** (L - d)
            T.append(T_d)
            bonus.append(b_d)
            P.append(T_d + b_d)
        # Fits by construction; keep the invariant loud.
        assert H0_top + bonus[1] <= H
        n_children = [n] * (L - 1)
        n_branch = n

    n_nodes = [1]
    for d in range(1, L):
        n_nodes.append(n_nodes[-1] * n_children[d - 1])

    levels = tuple(
        LevelSpec(
            name=f'L{d}',
            strategy=top_strategy if d == 0 else fine_strategy,
            p_h=g,
            plan_blocks=P[d],
            commit=T[d],
            n_subgoals=1 if d == 0 else n_children[d - 1],
            spacing=None if d == 0 else T[d],
            n_nodes=n_nodes[d],
            budget=coarse_budget if d == 0 else fine_budget,
            model_spec=None,
            model=model,
        )
        for d in range(L)
    )
    H0 = T[0] if L == 1 else n_nodes[-1] * T[-1]
    return HierarchyPlan(
        mode='auto', horizon=H, levels=levels, H0=H0,
        bonus_blocks=bonus_blocks, n_branch=n_branch,
    )


def _manual_budget(level_index: int, name: str, level: dict, strategy: str) -> dict:
    """Normalize and validate one manual level's strategy budget."""
    if strategy == 'cem':
        assert 'topk' in level, (
            f"level {level_index} ('{name}') is cem but missing "
            f"'topk' (CEM elites per refit)"
        )
        stray = [key for key in _ADAM_ONLY if key in level]
        assert not stray, (
            f"level {level_index} ('{name}') is cem but sets "
            f'adam-only key(s) {stray} — did you forget '
            f'strategy: adam? (one quantity, one config node)'
        )
        return {
            'num_samples': int(level['num_samples']),
            'n_steps': int(level['n_steps']),
            'var_scale': float(level['var_scale']),
            'topk': int(level['topk']),
            'lr': None, 'action_noise': None, 'grad_clip': None,
        }

    assert 'topk' not in level, (
        f"level {level_index} ('{name}') is adam but sets "
        f"'topk' (CEM-only) — drop it or set strategy: cem"
    )
    budget = {
        'num_samples': int(level['num_samples']),
        'n_steps': int(level['n_steps']),
        'var_scale': float(level['var_scale']),
        'topk': None,
        'lr': float(level.get('lr', 0.1)),
        'action_noise': float(level.get('action_noise', 0.0)),
        'grad_clip': (None if level.get('grad_clip') is None
                      else float(level['grad_clip'])),
    }
    assert budget['num_samples'] >= 1 and budget['n_steps'] >= 1
    assert budget['lr'] > 0, f'level {level_index}: lr must be > 0'
    return budget


def derive_manual(
    *,
    default_model: Any,
    raw_levels: list[dict],
    planning_horizon: int | None,
    H: int,
    device,
) -> HierarchyPlan:
    """Resolve and validate an explicit per-level hierarchy tree."""
    assert planning_horizon is not None, (
        "hierarchy_mode='manual' needs planning_horizon in the solver "
        'config (blocks) — it is asserted against plan_config.horizon'
    )
    assert planning_horizon == H, (
        f'solver planning_horizon {planning_horizon} != eval '
        f'plan_config.horizon {H} — set the layers to tile exactly the '
        f'eval horizon'
    )

    L = len(raw_levels)
    names = [str(level.get('name', f'L{d}'))
             for d, level in enumerate(raw_levels)]

    strategies: list[str] = []
    budgets: list[dict[str, Any]] = []
    for d, level in enumerate(raw_levels):
        for key in _SHARED_KEYS:
            assert key in level, (
                f"level {d} ('{names[d]}') missing required key "
                f"'{key}' — manual levels need plan_blocks, p_h, "
                f'n_subgoals and a budget (num_samples, n_steps, '
                f'var_scale, + topk for cem / lr for adam)'
            )
        strategy = str(level.get('strategy', 'cem'))
        assert strategy in ('cem', 'adam'), (
            f"level {d} ('{names[d]}'): unknown strategy "
            f'{strategy!r} — must be cem or adam'
        )
        strategies.append(strategy)
        budgets.append(_manual_budget(d, names[d], level, strategy))

    n_subgoals = [int(level.get('n_subgoals', 1)) for level in raw_levels]
    assert n_subgoals[0] == 1, (
        f"top level ('{names[0]}') must have n_subgoals: 1 — "
        'its single target is the true goal'
    )
    for d in range(1, L):
        assert 'n_subgoals' in raw_levels[d], (
            f"level {d} ('{names[d]}') needs n_subgoals "
            '(subgoals per parent solver)'
        )
        assert n_subgoals[d] >= 1, f'level {d}: n_subgoals must be >= 1'

    strides = [int(level['p_h']) for level in raw_levels]
    plans = [int(level['plan_blocks']) for level in raw_levels]
    commits = list(plans)  # full commit
    for d in range(L):
        assert strides[d] >= 1 and plans[d] >= 1
        assert plans[d] % strides[d] == 0, (
            f"level {d} ('{names[d]}'): p_h={strides[d]} must divide "
            f'plan_blocks={plans[d]} (rollout chunk alignment)'
        )

    n_nodes = [1]
    for d in range(1, L):
        n_nodes.append(n_nodes[-1] * n_subgoals[d])

    spacing: list[int | None] = [None]
    for d in range(1, L):
        parent_plan, n = plans[d - 1], n_subgoals[d]
        assert parent_plan % n == 0, (
            f"level {d} ('{names[d]}'): parent plan_blocks "
            f'{parent_plan} not divisible by n_subgoals {n} — subgoal '
            f'spacing must be a whole number of blocks'
        )
        s = parent_plan // n
        assert s % strides[d - 1] == 0, (
            f"level {d}: spacing {s} not on the parent's p_h="
            f'{strides[d - 1]} chunk grid — the parent never predicted '
            f'intermediate states there (adjust n_subgoals)'
        )
        assert s % strides[d] == 0, (
            f"level {d}: spacing {s} not on this level's p_h="
            f'{strides[d]} chunk grid — cannot slice/score subgoal '
            f'latents at those blocks'
        )
        spacing.append(s)
        assert plans[d] >= s, (
            f"level {d} ('{names[d]}') plans {plans[d]} blocks "
            f'but its subgoals sit {s} blocks apart — solvers would have '
            f'fewer actions than their subgoal distance (solver 0 could '
            f'not even reach its subgoal: empty cost window). Raise '
            f'plan_blocks to at least the spacing.'
        )

    # Every subgoal must lie strictly ahead of its solver start and no later
    # than that solver's full-commit end. The rightmost edge targets the goal.
    for d in range(1, L):
        plan_blocks, s = plans[d], spacing[d]
        for i in range(n_nodes[d] - 1):
            start = i * plan_blocks
            parent_index, child_index = divmod(i, n_subgoals[d])
            goal_block = (
                parent_index * plans[d - 1] + (child_index + 1) * s
            )
            assert start < goal_block, (
                f"level {d} ('{names[d]}') solver {i}: subgoal at "
                f'block {goal_block} is not ahead of its start at {start} — '
                f'plan_blocks {plan_blocks} > spacing {s} drifts siblings past '
                f'the subgoal grid; reduce plan_blocks or n_subgoals'
            )
            assert goal_block <= start + plan_blocks, (
                f"level {d} ('{names[d]}') solver {i}: subgoal at "
                f'block {goal_block} beyond its plan end {start + plan_blocks} — '
                f'increase plan_blocks'
            )

    H0 = n_nodes[-1] * commits[-1]
    assert H0 <= H, (
        f'hierarchy assembles {H0} blocks '
        f'({n_nodes[-1]} bottom solvers x {commits[-1]}) > '
        f'planning_horizon {H} — total length surpasses the planning '
        f'horizon'
    )

    model_specs = [level.get('model') for level in raw_levels]
    level_models = [
        load_level_model(default_model, level, strides[d], device)
        for d, level in enumerate(raw_levels)
    ]
    levels = tuple(
        LevelSpec(
            name=names[d],
            strategy=strategies[d],
            p_h=strides[d],
            plan_blocks=plans[d],
            commit=commits[d],
            n_subgoals=n_subgoals[d],
            spacing=spacing[d],
            n_nodes=n_nodes[d],
            budget=budgets[d],
            model_spec=model_specs[d],
            model=level_models[d],
        )
        for d in range(L)
    )
    return HierarchyPlan(
        mode='manual', horizon=H, levels=levels, H0=H0,
        bonus_blocks=0, n_branch=None,
    )
