"""Human-readable diagnostics for resolved hierarchical plans."""

from __future__ import annotations

import numpy as np

from .models import path_tag


def budget_tag(strategy: str, budget: dict) -> str:
    """Compact per-level optimizer/budget label."""
    if strategy == 'cem':
        return (f"CEM {budget['num_samples']}x{budget['n_steps']} "
                f"topk={budget['topk']} var={budget['var_scale']}")
    return (f"ADAM {budget['num_samples']} cand x {budget['n_steps']} steps "
            f"lr={budget['lr']} var={budget['var_scale']} "
            f"noise={budget['action_noise']} clip={budget['grad_clip']}")


def describe(solver, H: int) -> str:
    """Full human-readable dump of what the config resolves to."""
    L = solver.n_levels
    ab = solver._config.action_block
    receding = getattr(solver._config, 'receding_horizon', '?')
    width = 78
    lines = [
        '=' * width,
        'HierarchicalSolver — resolved planning structure'.center(width),
        '=' * width,
        f'inputs:   H={H} blocks (x action_block={ab} = {H * ab} env frames), '
        f'receding={receding} blocks',
        f'          mode={solver.hierarchy_mode}, n_levels={L}'
        + (f', bonus_fraction={solver.bonus_fraction}'
           if solver.hierarchy_mode == 'auto' else ' (levels given explicitly)')
        + f', conditioning={solver.conditioning}, tail_mode={solver.tail_mode}',
    ]

    if solver.hierarchy_mode == 'auto':
        lines.append(
            'budgets:  top:  '
            + budget_tag(solver.top_strategy, solver.coarse_budget)
        )
        lines.append(
            '          deep: '
            + budget_tag(solver.fine_strategy, solver.fine_budget)
            + '  (all levels below top)'
        )
        if solver.tail > 0 and solver.tail_mode == 'cem':
            lines.append(
                '          tail: '
                + budget_tag(solver.tail_strategy, solver.fine_budget)
                + '  @ g=1'
            )
        if L == 1:
            lines.append(
                f'derived:  L=1 -> flat {solver.top_strategy} over all {H} '
                f'blocks toward the true goal, g={solver.g[0]} '
                '(baseline-equivalent)'
            )
        else:
            n = solver.n_children[0]
            consumed = sum(
                int(np.prod(solver.n_children[:d])) * solver.b[d]
                for d in range(1, L)
            )
            lines.append(
                f'derived:  bonus pool B={solver.bonus_blocks} blocks '
                f'({solver.bonus_fraction:.0%} of H) -> first-level base='
                f'{H - solver.bonus_blocks} -> branching n={n}, H0={solver.H0}'
            )
            lines.append(
                f'          assembled plan={solver.H0} blocks ({solver.H0 * ab} frames), '
                f'pad={solver.tail} blocks ({solver.tail * ab} frames) -> '
                f'{solver.tail_mode}; bonus consumed={consumed}/'
                f'{solver.bonus_blocks}, rounding leftover={H - solver.H0 - consumed}'
            )
    else:
        tail_note = ''
        if solver.tail > 0 and solver.tail_mode == 'cem':
            tail_note = (
                f' [tail: {path_tag(solver.tail_model_spec)} @ g=1, '
                + budget_tag(solver.tail_strategy, solver.fine_budget) + ']'
            )
        lines.append(
            f'derived:  manual levels (full commit) -> assembled plan='
            f'{solver.H0} blocks ({solver.H0 * ab} frames), tail={solver.tail} '
            f'blocks ({solver.tail * ab} frames) -> {solver.tail_mode}'
            + tail_note
        )
        lines.append('budgets:  per level (see tree)')

    if L > 1 or solver.hierarchy_mode == 'manual':
        lines.append('tree:')
        total_planners = 0
        n_cem = n_adam = 0
        for d in range(L):
            P, C, g = solver.plan[d], solver.commit[d], solver.g[d]
            tag = 'top' if d == 0 else ('bottom' if d == L - 1 else 'mid')
            name = solver.names[d] if hasattr(solver, 'names') else f'L{d}'
            model_label = path_tag(solver._model_specs[d])
            segment = (
                f'plan_blocks={P} ({P // g} chunks @ p_h={g}), commits {C}, '
                f'model={model_label}, {budget_tag(solver.strategies[d], solver.budgets[d])}'
            )
            if d == 0:
                if solver.hierarchy_mode == 'manual':
                    window = f'cost window final step (+{P})'
                else:
                    window = f'cost window [{C},{P}]'
            elif solver.hierarchy_mode == 'manual':
                window = (f'arrival window [subgoal, +{P}] '
                          f'(spacing {solver.spacing[d]})')
            else:
                window = f'arrival window [{C},{P}]'
            target = 'target: TRUE GOAL' if d == 0 else 'target: parent subgoal'
            if d < L - 1:
                children = (
                    f'-> {solver.n_children[d]} children each, spacing '
                    f'{solver.spacing[d + 1]} blocks'
                )
            else:
                children = f'-> commits {C} blocks each'
            lines.append(
                f'  L{d} "{name}" ({tag}) [{solver.strategies[d]}]: '
                f'{solver.n_nodes[d]} planner(s) | {segment} | {window} | '
                f'{target} {children}'
            )
            total_planners += solver.n_nodes[d]
            n_cem += solver.n_nodes[d] * (solver.strategies[d] == 'cem')
            n_adam += solver.n_nodes[d] * (solver.strategies[d] == 'adam')
        solves = total_planners + (
            1 if (solver.tail and solver.tail_mode == 'cem') else 0
        )
        mix = f' ({n_cem} cem, {n_adam} adam)' if n_adam else ''
        lines.append(
            f'totals:   {total_planners} planners{mix} -> {solves} solves '
            f'per replan; rightmost edge always targets the true goal'
        )
    lines.append('=' * width)
    return '\n'.join(lines)
