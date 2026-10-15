"""Tail completion for hierarchical plans that undershoot the horizon."""

from __future__ import annotations

import torch


def make_tail(solver, info: dict, assembled: torch.Tensor) -> torch.Tensor:
    """Append ``H - H0`` blocks to the assembled bottom-level plan."""
    if solver.tail == 0:
        return assembled
    B, _, A = assembled.shape

    if solver.tail_mode == 'zeros':
        tail = torch.zeros(
            B, solver.tail, A, device=solver.device, dtype=solver.dtype
        )
    elif solver.tail_mode == 'repeat':
        tail = assembled[:, -1:].expand(B, solver.tail, A).contiguous()
    else:
        # Optimizer tail: from the assembled end-state to the true goal at g=1.
        H = solver.horizon
        warm = assembled[:, -1:].expand(B, solver.tail, A).contiguous()
        cost_fn = solver._obs_node_cost(
            solver._tail_model, info, assembled,
            solver._goal_latent_tail, H, H, 1,
        )
        tail, elite = solver._run_strategy(
            solver.tail_strategy, cost_fn, B, solver.tail,
            solver.fine_budget, warm,
        )
        solver._acc_cost(solver.n_levels - 1, elite, B)

    return torch.cat([assembled, tail], dim=1)
