"""CEM/Adam adapters around the shared optimization cores."""

from __future__ import annotations

import contextlib

import torch

from .solverCores import adam_optimize, cem_optimize

def cem(solver, cost_fn, N: int, P: int, budget: dict,
        init_mean: torch.Tensor | None):
    """Optimize ``N`` independent ``P``-block plans with CEM."""
    if init_mean is None:
        warm_mean = None
    else:
        warm_mean = init_mean.to(device=solver.device, dtype=solver.dtype)
        assert warm_mean.shape == (N, P, solver.action_dim), (
            f'warm start shape {warm_mean.shape} != {(N, P, solver.action_dim)}'
        )
    out = cem_optimize(
        cost_fn,
        n=N, plan_len=P, action_dim=solver.action_dim,
        num_samples=budget['num_samples'], n_steps=budget['n_steps'],
        topk=budget['topk'], var_scale=budget['var_scale'],
        torch_gen=solver.torch_gen, device=solver.device, dtype=solver.dtype,
        warm_mean=warm_mean,
    )
    return out['winner'], out['elite_vals'].mean(dim=1)


def gd(solver, cost_fn, N: int, P: int, budget: dict,
       init_mean: torch.Tensor | None):
    """Optimize ``N`` independent plans with Adam over candidate actions."""
    if init_mean is None:
        warm = None
    else:
        warm = init_mean.detach().clone().to(
            device=solver.device, dtype=solver.dtype
        )
        assert warm.shape == (N, P, solver.action_dim), (
            f'warm start shape {warm.shape} != {(N, P, solver.action_dim)}'
        )
    out = adam_optimize(
        cost_fn,
        n=N, plan_len=P, action_dim=solver.action_dim,
        num_samples=budget['num_samples'], n_steps=budget['n_steps'],
        var_scale=budget['var_scale'],
        torch_gen=solver.torch_gen, device=solver.device, dtype=solver.dtype,
        warm=warm,
        optimizer_cls=torch.optim.Adam,
        optimizer_kwargs={'lr': budget['lr']},
        grad_clip=budget['grad_clip'],
        action_noise=budget['action_noise'],
        winner_mode='reeval',
    )
    return out['winner'].contiguous(), out['best_cost']


def no_grad_if_mixed(solver):
    """Use plain ``no_grad`` for CEM units when any Adam unit needs autograd."""
    return torch.no_grad() if solver._mixed else contextlib.nullcontext()


def run_strategy(solver, strategy: str, cost_fn, N: int, P: int,
                 budget: dict, warm: torch.Tensor | None):
    """Dispatch one optimization unit to its configured strategy."""
    if strategy == 'cem':
        with no_grad_if_mixed(solver):
            return cem(solver, cost_fn, N, P, budget, warm)
    return gd(solver, cost_fn, N, P, budget, warm)
