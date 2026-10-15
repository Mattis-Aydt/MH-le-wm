"""Shared trajectory-optimization cores: sampling (CEM) and gradient (Adam).

Single implementation used by myCEMSolver / myAdamSolver (flat solvers) and
hierarchicalSolver (per-level cores). Each core is a pure function of a cost
callable + warm start; the caller owns the torch.Generator (RNG-stream control
stays with the solver) and chooses the autograd context (inference_mode /
no_grad / none) outside.

cost_fn signature: candidates (N, S, P, A) -> costs (N, S).
For adam_optimize the costs must be differentiable w.r.t. the candidates.

Numerics are bit-identical to the implementations these replaced:
- cem_optimize  == myCEMSolver / HierarchicalCEM inner loop
                  (refit: mean = elites.mean, var = elites.std (unbiased);
                  var_scale seeds the initial var only)
- adam_optimize == stable_worldmodel GradientSolver loop with
                  winner_mode='pre_update' (ranks by the last pre-step costs),
                  or winner_mode='reeval' (fresh cost eval after the final
                  step — hierarchicalSolver GD levels).
"""

from __future__ import annotations

import torch


def cem_optimize(
    cost_fn,
    *,
    n: int,
    plan_len: int,
    action_dim: int,
    num_samples: int,
    n_steps: int,
    topk: int,
    var_scale: float,
    torch_gen: torch.Generator,
    device,
    dtype: torch.dtype,
    warm_mean: torch.Tensor | None = None,
    warm_var: torch.Tensor | None = None,
    step_callback=None,
) -> dict:
    """CEM over plan_len-step action sequences for n nodes.

    warm_mean / warm_var: (n, plan_len, action_dim) distribution starts;
    defaults zeros / var_scale*ones. step_callback (optional) is called each
    iteration after the refit with the myCEMSolver callback kwargs.
    Returns dict(winner=final mean (n,P,A), mean, var, elite_vals (n,topk),
    elite_inds (n,topk)) from the last iteration.
    """
    if warm_mean is None:
        mean = torch.zeros(n, plan_len, action_dim, dtype=dtype, device=device)
    else:
        mean = warm_mean.to(device=device, dtype=dtype)
    if warm_var is None:
        var = var_scale * torch.ones(
            n, plan_len, action_dim, dtype=dtype, device=device
        )
    else:
        var = warm_var.to(device=device, dtype=dtype)

    vals = inds = None
    for step in range(n_steps):
        cand = torch.randn(
            n, num_samples, plan_len, action_dim,
            generator=torch_gen, device=device, dtype=dtype,
        )
        cand = cand * var.unsqueeze(1) + mean.unsqueeze(1)
        cand[:, 0] = mean  # force the current mean as first candidate

        costs = cost_fn(cand)  # (n, num_samples)
        assert costs.shape == (n, num_samples), (
            f'cost shape {costs.shape} != {(n, num_samples)}'
        )

        vals, inds = torch.topk(costs, k=topk, dim=1, largest=False)
        bidx = torch.arange(n, device=device).unsqueeze(1).expand(-1, topk)
        elites = cand[bidx, inds]  # (n, topk, P, A)
        prev_mean, prev_var = mean, var
        mean = elites.mean(dim=1)
        var = elites.std(dim=1)

        if step_callback is not None:
            step_callback(
                step=step, candidates=cand, costs=costs,
                topk_vals=vals, topk_inds=inds, topk_candidates=elites,
                mean=mean, var=var, prev_mean=prev_mean, prev_var=prev_var,
            )

    return {
        'winner': mean, 'mean': mean, 'var': var,
        'elite_vals': vals, 'elite_inds': inds,
    }


def adam_optimize(
    cost_fn,
    *,
    n: int,
    plan_len: int,
    action_dim: int,
    num_samples: int,
    n_steps: int,
    var_scale: float,
    torch_gen: torch.Generator,
    device,
    dtype: torch.dtype,
    warm: torch.Tensor | None = None,
    optimizer_cls=torch.optim.Adam,
    optimizer_kwargs: dict | None = None,
    grad_clip: float | None = None,
    action_noise: float = 0.0,
    winner_mode: str = 'reeval',
    step_callback=None,
) -> dict:
    """Adam over num_samples candidate plans per node.

    warm: None | (n, plan_len, action_dim) mean start — expanded to
        num_samples copies, all but candidate 0 get var_scale init noise
        (GradientSolver convention); | (n, num_samples, plan_len, action_dim)
        pre-noised candidates, cloned and optimized as-is (package
        GradientSolver path where init noise was already applied globally).
    winner_mode: 'reeval' = winner by a fresh cost eval after the final step;
        'pre_update' = winner ranked by the last pre-step costs (package
        GradientSolver behavior).
    Returns dict(winner (n,P,A) detached, best_cost (n,), candidates
    (n,S,P,A) optimized leaf, cost_history (list of per-step batch cost
    sums), last_costs (n,S)).
    """
    if warm is not None and warm.dim() == 4:
        assert warm.shape == (n, num_samples, plan_len, action_dim), (
            f'warm shape {warm.shape} != {(n, num_samples, plan_len, action_dim)}'
        )
        x = warm.clone().detach()
        x.requires_grad = True
    else:
        if warm is None:
            mean = torch.zeros(n, plan_len, action_dim, dtype=dtype, device=device)
        else:
            # detach+clone: sever any autograd/inference ties from the caller
            mean = warm.detach().clone().to(device=device, dtype=dtype)
            assert mean.shape == (n, plan_len, action_dim), (
                f'warm shape {mean.shape} != {(n, plan_len, action_dim)}'
            )
        x = mean.unsqueeze(1).repeat_interleave(num_samples, dim=1)
        x[:, 1:] += (  # noise all but candidate 0
            torch.randn(x[:, 1:].shape, generator=torch_gen,
                        device=device, dtype=dtype)
            * var_scale
        )
        x = x.detach().requires_grad_(True)  # leaf

    optim = optimizer_cls([x], **(optimizer_kwargs or {'lr': 1.0}))
    cost_history = []
    costs = None
    for step in range(n_steps):
        costs = cost_fn(x)  # (n, num_samples)
        assert isinstance(costs, torch.Tensor) and costs.shape == (
            n, num_samples
        ), f'cost shape {costs.shape} != {(n, num_samples)}'
        assert costs.requires_grad, (
            'adam_optimize: costs must require grad — do not run under '
            'inference_mode/no_grad, and the model rollout must be '
            'differentiable w.r.t. the candidates'
        )
        cost = costs.sum()
        cost.backward()
        if step_callback is not None:
            step_callback(step=step, params=x, cost=cost, costs=costs)
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(x, grad_clip)
        optim.step()
        optim.zero_grad(set_to_none=True)
        if action_noise > 0:
            x.data.add_(
                torch.randn(x.shape, generator=torch_gen,
                            device=device, dtype=dtype)
                * action_noise
            )
        cost_history.append(cost.item())

    if winner_mode == 'pre_update':
        top_idx = torch.argsort(costs, dim=1)[:, 0]  # package quirk: pre-step
    else:
        with torch.no_grad():
            costs = cost_fn(x)  # fresh eval after the final step
        top_idx = costs.argmin(dim=1)
    rows = torch.arange(n, device=x.device)
    return {
        'winner': x.detach()[rows, top_idx],
        'best_cost': costs[rows, top_idx].detach(),
        'candidates': x,
        'cost_history': cost_history,
        'last_costs': costs,
    }
