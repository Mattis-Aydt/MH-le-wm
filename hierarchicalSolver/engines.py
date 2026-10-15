"""Observation- and latent-conditioned hierarchical planning engines."""

from __future__ import annotations

import torch


def plan_obs(solver, info: dict, depth: int, prefix: torch.Tensor,
             target: torch.Tensor, is_final: bool,
             warm: torch.Tensor | None,
             goal_block: int | None = None) -> torch.Tensor:
    """Plan one observation-conditioned node and recursively expand children."""
    B, prefix_len = prefix.shape[0], prefix.shape[1]
    P, C, g = solver.plan[depth], solver.commit[depth], solver.g[depth]
    model = solver.level_models[depth]
    budget = solver.budgets[depth]

    # Cost window in chunk units. prefix_len is g-aligned by construction.
    if solver.hierarchy_mode == 'manual':
        if goal_block is None:          # goal-aimed: final step of the plan
            lo = hi = (prefix_len + P) // g
        else:                           # subgoal-aimed: [G, plan end]
            lo, hi = goal_block // g, (prefix_len + P) // g
    else:                               # auto: arrival window [cover, plan]
        lo, hi = (prefix_len + C) // g, (prefix_len + P) // g

    cost_fn = solver._obs_node_cost(model, info, prefix, target, lo, hi, g)
    winner, elite = solver._optimize(depth, cost_fn, B, P, warm)
    solver._acc_cost(depth, elite, B)

    if depth == solver.n_levels - 1:
        return winner[:, :C]

    n = solver.n_children[depth]
    spacing = solver.spacing[depth + 1]
    child_model, child_g = solver.level_models[depth + 1], solver.g[depth + 1]

    # Child subgoals must live in the child model's latent space. Reuse the
    # parent rollout when model and stride match; otherwise re-encode with the
    # child model by rolling the same action sequence once.
    if child_model is model and child_g == g:
        subgoal_latents = solver._node_latents(model, info, prefix, winner, g)
        subgoal_stride = g
    else:
        subgoal_latents = solver._node_latents(
            child_model, info, prefix, winner, child_g
        )
        subgoal_stride = child_g

    commits = []
    for child_index in range(n):
        child_is_final = is_final and (child_index == n - 1)
        child_goal_block = prefix_len + (child_index + 1) * spacing
        child_target = (
            solver._goal_latents[depth + 1] if child_is_final
            else subgoal_latents[:, child_goal_block // subgoal_stride]
        )
        child_warm_start = solver._child_warm(
            winner, child_index * solver.commit[depth + 1],
            solver.plan[depth + 1]
        )
        child_prefix = (
            torch.cat([prefix] + commits, dim=1) if commits else prefix
        )
        commits.append(
            plan_obs(
                solver, info, depth + 1, child_prefix, child_target,
                child_is_final, child_warm_start,
                None if child_is_final else child_goal_block,
            )
        )
    return torch.cat(commits, dim=1)


def plan_latent(solver, info: dict, warm_top: torch.Tensor | None,
                B: int) -> torch.Tensor:
    """Plan one full latent-conditioned hierarchy, batched level by level."""
    # Latent mode requires one shared model/latent space (checked at configure).
    model = solver.level_models[0]
    starts = solver._encode_obs(model, info, B)                           # (B,D)
    targets = solver._goal_latents[0]                                     # (B,D)
    node_final = torch.ones(B, dtype=torch.bool, device=solver.device)
    warms = warm_top                                                      # (B,H0,A)|None

    for depth in range(solver.n_levels):
        P, C, g = solver.plan[depth], solver.commit[depth], solver.g[depth]
        n_nodes = solver.n_nodes[depth]
        N = B * n_nodes
        budget = solver.budgets[depth]

        # Window is in chunk units relative to each node start.
        lo = (C if depth == 0 else solver.spacing[depth]) // g
        cost_fn = solver._latent_node_cost(
            model, starts, targets, lo, P // g, P, g
        )
        winners, elite = solver._optimize(depth, cost_fn, N, P, warms)
        solver._acc_cost(depth, elite, B)

        if depth == solver.n_levels - 1:
            return winners[:, :C].reshape(B, n_nodes * C, -1)

        # Subgoal extraction is post-optimization and never needs gradients.
        with solver._no_grad_if_mixed():
            latents = model.latent_rollout(
                starts.unsqueeze(1), winners.unsqueeze(1), steps_per_chunk=g
            )[:, 0]                                                       # (N,P//g+1,D)

        n = solver.n_children[depth]
        spacing = solver.spacing[depth + 1]
        assert spacing % g == 0, 'subgoal spacing must align with stride g'
        child_indices = torch.arange(n, device=solver.device)

        starts = latents[:, child_indices * (spacing // g), :].reshape(N * n, -1)
        targets = latents[:, (child_indices + 1) * (spacing // g), :].reshape(N * n, -1)

        # The rightmost edge inherits the true goal.
        goal_per_child = solver._goal_latents[depth + 1].repeat_interleave(
            n_nodes * n, dim=0
        )
        use_goal = (
            node_final.repeat_interleave(n)
            & (child_indices.repeat(N) == n - 1)
        )
        targets[use_goal] = goal_per_child[use_goal]
        node_final = (
            node_final.repeat_interleave(n)
            & (child_indices.repeat(N) == n - 1)
        )
        warms = solver._child_warms_batched(
            winners, solver.plan[depth + 1], spacing, n
        )

    raise AssertionError('unreachable')
