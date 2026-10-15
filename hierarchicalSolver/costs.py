"""Model-facing cost and encoding helpers."""

from __future__ import annotations

import torch


def expand_info(info: dict, N: int, S: int) -> dict:
    """Expand tensor entries from ``(N, ...)`` to ``(N, S, ...)``.

    ``N`` is explicit because non-tensor metadata cannot reliably provide the
    environment batch dimension.
    """
    out = {}
    for key, value in info.items():
        if torch.is_tensor(value):
            assert value.shape[0] == N, (
                f'info[{key!r}] batch {value.shape[0]} != candidates batch {N}'
            )
            out[key] = value.unsqueeze(1).expand(N, S, *value.shape[1:])
        else:
            out[key] = value
    return out


def window_cost(pred: torch.Tensor, target: torch.Tensor,
                lo: int, hi: int) -> torch.Tensor:
    """Minimum summed squared latent error over rollout window ``[lo, hi]``."""
    window = pred[:, :, lo : hi + 1, :]                                  # (N,S,W,D)
    target = target.reshape(target.shape[0], 1, 1, target.shape[-1])     # (N,1,1,D)
    distance = ((window - target) ** 2).sum(-1)                          # (N,S,W)
    return distance.min(dim=2).values


def obs_node_cost(model, info: dict, prefix: torch.Tensor,
                  target: torch.Tensor, lo: int, hi: int, g: int):
    """Cost closure that rolls candidates after a frozen action prefix."""
    def cost_fn(candidates: torch.Tensor) -> torch.Tensor:
        N, S = candidates.shape[:2]
        full = torch.cat(
            [prefix.unsqueeze(1).expand(N, S, -1, -1), candidates], dim=2
        )
        out = model.rollout(expand_info(info, N, S), full, steps_per_chunk=g)
        return window_cost(out['predicted_emb'], target, lo, hi)

    return cost_fn


def latent_node_cost(model, starts: torch.Tensor, targets: torch.Tensor,
                     Tc: int, Pc: int, P: int, g: int):
    """Cost closure that rolls candidates from one latent per node."""
    def cost_fn(candidates: torch.Tensor) -> torch.Tensor:
        N, S = candidates.shape[:2]
        # latent_rollout contract: emb (B', M, D), actions (B', S', T, A).
        start_embeddings = starts.unsqueeze(1).expand(N, S, -1).reshape(N * S, 1, -1)
        actions = candidates.reshape(N * S, 1, P, -1)
        pred = model.latent_rollout(
            start_embeddings, actions, steps_per_chunk=g
        )  # (N*S, 1, Pc+1, D)
        pred = pred.reshape(N, S, Pc + 1, -1)
        return window_cost(pred, targets, Tc, Pc)

    return cost_fn


def node_latents(model, info: dict, prefix: torch.Tensor,
                 winner: torch.Tensor, g: int) -> torch.Tensor:
    """Roll ``[prefix | winner]`` once and return predicted node latents."""
    full = torch.cat([prefix, winner], dim=1).unsqueeze(1)               # (N,1,len,A)
    out = model.rollout(
        expand_info(info, winner.shape[0], 1), full, steps_per_chunk=g
    )
    return out['predicted_emb'][:, 0]


def encode_goal(model, info: dict, N: int) -> torch.Tensor:
    """Encode the true goal into ``model``'s latent space, shape ``(N, D)``."""
    expanded = expand_info(info, N, 1)
    goal = {k: v[:, 0] for k, v in expanded.items() if torch.is_tensor(v)}
    goal['pixels'] = goal['goal']
    for key in list(goal.keys()):
        if key.startswith('goal_'):
            goal[key[len('goal_'):]] = goal.pop(key)
    goal.pop('action', None)
    encoded = model.encode(goal)
    return encoded['emb'][:, -1, :]


def encode_obs(model, info: dict, N: int) -> torch.Tensor:
    """Encode the current frame as the start latent, shape ``(N, D)``."""
    expanded = expand_info(info, N, 1)
    initial = {k: v[:, 0] for k, v in expanded.items() if torch.is_tensor(v)}
    initial.pop('action', None)
    encoded = model.encode(initial)
    return encoded['emb'][:, -1, :]
