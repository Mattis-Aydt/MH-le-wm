"""Warm-start tensor utilities."""

from __future__ import annotations

import torch


def fit_length(actions: torch.Tensor, P: int) -> torch.Tensor:
    """Truncate to ``P`` blocks or zero-pad (the flat-solver convention)."""
    if actions.shape[1] >= P:
        return actions[:, :P].contiguous()
    pad = torch.zeros(
        actions.shape[0], P - actions.shape[1], actions.shape[2],
        device=actions.device, dtype=actions.dtype,
    )
    return torch.cat([actions, pad], dim=1)


def child_warm(winner: torch.Tensor, start: int, length: int) -> torch.Tensor:
    """Slice a child warm start, repeat-last padding when necessary."""
    if start >= winner.shape[1]:
        return winner[:, -1:].expand(-1, length, -1).contiguous()
    available = winner[:, start:]
    if available.shape[1] >= length:
        return available[:, :length]
    pad = available[:, -1:].expand(-1, length - available.shape[1], -1)
    return torch.cat([available, pad], dim=1)


def child_warms_batched(winners: torch.Tensor, P_next: int,
                        spacing: int, n: int) -> torch.Tensor:
    """Create all child warm starts for one level in one tensor operation."""
    N, P, A = winners.shape
    starts = torch.arange(n, device=winners.device) * spacing             # (n,)
    indices = (
        starts.view(1, n, 1)
        + torch.arange(P_next, device=winners.device).view(1, 1, P_next)
    )
    indices = indices.clamp(max=P - 1)                                    # (1,n,P_next)
    expanded = winners.unsqueeze(1).expand(N, n, P, A)
    warm = torch.gather(
        expanded, 2, indices.unsqueeze(-1).expand(N, n, P_next, A)
    )                                                                      # (N,n,P_next,A)
    return warm.reshape(N * n, P_next, A)
