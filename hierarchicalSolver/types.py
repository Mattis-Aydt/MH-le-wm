"""Resolved hierarchy data structures.

The solver configuration is resolved once at ``configure`` time into an
immutable ``HierarchyPlan``. Runtime planning code reads this resolved plan
instead of reinterpreting raw constructor/configuration dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LevelSpec:
    """One resolved hierarchy level."""

    name: str
    strategy: str
    p_h: int
    plan_blocks: int
    commit: int
    n_subgoals: int
    spacing: int | None
    n_nodes: int
    budget: dict[str, Any]
    model_spec: str | None
    model: Any


@dataclass(frozen=True)
class HierarchyPlan:
    """Fully resolved hierarchy geometry for one planning horizon."""

    mode: str
    horizon: int
    levels: tuple[LevelSpec, ...]
    H0: int
    bonus_blocks: int = 0
    n_branch: int | None = None

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    @property
    def names(self) -> list[str]:
        return [level.name for level in self.levels]

    @property
    def strategies(self) -> list[str]:
        return [level.strategy for level in self.levels]

    @property
    def g(self) -> list[int]:
        return [level.p_h for level in self.levels]

    @property
    def plan(self) -> list[int]:
        return [level.plan_blocks for level in self.levels]

    @property
    def commit(self) -> list[int]:
        return [level.commit for level in self.levels]

    @property
    def n_subgoals(self) -> list[int]:
        return [level.n_subgoals for level in self.levels]

    @property
    def spacing(self) -> list[int | None]:
        return [level.spacing for level in self.levels]

    @property
    def n_nodes(self) -> list[int]:
        return [level.n_nodes for level in self.levels]

    @property
    def budgets(self) -> list[dict[str, Any]]:
        return [level.budget for level in self.levels]

    @property
    def model_specs(self) -> list[str | None]:
        return [level.model_spec for level in self.levels]

    @property
    def level_models(self) -> list[Any]:
        return [level.model for level in self.levels]

    @property
    def n_children(self) -> list[int]:
        return self.n_subgoals[1:]

    @property
    def b(self) -> list[int]:
        if self.mode == 'auto':
            return [
                level.plan_blocks - level.commit
                for level in self.levels
            ]
        return [0] + [
            level.plan_blocks - (level.spacing or 0)
            for level in self.levels[1:]
        ]

    @property
    def tail(self) -> int:
        return self.horizon - self.H0
