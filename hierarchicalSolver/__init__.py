"""Hierarchical world-model planner package.

``HierarchicalSolver`` plans action-block sequences through recursive latent
subgoals. Each level can use CEM or Adam, while observation and latent
conditioning engines share the same resolved geometry and optimizer cores.

The package root preserves the original Hydra target:
``hierarchicalSolver.HierarchicalSolver``.
"""

from .solver import HierarchicalSolver, _iroot_floor
from .types import HierarchyPlan, LevelSpec

__all__ = [
    'HierarchicalSolver',
    'HierarchyPlan',
    'LevelSpec',
    '_iroot_floor',
]
