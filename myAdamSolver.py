"""Gradient-based solver (Adam) for MH-le-wm eval — subclasses the installed
stable_worldmodel GradientSolver with two changes:

1. DEVICE FIX (package bug): GradientSolver.init_action() only moves actions
   to self.device inside the `remaining > 0` branch, but prepare_init_action
   always returns a full-horizon CPU tensor -> the noise injection
   `actions[:, 1:] += torch.randn(..., device=self.device)` crashes with
   "Expected all tensors to be on the same device" whenever
   num_samples > 1 and device = "cuda". (num_samples=1 silently skips the
   empty slice, which is why the package default never hits it.)
   Fixed here by moving actions to self.device before the parent logic.

2. optimizer_cls defaults to Adam. Hydra yaml cannot pass class references,
   so this default has to live in code; optimizer_kwargs (e.g. lr) stay
   configurable from the yaml.

Hookup: solver group yaml with `_target_: myAdamSolver.MyAdamSolver`,
this file next to eval_solver.py. configure()/solve()/protocol inherited.
"""

import torch
from stable_worldmodel.solver import GradientSolver


class MyAdamSolver(GradientSolver):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("optimizer_cls", torch.optim.Adam)
        kwargs.setdefault("optimizer_kwargs", {"lr": 0.1})
        super().__init__(*args, **kwargs)

    def init_action(self, n_envs: int, actions: torch.Tensor | None = None) -> None:
        if actions is not None:
            actions = actions.to(self.device)
        super().init_action(n_envs, actions)
