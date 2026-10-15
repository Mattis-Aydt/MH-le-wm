"""Public solver protocol and orchestration for the hierarchical planner."""

from __future__ import annotations

import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box
from loguru import logger as logging

from . import costs, diagnostics, engines, optimizers, tail, warmstart
from .geometry import (
    _ADAM_ONLY,
    _CEM_ONLY,
    _SHARED_KEYS,
    derive_auto,
    derive_manual,
    iroot_floor,
)
from .models import load_level_model, path_tag
from .types import HierarchyPlan


def _iroot_floor(x: int, L: int) -> int:
    """Backward-compatible alias for the auto-geometry integer root."""
    return iroot_floor(x, L)


class HierarchicalSolver:
    """Recursive multi-level planner with per-level CEM or Adam optimization."""

    # Kept as class attributes for compatibility with the monolithic module.
    _SHARED_KEYS = _SHARED_KEYS
    _CEM_ONLY = _CEM_ONLY
    _ADAM_ONLY = _ADAM_ONLY

    def __init__(
        self,
        model,
        batch_size: int = 1,
        device: str | torch.device = 'cpu',
        seed: int = 1234,
        hierarchy_mode: str = 'auto',
        n_levels: int = 2,
        bonus_fraction: float = 0.3,
        planning_horizon: int | None = None,
        levels: list | None = None,
        tail_model: str | None = None,
        conditioning: str = 'obs',
        tail_mode: str = 'cem',
        prediction_horizon: int = 1,
        top_strategy: str = 'cem',
        fine_strategy: str = 'cem',
        tail_strategy: str = 'cem',
        num_samples: int = 300,
        n_steps: int = 30,
        var_scale: float = 1.0,
        topk: int = 30,
        lr: float = 0.1,
        action_noise: float = 0.0,
        grad_clip: float | None = None,
        fine_num_samples: int = 128,
        fine_n_steps: int = 10,
        fine_var_scale: float = 1.0,
        fine_topk: int = 16,
        fine_lr: float = 0.1,
        fine_action_noise: float = 0.0,
        fine_grad_clip: float | None = None,
        callbacks: list | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.device = device
        self.torch_gen = torch.Generator(device=device).manual_seed(seed)

        self.hierarchy_mode = str(hierarchy_mode)
        self.n_levels = int(n_levels)
        self.bonus_fraction = float(bonus_fraction)
        self.planning_horizon = None if planning_horizon is None else int(planning_horizon)
        self.levels = [dict(level) for level in levels] if levels is not None else None
        self.tail_model_spec = tail_model
        self.conditioning = conditioning
        self.tail_mode = tail_mode
        self.prediction_horizon = int(prediction_horizon)

        self.top_strategy = str(top_strategy)
        self.fine_strategy = str(fine_strategy)
        self.tail_strategy = str(tail_strategy)
        for tag, strategy in (
            ('top_strategy', self.top_strategy),
            ('fine_strategy', self.fine_strategy),
            ('tail_strategy', self.tail_strategy),
        ):
            assert strategy in ('cem', 'adam'), (
                f"{tag} must be 'cem' or 'adam', got {strategy!r}"
            )

        self.coarse_budget = {
            'num_samples': int(num_samples), 'n_steps': int(n_steps),
            'var_scale': float(var_scale), 'topk': int(topk),
            'lr': float(lr), 'action_noise': float(action_noise),
            'grad_clip': None if grad_clip is None else float(grad_clip),
        }
        self.fine_budget = {
            'num_samples': int(fine_num_samples), 'n_steps': int(fine_n_steps),
            'var_scale': float(fine_var_scale), 'topk': int(fine_topk),
            'lr': float(fine_lr), 'action_noise': float(fine_action_noise),
            'grad_clip': None if fine_grad_clip is None else float(fine_grad_clip),
        }
        self.callbacks = list(callbacks) if callbacks else []

        assert self.hierarchy_mode in ('auto', 'manual'), (
            f'unknown hierarchy_mode: {self.hierarchy_mode}'
        )
        if self.hierarchy_mode == 'auto':
            assert self.n_levels >= 1
            assert 0.0 <= self.bonus_fraction < 1.0
            assert self.prediction_horizon == 1, (
                "hierarchy_mode='auto' assumes g=1 at every level (fxc1-1fs5). "
                "For multi-gap models use hierarchy_mode='manual' with "
                'per-level g — see module docstring.'
            )
        else:
            assert self.levels, "hierarchy_mode='manual' needs a non-empty levels: list"
        assert conditioning in ('obs', 'latent'), f'unknown conditioning: {conditioning}'
        assert tail_mode in ('cem', 'repeat', 'zeros'), (
            f"unknown tail_mode: {tail_mode} ('cem' = optimizer tail; which "
            'optimizer is set by tail_strategy)'
        )
        if conditioning == 'latent':
            assert hasattr(model, 'latent_rollout'), (
                "conditioning='latent' needs the refactored jepa.py exposing "
                'latent_rollout() — see HierarchicalCEM module docstring for '
                'the contract.'
            )

        try:
            self._dtype = next(model.parameters()).dtype
        except (AttributeError, StopIteration):
            self._dtype = torch.float32

    # ---------------- solver protocol ----------------

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        self._action_space = action_space
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))

        H = int(config.horizon)
        assert H >= 1

        if self.hierarchy_mode == 'manual':
            self._derive_manual(H)
        else:
            self._derive_auto(H)

        self.tail = H - self.H0
        assert self.tail >= 0, (
            f'assembled plan H0={self.H0} blocks > horizon H={H}'
        )
        self._tail_model = (
            self._load_level_model({'model': self.tail_model_spec}, 1)
            if (self.tail > 0 and self.tail_mode == 'cem')
            else self.model
        )
        if self.conditioning == 'latent':
            assert all(model is self.level_models[0] for model in self.level_models), (
                "conditioning='latent' chains latents parent -> child, which "
                'is only meaningful within ONE latent space: all levels must '
                'share the same model. Use obs conditioning for multi-model '
                'hierarchies (each level re-encodes subgoals with its own model).'
            )
            if self.hierarchy_mode == 'manual':
                for depth in range(1, self.n_levels):
                    assert self.plan[depth] == self.spacing[depth], (
                        f"conditioning='latent' + manual mode: level {depth} "
                        f"('{self.names[depth]}') has plan_blocks {self.plan[depth]} "
                        f'!= spacing {self.spacing[depth]} — latent chaining '
                        'reads child starts on the subgoal grid, so the '
                        'assembled plan only stays temporally coherent when '
                        'children tile the parent exactly (plan_blocks == '
                        'spacing). Use obs conditioning for drifted layouts.'
                    )

        # Any Adam unit forbids the global inference_mode wrapper.
        self._mixed = (
            any(strategy == 'adam' for strategy in self.strategies)
            or (self.tail > 0 and self.tail_mode == 'cem'
                and self.tail_strategy == 'adam')
        )

        if not isinstance(action_space, Box):
            logging.warning(
                f'Action space is discrete, got {type(action_space)}. '
                'HierarchicalSolver may not work as expected.'
            )
        print(self._describe(H))

    def _set_hierarchy(self, hierarchy: HierarchyPlan) -> None:
        """Install resolved geometry while preserving the old attribute API."""
        self.hierarchy_plan = hierarchy
        self.n_levels = hierarchy.n_levels
        self.names = hierarchy.names
        self.strategies = hierarchy.strategies
        self.budgets = hierarchy.budgets
        self.g = hierarchy.g
        self.plan = hierarchy.plan
        self.commit = hierarchy.commit
        self.spacing = hierarchy.spacing
        self.n_children = hierarchy.n_children
        self.n_nodes = hierarchy.n_nodes
        self.H0 = hierarchy.H0
        self.b = hierarchy.b
        self.bonus_blocks = hierarchy.bonus_blocks
        if hierarchy.n_branch is not None:
            self._n_branch = hierarchy.n_branch
        self._model_specs = hierarchy.model_specs
        self.level_models = hierarchy.level_models

    def _derive_auto(self, H: int) -> None:
        self._set_hierarchy(derive_auto(
            model=self.model,
            H=H,
            n_levels=self.n_levels,
            bonus_fraction=self.bonus_fraction,
            prediction_horizon=self.prediction_horizon,
            top_strategy=self.top_strategy,
            fine_strategy=self.fine_strategy,
            coarse_budget=self.coarse_budget,
            fine_budget=self.fine_budget,
        ))

    def _derive_manual(self, H: int) -> None:
        self._set_hierarchy(derive_manual(
            default_model=self.model,
            raw_levels=self.levels,
            planning_horizon=self.planning_horizon,
            H=H,
            device=self.device,
        ))

    def _load_level_model(self, spec: dict, g: int):
        return load_level_model(self.model, spec, g, self.device)

    # ---------------- diagnostics ----------------

    @staticmethod
    def _budget_tag(strategy: str, budget: dict) -> str:
        return diagnostics.budget_tag(strategy, budget)

    def _describe(self, H: int) -> str:
        return diagnostics.describe(self, H)

    def _tail_tag(self) -> str:
        return path_tag(self.tail_model_spec)

    def _model_tag(self, depth: int) -> str:
        return path_tag(self._model_specs[depth])

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim * self._config.action_block

    @property
    def horizon(self) -> int:
        return self._config.horizon

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    # ---------------- model, cost, and warm-start helpers ----------------

    def _expand_info(self, info: dict, N: int, S: int) -> dict:
        return costs.expand_info(info, N, S)

    @staticmethod
    def _window_cost(pred: torch.Tensor, target: torch.Tensor,
                     lo: int, hi: int) -> torch.Tensor:
        return costs.window_cost(pred, target, lo, hi)

    def _obs_node_cost(self, model, info: dict, prefix: torch.Tensor,
                       target: torch.Tensor, lo: int, hi: int, g: int):
        return costs.obs_node_cost(model, info, prefix, target, lo, hi, g)

    def _latent_node_cost(self, model, starts: torch.Tensor,
                          targets: torch.Tensor, Tc: int, Pc: int,
                          P: int, g: int):
        return costs.latent_node_cost(model, starts, targets, Tc, Pc, P, g)

    def _node_latents(self, model, info: dict, prefix: torch.Tensor,
                      winner: torch.Tensor, g: int) -> torch.Tensor:
        return costs.node_latents(model, info, prefix, winner, g)

    def _encode_goal(self, model, info: dict, N: int) -> torch.Tensor:
        return costs.encode_goal(model, info, N)

    def _encode_obs(self, model, info: dict, N: int) -> torch.Tensor:
        return costs.encode_obs(model, info, N)

    @staticmethod
    def _fit_length(actions: torch.Tensor, P: int) -> torch.Tensor:
        return warmstart.fit_length(actions, P)

    @staticmethod
    def _child_warm(winner: torch.Tensor, start: int, length: int) -> torch.Tensor:
        return warmstart.child_warm(winner, start, length)

    def _child_warms_batched(self, winners: torch.Tensor, P_next: int,
                             spacing: int, n: int) -> torch.Tensor:
        return warmstart.child_warms_batched(winners, P_next, spacing, n)

    # ---------------- optimizer adapters ----------------

    def _cem(self, cost_fn, N: int, P: int, budget: dict,
             init_mean: torch.Tensor | None):
        return optimizers.cem(self, cost_fn, N, P, budget, init_mean)

    def _gd(self, cost_fn, N: int, P: int, budget: dict,
            init_mean: torch.Tensor | None):
        return optimizers.gd(self, cost_fn, N, P, budget, init_mean)

    def _no_grad_if_mixed(self):
        return optimizers.no_grad_if_mixed(self)

    def _run_strategy(self, strategy: str, cost_fn, N: int, P: int,
                      budget: dict, warm: torch.Tensor | None):
        return optimizers.run_strategy(
            self, strategy, cost_fn, N, P, budget, warm
        )

    def _optimize(self, depth: int, cost_fn, N: int, P: int,
                  warm: torch.Tensor | None):
        return self._run_strategy(
            self.strategies[depth], cost_fn, N, P, self.budgets[depth], warm
        )

    def _acc_cost(self, depth: int, elite: torch.Tensor, B: int) -> None:
        per_env = elite.reshape(B, -1).mean(dim=1)
        total, count = self._acc[depth]
        self._acc[depth] = (total + per_env, count + 1)

    # ---------------- planning engines and tail ----------------

    def _plan_obs(self, info: dict, depth: int, prefix: torch.Tensor,
                  target: torch.Tensor, is_final: bool,
                  warm: torch.Tensor | None,
                  goal_block: int | None = None) -> torch.Tensor:
        return engines.plan_obs(
            self, info, depth, prefix, target, is_final, warm, goal_block
        )

    def _plan_latent(self, info: dict, warm_top: torch.Tensor | None,
                     B: int) -> torch.Tensor:
        return engines.plan_latent(self, info, warm_top, B)

    def _make_tail(self, info: dict, assembled: torch.Tensor) -> torch.Tensor:
        return tail.make_tail(self, info, assembled)

    # ---------------- solve ----------------

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        if self._mixed:
            return self._solve_impl(info_dict, init_action)
        with torch.inference_mode():
            return self._solve_impl(info_dict, init_action)

    def _solve_impl(self, info_dict: dict,
                    init_action: torch.Tensor | None = None) -> dict:
        start_time = time.time()
        total_envs = len(next(iter(info_dict.values())))

        outputs = {'costs': [], 'level_costs': {}}
        all_actions = torch.zeros(total_envs, self.horizon, self.action_dim)

        for start_idx in range(0, total_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, total_envs)
            B = end_idx - start_idx

            info = {}
            for key, value in info_dict.items():
                if torch.is_tensor(value):
                    value = value[start_idx:end_idx]
                    info[key] = value.to(
                        device=self.device,
                        dtype=self.dtype if value.is_floating_point() else None,
                    )
                elif isinstance(value, np.ndarray):
                    info[key] = value[start_idx:end_idx]
                else:
                    info[key] = value

            # Encode the true goal once per distinct level model.
            goal_by_model = {}
            self._goal_latents = []
            for depth in range(self.n_levels):
                model = self.level_models[depth]
                if id(model) not in goal_by_model:
                    goal_by_model[id(model)] = self._encode_goal(model, info, B)
                self._goal_latents.append(goal_by_model[id(model)])

            self._goal_latent_tail = None
            if self.tail > 0 and self.tail_mode == 'cem':
                tail_model = self._tail_model
                if id(tail_model) not in goal_by_model:
                    goal_by_model[id(tail_model)] = self._encode_goal(
                        tail_model, info, B
                    )
                self._goal_latent_tail = goal_by_model[id(tail_model)]

            self._acc = {
                depth: (torch.zeros(B, device=self.device), 0)
                for depth in range(self.n_levels)
            }

            warm_top = None
            if init_action is not None:
                warm = init_action[start_idx:end_idx].to(
                    device=self.device, dtype=self.dtype
                )
                warm_top = self._fit_length(warm, self.plan[0])

            if self.conditioning == 'obs':
                prefix = torch.zeros(
                    B, 0, self.action_dim,
                    device=self.device, dtype=self.dtype,
                )
                assembled = self._plan_obs(
                    info, 0, prefix, self._goal_latents[0], True, warm_top
                )
            else:
                assembled = self._plan_latent(info, warm_top, B)

            plan = self._make_tail(info, assembled)
            assert plan.shape == (B, self.horizon, self.action_dim), (
                f'assembled plan {plan.shape} != {(B, self.horizon, self.action_dim)}'
            )
            all_actions[start_idx:end_idx] = plan.detach().cpu()

            for depth in range(self.n_levels):
                total, count = self._acc[depth]
                outputs['level_costs'].setdefault(depth, []).extend(
                    (total / max(count, 1)).tolist()
                )
            outputs['costs'].extend(outputs['level_costs'][0][-B:])

        outputs['actions'] = all_actions

        level_summary = ' | '.join(
            f'L{depth}: {np.mean(outputs["level_costs"][depth]):.4f}'
            for depth in sorted(outputs['level_costs'])
        )
        print(
            f'HierarchicalSolver solve time: {time.time() - start_time:.4f}s '
            f'(L={self.n_levels}, {self.conditioning}, '
            f'strategies={"/".join(self.strategies)}) — {level_summary}'
        )
        return outputs
