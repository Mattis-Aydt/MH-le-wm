"""Gradient-based solver (Adam) for MH-le-wm eval — subclasses the installed
stable_worldmodel GradientSolver with these changes:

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

3. The per-batch optimization runs through solverCores.adam_optimize (shared
   with hierarchicalSolver). solve() below replicates the package
   GradientSolver.solve control flow exactly — same RNG draws, same
   winner-by-last-pre-update-costs quirk, same outputs — so results are
   bit-identical to the inherited implementation.

Hookup: solver group yaml with `_target_: myAdamSolver.MyAdamSolver`,
this file next to eval_solver.py. configure()/protocol inherited.
"""

import time

import numpy as np
import torch
from stable_worldmodel.solver import GradientSolver
from stable_worldmodel.solver.utils import prepare_init_action

try:
    from solverCores import adam_optimize          # repo-root layout
except ImportError:
    from hierarchicalSolver.solverCores import adam_optimize  # package layout


class MyAdamSolver(GradientSolver):
    def __init__(self, *args, prediction_horizon: int = 1, **kwargs):
        """prediction_horizon: rollout stride g — bundled blocks per predict
        call (passed to model.get_cost as steps_per_chunk). 1 = classical
        behavior. Must divide the plan horizon; must be a gap the checkpoint
        was trained on (untrained g degrades silently via learned time
        embeddings). Mirrors MyCEMSolver's g wiring (2026-11-09)."""
        kwargs.setdefault("optimizer_cls", torch.optim.Adam)
        kwargs.setdefault("optimizer_kwargs", {"lr": 0.1})
        super().__init__(*args, **kwargs)
        self.prediction_horizon = int(prediction_horizon)
        assert self.prediction_horizon >= 1
        # per-env final-sample-cost logging (sample-success comparison vs
        # latentGD; mirrors LatentGDSolver's run-dir discovery pattern)
        self._log_dir = None
        self._solve_count = 0

    def _discover_log_dir(self) -> None:
        """Find the eval's run dir without eval cooperation: newest
        $STABLEWM_HOME/solvers/<solver>/runs/<stamp>__<ckpt>/ (same pattern
        as LatentGDSolver._discover_run_dir; logs into subfolder myadam/)."""
        try:
            from hydra.core.hydra_config import HydraConfig
            from latentActionSolver.action_denoiser import resolve_path
            solver_name = HydraConfig.get().runtime.choices.get(
                "solver", "myAdamSolver")
            runs = resolve_path("solvers") / solver_name / "runs"
            dirs = sorted(runs.glob("*__*"), key=lambda p: p.stat().st_mtime)
            assert dirs, f"no run dirs under {runs}"
            self._log_dir = dirs[-1] / "myadam"
            self._log_dir.mkdir(parents=True, exist_ok=True)
            print(f"MyAdamSolver: logging into {self._log_dir}")
        except Exception as exc:
            print(f"MyAdamSolver: run-dir discovery failed ({exc}); "
                  "per-sample cost logging disabled")
            self._log_dir = False  # don't retry every solve

    def _log_final_sample_costs(self, last_costs, env_idx):
        """last_costs: (B, S) final pre-step candidate costs -> one .pt per env."""
        if self._log_dir is None:
            self._discover_log_dir()
        if not self._log_dir:
            return
        sv = self._solve_count
        for b, e in enumerate(env_idx):
            torch.save(
                {
                    "final_sample_costs": last_costs[b].detach().cpu(),
                    "config": {
                        "n_steps": self.n_steps,
                        "num_samples": self.num_samples,
                        "var_scale": self.var_scale,
                        "horizon": self.horizon,
                        "prediction_horizon": self.prediction_horizon,
                    },
                },
                self._log_dir / f"myadam_env{e:03d}_solve{sv}.pt",
            )

    def configure(self, *, action_space, n_envs: int, config) -> None:
        super().configure(action_space=action_space, n_envs=n_envs,
                          config=config)
        assert config.horizon % self.prediction_horizon == 0, (
            f"plan horizon {config.horizon} not divisible by "
            f"prediction_horizon {self.prediction_horizon}"
        )

    def init_action(self, n_envs: int, actions: torch.Tensor | None = None) -> None:
        if actions is not None:
            actions = actions.to(self.device)
        super().init_action(n_envs, actions)

    def solve(
        self, info_dict: dict, init_action: torch.Tensor | None = None
    ) -> dict:
        """Solve the planning problem using gradient descent.

        Control flow identical to stable_worldmodel GradientSolver.solve;
        the inner loop is delegated to solverCores.adam_optimize.
        """
        info_dict = dict(info_dict)
        env_idx_t = info_dict.pop("_env_idx", None)
        env_idx = (env_idx_t.tolist() if env_idx_t is not None
                   else list(range(len(next(iter(info_dict.values()))))))

        start_time = time.time()
        outputs = {
            'cost': [],  # Will store list of cost histories per batch
            'actions': None,
        }

        # Batch size is taken from info_dict so callers can solve for a subset of envs
        total_envs = len(next(iter(info_dict.values())))

        with torch.no_grad():
            init_action = prepare_init_action(
                self.model,
                info_dict,
                init_action,
                self.horizon,
                n_envs=total_envs,
                action_dim=self.action_dim,
            )
            self.init_action(total_envs, init_action)

        for cb in self.callbacks:
            cb.reset()

        # Determine batch size (default to all envs if not specified which can cause memory issues)
        batch_size = (
            self.batch_size if self.batch_size is not None else total_envs
        )

        # Lists to hold results from each batch to be concatenated later
        batch_top_actions_list = []
        batch_last_costs_list = []   # (bs, S) final candidate costs per batch

        # --- Outer Loop: Iterate over batches ---
        for start_idx in range(0, total_envs, batch_size):
            end_idx = min(start_idx + batch_size, total_envs)
            current_bs = end_idx - start_idx

            expanded_infos = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    target_dtype = (
                        self.dtype if v_batch.is_floating_point() else None
                    )
                    v_batch = (
                        v_batch.to(device=self.device, dtype=target_dtype)
                        .unsqueeze(1)
                        .expand(
                            current_bs,
                            self.num_samples,
                            *v_batch.shape[1:],
                        )
                    )
                elif isinstance(v, np.ndarray):
                    v_batch = np.repeat(
                        v_batch[:, None, ...], self.num_samples, axis=1
                    )
                expanded_infos[k] = v_batch

            def cost_fn(candidates):
                return self.model.get_cost(
                    expanded_infos, candidates,
                    steps_per_chunk=self.prediction_horizon,
                )

            def step_callback(**kwargs):
                for cb in self.callbacks:
                    cb(**kwargs)

            for cb in self.callbacks:
                cb.start_batch()

            # Perform Gradient Descent for this batch (shared Adam core)
            out = adam_optimize(
                cost_fn,
                n=current_bs,
                plan_len=self.horizon,
                action_dim=self.action_dim,
                num_samples=self.num_samples,
                n_steps=self.n_steps,
                var_scale=self.var_scale,
                torch_gen=self.torch_gen,
                device=self.device,
                dtype=self.dtype,
                warm=self.init[start_idx:end_idx],  # pre-noised (init_action)
                optimizer_cls=self.optimizer_cls,
                optimizer_kwargs=self.optimizer_kwargs,
                grad_clip=self.grad_clip,
                action_noise=self.action_noise,
                winner_mode='pre_update',  # package ranking quirk
                step_callback=step_callback if self.callbacks else None,
            )

            # Store cost history for this batch
            outputs['cost'].append(out['cost_history'])

            # Update the global self.init with the optimized batch values
            with torch.no_grad():
                self.init[start_idx:end_idx] = out['candidates']

            batch_top_actions_list.append(out['winner'].detach().cpu())
            batch_last_costs_list.append(out['last_costs'].detach().cpu())

        # Concatenate all batch results
        outputs['actions'] = torch.cat(batch_top_actions_list, dim=0)

        # per-env final per-sample costs (sample-success comparison)
        if batch_last_costs_list:
            self._log_final_sample_costs(
                torch.cat(batch_last_costs_list, dim=0), env_idx)
        self._solve_count += 1

        if self.callbacks:
            outputs['callbacks'] = {}
            for cb in self.callbacks:
                cb.end_solve()
                outputs['callbacks'][cb.output_key] = cb.history

        end_time = time.time()
        print(
            f'GradientSolver.solve completed in {end_time - start_time:.4f} seconds.'
        )

        return outputs
