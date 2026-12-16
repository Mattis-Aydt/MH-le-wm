"""LatentHierarchicalSolver — persistent latent-subgoal hierarchy.

A coarse latent plan is created once per environment and episode. Only its
first not-yet-traversed segment matters. Long/uncertain segments are refined
lazily into a cached child plan; recursion follows the first unresolved child.
Every solve returns exactly ONE bundled action block, polished from the fresh
real observation toward the next saved predicted subgoal.

Duration is read from the optimized latent itself through the model's
ActionChunkEncoder.duration_logits, never inferred from its nearest neighbour.
Ordinary leaves are NN-decoded against duration-1 cache entries only. At the
recursion limit a long leaf is decoded/polished as a whole, but only its first
block is returned (the explicit fallback requested for this arm).
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from latentActionSolver.action_denoiser import resolve_path
from latentActionSolver.latentGDSolver import LatentGDSolver


@dataclass
class _Node:
    node_id: int
    plan_id: int
    parent_id: int | None
    depth: int
    state_index: int                # A_j connects Z_j -> Z_(j+1) in this plan
    z: torch.Tensor                 # CPU (D,), optimized action-chunk latent
    end: torch.Tensor               # CPU (D,), predicted observation subgoal
    duration: int                   # masked duration-head argmax
    raw_duration: int               # unmasked argmax; 0 = invalid/garbage
    confidence: float               # probability of masked duration argmax
    expected_duration: float
    nn_dist: float
    children: list["_Node"] | None = None


@dataclass
class _Frame:
    nodes: list[_Node]
    index: int = 0


@dataclass
class _EnvState:
    roots: list[_Node] = field(default_factory=list)
    stack: list[_Frame] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    next_node_id: int = 0
    next_plan_id: int = 0           # root=0; one id per cached child plan
    executed: int = 0
    done: bool = False
    last_target: torch.Tensor | None = None
    last_node_id: int | None = None


class LatentHierarchicalSolver(LatentGDSolver):
    """Persistent first-action refinement over a cached latent plan tree."""

    def __init__(
        self,
        model,
        denoiser_ckpt: str,
        cache_pt: str,
        plan_blocks: int,
        num_samples: int = 10,
        var_scale: float = 1.0,
        n_cycles: int = 100,
        gd_steps_per_cycle: int = 10,
        denoise_steps_per_cycle: int = 1,
        lr_start: float = 0.1,
        lr_end: float | None = None,
        lr_schedule: str = "constant",
        grad_clip: float | None = None,
        step_clamp: float | None = 0.4,
        time_penalty: float = 0.0,
        goal_weight: float = 1.0,
        gd_microbatch: int | None = None,
        sigma_mult: float = 1.0,
        sigma_decay: float = 1.0,
        calib_divisor: float = 13.9,
        sigma_mult_start: float | None = None,
        sigma_ramp: str = "constant",
        final_denoise_steps: int = 0,
        init_mode: str = "cache_sample",
        init_noise_std: float = 1.0,
        polish: dict | None = None,
        hierarchy: dict | None = None,
        diagnostics: dict | None = None,
        seed: int = 0,
        history_size: int = 3,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__(
            model=model, denoiser_ckpt=denoiser_ckpt, cache_pt=cache_pt,
            plan_blocks=plan_blocks, num_samples=num_samples,
            var_scale=var_scale, n_cycles=n_cycles,
            gd_steps_per_cycle=gd_steps_per_cycle,
            denoise_steps_per_cycle=denoise_steps_per_cycle,
            lr_start=lr_start, lr_end=lr_end, lr_schedule=lr_schedule,
            grad_clip=grad_clip, step_clamp=step_clamp,
            time_penalty=time_penalty, goal_weight=goal_weight,
            gd_microbatch=gd_microbatch, sigma_mult=sigma_mult,
            sigma_decay=sigma_decay, calib_divisor=calib_divisor,
            sigma_mult_start=sigma_mult_start, sigma_ramp=sigma_ramp,
            final_denoise_steps=final_denoise_steps, init_mode=init_mode,
            init_noise_std=init_noise_std, execute="nn_decode", polish=polish,
            seed=seed, history_size=history_size, device=device, dtype=dtype,
        )
        if getattr(model.action_chunk_encoder, "duration_head", None) is None:
            raise ValueError(
                "LatentHierarchicalSolver requires a model trained with "
                "use_duration_head: true"
            )
        self.hierarchy = self._as_dict(hierarchy)
        self.diagnostics = self._as_dict(diagnostics)
        self.max_depth = int(self.hierarchy.get("max_depth", 3))
        refine_blocks = self.hierarchy.get("refine_blocks", 3)
        if isinstance(refine_blocks, str):
            assert refine_blocks == "parent_duration", (
                "hierarchy.refine_blocks must be a positive integer or "
                "'parent_duration'"
            )
            self.refine_blocks = refine_blocks
        else:
            self.refine_blocks = int(refine_blocks)
        self.refine_samples = int(
            self.hierarchy.get("num_samples", self.num_samples)
        )
        self.refine_cycles = int(
            self.hierarchy.get("n_cycles", self.n_cycles)
        )
        self.refine_gd_steps = int(
            self.hierarchy.get("gd_steps_per_cycle", self.gd_steps_per_cycle)
        )
        self.refine_denoise_steps = int(
            self.hierarchy.get(
                "denoise_steps_per_cycle", self.denoise_steps_per_cycle
            )
        )
        self.duration_weight = float(
            self.hierarchy.get("duration_ce_weight", 1.0)
        )
        self.duration_confidence = float(
            self.hierarchy.get("duration_confidence", 0.0)
        )
        self.refine_g1_init = bool(
            self.hierarchy.get("refine_g1_init", True)
        )
        assert self.max_depth >= 0
        assert (self.refine_blocks == "parent_duration"
                or self.refine_blocks >= 1)
        assert self.refine_samples >= 1 and self.refine_cycles >= 1
        assert self.refine_gd_steps >= 1 and self.refine_denoise_steps >= 0

        self._g1_indices = torch.nonzero(
            self.cache_lengths == 1, as_tuple=False
        ).flatten()
        if self._g1_indices.numel() == 0:
            raise ValueError("latent cache contains no duration-1 entries")
        self._cache_z_g1 = self.cache_z[self._g1_indices.to(self.cache_z.device)]
        self._states: dict[int, _EnvState] = {}
        self._event_path = None
        self._opt_path = None
        self._polish_path = None
        self._polish_samples_path = None
        self._plans_path = None
        self._nodes_path = None
        self._states_path = None
        self._sample_opt_path = None

    @staticmethod
    def _as_dict(x):
        if x is None:
            return {}
        if isinstance(x, dict):
            return dict(x)
        from omegaconf import OmegaConf
        return OmegaConf.to_container(x, resolve=True)

    # ------------------------------------------------------------------ #
    # Solver protocol and episode lifecycle
    # ------------------------------------------------------------------ #

    def configure(self, *, action_space, n_envs: int, config) -> None:
        self._n_envs = n_envs
        self._budget_blocks = config.budget_blocks
        self._block_adim = config.action_block * action_space.shape[-1]
        assert getattr(config, "history_len", 1) == 1, (
            "LatentHierarchicalSolver requires eval history_len == 1"
        )
        self._states.clear()
        print(
            f"LatentHierarchicalSolver: coarse_blocks={self.plan_blocks}, "
            f"refine_blocks={self.refine_blocks}, max_depth={self.max_depth}, "
            f"samples={self.num_samples}/{self.refine_samples}, "
            f"goal_weight={self.goal_weight}, time_penalty={self.time_penalty}, "
            f"duration_ce={self.duration_weight}, one block per solve"
        )

    @property
    def horizon(self) -> int:
        return 1

    def reset(self, env_idx) -> None:
        """Clear cached episode trees. Called by SolverDrivenPolicy on flush."""
        idx = [int(env_idx)] if np.isscalar(env_idx) else [
            int(i) for i in np.asarray(env_idx).reshape(-1)
        ]
        for e in idx:
            self._states.pop(e, None)

    def set_log_dir(self, path) -> None:
        self.log_dir = Path(path)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._event_path = self.log_dir / "hierarchy_events.csv"
        self._opt_path = self.log_dir / "optimization_steps.csv"
        self._polish_path = self.log_dir / "polish_steps.csv"
        self._polish_samples_path = self.log_dir / "polish_samples.csv"
        self._plans_path = self.log_dir / "plans.csv"
        self._nodes_path = self.log_dir / "plan_nodes.csv"
        self._states_path = self.log_dir / "plan_states.csv"
        self._sample_opt_path = self.log_dir / "optimization_samples.csv"
        self._write_header(self._event_path, [
            "env", "solve", "exec_step", "event", "depth", "node_id",
            "parent_id", "plan_nodes", "duration", "raw_duration",
            "duration_conf", "expected_duration", "start_subgoal_dist",
            "latent_dist", "decode_dist", "polished_dist",
            "executed_pred_dist", "realized_prev_dist", "realized_for_node",
            "decoded_length", "cost_pre", "cost_post", "nn_dist",
            "fallback", "done", "wall_s",
        ])
        self._write_header(self._opt_path, [
            "env", "solve", "depth", "parent_id", "cycle", "gd_step",
            "phase", "terminal_mean", "terminal_min", "duration_ce",
            "expected_duration", "first_duration", "first_p1", "nn_dist",
            "sigma", "wall_s", "total_mean", "total_min", "goal_mean",
            "goal_min", "time_mean", "time_min", "delta_mean", "delta_max",
            "z_norm_mean",
        ])
        self._write_header(self._polish_path, [
            "env", "solve", "exec_step", "depth", "node_id", "step",
            "cost_mean", "cost_min", "wall_s",
        ])
        self._write_header(self._polish_samples_path, [
            "env", "solve", "exec_step", "depth", "node_id", "step",
            "sample", "cost", "wall_s",
        ])
        self._write_header(self._plans_path, [
            "env", "solve", "plan_id", "depth", "parent_id",
            "parent_state_index", "winner_sample", "num_samples", "plan_nodes",
            "start_goal_dist", "terminal_mse", "terminal_l2", "mean_nn_dist",
            "wall_s", "winner_total_cost", "winner_goal_cost",
            "winner_time_cost", "winner_duration_ce_cost",
        ])
        self._write_header(self._nodes_path, [
            "env", "plan_id", "depth", "node_id", "parent_id", "state_index",
            "action_name", "duration", "raw_duration", "duration_conf",
            "expected_duration", "nn_dist", "end_goal_dist", "is_final",
        ])
        self._write_header(self._states_path, [
            "env", "plan_id", "depth", "state_index", "state_name",
            "goal_l2", "is_final",
        ])
        self._write_header(self._sample_opt_path, [
            "env", "solve", "plan_id", "depth", "parent_id", "sample",
            "cycle", "gd_step", "phase", "goal_l2", "nn_dist", "wall_s",
            "total_cost", "goal_cost", "time_cost", "duration_ce_cost",
            "delta", "sigma", "z_norm",
        ])

    @staticmethod
    def _write_header(path, names):
        if not path.exists():
            with path.open("w", newline="") as f:
                csv.writer(f).writerow(names)

    def _discover_run_dir(self) -> None:
        try:
            from hydra.core.hydra_config import HydraConfig
            solver_name = HydraConfig.get().runtime.choices.get(
                "solver", "latentHierarchical"
            )
            runs = resolve_path("solvers") / solver_name / "runs"
            dirs = sorted(runs.glob("*__*"), key=lambda p: p.stat().st_mtime)
            assert dirs, f"no run dirs under {runs}"
            self.set_log_dir(dirs[-1] / "latent_hierarchical")
            print(f"LatentHierarchicalSolver: logging into {self.log_dir}")
        except Exception as exc:
            print(
                f"LatentHierarchicalSolver: WARNING — run-dir discovery failed "
                f"({exc}); diagnostic logging is OFF"
            )

    @staticmethod
    def _append(path, rows):
        if path is None or not rows:
            return
        with path.open("a", newline="") as f:
            csv.writer(f).writerows(rows)

    # ------------------------------------------------------------------ #
    # Latent plan optimization
    # ------------------------------------------------------------------ #

    def _duration_stats(self, z):
        """Duration of the actual z, with class 0 retained as a garbage flag."""
        logits = self.model.action_chunk_encoder.duration_logits(z)
        masked = logits.clone()
        masked[..., 0] = float("-inf")
        probs = torch.softmax(masked, dim=-1)
        pred = probs.argmax(dim=-1)
        raw = logits.argmax(dim=-1)
        classes = torch.arange(
            1, logits.size(-1), device=z.device, dtype=z.dtype
        )
        expected = (probs[..., 1:] * classes).sum(dim=-1)
        ce = F.nll_loss(
            torch.log_softmax(masked, dim=-1).reshape(-1, logits.size(-1)),
            torch.ones(z.shape[:-1], dtype=torch.long, device=z.device).reshape(-1),
            reduction="none",
        ).view(*z.shape[:-1]).mean(dim=-1)
        return ce, probs, pred, raw, expected

    def _init_plan(self, samples: int, blocks: int, depth: int, batch: int = 1):
        dev, dt = self.device, self.dtype
        S, T, D = samples, blocks, self.latent_dim
        if self.init_mode == "zeros_encoded":
            zeros = torch.zeros(batch, T, self._block_adim, device=dev, dtype=dt)
            with torch.no_grad():
                z0 = self.model._encode_chunks(zeros, 1)
            z = z0.unsqueeze(1).repeat_interleave(S, dim=1)
            if S > 1:
                z[:, 1:] += torch.randn(
                    z[:, 1:].shape, generator=self.torch_gen,
                    device=dev, dtype=dt,
                ) * self.var_scale
        elif self.init_mode == "noise":
            z = torch.randn(
                batch, S, T, D, generator=self.torch_gen,
                device=dev, dtype=dt,
            ) * self.init_noise_std
        else:
            source = (
                self._cache_z_g1
                if depth > 0 and self.refine_g1_init else self.cache_z
            )
            idx = torch.randint(
                source.size(0), (batch, S, T), generator=self.torch_gen,
                device=dev,
            )
            z = source[idx].clone()
        return z.detach().requires_grad_(True)

    def _lr_local(self, step: int, total_steps: int) -> float:
        total = max(total_steps - 1, 1)
        t = min(step, total) / total
        if self.lr_schedule == "constant" or self.lr_end is None:
            return self.lr_start
        if self.lr_schedule == "linear":
            return self.lr_start + (self.lr_end - self.lr_start) * t
        return self.lr_end + 0.5 * (self.lr_start - self.lr_end) * (
            1 + math.cos(math.pi * t)
        )

    def _sigma_local(self, cycle: int, cycles: int) -> float:
        if self.sigma_ramp == "constant" or self.sigma_mult_start is None:
            return self.sigma_mult
        t = cycle / max(cycles - 1, 1)
        a, b = self.sigma_mult_start, self.sigma_mult
        if self.sigma_ramp == "linear":
            return a + (b - a) * t
        return b + 0.5 * (a - b) * (1 + math.cos(math.pi * t))

    def _nearest(self, z, g1_only=False):
        """Nearest cache row and Euclidean distance for (..., D) latents."""
        flat = z.detach().reshape(-1, self.latent_dim)
        source = self._cache_z_g1 if g1_only else self.cache_z
        best = torch.full(
            (flat.size(0),), float("inf"), device=flat.device, dtype=flat.dtype
        )
        idx = torch.zeros(flat.size(0), dtype=torch.long, device=flat.device)
        for i in range(0, source.size(0), 8192):
            d = torch.cdist(flat, source[i:i + 8192])
            val, arg = d.min(dim=1)
            take = val < best
            best[take] = val[take]
            idx[take] = arg[take] + i
        if g1_only:
            idx = self._g1_indices.to(idx.device)[idx]
        return idx, best

    def _optimize_plan(
        self, *, start, target, depth, parent_id, env, solve, state, t0,
        parent_state_index=None, parent_duration=None,
    ):
        """Optimize one plan or a same-depth batch of independent env plans."""
        many = isinstance(env, (list, tuple))
        envs = list(env) if many else [env]
        states = list(state) if many else [state]
        parent_ids = (
            list(parent_id) if isinstance(parent_id, (list, tuple))
            else [parent_id] * len(envs)
        )
        parent_state_indices = (
            list(parent_state_index)
            if isinstance(parent_state_index, (list, tuple))
            else [parent_state_index] * len(envs)
        )
        batch = start.size(0)
        assert len(envs) == len(states) == len(parent_ids) == batch
        assert len(parent_state_indices) == batch
        plan_ids = []
        for st in states:
            plan_ids.append(st.next_plan_id)
            st.next_plan_id += 1
        root = depth == 0
        if root:
            blocks = self.plan_blocks
        elif self.refine_blocks == "parent_duration":
            assert parent_duration is not None and int(parent_duration) >= 1, (
                "refine_blocks='parent_duration' requires the parent node's "
                "masked duration-head prediction"
            )
            blocks = int(parent_duration)
        else:
            blocks = self.refine_blocks
        samples = self.num_samples if root else self.refine_samples
        cycles = self.n_cycles if root else self.refine_cycles
        gd_steps = self.gd_steps_per_cycle if root else self.refine_gd_steps
        dn_steps = (
            self.denoise_steps_per_cycle if root else self.refine_denoise_steps
        )
        duration_weight = 0.0 if root else self.duration_weight
        z = self._init_plan(samples, blocks, depth, batch=batch)
        optim = torch.optim.Adam([z], lr=self.lr_start)
        opt_rows = []
        gd_index = 0
        log_every = max(int(self.diagnostics.get("log_every", 1)), 1)
        nn_every = max(int(self.diagnostics.get("nn_every", 10)), 1)

        def forward(x):
            preds = self.model.latent_rollout_z(
                start, x, history_size=self.history_size
            )
            terminal = F.mse_loss(
                preds[..., -1:, :],
                target[..., -1:, :].unsqueeze(1).expand_as(preds[..., -1:, :]).detach(),
                reduction="none",
            ).sum(dim=tuple(range(2, preds.ndim)))
            ce, probs, pred, raw, expected = self._duration_stats(x)
            goal_term = self.goal_weight * terminal
            # Match LatentGDSolver: differentiable PRE-SNAP expected duration,
            # class 0 masked, summed over all chunks in this plan.
            time_term = self.time_penalty * expected.sum(dim=-1)
            ce_term = duration_weight * ce
            total = goal_term + time_term + ce_term
            return (total, goal_term, time_term, ce_term, terminal,
                    probs, pred, raw, expected)

        for cycle in range(cycles):
            z_flip_start = z.detach().clone()
            cycle_sample_rows = []
            for _ in range(gd_steps):
                for pg in optim.param_groups:
                    pg["lr"] = self._lr_local(gd_index, cycles * gd_steps)
                (total, goal_term, time_term, ce_term, terminal,
                 probs, pred, raw, expected) = forward(z)
                total.sum().backward()
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(z, self.grad_clip)
                with torch.no_grad():
                    before = z.detach().clone()
                    optim.step()
                    delta = z - before
                    if self.step_clamp is not None:
                        norm = delta.norm(dim=-1, keepdim=True)
                        scale = (self.step_clamp / norm.clamp(min=1e-12)).clamp(max=1.0)
                        z.data.copy_(before + delta * scale)
                    optim.zero_grad(set_to_none=True)

                    # Costs describe the pre-update iterate; delta/z_norm describe
                    # the update it produced, matching graph_latent_gd semantics.
                    if gd_index % log_every == 0:
                        nn_all = self._nn_dist(z) if gd_index % nn_every == 0 else None
                        goal_l2 = terminal.clamp_min(0).sqrt()
                        delta_norm = delta.norm(dim=-1)
                        z_norm = z.norm(dim=-1).mean(dim=-1)
                        # One batched host transfer per diagnostic tensor.
                        hosts = [
                            v.detach().cpu().tolist() for v in (
                                goal_l2, total, goal_term, time_term, ce_term,
                                delta_norm, z_norm,
                            )
                        ]
                        (goal_l2_host, total_host, goal_host, time_host,
                         ce_host, delta_host, znorm_host) = hosts
                        nn_host = (
                            nn_all.detach().cpu().tolist() if nn_all is not None else None
                        )
                        for b, (e, pid, plan_id) in enumerate(
                            zip(envs, parent_ids, plan_ids)
                        ):
                            nn = nn_all[b].mean().item() if nn_all is not None else ""
                            opt_rows.append([
                                e, solve, depth, pid if pid is not None else "",
                                cycle, gd_index, "gd",
                                terminal[b].mean().item(), terminal[b].min().item(),
                                ce_term[b].mean().item(), expected[b].mean().item(),
                                int(pred[b, :, 0].mode().values.item()),
                                probs[b, :, 0, 1].mean().item(), nn, "",
                                time.time() - t0,
                                total[b].mean().item(), total[b].min().item(),
                                goal_term[b].mean().item(), goal_term[b].min().item(),
                                time_term[b].mean().item(), time_term[b].min().item(),
                                delta_norm[b].mean().item(), delta_norm[b].max().item(),
                                z_norm[b].mean().item(),
                            ])
                            if self._sample_opt_path is not None:
                                for s in range(samples):
                                    cycle_sample_rows.append([
                                        e, solve, plan_id, depth,
                                        pid if pid is not None else "", s,
                                        cycle, gd_index, "gd", goal_l2_host[b][s],
                                        nn_host[b][s] if nn_host is not None else "",
                                        time.time() - t0, total_host[b][s],
                                        goal_host[b][s], time_host[b][s], ce_host[b][s],
                                        delta_host[b][s], "", znorm_host[b][s],
                                    ])
                gd_index += 1
            self._append(self._sample_opt_path, cycle_sample_rows)

            with torch.no_grad():
                for i in range(dn_steps):
                    delta = (z - z_flip_start).norm(dim=-1)
                    sigma = (
                        self._sigma_local(cycle, cycles) * delta
                        / self.calib_divisor * self.sigma_decay ** i
                    )
                    z_dn = self.denoiser.denoise(
                        z.reshape(-1, self.latent_dim), sigma.reshape(-1)
                    ).view_as(z)
                    z.data.copy_(z_dn)
                    if cycle % log_every == 0:
                        _, probs, pred, _, expected = self._duration_stats(z)
                        nn_all = self._nn_dist(z) if cycle % nn_every == 0 else None
                        z_norm = z.norm(dim=-1).mean(dim=-1)
                        for b, (e, pid, plan_id) in enumerate(
                            zip(envs, parent_ids, plan_ids)
                        ):
                            nn = nn_all[b].mean().item() if nn_all is not None else ""
                            opt_rows.append([
                                e, solve, depth, pid if pid is not None else "",
                                cycle, gd_index, "denoise", "", "", "",
                                expected[b].mean().item(),
                                int(pred[b, :, 0].mode().values.item()),
                                probs[b, :, 0, 1].mean().item(), nn,
                                sigma[b].mean().item(), time.time() - t0,
                                "", "", "", "", "", "",
                                delta[b].mean().item(), delta[b].max().item(),
                                z_norm[b].mean().item(),
                            ])
                            if self._sample_opt_path is not None:
                                for s in range(samples):
                                    cycle_sample_rows.append([
                                        e, solve, plan_id, depth,
                                        pid if pid is not None else "", s,
                                        cycle, gd_index, "denoise", "",
                                        nn_all[b, s].item() if nn_all is not None else "",
                                        time.time() - t0, "", "", "", "",
                                        delta[b, s].mean().item(),
                                        sigma[b, s].mean().item(),
                                        z_norm[b, s].item(),
                                    ])

        with torch.no_grad():
            (total, goal_term, time_term, ce_term, terminal,
             probs, pred, raw, expected) = forward(z)
            winner = total.argmin(dim=1)                       # (B,) lowest cost
            rowsel = torch.arange(batch, device=z.device)
            z_win = z[rowsel, winner].detach()                 # (B,T,D)
            preds = self.model.latent_rollout_z(
                start, z_win.unsqueeze(1), history_size=self.history_size
            )[:, 0]
            ends = preds[:, 1:]                                # (B,T,D)
            nn_idx, nn_dist = self._nearest(z_win)
            nn_dist = nn_dist.view(batch, blocks)
            plans = []
            plan_rows, node_rows, state_rows, final_sample_rows = [], [], [], []
            final_goal_l2 = terminal.clamp_min(0).sqrt()
            final_goal_l2_host = final_goal_l2.cpu().tolist()
            for b, (e, pid, psi, plan_id, st) in enumerate(zip(
                envs, parent_ids, parent_state_indices, plan_ids, states
            )):
                nodes = []
                start_dist = (start[b, -1] - target[b, -1]).norm().item()
                state_rows.append([
                    e, plan_id, depth, 0, f"{depth}_Z0", start_dist, False,
                ])
                for s in range(samples):
                    final_sample_rows.append([
                        e, solve, plan_id, depth,
                        pid if pid is not None else "", s, cycles - 1,
                        cycles * gd_steps, "final", final_goal_l2_host[b][s],
                        "", time.time() - t0, total[b, s].item(),
                        goal_term[b, s].item(), time_term[b, s].item(),
                        ce_term[b, s].item(), "", "", z[b, s].norm(dim=-1).mean().item(),
                    ])
                for j in range(blocks):
                    is_final = j == blocks - 1
                    end_dist = (ends[b, j] - target[b, -1]).norm().item()
                    node = _Node(
                        node_id=st.next_node_id, plan_id=plan_id,
                        parent_id=pid, depth=depth, state_index=j,
                        z=z_win[b, j].cpu(), end=ends[b, j].cpu(),
                        duration=int(pred[b, winner[b], j].item()),
                        raw_duration=int(raw[b, winner[b], j].item()),
                        confidence=float(probs[b, winner[b], j].gather(
                            0, pred[b, winner[b], j:j + 1]
                        ).item()),
                        expected_duration=float(expected[b, winner[b], j].item()),
                        nn_dist=float(nn_dist[b, j].item()),
                    )
                    nodes.append(node)
                    node_rows.append([
                        e, plan_id, depth, node.node_id,
                        pid if pid is not None else "", j, f"{depth}_A{j}",
                        node.duration, node.raw_duration, node.confidence,
                        node.expected_duration, node.nn_dist, end_dist, is_final,
                    ])
                    state_rows.append([
                        e, plan_id, depth, j + 1,
                        f"{depth}_Zfin" if is_final else f"{depth}_Z{j + 1}",
                        end_dist, is_final,
                    ])
                    st.next_node_id += 1
                plans.append(nodes)
                plan_rows.append([
                    e, solve, plan_id, depth, pid if pid is not None else "",
                    psi if psi is not None else "", int(winner[b].item()), samples,
                    blocks, start_dist, terminal[b, winner[b]].item(),
                    final_goal_l2[b, winner[b]].item(),
                    float(nn_dist[b].mean().item()), time.time() - t0,
                    total[b, winner[b]].item(), goal_term[b, winner[b]].item(),
                    time_term[b, winner[b]].item(), ce_term[b, winner[b]].item(),
                ])
                event = "coarse_plan" if root else "refine_plan"
                self._append(self._event_path, [[
                    e, solve, st.executed, event, depth, "",
                    pid if pid is not None else "", blocks,
                    float(pred[b, winner[b]].float().mean().item()), "",
                    float(probs[b, winner[b]].gather(
                        -1, pred[b, winner[b]].unsqueeze(-1)
                    ).mean().item()),
                    float(expected[b, winner[b]].mean().item()),
                    start_dist, "", "", "", "", "", "", "",
                    terminal[b, winner[b]].item(), "",
                    float(nn_dist[b].mean().item()), False, st.done,
                    time.time() - t0,
                ]])
        self._append(self._opt_path, opt_rows)
        self._append(self._sample_opt_path, final_sample_rows)
        self._append(self._plans_path, plan_rows)
        self._append(self._nodes_path, node_rows)
        self._append(self._states_path, state_rows)
        return plans if many else plans[0]

    # ------------------------------------------------------------------ #
    # Cached-tree traversal and one-block execution
    # ------------------------------------------------------------------ #

    def _is_g1(self, node: _Node) -> bool:
        return (
            node.duration == 1 and node.raw_duration == 1
            and node.confidence >= self.duration_confidence
        )

    @staticmethod
    def _current(state: _EnvState) -> _Node:
        frame = state.stack[-1]
        return frame.nodes[frame.index]

    def _advance(self, state: _EnvState) -> None:
        """Mark the current segment executed, then finish any exhausted plans."""
        if not state.stack:
            state.done = True
            return
        state.stack[-1].index += 1
        while state.stack and state.stack[-1].index >= len(state.stack[-1].nodes):
            state.stack.pop()
            if state.stack:
                # All children finished => the parent segment finished too.
                state.stack[-1].index += 1
        if not state.stack:
            state.done = True

    def _action_cost(self, actions, start, target):
        """Terminal MSE and endpoint for (1,S,T,A) raw bundled actions."""
        S, T = actions.size(1), actions.size(2)
        z = self.model._encode_chunks(
            actions.reshape(S, T, self._block_adim), 1
        ).view(1, S, T, self.latent_dim)
        preds = self.model.latent_rollout_z(
            start, z, history_size=self.history_size
        )
        cost = F.mse_loss(
            preds[..., -1:, :],
            target[..., -1:, :].unsqueeze(1).expand_as(preds[..., -1:, :]).detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, preds.ndim)))
        return cost, preds[..., -1, :]

    def _execute_node(self, *, node, start, env, solve, state, t0):
        dev, dt = self.device, self.dtype
        g1 = self._is_g1(node)
        fallback = not g1                         # only reached at max depth
        target = node.end.to(device=dev, dtype=dt)[None, None]
        with torch.no_grad():
            nn_idx, nn_dist = self._nearest(
                node.z.to(device=dev, dtype=dt), g1_only=g1
            )
            decoded = self.cache_actions[nn_idx[0].cpu()]
            length = int(self.cache_lengths[nn_idx[0].cpu()].item())
            a0 = decoded[:length].to(device=dev, dtype=dt).unsqueeze(0)
            latent_end = self.model.latent_rollout_z(
                start, node.z.to(dev, dt)[None, None, None],
                history_size=self.history_size,
            )[0, 0, -1]
            latent_dist = (latent_end - target[0, 0]).norm().item()
            pre, _ = self._action_cost(a0.unsqueeze(1), start, target)
            pre_value = float(pre[0, 0].item())
            decode_end = self.model.latent_rollout_z(
                start,
                self.model._encode_chunks(a0, 1).unsqueeze(1),
                history_size=self.history_size,
            )[0, 0, -1]
            decode_dist = (decode_end - target[0, 0]).norm().item()

        polish_rows = []
        polish_sample_rows = []
        post_value = pre_value
        polished = a0
        if self.polish.get("enable", False):
            from hierarchicalSolver.solverCores import adam_optimize, cem_optimize
            spec = self.polish

            def cb(step, costs, **kw):
                now = time.time() - t0
                polish_rows.append([
                    env, solve, state.executed, node.depth, node.node_id, step,
                    costs[0].mean().item(), costs[0].min().item(), now,
                ])
                for sample, cost in enumerate(costs[0].detach().cpu().tolist()):
                    polish_sample_rows.append([
                        env, solve, state.executed, node.depth, node.node_id,
                        step, sample, cost, now,
                    ])

            if spec.get("solver", "adam") == "adam":
                res = adam_optimize(
                    lambda x: self._action_cost(x, start, target)[0],
                    n=1, plan_len=length, action_dim=self._block_adim,
                    num_samples=int(spec.get("num_samples", 16)),
                    n_steps=int(spec.get("n_steps", 50)),
                    var_scale=float(spec.get("var_scale", 0.05)),
                    torch_gen=self.torch_gen, device=dev, dtype=dt,
                    warm=a0,
                    optimizer_kwargs={"lr": float(spec.get("lr", 0.03))},
                    grad_clip=spec.get("grad_clip"), winner_mode="reeval",
                    step_callback=cb,
                )
            else:
                with torch.no_grad():
                    res = cem_optimize(
                        lambda x: self._action_cost(x, start, target)[0],
                        n=1, plan_len=length, action_dim=self._block_adim,
                        num_samples=int(spec.get("num_samples", 64)),
                        n_steps=int(spec.get("n_steps", 10)),
                        topk=int(spec.get("topk", 8)),
                        var_scale=float(spec.get("var_scale", 0.1)),
                        torch_gen=self.torch_gen, device=dev, dtype=dt,
                        warm_mean=a0, step_callback=cb,
                    )
            polished = res["winner"].detach()
            with torch.no_grad():
                post, _ = self._action_cost(
                    polished.unsqueeze(1), start, target
                )
                post_value = float(post[0, 0].item())

        with torch.no_grad():
            _, polished_end = self._action_cost(
                polished.unsqueeze(1), start, target
            )
            polished_dist = (polished_end[0, 0] - target[0, 0]).norm().item()
            prefix = polished[:, :1]
            prefix_cost, prefix_end = self._action_cost(
                prefix.unsqueeze(1), start, target
            )
            executed_pred_dist = (prefix_end[0, 0] - target[0, 0]).norm().item()

        self._append(self._polish_path, polish_rows)
        self._append(self._polish_samples_path, polish_sample_rows)
        metrics = {
            "duration": node.duration,
            "raw_duration": node.raw_duration,
            "duration_conf": node.confidence,
            "expected_duration": node.expected_duration,
            "start_subgoal_dist": (start[0, -1] - target[0, 0]).norm().item(),
            "latent_dist": latent_dist,
            "decode_dist": decode_dist,
            "polished_dist": polished_dist,
            "executed_pred_dist": executed_pred_dist,
            "decoded_length": length,
            "cost_pre": pre_value,
            "cost_post": post_value,
            "nn_dist": float(nn_dist[0].item()),
            "fallback": fallback,
            "prefix_cost": float(prefix_cost[0, 0].item()),
        }
        return prefix.float().cpu(), metrics

    # ------------------------------------------------------------------ #
    # State snapshots: complete tensors for analysis + compact readable tree
    # ------------------------------------------------------------------ #

    @staticmethod
    def _node_dict(node):
        return {
            "node_id": node.node_id, "plan_id": node.plan_id,
            "parent_id": node.parent_id, "depth": node.depth,
            "state_index": node.state_index, "z": node.z, "end": node.end,
            "duration": node.duration, "raw_duration": node.raw_duration,
            "confidence": node.confidence,
            "expected_duration": node.expected_duration,
            "nn_dist": node.nn_dist,
            "children": None if node.children is None else [
                LatentHierarchicalSolver._node_dict(c) for c in node.children
            ],
        }

    def _save_state(self, env, state):
        if self.log_dir is None:
            return
        roots = state.roots
        current = None if state.done or not state.stack else self._current(state).node_id
        payload = {
            "env": env, "executed": state.executed, "done": state.done,
            "cursor": [f.index for f in state.stack],
            "current_node": current, "roots": [self._node_dict(n) for n in roots],
            "last_target": state.last_target, "last_node_id": state.last_node_id,
            "config": {
                "plan_blocks": self.plan_blocks,
                "refine_blocks": self.refine_blocks,
                "max_depth": self.max_depth,
                "duration_ce_weight": self.duration_weight,
                "time_penalty": self.time_penalty,
                "goal_weight": self.goal_weight,
                "duration_confidence": self.duration_confidence,
                "refine_g1_init": self.refine_g1_init,
            },
        }
        torch.save(payload, self.log_dir / f"latent_hier_env{env:03d}.pt")

        lines = [
            f"env {env:03d} | executed={state.executed} | done={state.done}",
            f"cursor={payload['cursor']} | current_node={current}",
            "> = next segment; durations are direct latent-head readouts",
        ]

        def visit(node, indent):
            marker = ">" if node.node_id == current else " "
            lines.append(
                f"{indent}{marker} plan={node.plan_id} {node.depth}_A{node.state_index} "
                f"#{node.node_id} d={node.duration} "
                f"(raw={node.raw_duration}, p={node.confidence:.3f}, "
                f"E[d]={node.expected_duration:.2f}) nn={node.nn_dist:.3f}"
            )
            for child in node.children or []:
                visit(child, indent + "  ")

        for node in roots:
            visit(node, "")
        (self.log_dir / f"hierarchy_env{env:03d}.txt").write_text(
            "\n".join(lines) + "\n"
        )

    # ------------------------------------------------------------------ #
    # Main entry: reuse the route, refresh only the actual start state
    # ------------------------------------------------------------------ #

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        if self.log_dir is None and not getattr(self, "_warned_nolog", False):
            self._discover_run_dir()
            self._warned_nolog = True
        info_dict = dict(info_dict)
        env_idx_t = info_dict.pop("_env_idx", None)
        env_idx = (
            env_idx_t.tolist() if env_idx_t is not None
            else list(range(len(next(iter(info_dict.values())))))
        )
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(self.device)
        emb_hist = self._history_emb(info_dict)
        goal_emb = self._goal_emb(info_dict)
        t0 = time.time()
        solve_id = self._solve_count
        self._solve_count += 1

        # Episode-start coarse planning is batched across environments. Later
        # refinement follows each env's own cached cursor and may be depth-local.
        pending = [
            b for b, env in enumerate(env_idx)
            if not self._states.get(int(env), _EnvState()).stack
            and not self._states.get(int(env), _EnvState()).done
        ]
        if pending:
            pending_envs = [int(env_idx[b]) for b in pending]
            pending_states = [
                self._states.setdefault(e, _EnvState()) for e in pending_envs
            ]
            roots = self._optimize_plan(
                start=emb_hist[pending], target=goal_emb[pending], depth=0,
                parent_id=None, env=pending_envs, solve=solve_id,
                state=pending_states, t0=t0,
            )
            for st, plan in zip(pending_states, roots):
                st.roots = plan
                st.stack = [_Frame(plan)]

        returned, costs, dones = [], [], []
        for b, env in enumerate(env_idx):
            env = int(env)
            start = emb_hist[b:b + 1]
            goal = goal_emb[b:b + 1]
            state = self._states.setdefault(env, _EnvState())
            realized = ""
            if state.last_target is not None:
                realized = (
                    start[0, -1].cpu() - state.last_target
                ).norm().item()
            realized_for = state.last_node_id if state.last_node_id is not None else ""

            while not state.done:
                node = self._current(state)
                if not self._is_g1(node) and node.depth < self.max_depth:
                    # Lazy, one-time refinement. Later visits reuse node.children.
                    if node.children is None:
                        target = node.end.to(self.device, self.dtype)[None, None]
                        node.children = self._optimize_plan(
                            start=start, target=target, depth=node.depth + 1,
                            parent_id=node.node_id, parent_state_index=node.state_index,
                            parent_duration=node.duration,
                            env=env, solve=solve_id, state=state, t0=t0,
                        )
                    state.stack.append(_Frame(node.children))
                    continue

                # Duration-1 leaf, or the explicit max-depth long-leaf fallback.
                action, metrics = self._execute_node(
                    node=node, start=start, env=env, solve=solve_id,
                    state=state, t0=t0,
                )
                state.last_target = node.end.clone()
                state.last_node_id = node.node_id
                self._advance(state)
                state.executed += 1
                returned.append(action[0])
                # Eval-facing cost prices the one block that actually executes;
                # full-fallback-chunk pre/post costs remain in the event log.
                costs.append(metrics["prefix_cost"])
                dones.append(state.done)
                self._append(self._event_path, [[
                    env, solve_id, state.executed - 1,
                    "execute_fallback" if metrics["fallback"] else "execute",
                    node.depth, node.node_id,
                    node.parent_id if node.parent_id is not None else "", 1,
                    metrics["duration"], metrics["raw_duration"],
                    metrics["duration_conf"], metrics["expected_duration"],
                    metrics["start_subgoal_dist"], metrics["latent_dist"],
                    metrics["decode_dist"], metrics["polished_dist"],
                    metrics["executed_pred_dist"], realized, realized_for,
                    metrics["decoded_length"], metrics["cost_pre"],
                    metrics["cost_post"], metrics["nn_dist"],
                    metrics["fallback"], state.done, time.time() - t0,
                ]])
                self._save_state(env, state)
                if state.done:
                    print(
                        f"[LatentHierarchical] env {env:03d}: hierarchy complete — "
                        f"{state.executed} blocks, "
                        f"{time.time() - state.started_at:.1f}s elapsed",
                        flush=True,
                    )
                break

        return {
            "actions": torch.stack(returned).float().cpu(),  # (B,1,block_adim)
            "costs": costs,
            "done": np.asarray(dones, dtype=bool),
        }
