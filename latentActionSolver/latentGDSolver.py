"""latentGDSolver.py — flat GD planner in action-chunk LATENT space with
diffusion-projection denoising (latentActionSolver).

Execution modes (config key `execute`):
  - random (default, diagnostic arm): one plan per sample, optimized once,
    then RANDOM blocks are returned — the deliverable is the per-step DATA
    (cost curve, goal-latent distance, on-manifold distance, sigma/delta
    ladder), not behavior. The eval never replans (budget-length buffer).
  - nn_decode: the winning plan is decoded to executable blocks by nearest-
    neighbour lookup into the extract cache (each chunk -> the first
    `lengths` blocks of its NN row; shorter env plans are padded by holding
    their last block). The eval replans when the buffer empties — real
    closed-loop execution of the latent plan.

Loop (all counts are config params):
    for cycle in range(n_cycles):
        gd_steps_per_cycle Adam steps on z through the time-free WM
            (per-step lr from lr_schedule over the GLOBAL gd-step index;
             optional step_clamp on per-chunk ||dz||, default 1.0 = r* rule)
        denoise_steps_per_cycle projections onto the real-latent manifold:
            delta_i = ||z - z_flip_start||   (per env/sample/chunk)
            sigma_i = sigma_mult * delta_i / calib_divisor * sigma_decay**i
            z.data.copy_(denoiser.denoise(z, sigma_i))   (Adam state survives)

Design rules honored (from the 2026-10-21/22 calibration):
  - gradient evaluated at the PROJECTED latent only: the projection is a
    hard z.data replacement between cycles, never inside cost_fn.
  - sigma declared from the measured GD displacement (calib: sigma = d/13.9).
  - final decode to executable actions = NN lookup into the extract cache
    (logged, not executed).

Interface: SelfPaced (eval_solverdriven.py). configure() receives the budget
config; solve() pops _env_idx, plans once, returns dict with
  'actions': (B, budget_blocks, block_adim) CPU — RANDOM normalized blocks
             (placeholders so the eval loop runs; never replanned because
             budget_blocks fills the whole buffer),
  'costs':   per-env list with the final winner cost (eval cost log).

Requirements: TIME-FREE model (latent rollout_z path; legacy models need
time_ids that raw latents don't carry). Plans start from the CURRENT
observation only (one-time encode -> Z0; the rollout window then grows to
history_size and slides — identical to every baseline solver). The
history_len==1 assert guards EVAL-side pre-plan context (past executed
frames/actions, gotcha #20): no solver in this project uses it, and feeding
it would deviate from baseline parity.

Hookup: repo latentActionSolver/latentGDSolver.py; hydra solver config
config/eval_selfPaced/solver/latentGD.yaml (mirror in pack).
"""

import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from latentActionSolver.action_denoiser import ActionLatentDenoiser, resolve_path


class LatentGDSolver:
    def __init__(
        self,
        model,
        denoiser_ckpt: str,
        cache_pt: str,
        plan_blocks: int,
        # --- population / budget ---
        num_samples: int = 300,
        var_scale: float = 1.0,
        # --- cycle structure ---
        n_cycles: int = 1,
        gd_steps_per_cycle: int = 30,
        denoise_steps_per_cycle: int = 1,
        # --- GD ---
        lr_start: float = 0.1,
        lr_end: float | None = None,      # None -> constant lr_start
        lr_schedule: str = "constant",    # constant | linear | cosine
        grad_clip: float | None = None,
        step_clamp: float | None = 1.0,   # per-chunk ||dz|| cap (r* rule)
        # --- time penalty ---
        # weight on the PRE-SNAP expected total duration (duration-head
        # softmax expectation, summed over chunks), ADDED to the terminal
        # cost: cost = terminal_MSE + time_penalty * E[sum of chunk lengths].
        # 0.0 = off (default, reproduces old behavior bit-exactly).
        time_penalty: float = 0.0,
        # weight on the terminal goal cost. 1.0 = normal (default).
        # 0.0 = PURE-DURATION diagnostic: goal ignored entirely, cost is
        # only the time term (requires time_penalty > 0). Use to verify the
        # duration head collapses latents to class 1 without goal gradients.
        goal_weight: float = 1.0,
        gd_microbatch: int | None = None,  # max B*S rows per rollout forward
                                           # (grad accumulation; null = all)
        # --- denoising ---
        sigma_mult: float = 1.0,          # multiplier on delta/calib_divisor
        sigma_decay: float = 1.0,         # per-denoise-step ladder decay
        calib_divisor: float = 13.9,      # from calibrate_denoiser (sigma*=d/13.9)
        # annealing ACROSS cycles: effective mult ramps
        # sigma_mult_start -> sigma_mult per sigma_ramp; constant = off.
        # Freedom early (explore off-manifold), manifold-bound late (cheap,
        # honest snap). sigma_mult stays the END value, divisor untouched.
        sigma_mult_start: float | None = None,
        sigma_ramp: str = "constant",     # constant | linear | cosine
        final_denoise_steps: int = 0,     # endgame: extra projections after
                                          # the last cycle (decay ladder)
        # --- init ---
        init_mode: str = "zeros_encoded",  # zeros_encoded | noise | cache_sample
        init_noise_std: float = 1.0,       # for init_mode='noise'
        # --- execution ---
        execute: str = "random",   # random | nn_decode (see solve docstring)
        # --- action-space polish (nn_decode only) ---
        # dict section, e.g. {enable: true, solver: adam, n_steps: 50,
        #   num_samples: 16, var_scale: 0.05, lr: 0.03, topk: 8,
        #   grad_clip: null}. solver: adam | cem (solverCores backends).
        polish: dict | None = None,
        # --- misc ---
        seed: int = 0,
        history_size: int = 3,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        self.model = model
        assert getattr(model, "time_free", False), (
            "LatentGDSolver requires a TIME-FREE model (latent_rollout_z); "
            "legacy models need time_ids that raw chunk latents don't carry"
        )
        self.plan_blocks = int(plan_blocks)
        self.num_samples = int(num_samples)
        self.var_scale = float(var_scale)
        self.n_cycles = int(n_cycles)
        self.gd_steps_per_cycle = int(gd_steps_per_cycle)
        self.denoise_steps_per_cycle = int(denoise_steps_per_cycle)
        self.lr_start = float(lr_start)
        self.lr_end = None if lr_end is None else float(lr_end)
        self.lr_schedule = str(lr_schedule)
        assert self.lr_schedule in ("constant", "linear", "cosine")
        self.grad_clip = grad_clip
        self.step_clamp = step_clamp
        self.time_penalty = float(time_penalty)
        self.goal_weight = float(goal_weight)
        assert self.goal_weight > 0.0 or self.time_penalty > 0.0, (
            "goal_weight=0 AND time_penalty=0 -> cost is identically zero, "
            "GD would optimize nothing")
        if self.time_penalty > 0.0:
            assert getattr(model.action_chunk_encoder, "duration_head",
                           None) is not None, (
                "time_penalty > 0 requires a model trained with "
                "use_duration_head: true")
        self.gd_microbatch = (None if gd_microbatch is None
                              else int(gd_microbatch))
        self.sigma_mult = float(sigma_mult)
        self.sigma_decay = float(sigma_decay)
        self.calib_divisor = float(calib_divisor)
        self.sigma_mult_start = (None if sigma_mult_start is None
                                 else float(sigma_mult_start))
        self.sigma_ramp = str(sigma_ramp)
        assert self.sigma_ramp in ("constant", "linear", "cosine")
        self.final_denoise_steps = int(final_denoise_steps)
        self.init_mode = str(init_mode)
        assert self.init_mode in ("zeros_encoded", "noise", "cache_sample")
        self.init_noise_std = float(init_noise_std)
        self.execute = str(execute)
        assert self.execute in ("random", "nn_decode")
        if polish is None:
            self.polish = {}
        elif isinstance(polish, dict):
            self.polish = dict(polish)
        else:  # hydra DictConfig
            from omegaconf import OmegaConf
            self.polish = OmegaConf.to_container(polish, resolve=True)
        assert self.polish.get("solver", "adam") in ("adam", "cem")
        self.history_size = int(history_size)
        self.device = device
        self.dtype = dtype

        self.torch_gen = torch.Generator(device=device)
        self.torch_gen.manual_seed(seed)

        # --- denoiser + real-latent cache (NN decode + on-manifold metric) ---
        den_ckpt_path = str(resolve_path(denoiser_ckpt))
        cache_path = str(resolve_path(cache_pt))
        self.denoiser = ActionLatentDenoiser.from_checkpoint(
            den_ckpt_path, device=device
        )
        cache = torch.load(cache_path, map_location="cpu",
                           weights_only=False)

        # consistency guard: the denoiser must have been trained on latents
        # extracted from the SAME WM checkpoint that produced this cache
        # (encoders differ across models; latents are not transferable).
        den_meta = torch.load(den_ckpt_path, map_location="cpu",
                              weights_only=False).get("meta", {})
        cache_meta = cache.get("meta", {})
        den_src = den_meta.get("ckpt")
        cache_src = cache_meta.get("ckpt")
        if den_src and cache_src:
            assert os.path.realpath(den_src) == os.path.realpath(cache_src), (
                f"latentGDSolver: denoiser was trained on latents from "
                f"'{den_src}' but the cache was extracted from "
                f"'{cache_src}' — cross-model latents are invalid. NOTE: "
                f"this does NOT check the eval's policy ckpt (the solver "
                f"never sees it) — verify policy == this pair yourself."
            )
        else:
            print("LatentGDSolver: WARNING — ckpt provenance missing from "
                  "denoiser or cache meta; cannot verify same-model pair")

        self.cache_z = cache["z"].to(device=device, dtype=dtype)       # (N, D)
        self.cache_actions = cache["actions"]                          # (N, L, ad) cpu
        self.cache_lengths = cache["lengths"]
        self.latent_dim = self.cache_z.size(1)

        # Logging: no config knob, no eval change — at first solve we
        # discover the eval's run dir ourselves (_discover_run_dir) and log
        # into <run_dir>/latent_gd/ next to config.yaml/videos/cost logs.
        self.log_dir = None
        self._log_path = None
        self._solve_count = 0   # replan index: eval calls solve() again with
                                # fresh env state when the buffer empties

        # plan geometry, filled at configure()
        self._n_envs = None
        self._budget_blocks = None
        self._block_adim = None

    # ------------------------------------------------------------------ #
    # SelfPaced interface
    # ------------------------------------------------------------------ #

    def configure(self, *, action_space, n_envs: int, config) -> None:
        self._n_envs = n_envs
        self._budget_blocks = config.budget_blocks
        raw_adim = action_space.shape[-1]
        self._block_adim = config.action_block * raw_adim
        assert getattr(config, "history_len", 1) == 1, (
            "LatentGDSolver keeps eval-side history_len == 1 for baseline "
            "parity: plans start from the current obs only (the rollout "
            "window grows to history_size=3 and slides, like every solver "
            "here). Pre-plan context = gotcha #20, deliberately unused."
        )
        print(
            f"LatentGDSolver: plan_blocks={self.plan_blocks}, "
            f"samples={self.num_samples}, cycles={self.n_cycles} x "
            f"({self.gd_steps_per_cycle} gd + {self.denoise_steps_per_cycle} "
            f"denoise), init={self.init_mode}, execute={self.execute}, "
            f"budget={self._budget_blocks} blocks, polish={self.polish or 'off'}"
        )

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        """Flattened block action dim (Solver protocol)."""
        return self._block_adim

    @property
    def horizon(self) -> int:
        """Blocks returned per solve (Solver protocol)."""
        return self._budget_blocks

    def __call__(self, *args, **kwargs):
        return self.solve(*args, **kwargs)

    def set_log_dir(self, path) -> None:
        """Point the diagnostic log at a directory (creates it)."""
        self.log_dir = Path(path)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self.log_dir / "latent_gd_steps.csv"
        if not self._log_path.exists():
            with self._log_path.open("w", newline="") as f:
                csv.writer(f).writerow([
                    "env", "solve", "cycle", "phase", "step_in_phase",
                    "gd_step", "lr", "sigma_mean", "delta_mean", "delta_max",
                    "cost_mean", "cost_min", "goal_dist_mean",
                    "goal_dist_min", "nn_dist_mean", "nn_dist_winner",
                    "z_norm_mean", "wall_s", "decoded_cost",
                    "goal_cost_mean", "goal_cost_min",
                    "dur_cost_mean", "dur_cost_min",
                ])

    def _discover_run_dir(self) -> None:
        """Find the eval's run dir WITHOUT eval cooperation or a config knob:
        hydra knows our solver-group name, the run dir is the newest
        $STABLEWM_HOME/solvers/<solver>/runs/<stamp>__<ckpt>/ (the eval
        creates it before world.evaluate -> before our first solve).
        Brittle only for parallel same-second runs of the same solver.
        """
        try:
            from hydra.core.hydra_config import HydraConfig
            solver_name = HydraConfig.get().runtime.choices.get(
                "solver", "latentGD")
            runs = resolve_path("solvers") / solver_name / "runs"
            dirs = sorted(runs.glob("*__*"), key=lambda p: p.stat().st_mtime)
            assert dirs, f"no run dirs under {runs}"
            self.set_log_dir(dirs[-1] / "latent_gd")
            print(f"LatentGDSolver: logging into {self.log_dir}")
        except Exception as exc:
            print(f"LatentGDSolver: WARNING — could not discover the eval run "
                  f"dir ({exc}); diagnostic logging is OFF for this run")

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    def _lr(self, gd_step: int) -> float:
        """lr for the GLOBAL gd-step index (0-based) per lr_schedule."""
        total = max(self.n_cycles * self.gd_steps_per_cycle - 1, 1)
        t = min(gd_step, total) / total
        if self.lr_schedule == "constant" or self.lr_end is None:
            return self.lr_start
        if self.lr_schedule == "linear":
            return self.lr_start + (self.lr_end - self.lr_start) * t
        return self.lr_end + 0.5 * (self.lr_start - self.lr_end) * (
            1 + math.cos(math.pi * t)
        )

    def _sigma_mult_at(self, cycle: int) -> float:
        """Annealed sigma multiplier for this cycle: ramps
        sigma_mult_start -> sigma_mult per sigma_ramp (constant = fixed)."""
        if self.sigma_ramp == "constant" or self.sigma_mult_start is None:
            return self.sigma_mult
        t = cycle / max(self.n_cycles - 1, 1)
        a, b = self.sigma_mult_start, self.sigma_mult
        if self.sigma_ramp == "linear":
            return a + (b - a) * t
        return b + 0.5 * (a - b) * (1 + math.cos(math.pi * t))   # cosine

    def _init_z(self, B: int) -> torch.Tensor:
        """(B, S, plan_blocks, D) leaf-ready start per init_mode.

        Mirrors the adam_optimize convention where applicable: candidate 0 is
        the CLEAN start, candidates 1..S-1 get var_scale noise.
        """
        B_, S, T, D = B, self.num_samples, self.plan_blocks, self.latent_dim
        dev, dt = self.device, self.dtype
        if self.init_mode == "zeros_encoded":
            # zero ACTION blocks encoded through the model's own chunk encoder
            zeros = torch.zeros(B_, T, self._block_adim, device=dev, dtype=dt)
            with torch.no_grad():
                z0 = self.model._encode_chunks(zeros, 1)          # (B, T, D)
            z = z0.unsqueeze(1).repeat_interleave(S, dim=1)       # (B,S,T,D)
            if S > 1:
                z[:, 1:] += torch.randn(
                    z[:, 1:].shape, generator=self.torch_gen, device=dev,
                    dtype=dt) * self.var_scale
        elif self.init_mode == "noise":
            z = torch.randn(B_, S, T, D, generator=self.torch_gen,
                            device=dev, dtype=dt) * self.init_noise_std
        else:  # cache_sample: random REAL latents from the extract cache
            idx = torch.randint(self.cache_z.size(0), (B_, S, T),
                                generator=torch.Generator().manual_seed(
                                    hash((B_, S, T)) % (2**31)))
            z = self.cache_z[idx].clone()
        return z.detach().requires_grad_(True)

    @staticmethod
    def _to_bt(x: torch.Tensor) -> torch.Tensor:
        """Normalize pixels/goal tensors to (B, T, C, H, W) for model.encode.

        The eval delivers (B, 1, C, H, W) or (B, 1, H, C, H, W) depending on
        history stacking; the baseline solvers see one EXTRA leading dim
        because they expand over num_samples before get_cost strips it with
        v[:, 0]. We encode from the unexpanded dict, so normalize by shape:
        drop leading singleton dims while >5-dim, add a time dim if 4-dim.
        """
        while x.dim() > 5 and x.size(1) == 1:
            x = x[:, 0]
        if x.dim() == 4:
            x = x.unsqueeze(1)
        assert x.dim() == 5, f"cannot normalize pixels shape {tuple(x.shape)}"
        return x

    def _goal_emb(self, info_dict: dict) -> torch.Tensor:
        """Encode the goal ONCE: (B, 1, D)."""
        g = self._to_bt(info_dict["goal"])
        with torch.no_grad():
            goal = self.model.encode({"pixels": g})
        return goal["emb"]

    def _history_emb(self, info_dict: dict) -> torch.Tensor:
        """Encode history pixels once: (B, M, D)."""
        px = self._to_bt(info_dict["pixels"])
        with torch.no_grad():
            init = self.model.encode({"pixels": px})
        return init["emb"]

    def _nn_dist(self, z: torch.Tensor) -> torch.Tensor:
        """Mean distance to the nearest REAL cache latent, per (b,s) plan."""
        flat = z.detach().reshape(-1, self.latent_dim)
        # chunked cdist against the cache (storage-bounded)
        best = torch.full((flat.size(0),), float("inf"), device=flat.device)
        for i in range(0, self.cache_z.size(0), 8192):
            d = torch.cdist(flat, self.cache_z[i:i + 8192])
            best = torch.minimum(best, d.min(dim=1).values)
        return best.view(*z.shape[:-1]).mean(dim=-1)                # (B, S)

    def _log(self, rows):
        if self.log_dir is None:
            return
        rows = [list(r) + [""] * (23 - len(r)) for r in rows]  # column pad
        with self._log_path.open("a", newline="") as f:
            csv.writer(f).writerows(rows)

    # ------------------------------------------------------------------ #
    # action-space polish (solverCores backends, nn_decode only)
    # ------------------------------------------------------------------ #

    def _polish_actions(self, actions, emb_hist, goal_emb, env_idx, t0):
        """Polish the SNAPPED plan in raw action space.

        actions: (B, T, block_adim) — the padded tensor that WILL execute
        (hold-last padding included), so the polish prices exactly what
        runs. Warm-starts the chosen solverCores backend from the snapped
        plan; the latent GD did the global search, this closes the decode
        gap locally. Returns (actions, pre_costs, post_costs, step_rows);
        no-op passthrough (post=None) when polish.enable is false.
        step_rows: per-step CSV rows (phase='polish_step', cost_mean/cost_min
        = candidate mean/min at that iterate) for the polish trajectory.
        """
        if not self.polish.get("enable", False):
            return actions, None, None, [], None, None
        from hierarchicalSolver.solverCores import adam_optimize, cem_optimize

        spec = self.polish
        B, T, A = actions.shape
        dev, dt = self.device, self.dtype
        a0 = actions.to(device=dev, dtype=dt)

        step_rows = []
        sample_costs = []   # per-polish-step (B, S) candidate costs
        last_costs = None   # final per-candidate costs (n, S) from solverCores

        def cb(step, costs, **kw):                      # costs (B, S)
            sample_costs.append(costs.detach().cpu())
            for b, e in enumerate(env_idx):
                step_rows.append([
                    e, self._solve_count - 1, self.n_cycles,
                    "polish_step", step, "", "", "", "", "",
                    f"{costs[b].mean().item():.6g}",
                    f"{costs[b].min().item():.6g}",
                    "", "", "", "", "",
                    f"{time.time() - t0:.2f}",
                ])

        def cost_fn(x):                                     # (B,S,T,A)
            S = x.size(1)
            z = self.model._encode_chunks(
                x.reshape(B * S, T, A), 1)                  # (B*S, T, D)
            z = z.view(B, S, T, self.latent_dim)
            preds = self.model.latent_rollout_z(
                emb_hist, z, history_size=self.history_size)  # (B,S,L,D)
            g = goal_emb[..., -1:, :].unsqueeze(1).expand_as(
                preds[..., -1:, :])
            return torch.nn.functional.mse_loss(
                preds[..., -1:, :], g.detach(), reduction="none"
            ).sum(dim=tuple(range(2, preds.ndim)))          # (B, S)

        with torch.no_grad():
            pre = cost_fn(a0.unsqueeze(1))[:, 0]            # (B,)

        if spec.get("solver", "adam") == "adam":
            res = adam_optimize(
                cost_fn, n=B, plan_len=T, action_dim=A,
                num_samples=int(spec.get("num_samples", 16)),
                n_steps=int(spec.get("n_steps", 50)),
                var_scale=float(spec.get("var_scale", 0.05)),
                torch_gen=self.torch_gen, device=dev, dtype=dt,
                warm=a0,
                optimizer_kwargs={"lr": float(spec.get("lr", 0.03))},
                grad_clip=spec.get("grad_clip"),
                winner_mode="reeval",
                step_callback=cb,
            )
        else:  # cem — no grads needed
            with torch.no_grad():
                res = cem_optimize(
                    cost_fn, n=B, plan_len=T, action_dim=A,
                    num_samples=int(spec.get("num_samples", 64)),
                    n_steps=int(spec.get("n_steps", 10)),
                    topk=int(spec.get("topk", 8)),
                    var_scale=float(spec.get("var_scale", 0.1)),
                    torch_gen=self.torch_gen, device=dev, dtype=dt,
                    warm_mean=a0,
                    step_callback=cb,
                )
        polished = res["winner"].float().cpu()
        with torch.no_grad():
            post = cost_fn(polished.to(dev, dt).unsqueeze(1))[:, 0]
        sc = (torch.stack(sample_costs) if sample_costs else None)  # (steps,B,S)
        last_costs = res.get("last_costs")              # (B, S) final candidates
        if last_costs is not None:
            last_costs = last_costs.detach().cpu()
        return polished, pre.tolist(), post.tolist(), step_rows, sc, last_costs

    # ------------------------------------------------------------------ #
    # solve
    # ------------------------------------------------------------------ #

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        if self.log_dir is None and not getattr(self, "_warned_nolog", False):
            self._discover_run_dir()
            self._warned_nolog = True
        info_dict = dict(info_dict)
        env_idx_t = info_dict.pop("_env_idx", None)
        env_idx = (env_idx_t.tolist() if env_idx_t is not None
                   else list(range(len(next(iter(info_dict.values()))))))
        B = len(env_idx)
        sv = self._solve_count
        self._solve_count += 1

        device = self.device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        emb_hist = self._history_emb(info_dict)                     # (B, M, D)
        goal_emb = self._goal_emb(info_dict)                        # (B, 1, D)

        def cost_parts(z):                                          # (B,S,T,D)
            """Return (total, goal_term, time_term), each (B, S).
            total == goal_term + time_term exactly (same forward pass)."""
            preds = self.model.latent_rollout_z(
                emb_hist, z, history_size=self.history_size
            )                                                       # (B,S,L,D)
            g = goal_emb[..., -1:, :].unsqueeze(1).expand_as(preds)
            terminal = self.goal_weight * torch.nn.functional.mse_loss(
                preds[..., -1:, :], g[..., -1:, :].detach(), reduction="none"
            ).sum(dim=tuple(range(2, preds.ndim)))                  # (B, S)
            if self.time_penalty <= 0.0:
                return terminal, terminal, torch.zeros_like(terminal)
            # Expected total duration under the duration-head softmax
            # (class index == chunk length in blocks, class 0 untrained ->
            # masked). Differentiable pull toward shorter chunks; argmax is
            # NOT used (non-differentiable). z is the raw GD variable, so
            # this is the PRE-SNAP readout.
            logits = self.model.action_chunk_encoder.duration_logits(
                z).clone()                                          # (B,S,T,C)
            logits[..., 0] = float("-inf")   # class 0 untrained -> masked
            lengths = torch.arange(logits.size(-1), device=logits.device,
                                   dtype=logits.dtype)              # (C,)
            exp_dur = (torch.softmax(logits, dim=-1) * lengths
                       ).sum(dim=-1).sum(dim=-1)                    # (B, S)
            time_term = self.time_penalty * exp_dur
            return terminal + time_term, terminal, time_term

        def cost_fn(z):
            return cost_parts(z)[0]

        z = self._init_z(B)                                         # leaf
        optim = torch.optim.Adam([z], lr=self.lr_start)
        rows = []
        gd_step = 0
        t0 = time.time()
        sample_costs = []   # per-GD-step (B, S) cost snapshots (pre-step eval)

        for cycle in range(self.n_cycles):
            z_flip_start = z.detach().clone()   # sigma := movement of THIS flip
            # ---------------- GD phase ----------------
            for j in range(self.gd_steps_per_cycle):
                lr = self._lr(gd_step)
                for pg in optim.param_groups:
                    pg["lr"] = lr
                # microbatched forward/backward: identical gradients (cost
                # is a sum over candidates), peak memory ~ one chunk
                S = z.size(1)
                if (self.gd_microbatch is None
                        or B * S <= self.gd_microbatch):
                    costs, goal_costs, dur_costs = cost_parts(z)    # (B, S)
                    costs.sum().backward()
                else:
                    sc = max(1, self.gd_microbatch // B)
                    optim.zero_grad(set_to_none=True)
                    parts, gparts, dparts = [], [], []
                    for s0 in range(0, S, sc):
                        c, gc, dc = cost_parts(z[:, s0:s0 + sc])    # (B, sc)
                        c.sum().backward()        # accumulates into z.grad
                        parts.append(c.detach())
                        gparts.append(gc.detach())
                        dparts.append(dc.detach())
                    costs = torch.cat(parts, dim=1)
                    goal_costs = torch.cat(gparts, dim=1)
                    dur_costs = torch.cat(dparts, dim=1)
                sample_costs.append(costs.detach().cpu())
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(z, self.grad_clip)
                with torch.no_grad():
                    z_before = z.detach().clone()
                    optim.step()
                    delta = z - z_before
                    step_clamped = False
                    if self.step_clamp is not None:
                        n = delta.norm(dim=-1, keepdim=True)
                        scale = (self.step_clamp / n.clamp(min=1e-12)
                                 ).clamp(max=1.0)
                        z.data.copy_(z_before + delta * scale)
                        step_clamped = bool((scale < 1).any())
                    optim.zero_grad(set_to_none=True)
                    # metrics at the CURRENT (post-step) point
                    dn = delta.norm(dim=-1)                         # (B,S,T)
                    nn_d = self._nn_dist(z)                         # (B, S)
                    goal_d = (self.model.latent_rollout_z(
                        emb_hist, z, history_size=self.history_size
                    )[..., -1, :] - goal_emb[:, -1, :].unsqueeze(1)
                    ).norm(dim=-1)                                  # (B, S)
                for b, e in enumerate(env_idx):
                    rows.append([
                        e, sv, cycle, "gd", j, gd_step, f"{lr:.6g}", "",
                        f"{dn[b].mean().item():.6g}",
                        f"{dn[b].max().item():.6g}",
                        f"{costs[b].mean().item():.6g}",
                        f"{costs[b].min().item():.6g}",
                        f"{goal_d[b].mean().item():.6g}",
                        f"{goal_d[b].min().item():.6g}",
                        f"{nn_d[b].mean().item():.6g}", "",
                        f"{z[b].norm(dim=-1).mean().item():.6g}",
                        f"{time.time() - t0:.2f}",
                        "",
                        f"{goal_costs[b].mean().item():.6g}",
                        f"{goal_costs[b].min().item():.6g}",
                        f"{dur_costs[b].mean().item():.6g}",
                        f"{dur_costs[b].min().item():.6g}",
                    ])
                gd_step += 1

            # ---------------- denoise phase ----------------
            with torch.no_grad():
                mult_c = self._sigma_mult_at(cycle)
                for i in range(self.denoise_steps_per_cycle):
                    delta = (z - z_flip_start).norm(dim=-1)         # (B,S,T)
                    sigma = (mult_c * delta / self.calib_divisor
                             * self.sigma_decay ** i)
                    flat = z.reshape(-1, self.latent_dim)
                    z_dn = self.denoiser.denoise(
                        flat, sigma.reshape(-1)
                    ).view_as(z)
                    z.data.copy_(z_dn)          # Adam state survives (same leaf)
                    nn_d = self._nn_dist(z)
                    goal_d = (self.model.latent_rollout_z(
                        emb_hist, z, history_size=self.history_size
                    )[..., -1, :] - goal_emb[:, -1, :].unsqueeze(1)
                    ).norm(dim=-1)                              # (B, S)
                    for b, e in enumerate(env_idx):
                        rows.append([
                            e, sv, cycle, "denoise", i, "", "",
                            f"{sigma[b].mean().item():.6g}",
                            f"{delta[b].mean().item():.6g}",
                            f"{delta[b].max().item():.6g}",
                            "", "",
                            f"{goal_d[b].mean().item():.6g}",
                            f"{goal_d[b].min().item():.6g}",
                            f"{nn_d[b].mean().item():.6g}", "",
                            f"{z[b].norm(dim=-1).mean().item():.6g}",
                            f"{time.time() - t0:.2f}",
                        ])

        # ---------------- endgame: final tightening ----------------
        # Extra projections AFTER the last cycle at the final (ramped) mult,
        # sigma from the LAST flip's measured delta with the decay ladder.
        # Forces the terminal state onto the manifold so the winner's snap
        # is cheap and honest. final_denoise_steps=0 disables.
        with torch.no_grad():
            for i in range(self.final_denoise_steps):
                delta = (z - z_flip_start).norm(dim=-1)             # (B,S,T)
                sigma = (self._sigma_mult_at(self.n_cycles - 1)
                         * delta / self.calib_divisor
                         * self.sigma_decay ** i)
                flat = z.reshape(-1, self.latent_dim)
                z.data.copy_(self.denoiser.denoise(
                    flat, sigma.reshape(-1)).view_as(z))
                nn_d = self._nn_dist(z)
                goal_d = (self.model.latent_rollout_z(
                    emb_hist, z, history_size=self.history_size
                )[..., -1, :] - goal_emb[:, -1, :].unsqueeze(1)
                ).norm(dim=-1)                                  # (B, S)
                for b, e in enumerate(env_idx):
                    rows.append([
                        e, sv, self.n_cycles, "final_denoise", i, "", "",
                        f"{sigma[b].mean().item():.6g}",
                        f"{delta[b].mean().item():.6g}",
                        f"{delta[b].max().item():.6g}",
                        "", "",
                        f"{goal_d[b].mean().item():.6g}",
                        f"{goal_d[b].min().item():.6g}",
                        f"{nn_d[b].mean().item():.6g}", "",
                        f"{z[b].norm(dim=-1).mean().item():.6g}",
                        f"{time.time() - t0:.2f}",
                    ])

        # ---------------- winner + final metrics ----------------
        with torch.no_grad():
            costs, goal_costs, dur_costs = cost_parts(z)            # reeval
            top = costs.argmin(dim=1)                               # (B,)
            rowsel = torch.arange(B, device=device)
            z_win = z[rowsel, top]                                  # (B, T, D)
            c_win = costs[rowsel, top]                              # (B,)
            gc_win = goal_costs[rowsel, top]                        # (B,)
            dc_win = dur_costs[rowsel, top]                         # (B,)
            nn_win = self._nn_dist(z_win.unsqueeze(1))[:, 0]        # (B,)
            goal_win = (self.model.latent_rollout_z(
                emb_hist, z_win.unsqueeze(1),
                history_size=self.history_size,
            )[:, 0, -1, :] - goal_emb[:, -1, :]).norm(dim=-1)       # (B,)

            # NN-decode into executable chunks (LOGGED, not executed)
            flat = z_win.reshape(-1, self.latent_dim)
            nn_idx = torch.empty(flat.size(0), dtype=torch.long)
            for i in range(0, flat.size(0), 4096):
                d = torch.cdist(flat[i:i + 4096].cpu(), self.cache_z.cpu())
                nn_idx[i:i + 4096] = d.argmin(dim=1)
            decoded = self.cache_actions[nn_idx].view(
                B, self.plan_blocks, *self.cache_actions.shape[1:])
            decoded_len = self.cache_lengths[nn_idx].view(B, self.plan_blocks)

            # PRE-SNAP duration readout: the WM's own duration head applied
            # DIRECTLY to the optimized winner latents (no NN lookup). This
            # is the continuous duration content of z_win; decoded_len above
            # is the POST-SNAP quantity (length of the nearest cache chunk).
            # Class index == chunk length in bundled blocks; class 0 is
            # untrained and masked out (same convention as the probe).
            dur_head = getattr(
                self.model.action_chunk_encoder, "duration_head", None)
            if dur_head is not None:
                dur_logits = self.model.action_chunk_encoder.duration_logits(
                    z_win.to(torch.float32))                    # (B, T, C)
                dur_logits[..., 0] = float("-inf")
                dur_probs = torch.softmax(dur_logits, dim=-1)   # (B, T, C)
                dur_pred = dur_probs.argmax(dim=-1)             # (B, T) in 1..max_h
            else:
                dur_probs = dur_pred = None

            # decoded_cost: WM rollout cost of the DECODED, EXECUTABLE plan
            # (per env, unpadded — exactly what the eval would execute).
            # This is the trustworthy number; the latent winner cost prices a
            # plan whose executed shadow (NN decode) may differ.
            dec_costs = []
            for b in range(B):
                blocks = torch.cat([
                    decoded[b, t, : int(decoded_len[b, t])]
                    for t in range(self.plan_blocks)
                ], dim=0).to(device)                          # (T_b, adim)
                z_dec = self.model._encode_chunks(
                    blocks.unsqueeze(0).to(self.dtype), 1)    # (1, T_b, D)
                preds = self.model.latent_rollout_z(
                    emb_hist[b: b + 1], z_dec.unsqueeze(1),
                    history_size=self.history_size,
                )                                             # (1, 1, L, D)
                g_b = goal_emb[b: b + 1, -1:, :].unsqueeze(1)  # (1, 1, 1, D)
                c = torch.nn.functional.mse_loss(
                    preds[..., -1:, :], g_b, reduction="none"
                ).sum(dim=tuple(range(2, preds.ndim)))
                dec_costs.append(float(c.item()))
            dec_costs_t = torch.tensor(dec_costs)

        # ---------------- execution assembly + optional polish ----------------
        # Built BEFORE the final rows are logged so the logged/returned cost
        # prices the plan that ACTUALLY executes (post-polish when enabled).
        polish_pre = polish_post = None
        polish_sample_costs = None
        polish_last_costs = None
        polish_rows = []
        if self.execute == "nn_decode":
            # per chunk, the cache row holds `lengths` real blocks (rest is
            # padding) — take those; pad shorter envs by holding the last
            # block. This padded tensor IS the executed buffer.
            per_env = []
            for b in range(B):
                blocks = []
                for t in range(self.plan_blocks):
                    L = int(decoded_len[b, t])
                    blocks.append(decoded[b, t, :L])      # (L, block_adim)
                per_env.append(torch.cat(blocks, dim=0))  # (T_b, adim)
            T_max = max(p.shape[0] for p in per_env)
            actions = torch.zeros(B, T_max, self._block_adim)
            for b, p in enumerate(per_env):
                actions[b, : p.shape[0]] = p
                if p.shape[0] < T_max:
                    actions[b, p.shape[0]:] = p[-1]
            actions, polish_pre, polish_post, polish_rows, \
                polish_sample_costs, polish_last_costs = \
                self._polish_actions(actions, emb_hist, goal_emb, env_idx, t0)
            if polish_post is not None:
                dec_costs = polish_post     # executed plan changed
            actions = actions.float()                          # CPU
        else:
            # random normalized blocks, full budget -> the eval never
            # replans; the plan itself is data (see logs), not behavior.
            actions = torch.randn(B, self._budget_blocks, self._block_adim)
            actions = actions.float()                          # CPU

        for b, e in enumerate(env_idx):
            rows.append([
                e, sv, self.n_cycles, "final", 0, "", "", "", "", "",
                f"{costs[b].mean().item():.6g}", f"{c_win[b].item():.6g}",
                "", f"{goal_win[b].item():.6g}", "",
                f"{nn_win[b].item():.6g}",
                f"{z_win[b].norm(dim=-1).mean().item():.6g}",
                f"{time.time() - t0:.2f}",
                f"{dec_costs[b]:.6g}",
                f"{gc_win[b].item():.6g}", f"{gc_win[b].item():.6g}",
                f"{dc_win[b].item():.6g}", f"{dc_win[b].item():.6g}",
            ])
            if polish_pre is not None:
                rows.append([                         # polish: pre -> post
                    e, sv, self.n_cycles, "polish", 0, "", "", "", "", "",
                    f"{polish_pre[b]:.6g}", f"{polish_post[b]:.6g}",
                    "", "", "", "", "",
                    f"{time.time() - t0:.2f}", f"{polish_post[b]:.6g}",
                ])
        rows.extend(polish_rows)
        self._log(rows)

        if self.log_dir is not None:
            for b, e in enumerate(env_idx):
                torch.save(
                    {
                        "z_winner": z_win[b].cpu(),
                        "winner_cost": float(c_win[b]),
                        # cost decomposition: winner_cost == winner_goal_cost
                        # + winner_time_cost (winner_time_cost = 0 when
                        # time_penalty is off)
                        "winner_goal_cost": float(gc_win[b]),
                        "winner_time_cost": float(dc_win[b]),
                        "winner_sample": int(top[b].cpu()),
                        "sample_costs": (torch.stack([sc[b] for sc in sample_costs])
                                         if sample_costs else None),
                        "polish_sample_costs": (None if polish_sample_costs is None
                                                else polish_sample_costs[:, b]),
                        # final per-sample costs (S,) — the numbers behind the
                        # sample-success-fraction comparison (threshold < 10):
                        # GD arm: winner-reeval costs over all S candidates;
                        # polish arm: solverCores last_costs over all candidates
                        "final_sample_costs": costs[b].detach().cpu(),
                        "polish_final_sample_costs": (
                            None if polish_last_costs is None
                            else polish_last_costs[b]),
                        "goal_latent_dist": float(goal_win[b]),
                        "nn_dist": float(nn_win[b]),
                        "decoded_actions": decoded[b],
                        "decoded_lengths": decoded_len[b],
                        # pre-snap duration-head readout on z_win (None if the
                        # model was trained without use_duration_head):
                        "duration_pred": (None if dur_pred is None
                                          else dur_pred[b].cpu()),
                        "duration_probs": (None if dur_probs is None
                                           else dur_probs[b].cpu()),
                        "decoded_cost": dec_costs[b],
                        "executed_actions": actions[b],
                        "polish_cost_pre": (None if polish_pre is None
                                            else polish_pre[b]),
                        "polish_cost_post": (None if polish_post is None
                                             else polish_post[b]),
                        "config": {
                            k: getattr(self, k) for k in (
                                "plan_blocks", "num_samples", "var_scale",
                                "n_cycles", "gd_steps_per_cycle",
                                "denoise_steps_per_cycle", "lr_start", "lr_end",
                                "lr_schedule", "grad_clip", "step_clamp",
                                "gd_microbatch", "time_penalty", "goal_weight",
                                "sigma_mult", "sigma_decay", "calib_divisor",
                                "sigma_mult_start", "sigma_ramp",
                                "final_denoise_steps",
                                "init_mode", "init_noise_std",
                            )
                        },
                        "polish_config": self.polish,
                    },
                    self.log_dir / f"latent_gd_env{e:03d}_solve{sv}.pt",
                )

        return {
            "actions": actions,
            # the eval's cost log gets the EXECUTED plan's cost (decoded),
            # not the latent winner's — results.txt is then directly
            # comparable to the classic action-space solvers
            "costs": dec_costs,
        }
