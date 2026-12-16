"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


class JEPA(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        action_chunk_encoder,
        projector=None,
        pred_proj=None,
        steps_per_chunk=1,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_embedder = action_encoder
        self.action_chunk_encoder = action_chunk_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        self.steps_per_chunk = steps_per_chunk
        self.horizon_conditioned = getattr(projector, "requires_horizon", False)
        # One authoritative switch: the predictor declares whether it accepts
        # explicit time. JEPA follows that to avoid config drift.
        self.time_free = not getattr(predictor, "use_time_embeddings", True)

    @staticmethod
    def _flatten_horizons(horizons, b, t, device):
        """Broadcast scalar/per-frame horizon classes to flattened B*T rows."""
        horizons = torch.as_tensor(horizons, device=device)
        if horizons.is_floating_point() and not torch.equal(
            horizons, horizons.round()
        ):
            raise ValueError("Horizon classes must be integers")
        horizons = horizons.to(dtype=torch.long)
        if horizons.numel() == 1:
            return horizons.reshape(1).expand(b * t)
        if horizons.ndim == 1 and horizons.numel() == b:
            return horizons.repeat_interleave(t)
        if horizons.numel() == b * t:
            return horizons.reshape(b * t)
        raise ValueError(
            f"Expected a scalar, B={b}, or B*T={b * t} horizon classes; "
            f"got shape {tuple(horizons.shape)}"
        )

    def _resolve_z_horizon(self, z_chunks, horizon=None):
        """One fixed class for a latent rollout, inferred from duration if needed."""
        if not self.horizon_conditioned:
            return None
        if horizon is not None:
            horizon = torch.as_tensor(horizon, device=z_chunks.device)
            if horizon.numel() != 1:
                raise ValueError(
                    "Horizon-conditioned latent rollouts currently require one "
                    "shared scalar horizon"
                )
            return int(horizon.item())

        duration_head = getattr(
            self.action_chunk_encoder, "duration_head", None,
        )
        if duration_head is None:
            raise ValueError(
                "Horizon-conditioned rollout_z needs horizon=... when no "
                "duration head is available"
            )
        logits = self.action_chunk_encoder.duration_logits(z_chunks)
        logits = logits.clone()
        logits[..., 0] = float("-inf")  # class 0 is untrained
        predicted = logits.argmax(dim=-1)
        if predicted.numel() == 0 or not torch.all(predicted == predicted.reshape(-1)[0]):
            raise ValueError(
                "Cannot infer one rollout horizon: predicted chunk durations "
                "differ. Mixed-duration horizon-conditioned rollouts are not "
                "supported by this fixed-horizon implementation"
            )
        return int(predicted.reshape(-1)[0].item())

    def encode(self, info, horizons=None):
        """Encode observations and actions into embeddings.

        horizons is required only for a horizon-conditioned projector. It may
        be one class, one class per batch element, or one per B*T observation.
        """

        pixels = info["pixels"].float()
        b, t = pixels.size(0), pixels.size(1)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = output.last_hidden_state[:, 0]
        if self.horizon_conditioned:
            if horizons is None:
                raise ValueError(
                    "This model has a horizon-conditioned projector; call "
                    "encode(info, horizons=...) with discrete horizon classes"
                )
            flat_horizons = self._flatten_horizons(horizons, b, t, pixels_emb.device)
            emb = self.projector(pixels_emb, horizons=flat_horizons)
        else:
            emb = self.projector(pixels_emb)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b, t=t)

        if "action" in info:
            # info["action"]: (B, T, L_max, action_dim)
            # info["action_lengths"]: (B, T)
            actions = info["action"]
            lengths = info["action_lengths"]

            B, T, L, D = actions.shape
            # Flatten batch+time for embedder
            actions_flat = rearrange(actions, "b t l d -> (b t) l d")
            lengths_flat = rearrange(lengths, "b t -> (b t)")

            # Per-step embedding: (B*T, L, D) -> (B*T, L, emb_dim)
            act_emb_flat = self.action_embedder(actions_flat)

            # Chunk encoding with padding mask
            chunk_latents = self.action_chunk_encoder(act_emb_flat, lengths=lengths_flat)
            # (B*T, 1, emb_dim) -> (B, T, emb_dim)
            chunk_latents = rearrange(chunk_latents, "(b t) 1 d -> b t d", b=B, t=T)

            info["act_emb"] = chunk_latents

            if getattr(self.action_chunk_encoder, "duration_head", None) is not None:
                info["act_duration_logits"] = (
                    self.action_chunk_encoder.duration_logits(chunk_latents)
                )

        return info

    def predict(self, emb, act_emb, time_ids=None):
        """Predict next state embedding."""
        if self.time_free and time_ids is not None:
            raise ValueError("time-free JEPA.predict received explicit time_ids")
        preds = self.predictor(emb, act_emb, time_ids=time_ids)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        return preds

    ####################
    ## Inference only ##
    ####################

    def _encode_chunks(self, act, chunk_len):
        """Encode (N, T, action_dim) actions grouped into length-`chunk_len` chunks.

        chunk_len=1 recovers unit chunks (each action its own chunk).
        Returns chunk latents (N, T // chunk_len, emb_dim).
        """
        N, T, _ = act.shape
        assert T % chunk_len == 0, f"T={T} not divisible by chunk_len={chunk_len}"
        a = self.action_embedder(act)  # (N, T, emb_dim)
        a = a.reshape(N * (T // chunk_len), chunk_len, -1)
        lengths = torch.full(
            (N * (T // chunk_len),), chunk_len, dtype=torch.long, device=act.device
        )
        c = self.action_chunk_encoder(a, lengths=lengths)  # (N*C, 1, emb_dim)
        return c.view(N, T // chunk_len, -1)

    def latent_rollout(self, emb, action_sequence, history_size: int = 3,
                       steps_per_chunk: int = None):
        """Autoregressive rollout purely in latent space — no observations needed.

        emb: initial history latents, either
            - (B, M, D): shared across all S samples, or
            - (B, S, M, D): per-sample history latents.
            M is the number of kept history frames, all spaced g apart
            (matching the fixed-gap training regime). The caller is
            responsible for that spacing — e.g. encode frames subsampled
            as [j0, j0+g, ..., H-1], or any latents obtained otherwise
            (predicted subgoals, imagined states, etc.).
        action_sequence: (B, S, T, action_dim) — S plan samples. Actions
            start at the OLDEST kept history frame (chunk j leaves latent j),
            so the first M-1 length-g chunks are history actions and the
            rest drive the future predictions. Requires T % g == 0 and
            T // g >= M.

        steps_per_chunk (g): prediction jump per rollout step, in bundled
            steps. None -> 1 (base case). g=2 matches fixed_gap=2 models.

        Returns predicted latents (B, S, M + (T//g - M) + 1, D): the kept
        history latents followed by every autoregressive prediction.
        """
        g = steps_per_chunk if steps_per_chunk is not None else 1

        B, S, T = action_sequence.shape[:3]
        assert T % g == 0, (
            f"T={T} not divisible by steps_per_chunk={g} — adjust plan horizon"
        )
        C = T // g  # total chunks (history + future)

        # broadcast a shared (B, M, D) latent over the S samples
        if emb.dim() == 3:
            emb = emb.unsqueeze(1).expand(B, S, -1, -1)
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()  # (B*S, M, D)

        M = emb.size(1)  # kept history frames
        assert C >= M, f"not enough actions (C={C}) for history (M={M})"

        # ---- one-time encode of ALL actions, as length-g chunks ----
        act_all = rearrange(action_sequence, "b s ... -> (b s) ...")  # (B*S, T, adim)
        act_chunks = self._encode_chunks(act_all, g)  # (B*S, C, D)

        HS = history_size
        device = emb.device

        def _predict_next(emb, act_chunks):
            """One autoregressive step with a growing window.

            Legacy models use window-relative time ids [0, g, ..., k*g].
            Time-free models use only observation positions and rely on the
            action-chunk latents to carry transition duration.
            """
            k = min(HS, emb.size(1))
            emb_trunc = emb[:, -k:]
            act_trunc = act_chunks[:, emb.size(1) - k : emb.size(1)]
            if self.time_free:
                pred = self.predict(emb_trunc, act_trunc, time_ids=None)[:, -1:]
            else:
                ids = torch.arange(0, k + 1, device=device) * g
                ids = ids.unsqueeze(0).expand(emb.size(0), -1)  # (B*S, k+1)
                pred = self.predict(emb_trunc, act_trunc, time_ids=ids)[:, -1:]
            return torch.cat([emb, pred], dim=1)

        # ---- autoregressive rollout: predict only ----
        n_steps = C - M  # future predictions beyond the final one
        for _ in range(n_steps):
            emb = _predict_next(emb, act_chunks)

        # predict the final state
        emb = _predict_next(emb, act_chunks)

        # unflatten batch and sample dimensions
        return rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)

    def latent_rollout_z(self, emb, z_chunks, history_size: int = 3):
        """latent_rollout with PRE-ENCODED action-chunk latents — TIME-FREE only.

        Same autoregressive growing-window mechanics as latent_rollout (which
        it mirrors step for step, cf. latent_duration_probe.rollout_free),
        except the action chunks arrive as latents instead of raw actions —
        the injection point for latent-space planning (latentActionSolver).

        emb: (B, M, D) shared history latents, or (B, S, M, D) per-sample.
        z_chunks: (B, S, C, D) — chunk j leaves latent j; the first M-1 are
            history chunks, the rest are the free plan. Requires C >= M.
        Returns (B, S, M + (C - M) + 1, D): kept history + all predictions.
        """
        assert self.time_free, (
            "latent_rollout_z is only defined for time-free models (chunk "
            "duration must live inside the latent); legacy models need "
            "time_ids, which raw latents do not carry"
        )

        B, S, C = z_chunks.shape[:3]

        # broadcast a shared (B, M, D) latent over the S samples
        if emb.dim() == 3:
            emb = emb.unsqueeze(1).expand(B, S, -1, -1)
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()  # (B*S, M, D)

        M = emb.size(1)
        assert C >= M, f"not enough chunks (C={C}) for history (M={M})"

        act_chunks = rearrange(z_chunks, "b s ... -> (b s) ...")  # (B*S, C, D)

        HS = history_size

        def _predict_next(emb, act_chunks):
            k = min(HS, emb.size(1))
            emb_trunc = emb[:, -k:]
            act_trunc = act_chunks[:, emb.size(1) - k : emb.size(1)]
            pred = self.predict(emb_trunc, act_trunc, time_ids=None)[:, -1:]
            return torch.cat([emb, pred], dim=1)

        n_steps = C - M  # future predictions beyond the final one
        for _ in range(n_steps):
            emb = _predict_next(emb, act_chunks)

        emb = _predict_next(emb, act_chunks)  # final state

        return rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)

    def rollout_z(self, info, z_chunks, history_size: int = 3, horizon=None):
        """rollout() twin for pre-encoded chunk latents (time-free only).

        pixels: (B, 1, H, C, H, W) history frames — used AS GIVEN, no g-
        subsampling (there is no chunk stride; durations live in the latents).
        Encodes the history once, then latent_rollout_z(). Horizon-conditioned
        models use one shared class per rollout. If omitted, it is inferred from
        the duration head; mixed predictions are rejected explicitly.
        """
        assert "pixels" in info, "pixels not in info_dict"
        horizon = self._resolve_z_horizon(z_chunks, horizon)
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init.pop("action", None)
        _init = self.encode(_init, horizons=horizon)  # emb: (B, M, D)

        info["predicted_emb"] = self.latent_rollout_z(
            _init["emb"], z_chunks, history_size=history_size
        )
        return info

    def rollout(self, info, action_sequence, history_size: int = 3, steps_per_chunk: int = None):
        """Rollout the model given an initial info dict and action sequence.

        pixels: (B, 1, H, C, H, W) — H history frames as provided by the
            policy (H may be smaller than history_size; the window grows)
        action_sequence: (B, S, T, action_dim) — S CEM plan samples,
            first H entries are history actions, rest are future actions.

        steps_per_chunk (g): prediction jump per rollout step, in bundled
            steps. None -> 1: the classical base case, one chunk per
            predict(). g=2 matches models trained with fixed_gap=2, etc.
            Indivisible (T - j0) % g != 0 raises — no graceful fallback yet.

        Mechanics (single code path for all g):
        - j0 = (H-1) % g: index of the oldest history frame that sits at
        spacing g from the current frame. History is subsampled to
        [j0, j0+g, ..., H-1] so context spacing matches training.
        - actions from index j0 on are chunk-aligned with the subsampled
        frames (chunk j leaves obs j); the rest is delegated to
        latent_rollout().
        - encode() is called ONCE for the history frames.
        """
        g = steps_per_chunk if steps_per_chunk is not None else 1  # ← was: else self.steps_per_chunk

        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)  # number of history frames provided
        T = action_sequence.size(2)

        j0 = (H - 1) % g  # oldest history frame index at spacing g from current
        n_act = T - j0    # actions from j0 onward (chunk-aligned)
        assert n_act % g == 0, (
            f"(T - j0)={n_act} not divisible by steps_per_chunk={g} "
            f"(H={H}, T={T}) — adjust plan horizon"
        )

        # ---- one-time encode of history frames, subsampled to spacing g ----
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init.pop("action", None)  # actions are encoded in latent_rollout
        _init["pixels"] = _init["pixels"][:, j0::g]  # (B, M, ...)
        _init = self.encode(_init, horizons=g)  # emb: (B, M, D)

        # ---- latent-space rollout from the encoded history ----
        info["predicted_emb"] = self.latent_rollout(
            _init["emb"],
            action_sequence[:, :, j0:],
            history_size=history_size,
            steps_per_chunk=g,
        )

        return info

    def criterion(self, info_dict: dict):
        pred_emb = info_dict["predicted_emb"]
        goal_emb = info_dict["goal_emb"]
        goal_emb = goal_emb[..., -1:, :].unsqueeze(1).expand_as(pred_emb)
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))
        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor,
             steps_per_chunk: int = None, goal_emb: torch.Tensor = None):  # ← new kwargs
        """Cost of action candidates w.r.t. the goal.

        steps_per_chunk: rollout stride in bundled steps; None -> base case
            g=1 (see rollout). Package solvers call this with 2 positional
            args and always get the base case.
        goal_emb: optional latent goal override of shape (B, 1, D) — same
            layout as encode() output for a single-frame goal. When given,
            skips goal encoding entirely (hierarchical subgoal planning).
            Broadcast over candidates happens in criterion.
        """
        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        if goal_emb is None:                                                    # ←
            assert "goal" in info_dict, "goal not in info_dict"
            goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
            goal["pixels"] = goal["goal"]

            for k in info_dict:
                if k.startswith("goal_"):
                    goal[k[len("goal_") :]] = goal.pop(k)

            goal.pop("action")
            g = steps_per_chunk if steps_per_chunk is not None else 1
            goal = self.encode(goal, horizons=g)
            info_dict["goal_emb"] = goal["emb"]
        else:                                                                   # ←
            info_dict["goal_emb"] = goal_emb.to(device)                         # ←

        info_dict = self.rollout(info_dict, action_candidates,
                                steps_per_chunk=steps_per_chunk)               # ← was self.steps_per_chunk
        cost = self.criterion(info_dict)
        return cost

    def get_cost_z(self, info_dict: dict, z_chunks: torch.Tensor,
                   goal_emb: torch.Tensor = None, history_size: int = 3,
                   horizon=None):
        """get_cost twin for latent-space planning: cost of PRE-ENCODED chunk
        latents z_chunks (B, S, C, D) w.r.t. the goal (time-free only).

        Same goal handling as get_cost: goal_emb (B, 1, D) override skips goal
        encoding; otherwise encodes info_dict['goal'] once. Horizon-conditioned
        models require one shared horizon, inferred from z_chunks if omitted.
        """
        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        if goal_emb is None:
            assert "goal" in info_dict, "goal not in info_dict"
            goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
            goal["pixels"] = goal["goal"]

            for k in info_dict:
                if k.startswith("goal_"):
                    goal[k[len("goal_") :]] = goal.pop(k)

            goal.pop("action")
            horizon = self._resolve_z_horizon(z_chunks, horizon)
            goal = self.encode(goal, horizons=horizon)
            info_dict["goal_emb"] = goal["emb"]
        else:
            info_dict["goal_emb"] = goal_emb.to(device)

        info_dict = self.rollout_z(
            info_dict, z_chunks, history_size=history_size, horizon=horizon,
        )
        cost = self.criterion(info_dict)
        return cost