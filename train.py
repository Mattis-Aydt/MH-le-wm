import math
import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from dataset import VariableHorizonDataset, variable_horizon_collate
from module import SIGReg
from utils import get_column_normalizer, get_img_preprocessor, SaveCkptCallback

import torch.nn.functional as F


def _validate_difficulty_config(cfg):
    """Fail early on invalid difficulty-reweighting settings."""
    difficulty = cfg.loss.get("difficulty_reweighting", {})
    if not difficulty.get("enabled", False):
        return

    shape = str(difficulty.get("shape", "cauchy")).lower()
    if shape not in {"cauchy", "gaussian"}:
        raise ValueError(f"Unknown difficulty-reweighting shape: {shape!r}")

    mix_weight = float(difficulty.get("mix_weight", 1.0))
    if not 0.0 <= mix_weight <= 1.0:
        raise ValueError("difficulty_reweighting.mix_weight must be in [0, 1]")
    if float(difficulty.get("tau", 1.0)) <= 0:
        raise ValueError("difficulty_reweighting.tau must be positive")
    if not 0.0 <= float(difficulty.get("ema_momentum", 0.99)) < 1.0:
        raise ValueError("difficulty_reweighting.ema_momentum must be in [0, 1)")
    if float(difficulty.get("eps", 1e-8)) <= 0:
        raise ValueError("difficulty_reweighting.eps must be positive")


def _validate_sigreg_adaptive_config(cfg):
    """Fail early on invalid SIGReg objective and adaptive-weight settings."""
    sigreg = cfg.loss.sigreg
    mode = str(sigreg.get("mode", "pooled")).lower()
    if mode not in {"pooled", "per_horizon_sum"}:
        raise ValueError(
            "loss.sigreg.mode must be 'pooled' or 'per_horizon_sum', "
            f"got {mode!r}"
        )
    adaptive = sigreg.get("adaptive", {})
    if not adaptive.get("enabled", False):
        return

    target_end = adaptive.get("target_end")
    if target_end is None or not math.isfinite(float(target_end)) or float(target_end) <= 0:
        raise ValueError(
            "loss.sigreg.adaptive.target_end must be a finite, positive raw "
            "SIGReg loss when adaptive control is enabled"
        )
    initial_weight = float(sigreg.weight)
    if not math.isfinite(initial_weight) or initial_weight <= 0:
        raise ValueError("loss.sigreg.weight must be finite and positive for adaptive control")

    ramp_epochs = float(adaptive.get("ramp_epochs", 10))
    if (
        not math.isfinite(ramp_epochs)
        or ramp_epochs != int(ramp_epochs)
        or ramp_epochs < 1
    ):
        raise ValueError("loss.sigreg.adaptive.ramp_epochs must be a positive integer")
    gain = float(adaptive.get("gain", 0.5))
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("loss.sigreg.adaptive.gain must be finite and positive")

    min_weight = float(adaptive.get("min_weight", 1e-6))
    max_weight = float(adaptive.get("max_weight", 10.0))
    if (
        not math.isfinite(min_weight)
        or not math.isfinite(max_weight)
        or not 0 < min_weight <= max_weight
    ):
        raise ValueError(
            "loss.sigreg.adaptive weights must be finite and satisfy "
            "0 < min_weight <= max_weight"
        )
    eps = float(adaptive.get("eps", 1e-8))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("loss.sigreg.adaptive.eps must be finite and positive")


def _sigreg_control_step(
    weight,
    mean_loss,
    target_start,
    target_end,
    epoch,
    ramp_epochs,
    gain,
    min_weight,
    max_weight,
    eps,
):
    """One epoch-level multiplicative SIGReg-weight update, in log space."""
    values = (weight, mean_loss, target_end, gain, min_weight, max_weight, eps)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Non-finite value passed to the adaptive SIGReg controller")
    if target_start is not None and not math.isfinite(float(target_start)):
        raise ValueError("Non-finite adaptive SIGReg starting target")

    measured = max(float(mean_loss), float(eps))
    if target_start is None:
        # Epoch zero establishes its own target, so its weight update is zero.
        target_start = measured
    target_start = max(float(target_start), float(eps))

    if ramp_epochs == 1:
        progress = 1.0
    else:
        # Ten ramp epochs means ten target points: epochs 0 through 9.
        progress = min(max(float(epoch) / (ramp_epochs - 1), 0.0), 1.0)
    target = math.exp(
        (1.0 - progress) * math.log(target_start)
        + progress * math.log(float(target_end))
    )
    log_error = math.log(measured) - math.log(target)

    # lambda_next = clip(lambda * (measured / target) ** gain).
    # Clamp in log space to avoid overflow on a bad loss spike.
    log_weight = math.log(float(weight)) + float(gain) * log_error
    log_weight = min(max(log_weight, math.log(min_weight)), math.log(max_weight))
    return math.exp(log_weight), target, target_start, log_error


class _SigRegAdaptiveWeightCallback(pl.Callback):
    """Update the persistent SIGReg coefficient once per training epoch."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg.loss.sigreg.adaptive

    def on_train_epoch_start(self, trainer, pl_module):
        pl_module.sigreg_epoch_loss_sum.zero_()
        pl_module.sigreg_epoch_loss_count.zero_()

    def on_train_epoch_end(self, trainer, pl_module):
        count = float(pl_module.sigreg_epoch_loss_count.item())
        if count <= 0:
            raise RuntimeError("Adaptive SIGReg received no training batches")

        mean_loss = float(
            (pl_module.sigreg_epoch_loss_sum / pl_module.sigreg_epoch_loss_count).item()
        )
        target_start = (
            float(pl_module.sigreg_target_start.item())
            if bool(pl_module.sigreg_target_initialized.item())
            else None
        )
        old_weight = float(pl_module.sigreg_adaptive_weight.item())
        new_weight, target, target_start, log_error = _sigreg_control_step(
            weight=old_weight,
            mean_loss=mean_loss,
            target_start=target_start,
            target_end=float(self.cfg.target_end),
            epoch=trainer.current_epoch,
            ramp_epochs=int(self.cfg.ramp_epochs),
            gain=float(self.cfg.gain),
            min_weight=float(self.cfg.min_weight),
            max_weight=float(self.cfg.max_weight),
            eps=float(self.cfg.eps),
        )

        pl_module.sigreg_target_start.fill_(target_start)
        pl_module.sigreg_target_initialized.fill_(True)
        pl_module.sigreg_adaptive_weight.fill_(new_weight)
        pl_module.log_dict(
            {
                "fit/sigreg_control/epoch_mean_loss": mean_loss,
                "fit/sigreg_control/target_loss": target,
                "fit/sigreg_control/log_error": log_error,
                "fit/sigreg_control/weight_current": old_weight,
                "fit/sigreg_control/weight_next": new_weight,
            },
            on_step=True,
            sync_dist=True,
        )


def _difficulty_bell(log_losses, reference_log_loss, shape, tau):
    """Detached bell weights around a global reference in log-loss space."""
    x = (log_losses - reference_log_loss) / tau
    if shape == "cauchy":
        return 1.0 / (1.0 + x.square())
    if shape == "gaussian":
        return torch.exp(-0.5 * x.square())
    raise ValueError(f"Unknown difficulty-reweighting shape: {shape!r}")


def _window_horizon_classes(batch):
    """One true discrete gap per homogeneous training window."""
    if "action_lengths" in batch:
        gaps = batch["action_lengths"]
    elif "time_ids" in batch:
        time_ids = batch["time_ids"]
        gaps = time_ids[:, 1:] - time_ids[:, :-1]
    else:
        raise ValueError(
            "Horizon-conditioned training needs action_lengths or time_ids"
        )
    if gaps.ndim != 2 or gaps.size(1) == 0:
        raise ValueError(f"Cannot derive window horizons from shape {tuple(gaps.shape)}")
    if not torch.all(gaps == gaps[:, :1]):
        raise ValueError(
            "The first horizon-conditioned projector implementation requires "
            "homogeneous gaps within each training window"
        )
    return gaps[:, 0].to(dtype=torch.long)


def _per_gap_sigreg(module, emb, time_ids, require_any=False):
    """Differentiable SIGReg for each homogeneous horizon group in the batch."""
    gaps = time_ids[:, 1:] - time_ids[:, :-1]
    losses = {}
    for gap in torch.unique(gaps).tolist():
        gap_mask = (gaps == gap).all(dim=1)
        if not gap_mask.any():
            continue  # mixed-gap windows have no single window class
        losses[gap] = module.sigreg(emb[gap_mask].transpose(0, 1))
    if require_any and not losses:
        raise ValueError("Per-horizon SIGReg received no homogeneous windows")
    return losses


def _log_per_gap_sigreg_values(module, losses, stage):
    for gap, gap_loss in losses.items():
        module.log(
            f"{stage}/sigreg_loss_by_gap/gap{gap}",
            gap_loss.detach(),
            on_step=True,
            sync_dist=True,
        )


def _sigreg_rng_devices(emb):
    if not emb.is_cuda:
        return []
    device_index = emb.device.index
    return [device_index if device_index is not None else torch.cuda.current_device()]


def _log_per_gap_sigreg(module, emb, time_ids, stage):
    """Log homogeneous-window SIGReg per gap without changing training RNG."""
    # Diagnostic evaluations must not alter subsequent dropout/projection draws.
    with torch.random.fork_rng(devices=_sigreg_rng_devices(emb)):
        with torch.no_grad():
            losses = _per_gap_sigreg(module, emb, time_ids)
            _log_per_gap_sigreg_values(module, losses, stage)


def _sigreg_losses(module, emb, time_ids, stage, mode):
    """Return pooled and optional per-horizon-summed SIGReg objectives."""
    if mode == "pooled":
        pooled = module.sigreg(emb.transpose(0, 1))
        if time_ids is not None:
            _log_per_gap_sigreg(module, emb, time_ids, stage)
        return pooled, None

    if mode != "per_horizon_sum":
        raise ValueError(f"Unknown SIGReg mode: {mode!r}")
    if time_ids is None:
        raise ValueError("Per-horizon-summed SIGReg requires time_ids")

    # The summed objective is differentiable; the pooled metric remains a
    # diagnostic and its extra random projections cannot affect training RNG.
    per_gap = _per_gap_sigreg(module, emb, time_ids, require_any=True)
    _log_per_gap_sigreg_values(module, per_gap, stage)
    summed = torch.stack(tuple(per_gap.values())).sum()
    with torch.random.fork_rng(devices=_sigreg_rng_devices(emb)):
        with torch.no_grad():
            pooled = module.sigreg(emb.transpose(0, 1))
    return pooled, summed


def _log_observation_cosine_by_gap(module, emb, time_ids, stage):
    """Within-horizon visual diversity; values near one indicate collapse."""
    gaps = time_ids[:, 1:] - time_ids[:, :-1]
    with torch.no_grad():
        for gap in torch.unique(gaps).tolist():
            gap_mask = (gaps == gap).all(dim=1)
            if not gap_mask.any():
                continue
            z = emb[gap_mask]
            if z.size(0) < 2:
                continue
            z = F.normalize(z, dim=-1)
            # Compare different windows at the same relative temporal position.
            similarity = torch.einsum("itd,jtd->tij", z, z)
            pair_mask = torch.triu(
                torch.ones(z.size(0), z.size(0), dtype=torch.bool, device=z.device),
                diagonal=1,
            )
            module.log(
                f"{stage}/obs_emb_cos_sim_by_gap/gap{gap}",
                similarity[:, pair_mask].mean().detach(),
                on_step=True,
                sync_dist=True,
            )


def _log_paired_horizon_cosine(module, batch, cfg, stage):
    """Encode identical validation observations under every trained horizon."""
    if stage in {"fit", "train"} or not getattr(module.model, "horizon_conditioned", False):
        return
    gaps = [int(g) for g in cfg.data.get("fixed_gaps", [])]
    if len(gaps) < 2:
        return

    # Limit extra encoder work. These diagnostics use observations only, never
    # actions, gradients, or the training RNG path.
    info = {
        key: value[:16]
        for key, value in batch.items()
        if key in {"pixels", "proprio", "state"}
    }
    with torch.random.fork_rng(devices=_sigreg_rng_devices(batch["pixels"])):
        with torch.no_grad():
            embeddings = {
                gap: module.model.encode(info, horizons=gap)["emb"]
                for gap in gaps
            }
            for index, left in enumerate(gaps):
                for right in gaps[index + 1:]:
                    left_z = F.normalize(embeddings[left], dim=-1)
                    right_z = F.normalize(embeddings[right], dim=-1)
                    cosine = (left_z * right_z).sum(dim=-1).mean()
                    module.log(
                        f"{stage}/obs_horizon_cos_sim/gap{left}_gap{right}",
                        cosine.detach(),
                        on_step=True,
                        sync_dist=True,
                    )


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    sigreg_mode = str(cfg.loss.sigreg.get("mode", "pooled")).lower()
    sigreg_adaptive = cfg.loss.sigreg.get("adaptive", {})
    sigreg_adaptive_enabled = bool(sigreg_adaptive.get("enabled", False))
    lambd = (
        self.sigreg_adaptive_weight
        if sigreg_adaptive_enabled
        else float(cfg.loss.sigreg.weight)
    )

    horizons = (
        _window_horizon_classes(batch)
        if getattr(self.model, "horizon_conditioned", False)
        else None
    )
    output = self.model.encode(batch, horizons=horizons)

    emb = output["emb"]  # (B, T, D)
    act_emb = output["act_emb"]  # (B, T-1, D)

    # === Collapse detection: pairwise cosine similarity of chunk latents ===
    # Healthy: ~0.0-0.3 (diverse). Collapse: → 1.0 (all identical).
    if act_emb is not None and act_emb.numel() > 0:
        B, T, D = act_emb.shape
        if B * T > 1:
            flat = F.normalize(act_emb.reshape(-1, D), dim=-1)
            sim = flat @ flat.t()
            mask = torch.triu(torch.ones_like(sim), diagonal=1).bool()
            if mask.any():
                self.log(f"{stage}/act_emb_cos_sim", sim[mask].mean().detach(), on_step=True, sync_dist=True)

    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]

    tgt_emb = emb[:, n_preds:]

    # time_ids shape: (B, T) where T = num_steps
    # predictor needs T+1 times for T positions, so slice ctx_len+1
    time_ids = batch.get("time_ids")
    time_free = getattr(self.model, "time_free", False)
    if time_ids is not None and not time_free:
        pred_time_ids = time_ids[:, : ctx_len + 1]
        pred_time_ids = pred_time_ids - pred_time_ids[:, :1]  # window-relative: first context = 0
    else:
        pred_time_ids = None

    if time_ids is not None:
        _log_observation_cosine_by_gap(self, emb, time_ids, stage)
    _log_paired_horizon_cosine(self, batch, cfg, stage)

    pred_emb = self.model.predict(ctx_emb, ctx_act, time_ids=pred_time_ids)

    # Optional readout: action-chunk latent -> number of bundled action blocks.
    duration_cfg = cfg.loss.get("duration", {})
    duration_weight = float(duration_cfg.get("weight", 0.0))
    duration_logits = output.get("act_duration_logits")
    if duration_weight > 0:
        if duration_logits is None:
            raise RuntimeError(
                "loss.duration.weight > 0 requires the action chunk encoder's "
                "duration head to be enabled"
            )
        duration_labels = batch["action_lengths"].to(
            device=duration_logits.device
        ).clamp(min=0, max=duration_logits.size(-1) - 1)
        output["duration_loss"] = F.cross_entropy(
            duration_logits.reshape(-1, duration_logits.size(-1)).float(),
            duration_labels.reshape(-1),
        )
        duration_acc = (
            duration_logits.argmax(dim=-1) == duration_labels
        ).float()
        self.log(
            f"{stage}/duration_acc", duration_acc.mean().detach(),
            on_step=True, sync_dist=True,
        )
        for length in torch.unique(duration_labels).tolist():
            length_mask = duration_labels == length
            self.log(
                f"{stage}/duration_acc_by_length/len{length}",
                duration_acc[length_mask].mean().detach(),
                on_step=True,
                sync_dist=True,
            )

    # Keep the original per-sample reduction for the actual/baseline loss.
    # Per-prediction losses drive difficulty weighting and mixed-gap diagnostics.
    squared_error = (pred_emb - tgt_emb).pow(2)
    per_sample = squared_error.mean(dim=(1, 2))
    per_prediction = squared_error.mean(dim=-1)  # (B, N)
    output["pred_loss"] = per_sample.mean()
    applied_pred_loss = output["pred_loss"]
    bell_weights = None
    effective_weights = None

    difficulty = cfg.loss.get("difficulty_reweighting", {})
    # stable_pretraining uses stage="fit" for training (not "train").
    # Accept both names; validation/test must never update the EMA or reweight.
    difficulty_active = stage in {"fit", "train"} and difficulty.get("enabled", False)
    if difficulty_active:
        shape = str(difficulty.get("shape", "cauchy")).lower()
        mix_weight = float(difficulty.get("mix_weight", 1.0))
        tau = float(difficulty.get("tau", 1.0))
        ema_momentum = float(difficulty.get("ema_momentum", 0.99))
        normalize = bool(difficulty.get("normalize", True))
        eps = float(difficulty.get("eps", 1e-8))

        detached_loss = per_prediction.detach().float()
        log_losses = torch.log(detached_loss + eps)
        batch_log_mean = log_losses.mean()

        # The first training batch initializes the reference and is weighted
        # immediately. Later batches use the previous EMA, then update it.
        with torch.no_grad():
            if not bool(self.difficulty_ema_initialized.item()):
                self.difficulty_log_loss_ema.copy_(batch_log_mean)
                self.difficulty_ema_initialized.fill_(True)
            reference_log_loss = self.difficulty_log_loss_ema.clone()

        bell_weights = _difficulty_bell(
            log_losses, reference_log_loss, shape=shape, tau=tau,
        ).detach()
        if normalize:
            bell_weights = bell_weights / bell_weights.mean().clamp_min(eps)

        # Detached weights: optimization cannot game the difficulty statistic.
        weighted_pred_loss = (bell_weights * per_prediction).mean()
        effective_weights = (1.0 - mix_weight) + mix_weight * bell_weights
        applied_pred_loss = (
            (1.0 - mix_weight) * output["pred_loss"]
            + mix_weight * weighted_pred_loss
        )

        with torch.no_grad():
            self.difficulty_log_loss_ema.mul_(ema_momentum).add_(
                batch_log_mean, alpha=1.0 - ema_momentum,
            )

        output["pred_loss_actual"] = output["pred_loss"]
        output["pred_loss_weighted"] = weighted_pred_loss
        output["pred_loss_applied"] = applied_pred_loss
        self.log(
            f"{stage}/difficulty/log_loss_ema",
            self.difficulty_log_loss_ema.detach(), on_step=True, sync_dist=True,
        )
        self.log(
            f"{stage}/difficulty/reference_loss",
            reference_log_loss.exp().detach(), on_step=True, sync_dist=True,
        )
        for name, values in (
            ("bell", bell_weights),
            ("applied", effective_weights),
        ):
            self.log(
                f"{stage}/difficulty/weight_{name}_mean",
                values.mean().detach(), on_step=True, sync_dist=True,
            )
            self.log(
                f"{stage}/difficulty/weight_{name}_min",
                values.min().detach(), on_step=True, sync_dist=True,
            )
            self.log(
                f"{stage}/difficulty/weight_{name}_max",
                values.max().detach(), on_step=True, sync_dist=True,
            )

    # === horizon-split logging (LOGGING ONLY — not used for training) ===
    if time_ids is not None:
        gaps = time_ids[:, 1:] - time_ids[:, :-1]  # (B, N) absolute gaps
        short = (gaps == 1).all(dim=1)
        if short.any():
            self.log(f"{stage}/pred_loss_by_gap/gap1", per_sample[short].mean().detach(), on_step=True)
        if (~short).any():
            self.log(f"{stage}/pred_loss_by_gap/multistep", per_sample[~short].mean().detach(), on_step=True)
        for gap in torch.unique(gaps).tolist():
            gap_mask = (gaps == gap).all(dim=1)
            if gap_mask.any():
                self.log(
                    f"{stage}/pred_loss_by_gap/gap{gap}",
                    per_sample[gap_mask].mean().detach(),
                    on_step=True,
                )

            # Per-prediction metrics include every window, including mixed gaps.
            prediction_mask = gaps == gap
            if prediction_mask.any():
                self.log(
                    f"{stage}/pred_loss_actual_by_gap/gap{gap}",
                    per_prediction[prediction_mask].mean().detach(),
                    on_step=True, sync_dist=True,
                )
                if bell_weights is not None:
                    self.log(
                        f"{stage}/pred_loss_weighted_by_gap/gap{gap}",
                        (bell_weights * per_prediction)[prediction_mask].mean().detach(),
                        on_step=True, sync_dist=True,
                    )
                    self.log(
                        f"{stage}/pred_loss_applied_by_gap/gap{gap}",
                        (effective_weights * per_prediction)[prediction_mask].mean().detach(),
                        on_step=True, sync_dist=True,
                    )
                    self.log(
                        f"{stage}/difficulty/weight_by_gap/gap{gap}",
                        effective_weights[prediction_mask].mean().detach(),
                        on_step=True, sync_dist=True,
                    )

    pooled_sigreg, summed_sigreg = _sigreg_losses(
        self, emb, time_ids, stage, sigreg_mode,
    )
    output["sigreg_loss"] = pooled_sigreg
    if summed_sigreg is not None:
        output["sigreg_loss_per_horizon_summed"] = summed_sigreg
    applied_sigreg_loss = (
        summed_sigreg if summed_sigreg is not None else pooled_sigreg
    )
    if sigreg_adaptive_enabled:
        self.log(
            f"{stage}/sigreg_weight", lambd.detach(), on_step=True, sync_dist=True,
        )
        if stage in {"fit", "train"}:
            # Accumulate only raw training SIGReg; validation never affects control.
            with torch.no_grad():
                self.sigreg_epoch_loss_sum.add_(output["sigreg_loss"].detach().float())
                self.sigreg_epoch_loss_count.add_(1)

    output["loss"] = applied_pred_loss + lambd * applied_sigreg_loss
    if "duration_loss" in output:
        output["loss"] = output["loss"] + duration_weight * output["duration_loss"]

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    return output



@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################


    print("=" * 60)
    print("FULL CONFIG:")
    print("=" * 60)
    print(OmegaConf.to_yaml(cfg, resolve=True))
    print("=" * 60, flush=True)
    _validate_difficulty_config(cfg)
    _validate_sigreg_adaptive_config(cfg)

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)

    from stable_worldmodel.data.utils import get_cache_dir, _resolve_dataset
    datasets_dir = get_cache_dir(cache_dir, sub_folder='datasets')
    lance_path = os.path.abspath(_resolve_dataset(dataset_name, datasets_dir))

    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]

    # Create dataset (transform=None for now, set after normalizers)
    dataset = VariableHorizonDataset(
        lance_path=lance_path,
        num_steps=cfg.data.dataset.num_steps,
        fixed_gaps=cfg.data.get("fixed_gaps", [1]),
        buffer_size=cfg.data.get("buffer_size", 2000),
        frameskip=cfg.data.dataset.frameskip,
        # transform=transform,   # only on the train/val instances, not the stats one
    )

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)
        cfg.model.action_encoder.input_dim = dataset.get_dim("action")

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform
    dataset._col_cache.clear()

    # Split by episode indices instead of random_split
    total_episodes = dataset.num_episodes
    n_train = int(total_episodes * cfg.train_split)

    train_dataset = VariableHorizonDataset(
        lance_path=lance_path,
        num_steps=cfg.data.dataset.num_steps,
        fixed_gaps=cfg.data.get("fixed_gaps", [1]),
        buffer_size=cfg.data.get("buffer_size", 2000),
        frameskip=cfg.data.dataset.frameskip,
        transform=transform
    )
    train_dataset.episode_order = list(range(n_train))

    val_dataset = VariableHorizonDataset(
        lance_path=lance_path,
        num_steps=cfg.data.dataset.num_steps,
        fixed_gaps=cfg.data.get("fixed_gaps", [1]),
        buffer_size=cfg.data.get("buffer_size", 2000),
        frameskip=cfg.data.dataset.frameskip,
        transform=transform,
    )
    val_dataset.episode_order = list(range(n_train, total_episodes))

    train = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.loader.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=variable_horizon_collate,
        persistent_workers=False,
        prefetch_factor=cfg.loader.get("prefetch_factor", 3) if cfg.num_workers > 0 else None,
        pin_memory=cfg.loader.get("pin_memory", True),
        multiprocessing_context="spawn" if cfg.num_workers > 0 else None,
    )
    val = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg.loader.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=variable_horizon_collate,
        persistent_workers=False,
        prefetch_factor=cfg.loader.get("prefetch_factor", 3) if cfg.num_workers > 0 else None,
        pin_memory=cfg.loader.get("pin_memory", True),
        multiprocessing_context="spawn" if cfg.num_workers > 0 else None,
    )

    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )
    if cfg.loss.get("difficulty_reweighting", {}).get("enabled", False):
        # Persistent buffers make the global difficulty reference resume-safe.
        world_model.register_buffer(
            "difficulty_log_loss_ema", torch.zeros((), dtype=torch.float32),
        )
        world_model.register_buffer(
            "difficulty_ema_initialized", torch.tensor(False, dtype=torch.bool),
        )
    if cfg.loss.sigreg.get("adaptive", {}).get("enabled", False):
        # All controller state is checkpointed for exact resume behavior.
        world_model.register_buffer(
            "sigreg_adaptive_weight",
            torch.tensor(float(cfg.loss.sigreg.weight), dtype=torch.float32),
        )
        world_model.register_buffer(
            "sigreg_target_start", torch.zeros((), dtype=torch.float32),
        )
        world_model.register_buffer(
            "sigreg_target_initialized", torch.tensor(False, dtype=torch.bool),
        )
        world_model.register_buffer(
            "sigreg_epoch_loss_sum", torch.zeros((), dtype=torch.float32),
        )
        world_model.register_buffer(
            "sigreg_epoch_loss_count", torch.zeros((), dtype=torch.float32),
        )

    ##########################
    ##       training       ##
    ##########################

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_id)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = SaveCkptCallback(
        run_name=cfg.output_model_name, cfg=cfg.model, epoch_interval=1,
    )
    callbacks = [object_dump_callback]
    if cfg.loss.sigreg.get("adaptive", {}).get("enabled", False):
        callbacks.append(_SigRegAdaptiveWeightCallback(cfg))

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )

    manager()
    return

if __name__ == "__main__":
    run()