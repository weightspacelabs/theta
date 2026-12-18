from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch

from .pipeline_weight_space import EncodedModel, WeightSpacePipeline
from .tokenizer import ThetaTokenizer


@dataclass(frozen=True)
class LayerStats:
    """Whole-layer energy and element count across all windows."""

    key: str
    numel: int
    energy: float


@dataclass(frozen=True)
class LayerWindowSegment:
    """Contiguous token slice of a single layer inside one window."""

    start: int
    end: int
    layer_index: int


def build_layer_window_map(
    state_dict: dict[str, torch.Tensor],
    tokenizer: ThetaTokenizer,
    window_size: int,
) -> tuple[list[LayerStats], dict[int, list[LayerWindowSegment]]]:
    """Map each floating-point state-dict tensor to its per-window token spans.

    Uses true whole-layer energy and element count so layers split across
    window boundaries are never normalized by a truncated tail segment.
    """
    layer_stats: list[LayerStats] = []
    segments_by_window: dict[int, list[LayerWindowSegment]] = {}
    token_cursor = 0

    for key, tensor in state_dict.items():
        if not tensor.is_floating_point() or tensor.numel() == 0:
            continue
        layer_tokens, layer_mask, _ = tokenizer.tokenize({key: tensor})
        n_tokens = int(layer_tokens.shape[0])
        layer_index = len(layer_stats)
        layer_stats.append(
            LayerStats(
                key=key,
                numel=int(layer_mask.sum().item()),
                energy=float(((layer_tokens.float() ** 2) * layer_mask).sum().item()),
            )
        )

        span_start = token_cursor
        span_end = token_cursor + n_tokens
        pos = span_start
        while pos < span_end:
            win_idx = pos // window_size
            local_start = pos % window_size
            local_end = min(window_size, local_start + (span_end - pos))
            segments_by_window.setdefault(win_idx, []).append(
                LayerWindowSegment(
                    start=local_start,
                    end=local_end,
                    layer_index=layer_index,
                )
            )
            pos += local_end - local_start
        token_cursor = span_end

    return layer_stats, segments_by_window


def scale_invariant_refinement_loss(
    decoded: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    window_indices: range | list[int],
    layer_stats: list[LayerStats],
    segments_by_window: dict[int, list[LayerWindowSegment]],
    *,
    dir_weight: float = 0.9,
    max_scale: float = 5.0,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Global sqrt-numel weighted Per-Token (256-dim) Scale-Invariant Projection Loss.

    Addresses two failure modes of window-level relative MSE during latent refinement:
    1. Small-layer gradient dilution: in mixed windows containing both large linear
       layers and small LayerNorm/Bias/Head tensors (up to 10^6x energy ratio),
       normalizing by window energy starves small layers. Weighting each layer by
       `sqrt(numel_l)` normalized by whole-layer `energy_l + eps` balances gradients
       without over-correcting tiny biases.
    2. Norm-shrinkage gradient waste: for each 256-dim token row `d` and target `t`,
       the non-negative optimal projection `s* = clamp(<d, t> / ||d||^2, 0, max_scale)`
       decouples angular direction from decoder variance attenuation. By the Envelope
       Theorem, detaching `s*` yields exact directional gradients strictly orthogonal
       to `d` whenever `0 < s* < max_scale`.
    """
    if not (0.0 <= dir_weight <= 1.0):
        raise ValueError(f"dir_weight must be in [0, 1], got {dir_weight}")

    loss = decoded.new_zeros(())
    mag_weight = 1.0 - dir_weight

    for batch_idx, win_idx in enumerate(window_indices):
        segments = segments_by_window.get(win_idx, ())
        win_loss = decoded.new_zeros(())
        weight_sum = 0.0
        for seg in segments:
            m_s = mask[batch_idx, seg.start : seg.end]
            t_s = tokens[batch_idx, seg.start : seg.end]
            d_s = decoded[batch_idx, seg.start : seg.end]
            stats = layer_stats[seg.layer_index]
            seg_frac = float(m_s.sum().item()) / max(float(stats.numel), 1.0)
            weight = math.sqrt(max(float(stats.numel), 1.0)) * seg_frac

            if dir_weight > 0.0:
                dm = d_s * m_s
                tm = t_s * m_s
                dot_dt = (dm * tm).sum(dim=-1, keepdim=True)
                norm_d2 = (dm * dm).sum(dim=-1, keepdim=True).clamp_min(1e-6)
                s_opt = (dot_dt / norm_d2).detach().clamp(0.0, max_scale)
                err_dir = (((s_opt * dm - tm) ** 2) * m_s).sum()
                if mag_weight > 0.0:
                    err_mag = (((dm - tm) ** 2) * m_s).sum()
                    err_sq = dir_weight * err_dir + mag_weight * err_mag
                else:
                    err_sq = err_dir
            else:
                err_sq = (((d_s - t_s) ** 2) * m_s).sum()

            win_loss = win_loss + weight * (err_sq / (stats.energy + eps))
            weight_sum += weight

        loss = loss + win_loss / max(weight_sum, 1e-12)

    return loss


def clamp_bn_running_var(
    state_dict: dict[str, torch.Tensor],
    *,
    min_var: float = 1e-5,
) -> dict[str, torch.Tensor]:
    """Clamp decoded BatchNorm `running_var` entries to prevent NaN logits (0 extra bytes)."""
    return {
        key: (
            tensor.float().clamp_min(min_var).to(tensor.dtype)
            if "running_var" in key and tensor.is_floating_point()
            else tensor
        )
        for key, tensor in state_dict.items()
    }


def calibrate_layer_rms(
    decoded_state_dict: dict[str, torch.Tensor],
    reference_state_dict: dict[str, torch.Tensor],
    *,
    include_biases_and_means: bool = False,
    min_scale: float = 0.1,
    max_scale: float = 10.0,
    min_var: float = 1e-5,
    eps: float = 1e-8,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Optional whole-layer FP16 RMS calibration (2 bytes per calibrated tensor).

    Restores whole-layer weight RMS (and BatchNorm `running_var` mean) attenuated by
    the autoencoder without altering intra-layer channel ratios. By default skips
    biases and `running_mean` (`~122-154 bytes` on ResNet-18 / ViT-S).

    Returns `(calibrated_state_dict, scales_fp16)` where `scales_fp16` maps each
    calibrated tensor key to a scalar `torch.float16` tensor.
    """
    calibrated: dict[str, torch.Tensor] = {}
    scales_fp16: dict[str, torch.Tensor] = {}

    for key, value in decoded_state_dict.items():
        if not value.is_floating_point() or value.numel() == 0:
            calibrated[key] = value
            continue
        if not include_biases_and_means and ("running_mean" in key or "bias" in key):
            calibrated[key] = value
            continue

        ref = reference_state_dict[key]
        if "running_var" in key:
            vc = value.float().clamp_min(min_var)
            raw_scale = (ref.float().mean() / vc.mean().clamp_min(eps)).clamp(
                min_scale, max_scale
            )
            scale_16 = raw_scale.to(dtype=torch.float16)
            calibrated[key] = (vc * scale_16.float()).to(value.dtype)
            scales_fp16[key] = scale_16
        else:
            vf = value.float()
            rf = ref.float()
            rms_dec = float(torch.sqrt((vf * vf).mean()).item())
            rms_ref = float(torch.sqrt((rf * rf).mean()).item())
            if rms_dec > eps and rms_ref > 0.0:
                sc = max(min(rms_ref / rms_dec, max_scale), min_scale)
            elif rms_ref == 0.0:
                sc = 0.0
            else:
                sc = 1.0
            scale_16 = torch.tensor(sc, dtype=torch.float16, device=value.device)
            calibrated[key] = (vf * scale_16.float()).to(value.dtype)
            scales_fp16[key] = scale_16

    return calibrated, scales_fp16


def refine_latents(
    pipeline: WeightSpacePipeline,
    encoded: EncodedModel,
    *,
    steps: int = 10,
    lr: float = 0.05,
    batch_size: int = 8,
    loss_mode: Literal["scale_invariant", "global_sqrt_mse", "window_mse"] = "scale_invariant",
    dir_weight: float = 0.9,
    max_scale: float = 5.0,
    eps: float = 1e-5,
    lape: dict[str, torch.Tensor] | None = None,
    description: torch.Tensor | None = None,
) -> EncodedModel:
    """Refine encoded latents with frozen Theta decoder using zero training data.

    Returns a new `EncodedModel` with refined latents (0 extra metadata bytes).
    """
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if steps == 0:
        return EncodedModel(
            latents=[latent.detach().cpu().clone() for latent in encoded.latents],
            state_dict=encoded.state_dict,
        )

    device = next(pipeline.model.parameters()).device
    windows = pipeline.prepare_state(encoded.state_dict, lape, description)
    win_size = int(pipeline.config["window_config"]["window_size"])
    layer_stats, segments_by_window = (
        build_layer_window_map(encoded.state_dict, pipeline.tokenizer, win_size)
        if loss_mode != "window_mse"
        else ([], {})
    )

    was_requires_grad = [p.requires_grad for p in pipeline.model.parameters()]
    pipeline.model.requires_grad_(False)
    refined_latents: list[torch.Tensor] = []

    try:
        for start in range(0, len(windows), batch_size):
            end = min(start + batch_size, len(windows))
            batch = windows[start:end]
            tokens = torch.stack([w.tokens for w in batch]).to(
                device=device, dtype=torch.float32
            )
            mask = torch.stack([w.mask for w in batch]).to(device=device)
            positions = torch.stack([w.pos for w in batch]).to(device=device)
            signals = {
                name: torch.stack([w.signals[name] for w in batch]).to(device=device)
                for name in batch[0].signals
            }

            z = (
                torch.stack([lat.float() for lat in encoded.latents[start:end]])
                .to(device=device)
                .detach()
                .requires_grad_(True)
            )
            optimizer = torch.optim.Adam([z], lr=lr)

            for _ in range(steps):
                decoded = pipeline.model.decode(
                    z, positions, signals=signals
                ).to(device=device, dtype=torch.float32)

                if loss_mode == "window_mse":
                    errors = ((decoded - tokens) ** 2 * mask).sum((1, 2)) / (
                        (tokens ** 2) * mask
                    ).sum((1, 2)).clamp_min(1e-12)
                    loss = errors.sum()
                elif loss_mode == "global_sqrt_mse":
                    loss = scale_invariant_refinement_loss(
                        decoded,
                        tokens,
                        mask,
                        range(start, end),
                        layer_stats,
                        segments_by_window,
                        dir_weight=0.0,
                        eps=eps,
                    )
                elif loss_mode == "scale_invariant":
                    loss = scale_invariant_refinement_loss(
                        decoded,
                        tokens,
                        mask,
                        range(start, end),
                        layer_stats,
                        segments_by_window,
                        dir_weight=dir_weight,
                        max_scale=max_scale,
                        eps=eps,
                    )
                else:
                    raise ValueError(f"Unknown loss_mode: {loss_mode!r}")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            refined_latents.extend(z.detach().cpu().unbind(0))
    finally:
        for param, req in zip(pipeline.model.parameters(), was_requires_grad, strict=True):
            param.requires_grad_(req)

    return EncodedModel(latents=refined_latents, state_dict=encoded.state_dict)
