"""Linear interpolation between the latents of two encoded models."""

from __future__ import annotations

import numbers

import torch

from .pipeline_weight_space import EncodedModel


def interpolate_latents(
    start: EncodedModel, end: EncodedModel, t: float
) -> EncodedModel:
    """Interpolate between the latents of two structurally compatible encodings.

    The returned ``EncodedModel`` carries latents equal to
    ``(1 - t) * start + t * end`` for each window and reuses ``start``'s
    state dict, so it can be passed directly to ``WeightSpacePipeline.decode``
    to reconstruct an in-between model of the same architecture.

    Args:
        start: Encoding of one model, as returned by ``WeightSpacePipeline.encode``.
        end: Encoding of another, architecturally identical model.
        t: Interpolation parameter; must be a real number in ``[0, 1]``.

    Returns:
        A new ``EncodedModel`` with interpolated latents and ``start``'s
        state dict.

    Raises:
        TypeError: If ``t`` is not a real number.
        ValueError: If ``t`` is outside ``[0, 1]`` or the two encodings are
            structurally incompatible.
    """
    if isinstance(t, bool) or not isinstance(t, numbers.Real):
        raise TypeError(f"t must be a real number, got {type(t).__name__}")
    t = float(t)
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"t must be within [0, 1], got {t}")

    _validate_compatibility(start, end)

    latents = [
        (1.0 - t) * start_latent + t * end_latent
        for start_latent, end_latent in zip(start.latents, end.latents, strict=True)
    ]
    return EncodedModel(latents=latents, state_dict=dict(start.state_dict))


def _validate_compatibility(start: EncodedModel, end: EncodedModel) -> None:
    """Reject encodings whose windows and latents cannot correspond."""
    start_keys = set(start.state_dict)
    end_keys = set(end.state_dict)
    if start_keys != end_keys:
        raise ValueError(
            "State-dict key mismatch between encodings: "
            f"only in start: {sorted(start_keys - end_keys)}, "
            f"only in end: {sorted(end_keys - start_keys)}"
        )
    for key in sorted(start_keys):
        start_shape = tuple(start.state_dict[key].shape)
        end_shape = tuple(end.state_dict[key].shape)
        if start_shape != end_shape:
            raise ValueError(
                f"State-dict tensor shape mismatch for {key!r}: "
                f"{start_shape} in start vs {end_shape} in end"
            )

    if len(start.latents) != len(end.latents):
        raise ValueError(
            "Latent count mismatch between encodings: "
            f"start has {len(start.latents)}, end has {len(end.latents)}"
        )
    for index, (start_latent, end_latent) in enumerate(
        zip(start.latents, end.latents)
    ):
        if start_latent.shape != end_latent.shape:
            raise ValueError(
                f"Latent shape mismatch for window {index}: "
                f"{tuple(start_latent.shape)} in start vs "
                f"{tuple(end_latent.shape)} in end"
            )
