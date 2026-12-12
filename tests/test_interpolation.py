import pytest
import torch

from theta import EncodedModel, interpolate_latents


def make_encoded(
    latent_specs: list[list[float]],
    weight: list[list[float]],
    bias: list[float],
) -> EncodedModel:
    latents = [torch.tensor(spec, dtype=torch.float32) for spec in latent_specs]
    state_dict = {
        "layer.weight": torch.tensor(weight, dtype=torch.float32),
        "layer.bias": torch.tensor(bias, dtype=torch.float32),
    }
    return EncodedModel(latents=latents, state_dict=state_dict)


START = make_encoded(
    [[0.0, 1.0, 2.0], [3.0, 4.0]],
    [[1.0, 2.0], [3.0, 4.0]],
    [0.5, -0.5],
)
END = make_encoded(
    [[2.0, 4.0, 6.0], [9.0, 12.0]],
    [[10.0, 20.0], [30.0, 40.0]],
    [1.5, -2.5],
)


def test_endpoints_are_exact() -> None:
    at_start = interpolate_latents(START, END, 0.0)
    assert len(at_start.latents) == len(START.latents)
    for got, expected in zip(at_start.latents, START.latents, strict=True):
        assert torch.equal(got, expected)

    at_end = interpolate_latents(START, END, 1.0)
    assert len(at_end.latents) == len(END.latents)
    for got, expected in zip(at_end.latents, END.latents, strict=True):
        assert torch.equal(got, expected)


def test_midpoint() -> None:
    result = interpolate_latents(START, END, 0.5)
    for got, start_latent, end_latent in zip(
        result.latents, START.latents, END.latents, strict=True
    ):
        torch.testing.assert_close(got, (start_latent + end_latent) / 2)


@pytest.mark.parametrize("t1,t2", [(0.1, 0.4), (0.25, 0.75), (0.0, 0.6)])
def test_affine_in_t(t1: float, t2: float) -> None:
    first = interpolate_latents(START, END, t1)
    second = interpolate_latents(START, END, t2)
    for i, (start_latent, end_latent) in enumerate(
        zip(START.latents, END.latents, strict=True)
    ):
        expected = (t2 - t1) * (end_latent - start_latent)
        torch.testing.assert_close(second.latents[i] - first.latents[i], expected)


def test_state_dict_is_copied_from_start() -> None:
    result = interpolate_latents(START, END, 0.5)
    assert result.state_dict is not START.state_dict
    assert set(result.state_dict) == set(START.state_dict)
    for key, value in START.state_dict.items():
        assert torch.equal(result.state_dict[key], value)


@pytest.mark.parametrize("t", [-1.0, -0.1, 1.1, 2.0])
def test_t_out_of_range(t: float) -> None:
    with pytest.raises(ValueError, match="must be within"):
        interpolate_latents(START, END, t)


def test_t_not_real() -> None:
    with pytest.raises(TypeError, match="real number"):
        interpolate_latents(START, END, "0.5")


def test_state_dict_key_mismatch() -> None:
    other = EncodedModel(
        latents=list(END.latents),
        state_dict={"other.weight": torch.zeros(2, 2)},
    )
    with pytest.raises(ValueError, match="key mismatch"):
        interpolate_latents(START, other, 0.5)


def test_state_dict_shape_mismatch() -> None:
    other = EncodedModel(
        latents=list(END.latents),
        state_dict={
            "layer.weight": torch.zeros(3, 3),
            "layer.bias": torch.zeros(2),
        },
    )
    with pytest.raises(ValueError, match="shape mismatch.*layer.weight"):
        interpolate_latents(START, other, 0.5)


def test_latent_count_mismatch() -> None:
    other = EncodedModel(
        latents=[*END.latents, torch.zeros(3)],
        state_dict=dict(END.state_dict),
    )
    with pytest.raises(ValueError, match="Latent count mismatch"):
        interpolate_latents(START, other, 0.5)


def test_latent_shape_mismatch() -> None:
    other = EncodedModel(
        latents=[torch.zeros(4), torch.zeros(2)],
        state_dict=dict(END.state_dict),
    )
    with pytest.raises(ValueError, match="Latent shape mismatch"):
        interpolate_latents(START, other, 0.5)
