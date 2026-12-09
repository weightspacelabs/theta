import pytest
import torch

from theta.windowing import Window, _pad_positions, stitch_windows


def window(values, mask_value: bool) -> Window:
    tokens = torch.tensor(values, dtype=torch.float32)
    mask = torch.full_like(tokens, mask_value, dtype=torch.bool)
    pos = torch.zeros(tokens.shape[0], 2)
    return Window(tokens=tokens, mask=mask, pos=pos)


def test_stitch_windows_drops_fully_padded_rows() -> None:
    stitched = stitch_windows(
        [
            window([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], True),
            window([[2.0, 2.0, 2.0]], False),
        ]
    )
    assert stitched.tokens.shape == (2, 3)
    assert torch.equal(stitched.tokens, torch.ones(2, 3))


def test_stitch_windows_rejects_an_empty_list() -> None:
    with pytest.raises(ValueError, match="Cannot stitch an empty list"):
        stitch_windows([])


def test_pad_positions_advances_row_and_keeps_layer_and_col() -> None:
    pos = torch.tensor([[5.0, 7.0, 9.0], [6.0, 8.0, 10.0]])
    padded = _pad_positions(pos, 2, ("layer", "row", "col"))
    assert torch.equal(
        padded,
        torch.tensor([[6.0, 9.0, 0.0], [6.0, 10.0, 0.0]]),
    )
