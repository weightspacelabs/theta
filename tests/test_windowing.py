import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from theta import ThetaConfig, ThetaModel, WeightSpacePipeline
from theta.lape import LAPEStore, layer_string
from theta.tokenizer import ThetaTokenizer
from theta.windowing import make_windows


def config() -> ThetaConfig:
    return ThetaConfig(d_model=128, num_layers=2)


def pipeline(window_size: int = 8) -> WeightSpacePipeline:
    return WeightSpacePipeline(
        model=ThetaModel(config()).eval(),
        tokenizer_config={},
        window_config={"window_size": window_size, "pad_windows": True},
        signal_dims={"description": 512, "lape": 512},
        use_amp=False,
    )


def conv_model() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 4, 3),
        nn.BatchNorm2d(4),
        nn.Flatten(),
        nn.Linear(4 * 6 * 6, 2),
    ).eval()


def lape_for(model: nn.Module) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        key: torch.randn(512)
        for key, value in model.state_dict().items()
        if value.is_floating_point() and value.numel()
    }


def test_make_windows_pads_on_the_tokenizer_device() -> None:
    class MetaTokenizer(ThetaTokenizer):
        device = torch.device("meta")

    tokenizer = MetaTokenizer()
    windows = make_windows({"weight": torch.randn(3, 300)}, tokenizer, window_size=8)
    assert windows[-1].tokens.shape[0] == 8
    assert windows[-1].tokens.device.type == "meta"
    assert windows[-1].mask.device.type == "meta"
    assert windows[-1].pos.device.type == "meta"


def test_tokenizer_roundtrip_packed_layers() -> None:
    # Tensors at most PACK_MAX_ROW_WIDTH columns wide share tokens (packed).
    tokenizer = ThetaTokenizer()
    reference = {
        "wide_row": torch.randn(5, 2),
        "column": torch.randn(1, 2),
        "vector": torch.randn(2),
        "scalar": torch.randn(()),
    }
    tokens, mask, positions = tokenizer.tokenize(reference)
    rebuilt = tokenizer.detokenize(tokens, mask, positions, reference)
    assert rebuilt.keys() == reference.keys()
    for key, value in reference.items():
        torch.testing.assert_close(rebuilt[key], value)


def test_encode_decode_multiple_windows_preserves_buffers() -> None:
    pipe = pipeline(window_size=8)
    model = conv_model()
    lape = lape_for(model)

    encoded = pipe.encode(model, lape)
    assert len(encoded.latents) > 1
    result = pipe.decode(encoded, lape)

    reference = model.state_dict()
    assert result.state_dict.keys() == reference.keys()
    for key, value in reference.items():
        assert result.state_dict[key].shape == value.shape
        if not value.is_floating_point():
            # Integer buffers such as num_batches_tracked survive untouched.
            assert torch.equal(result.state_dict[key], value)


def test_pipeline_store_roundtrip_resolves_lape(tmp_path, monkeypatch) -> None:
    model = conv_model()
    strings = [
        layer_string(key, tuple(value.shape))
        for key, value in model.state_dict().items()
        if value.is_floating_point() and value.numel()
    ]
    store_directory = tmp_path / "store"
    store_directory.mkdir()
    (store_directory / "lape_index.json").write_text(json.dumps(strings))
    torch.manual_seed(0)
    save_file(
        {"embeddings": torch.randn(len(strings), 512).half()},
        store_directory / "lape.safetensors",
    )
    source = WeightSpacePipeline(
        model=ThetaModel(config()).eval(),
        tokenizer_config={},
        # from_pretrained applies the released pipeline configuration, so the
        # source pipeline must match it for a like-for-like roundtrip.
        window_config={"window_size": 2048, "pad_windows": True},
        signal_dims={"description": 512, "lape": 512},
        use_amp=False,
        lape_store=LAPEStore(store_directory),
    )
    source.save_pretrained(tmp_path / "saved")

    def unexpected_download(*args, **kwargs):
        raise AssertionError("local loading must not download files")

    monkeypatch.setattr(
        "theta.pipeline_weight_space.hf_hub_download", unexpected_download
    )
    loaded = WeightSpacePipeline.from_pretrained(tmp_path / "saved")

    # No explicit LAPE: the saved store resolves every layer.
    encoded = loaded.encode(model)
    result = loaded.decode(encoded)
    assert result.state_dict.keys() == model.state_dict().keys()
    expected = source.decode(source.encode(model), None).state_dict
    for key, value in result.state_dict.items():
        if value.is_floating_point():
            torch.testing.assert_close(value, expected[key])


def test_encode_reports_the_missing_lape_key() -> None:
    pipe = pipeline()
    model = conv_model()
    lape = lape_for(model)
    dropped = lape.pop("3.bias")
    with pytest.raises(ValueError, match=r"Missing LAPE embedding.*3\.bias"):
        pipe.encode(model, lape)


def test_prepare_state_rejects_an_invalid_description() -> None:
    pipe = pipeline()
    model = conv_model()
    with pytest.raises(ValueError, match="Invalid description signal.*1D tensor"):
        pipe.prepare_state(
            model.state_dict(), lape_for(model), torch.randn(2, 512)
        )
