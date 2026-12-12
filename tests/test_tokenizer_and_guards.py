import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from theta.model.gpt_transformer import Block, GPTTransformer, SelfAttention
from theta.tokenizer import ThetaTokenizer


def test_unslice_sorted_and_scrambled_match_reference() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(300, 12),
        nn.LayerNorm(12),
        nn.Linear(12, 512),
        nn.Linear(512, 2),
    )
    sd = model.state_dict()
    tokenizer = ThetaTokenizer()
    tokens, mask, _ = tokenizer.tokenize(sd)
    structure = torch.cat(
        [st for _, _, st in tokenizer._slice_layers(tokenizer._flatten(sd))],
        dim=0,
    )

    rebuilt_sorted = tokenizer._unslice(tokens, mask, structure)
    expected = [t.reshape(-1) for t in sd.values() if t.is_floating_point() and t.numel()]
    assert len(rebuilt_sorted) == len(expected)
    for got, ref in zip(rebuilt_sorted, expected, strict=True):
        torch.testing.assert_close(got, ref)

    perm = torch.randperm(tokens.shape[0])
    rebuilt_scrambled = tokenizer._unslice(tokens[perm], mask[perm], structure[perm])
    assert len(rebuilt_scrambled) == len(expected)
    for got, ref in zip(rebuilt_scrambled, expected, strict=True):
        torch.testing.assert_close(got, ref)


def test_unslice_empty_returns_empty_list() -> None:
    tokenizer = ThetaTokenizer()
    empty_tokens = torch.empty((0, tokenizer.tokensize), dtype=torch.float32)
    empty_mask = torch.empty((0, tokenizer.tokensize), dtype=torch.bool)
    empty_structure = torch.empty((0, 4), dtype=torch.int32)
    assert tokenizer._unslice(empty_tokens, empty_mask, empty_structure) == []


def test_transformer_runtime_guards_enforced_under_optimize_flag() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        SelfAttention(d_model=100, n_head=3)

    uncond_block = Block(d_model=16, n_head=2, condition_dim=None)
    with pytest.raises(ValueError, match="unconditioned Block"):
        uncond_block(torch.randn(1, 2, 16), condition=torch.randn(1, 1, 8))

    uncond_gpt = GPTTransformer(n_layer=0, n_head=2, d_model=16, condition_dim=None)
    with pytest.raises(ValueError, match="unconditioned GPTTransformer"):
        uncond_gpt(torch.randn(1, 2, 16), condition=torch.randn(1, 1, 8))

    src_dir = Path(__file__).resolve().parents[1] / "src"
    probe = (
        "import sys, types, torch\n"
        f"pkg = types.ModuleType('theta'); pkg.__path__ = [{str(src_dir / 'theta')!r}]; sys.modules['theta'] = pkg\n"
        "from theta.model.gpt_transformer import SelfAttention\n"
        "try:\n"
        "    SelfAttention(100, 3)\n"
        "except ValueError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_decode_rejects_empty_and_mismatched_latents() -> None:
    from theta import EncodedModel, ThetaConfig, ThetaModel, WeightSpacePipeline

    pipe = WeightSpacePipeline(
        model=ThetaModel(ThetaConfig(d_model=128, num_layers=2)).eval(),
        tokenizer_config={},
        window_config={"window_size": 8, "pad_windows": True},
        signal_dims={"description": 512, "lape": 512},
    )
    model = nn.Linear(3, 2)
    lape = {key: torch.randn(512) for key in model.state_dict()}

    with pytest.raises(ValueError, match="must not be empty"):
        pipe.decode(EncodedModel(latents=[], state_dict=model.state_dict()), lape=lape)

    encoded = pipe.encode(model, lape=lape)
    with pytest.raises(ValueError, match="Expected 1 latent windows"):
        pipe.decode(
            EncodedModel(latents=encoded.latents * 2, state_dict=encoded.state_dict),
            lape=lape,
        )
