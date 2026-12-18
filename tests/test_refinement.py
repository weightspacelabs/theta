import torch
from torch import nn

from theta import (
    ThetaConfig,
    ThetaModel,
    WeightSpacePipeline,
    calibrate_layer_rms,
    clamp_bn_running_var,
    refine_latents,
)
from theta.refinement import (
    build_layer_window_map,
    scale_invariant_refinement_loss,
)


def _tiny_pipeline(window_size: int = 8) -> WeightSpacePipeline:
    return WeightSpacePipeline(
        model=ThetaModel(ThetaConfig(d_model=128, num_layers=2)).eval(),
        tokenizer_config={
            "tokenizer_class": "mixed",
            "tokensize": 256,
            "device": "cpu",
            "mode": "full_model",
            "padding": "zero",
            "concat_weight_bias": False,
            "weight_bias_names_only": False,
            "dtype": "float32",
            "positions": "row-col",
        },
        window_config={"window_size": window_size, "pad_windows": True},
        signal_dims={"description": 512, "lape": 512},
        use_amp=False,
    )


def _model_and_lape(seed: int) -> tuple[nn.Module, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4), nn.Linear(4, 2))
    lape = {
        key: torch.randn(512)
        for key, value in model.state_dict().items()
        if value.is_floating_point()
    }
    return model, lape


def test_scale_invariant_loss_envelope_gradient_is_orthogonal_to_decoded() -> None:
    """When dir_weight=1.0 and 0 < s* < max_scale, dL/d(decoded) is orthogonal to decoded."""
    torch.manual_seed(0)
    sd = {"w": torch.randn(4, 128)}
    pipe = _tiny_pipeline(window_size=8)
    win_size = int(pipe.config["window_config"]["window_size"])
    layer_stats, segs = build_layer_window_map(sd, pipe.tokenizer, win_size)
    tokens, mask, _ = pipe.tokenizer.tokenize(sd)

    pad = win_size - tokens.shape[0]
    tok_w = torch.cat([tokens.float(), torch.zeros(pad, tokens.shape[1])], dim=0).unsqueeze(0)
    mask_w = torch.cat([mask, torch.zeros(pad, mask.shape[1], dtype=torch.bool)], dim=0).unsqueeze(0)
    dec_w = (0.6 * tok_w + 0.05 * torch.randn_like(tok_w)).detach().requires_grad_(True)

    loss = scale_invariant_refinement_loss(
        dec_w, tok_w, mask_w, range(0, 1), layer_stats, segs, dir_weight=1.0, max_scale=5.0
    )
    loss.backward()
    assert dec_w.grad is not None

    valid_rows = mask_w[0].any(dim=-1)
    d_valid = (dec_w[0] * mask_w[0])[valid_rows]
    g_valid = (dec_w.grad[0] * mask_w[0])[valid_rows]
    inner = (d_valid * g_valid).sum(dim=-1)
    torch.testing.assert_close(inner, torch.zeros_like(inner), atol=1e-5, rtol=1e-5)


def test_small_layer_gradient_not_diluted_by_large_layer() -> None:
    """Small bias sharing a window with a ~10^6x higher-energy weight keeps strong gradient."""
    torch.manual_seed(1)
    sd = {
        "big.weight": torch.randn(4, 256) * 10.0,  # ~1.0e5 energy, 4 tokens
        "tiny.bias": torch.randn(8) * 0.005,        # ~2e-4 energy, 1 token
    }
    pipe = _tiny_pipeline(window_size=8)
    win_size = int(pipe.config["window_config"]["window_size"])
    layer_stats, segs = build_layer_window_map(sd, pipe.tokenizer, win_size)
    tokens, mask, _ = pipe.tokenizer.tokenize(sd)
    pad = win_size - tokens.shape[0]
    tok_w = torch.cat([tokens.float(), torch.zeros(pad, tokens.shape[1])], dim=0).unsqueeze(0)
    mask_w = torch.cat([mask, torch.zeros(pad, mask.shape[1], dtype=torch.bool)], dim=0).unsqueeze(0)

    tiny_seg = segs[0][-1]
    dec_up = (tok_w * 0.8).detach().requires_grad_(True)
    err_up = ((dec_up - tok_w) ** 2 * mask_w).sum((1, 2)) / ((tok_w ** 2) * mask_w).sum((1, 2))
    err_up.sum().backward()
    grad_tiny_upstream = dec_up.grad[0, tiny_seg.start : tiny_seg.end].abs().max().item()

    dec_ours = (tok_w * 0.8).detach().requires_grad_(True)
    loss_ours = scale_invariant_refinement_loss(
        dec_ours, tok_w, mask_w, range(0, 1), layer_stats, segs, dir_weight=0.9
    )
    loss_ours.backward()
    grad_tiny_ours = dec_ours.grad[0, tiny_seg.start : tiny_seg.end].abs().max().item()

    assert grad_tiny_ours > 100.0 * grad_tiny_upstream


def test_cross_window_layer_shares_whole_layer_energy() -> None:
    """A layer split across 2 windows references one shared whole-layer LayerStats."""
    pipe = _tiny_pipeline(window_size=8)
    win_size = int(pipe.config["window_config"]["window_size"])
    sd = {"split.weight": torch.randn(win_size + 3, 256)}
    layer_stats, segs = build_layer_window_map(sd, pipe.tokenizer, win_size)
    assert len(layer_stats) == 1
    assert 0 in segs and 1 in segs
    assert segs[0][0].layer_index == 0
    assert segs[1][0].layer_index == 0
    assert segs[0][0].end - segs[0][0].start == win_size
    assert segs[1][0].end - segs[1][0].start == 3


def test_refine_latents_end_to_end_preserves_state_dict() -> None:
    pipe = _tiny_pipeline(window_size=8)
    model, lape = _model_and_lape(1)
    encoded = pipe.encode(model, lape)

    refined = refine_latents(
        pipe,
        encoded,
        steps=2,
        lr=0.05,
        batch_size=2,
        loss_mode="scale_invariant",
        lape=lape,
    )
    assert len(refined.latents) == len(encoded.latents)
    decoded = pipe.decode(refined, lape)
    assert list(decoded.state_dict.keys()) == list(model.state_dict().keys())
    for key, ref_val in model.state_dict().items():
        assert decoded.state_dict[key].shape == ref_val.shape
        assert torch.isfinite(decoded.state_dict[key]).all()


def test_clamp_bn_running_var_and_calibrate_layer_rms() -> None:
    bn = nn.BatchNorm2d(8).eval()
    ref_sd = {k: v.clone() for k, v in bn.state_dict().items()}
    dec_sd = {k: v.clone() for k, v in ref_sd.items()}
    dec_sd["running_var"] = torch.tensor([-0.5, -0.1, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6])
    dec_sd["weight"] = ref_sd["weight"] * 0.5

    guarded = clamp_bn_running_var(dec_sd)
    assert (guarded["running_var"] >= 1e-5).all()
    bn.load_state_dict(guarded)
    out = bn(torch.randn(2, 8, 4, 4))
    assert torch.isfinite(out).all()

    cal_sd, scales_fp16 = calibrate_layer_rms(dec_sd, ref_sd, include_biases_and_means=False)
    assert "weight" in scales_fp16 and "running_var" in scales_fp16
    assert "bias" not in scales_fp16 and "running_mean" not in scales_fp16
    assert all(s.dtype == torch.float16 for s in scales_fp16.values())
    rms_ref = torch.sqrt((ref_sd["weight"] ** 2).mean())
    rms_cal = torch.sqrt((cal_sd["weight"] ** 2).mean())
    torch.testing.assert_close(rms_cal, rms_ref, atol=1e-2, rtol=1e-2)
