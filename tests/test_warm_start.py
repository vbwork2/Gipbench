"""Mandatory Phase 1 unit tests for DeepJoinerMLP Residual Warm-Start and k2 pruned RNN-T backward."""

import json
from pathlib import Path
import sys

import k2
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.deep_joiner import DeepJoinerMLP
from models.vietnote_loader import (
    build_base_asr_model,
    get_fbank_extractor,
    greedy_decode_utterance,
    load_audio_16k,
    load_audit_config,
    load_vietnote_model,
    normalize_transcript,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_warm_start_state_dict_keys() -> None:
    audit_cfg = load_audit_config()
    model = build_base_asr_model(audit_cfg)
    model.joiner = DeepJoinerMLP(
        encoder_dim=int(audit_cfg["encoder_dim"]),
        decoder_dim=int(audit_cfg["decoder_dim"]),
        joiner_dim=int(audit_cfg["joiner_dim"]),
        vocab_size=int(audit_cfg["vocab_size"]),
        mlp_dim=2048,
        num_layers=2,
        dropout=0.1,
    )
    ckpt = torch.load(str(REPO_ROOT / audit_cfg["checkpoint_path"]), map_location="cpu", weights_only=False)
    state_dict = ckpt["model"]
    incompat = model.load_state_dict(state_dict, strict=False)

    assert incompat.unexpected_keys == [], f"Unexpected keys: {incompat.unexpected_keys}"
    allowed_prefixes = (
        "joiner.fusion_in.",
        "joiner.mlp_blocks.",
        "joiner.out_proj.",
        "joiner.res_scale",
    )
    bad_missing = [k for k in incompat.missing_keys if not k.startswith(allowed_prefixes)]
    assert bad_missing == [], f"Unexpected missing keys: {bad_missing}"
    for prefix in ("joiner.fusion_in.", "joiner.mlp_blocks.", "joiner.out_proj."):
        assert any(k.startswith(prefix) for k in incompat.missing_keys), f"Expected missing keys for {prefix}"

    assert torch.count_nonzero(model.joiner.out_proj.weight) == 0
    assert torch.count_nonzero(model.joiner.out_proj.bias) == 0


def test_synthetic_parity() -> None:
    dev = _device()
    model_native, _, audit_cfg = load_vietnote_model("track_a", device=dev, native_joiner=True)
    model_a, _, _ = load_vietnote_model("track_a", device=dev)
    model_b, _, _ = load_vietnote_model("track_b", device=dev, warm_start_from_track_a=True)
    model_native.eval()
    model_a.eval()
    model_b.eval()

    torch.manual_seed(0)
    b, t, s_range, d = 2, 10, 5, int(audit_cfg["joiner_dim"])
    enc = torch.randn(b, t, s_range, d, device=dev)
    dec = torch.randn(b, t, s_range, d, device=dev)

    with torch.no_grad():
        for project_input in (True, False):
            logits_native = model_native.joiner(enc, dec, project_input=project_input)
            logits_a = model_a.joiner(enc, dec, project_input=project_input)
            logits_b = model_b.joiner(enc, dec, project_input=project_input)
            assert torch.allclose(logits_native, logits_a, atol=1e-6), (
                f"TrackA vs native max diff: {(logits_native - logits_a).abs().max().item()}"
            )
            assert torch.allclose(logits_a, logits_b, atol=1e-6), (
                f"TrackA vs TrackB max diff: {(logits_a - logits_b).abs().max().item()}"
            )


def test_real_utterance_parity() -> None:
    dev = _device()
    model_a, sp, audit_cfg = load_vietnote_model("track_a", device=dev)
    model_b, _, _ = load_vietnote_model("track_b", device=dev, warm_start_from_track_a=True)
    model_a.eval()
    model_b.eval()

    manifest = REPO_ROOT / "data/benchmarks/code_switch_v1_1/manifest.jsonl"
    first_row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    wav_path = manifest.parent / first_row["audio"]
    wav = load_audio_16k(wav_path)
    fbank = get_fbank_extractor(dev)

    out_a = greedy_decode_utterance(
        model_a,
        fbank,
        wav,
        sp,
        dev,
        blank_id=int(audit_cfg["blank_id"]),
        context_size=int(audit_cfg["context_size"]),
        return_logits=True,
    )
    out_b = greedy_decode_utterance(
        model_b,
        fbank,
        wav,
        sp,
        dev,
        blank_id=int(audit_cfg["blank_id"]),
        context_size=int(audit_cfg["context_size"]),
        return_logits=True,
    )
    assert out_a.token_ids == out_b.token_ids, f"Token mismatch: {out_a.token_ids} vs {out_b.token_ids}"
    assert out_a.step_logits is not None and out_b.step_logits is not None
    max_diff = float((out_a.step_logits - out_b.step_logits).abs().max().item())
    assert torch.allclose(out_a.step_logits, out_b.step_logits, atol=1e-6), f"Max logit diff: {max_diff}"


def test_pruned_rnnt_backward_and_sparsity() -> None:
    dev = _device()
    model, sp, audit_cfg = load_vietnote_model(
        "track_b", device=dev, warm_start_from_track_a=True, modality_dropout=0.1
    )

    for name, param in model.named_parameters():
        if name.startswith(("joiner.fusion_in.", "joiner.mlp_blocks.", "joiner.out_proj.", "joiner.res_scale")):
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    am_w_before = model.simple_am_proj.weight.detach().clone()
    lm_w_before = model.simple_lm_proj.weight.detach().clone()

    manifest = REPO_ROOT / "data/benchmarks/code_switch_v1_1/manifest.jsonl"
    first_row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    wav = load_audio_16k(manifest.parent / first_row["audio"])
    fbank = get_fbank_extractor(dev)
    x, x_lens = fbank([torch.from_numpy(wav)])
    tokens = sp.encode(normalize_transcript(first_row["text_tagged"]))
    y = k2.RaggedTensor([tokens])

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    # Step 0: pruned RNN-T + simple + L1 sparsity
    opt.zero_grad()
    simple_loss, pruned_loss, _, _, _ = model(x=x.to(dev), x_lens=x_lens.to(dev), y=y, prune_range=5)
    l1_loss = model.joiner.get_l1_sparsity_loss()
    assert l1_loss.requires_grad and float(l1_loss.item()) > 0.0
    total = pruned_loss + 0.5 * simple_loss + 5e-5 * l1_loss
    total.backward()

    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        else:
            assert p.grad is None, f"Frozen param {name} should not have grad"
    assert model.joiner.out_proj.weight.grad.abs().sum().item() > 0.0
    opt.step()

    # Step 1: after out_proj becomes non-zero, pruned RNN-T alone must send finite non-zero grads into mlp_blocks.
    opt.zero_grad()
    _, pruned_loss_1, _, _, _ = model(x=x.to(dev), x_lens=x_lens.to(dev), y=y, prune_range=5)
    pruned_loss_1.backward()
    mlp_grad_norm = sum(
        float(p.grad.abs().sum().item())
        for n, p in model.joiner.named_parameters()
        if n.startswith("mlp_blocks.") and p.grad is not None
    )
    assert mlp_grad_norm > 0.0, f"Expected non-zero pruned RNN-T grad on mlp_blocks, got {mlp_grad_norm}"
    assert torch.equal(model.simple_am_proj.weight, am_w_before)
    assert torch.equal(model.simple_lm_proj.weight, lm_w_before)

    # Verify eval mode cleans up cached sparsity tensors and returns 0.
    model.eval()
    with torch.no_grad():
        _ = model.joiner(torch.randn(1, 2, 1, 512, device=dev), torch.randn(1, 2, 1, 512, device=dev))
    assert all(b._last_l1 is None for b in model.joiner.mlp_blocks)
    assert float(model.joiner.get_l1_sparsity_loss().item()) == 0.0


def main() -> None:
    tests = [
        test_warm_start_state_dict_keys,
        test_synthetic_parity,
        test_real_utterance_parity,
        test_pruned_rnnt_backward_and_sparsity,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"All {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
