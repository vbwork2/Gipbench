"""Mandatory verification & unit tests for ViP-VL zero-overhead ablation (M1, M2, M3)."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vipvl_ablation.build_dialect_clusters import DialectClusterModel
from experiments.vipvl_ablation.dialect_sampler import DialectBalancedSampler
from experiments.vipvl_ablation.mlws import (
    DEFAULT_TAP_STACKS,
    MultiLayerWeightedSum,
    extract_multilayer_offline,
    extract_multilayer_streaming_utterance,
    get_mlws_layer_dims,
    greedy_decode_utterance_mlws,
)
from experiments.vipvl_ablation.report import build_ablation_report, evaluate_guardrail
from experiments.vipvl_ablation.rf_mask import (
    PreSubsamplingRFMask,
    StructuredTimeBlockMask,
    extract_contiguous_spans,
)
from experiments.vipvl_ablation.stats import compare_pair_clustered
from models.backbone_loader import get_fbank_extractor, load_audio_16k, load_backbone_model


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sample_wav_path() -> Path:
    manifest = REPO_ROOT / "data/benchmarks/code_switch_v1_1/manifest.jsonl"
    first_row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    return manifest.parent / first_row["audio"]


def test_m1_step0_identity_parity() -> None:
    """Assert E1_mlws matches E0_baseline within <1e-3 at step 0 and receives gradients."""
    dev = _device()
    model, _, audit_cfg = load_backbone_model(
        model_tag="vietnote78",
        track="track_b",
        device=dev,
        warm_start_from_track_a=True,
        modality_dropout=0.0,
    )
    model.eval()
    layer_dims = get_mlws_layer_dims(model, tap_stacks=DEFAULT_TAP_STACKS)
    mlws = MultiLayerWeightedSum(
        layer_dims=layer_dims,
        out_dim=int(audit_cfg["encoder_dim"]),
        option="B",
    ).to(dev)
    mlws.eval()

    g = mlws.gate()
    assert abs(float(g.item())) < 1e-3, f"Expected |tanh(beta)| < 1e-3 at Step 0, got {g.item()}"
    w = mlws.weights()
    assert torch.allclose(w, torch.full((3,), 1.0 / 3.0, device=dev), atol=1e-5), (
        f"Expected uniform stack weights [1/3, 1/3, 1/3], got {w.tolist()}"
    )

    wav = load_audio_16k(_sample_wav_path())
    fbank = get_fbank_extractor(dev)
    x, x_lens = fbank([torch.from_numpy(wav)])
    x, x_lens = x.to(dev), x_lens.to(dev)

    with torch.no_grad():
        tapped, enc_last, _ = extract_multilayer_offline(model, x, x_lens, tap_stacks=DEFAULT_TAP_STACKS)
        h_fused = mlws(tapped)
        max_h_diff = float((h_fused - enc_last).abs().max().item())
        assert max_h_diff < 1e-3, f"Step-0 h_fused drift {max_h_diff} >= 1e-3"

        dec_in = torch.tensor([[0, 0]], dtype=torch.int64, device=dev)
        dec_out = model.decoder(dec_in, need_pad=False).expand(-1, h_fused.size(1), -1)
        logits_e0 = model.joiner(enc_last, dec_out, project_input=True)
        logits_e1 = model.joiner(h_fused, dec_out, project_input=True)
        max_logit_diff = float((logits_e1 - logits_e0).abs().max().item())
        assert max_logit_diff < 1e-3, f"Step-0 logit drift {max_logit_diff} >= 1e-3"

    # Verify backward gradient flow into mlws.beta, mlws.alpha, and all projections.
    mlws.train()
    tapped_det = [t.detach().requires_grad_(False) for t in tapped]
    h_fused_train = mlws(tapped_det)
    loss = (h_fused_train ** 2).mean()
    loss.backward()
    assert mlws.beta.grad is not None and float(mlws.beta.grad.abs().item()) > 0.0
    assert mlws.alpha.grad is not None and float(mlws.alpha.grad.abs().sum().item()) > 0.0
    proj_grad = sum(
        float(p.grad.abs().sum().item())
        for mod in mlws.projections
        for p in mod.parameters()
        if p.grad is not None
    )
    assert proj_grad > 0.0, "Expected non-zero gradients into MLWS projections"


def test_m1_residual_gate_optimization_sanity() -> None:
    """Confirm 5 AdamW steps (weight_decay=0.0) move |tanh(beta)| > 1e-3 purely from task loss."""
    dev = _device()
    torch.manual_seed(17)
    layer_dims = [384, 512, 384, 512]
    mlws = MultiLayerWeightedSum(layer_dims=layer_dims, out_dim=512, init_beta=1e-5).to(dev)
    mlws.train()

    b_sz, t_len = 2, 16
    h0 = torch.randn(b_sz, t_len, 384, device=dev)
    h1 = torch.randn(b_sz, t_len, 512, device=dev)
    h2 = torch.randn(b_sz, t_len, 384, device=dev)
    h_last = torch.randn(b_sz, t_len, 512, device=dev)
    signal = torch.cat([h0[..., :256], h2[..., :256]], dim=-1)
    target = h_last + 0.5 * signal
    tapped = [h0, h1, h2, h_last]

    proj_params = [p for n, p in mlws.named_parameters() if n not in ("beta", "alpha")]
    opt = torch.optim.AdamW(
        [
            {"params": proj_params, "lr": 5e-4, "weight_decay": 0.0},
            {"params": [mlws.beta, mlws.alpha], "lr": 1e-3, "weight_decay": 0.0},
        ]
    )

    losses: List[float] = []
    for _ in range(5):
        opt.zero_grad()
        pred = mlws(tapped)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        losses.append(float(loss.item()))
        opt.step()

    assert losses[-1] < losses[0], f"Expected task loss to drop: {losses}"
    gate_mag = abs(float(mlws.gate().detach().item()))
    assert gate_mag > 1e-3, f"Expected |tanh(beta)| > 1e-3 after 5 steps, got {gate_mag}"


def test_m1_streaming_no_future_leakage() -> None:
    """Verify zero future-chunk leakage on vietnote78 (chunk_size=16, left_context_frames=128)."""
    dev = _device()
    chunk_size = 16
    left_ctx = 128
    model, _, audit_cfg = load_backbone_model(
        model_tag="vietnote78",
        track="track_a",
        device=dev,
        chunk_size=chunk_size,
        left_context_frames=left_ctx,
    )
    model.eval()
    layer_dims = get_mlws_layer_dims(model, tap_stacks=DEFAULT_TAP_STACKS)
    torch.manual_seed(7)
    mlws = MultiLayerWeightedSum(
        layer_dims=layer_dims,
        out_dim=int(audit_cfg["encoder_dim"]),
        init_beta=0.5,  # Strong residual gate so all tapped layers are exercised!
    ).to(dev)
    mlws.eval()

    fbank = get_fbank_extractor(dev)
    rng = np.random.default_rng(123)
    # 5 seconds @ 16 kHz -> 500 fbank frames -> ~246 50Hz frames -> ~123 25Hz frames
    wav_clean = rng.standard_normal(16000 * 5, dtype=np.float32) * 0.05
    cut_sample = 16000 * 3  # Modify tail strictly after 3.0 s
    wav_corrupt = wav_clean.copy()
    wav_corrupt[cut_sample:] = rng.standard_normal(len(wav_corrupt) - cut_sample, dtype=np.float32) * 0.8

    x_c, xl_c = fbank([torch.from_numpy(wav_clean)])
    x_n, xl_n = fbank([torch.from_numpy(wav_corrupt)])
    x_c, xl_c = x_c.to(dev), xl_c.to(dev)
    x_n, xl_n = x_n.to(dev), xl_n.to(dev)

    # Cut frame in 25Hz output coordinates strictly before Conv2dSubsampling lookahead + 1 chunk.
    # At 3.0s = 300 fbank frames -> 50Hz ~ 146 -> 25Hz ~ 73; subtract chunk_out=8 + margin -> safe cutoff 56.
    chunk_out = chunk_size // 2  # 8 frames at 40ms
    t_out_cut = (cut_sample // 160 - 7) // 4
    safe_end = t_out_cut - chunk_out - 4
    assert safe_end > 20

    with torch.no_grad():
        # 1. Chunk-masked offline path (Zipformer2 causal chunk attention)
        tap_off_c, _, _ = extract_multilayer_offline(model, x_c, xl_c, tap_stacks=DEFAULT_TAP_STACKS)
        tap_off_n, _, _ = extract_multilayer_offline(model, x_n, xl_n, tap_stacks=DEFAULT_TAP_STACKS)
        fused_off_c = mlws(tap_off_c)[:, :safe_end, :]
        fused_off_n = mlws(tap_off_n)[:, :safe_end, :]
        off_diff = float((fused_off_c - fused_off_n).abs().max().item())
        assert off_diff < 1e-5, f"Offline chunk-masked future leakage detected: {off_diff}"

        # 2. Stateful chunk-by-chunk streaming path
        tap_str_c, _, _ = extract_multilayer_streaming_utterance(
            model, x_c, int(xl_c[0].item()), chunk_size_50hz=chunk_size, left_context_50hz=left_ctx
        )
        tap_str_n, _, _ = extract_multilayer_streaming_utterance(
            model, x_n, int(xl_n[0].item()), chunk_size_50hz=chunk_size, left_context_50hz=left_ctx
        )
        fused_str_c = mlws(tap_str_c)[:, :safe_end, :]
        fused_str_n = mlws(tap_str_n)[:, :safe_end, :]
        str_diff = float((fused_str_c - fused_str_n).abs().max().item())
        assert str_diff < 1e-5, f"Stateful streaming future leakage detected: {str_diff}"


def test_m2_anti_leakage_clustering_and_sampler() -> None:
    """Verify training-only cluster fitting (zero eval leakage) and DialectBalancedSampler balance."""
    rng = np.random.default_rng(42)
    n_train = 180
    n_probe = 40
    n_test = 40
    dim = 1024

    train_ids = [f"tr_{i}" for i in range(n_train)]
    probe_ids = [f"pr_{i}" for i in range(n_probe)]
    test_ids = [f"te_{i}" for i in range(n_test)]

    # Imbalanced regions/subclusters in train
    train_regions = ["North"] * 100 + ["Central"] * 50 + ["South"] * 30
    train_embs = rng.standard_normal((n_train, dim), dtype=np.float32)
    probe_embs = rng.standard_normal((n_probe, dim), dtype=np.float32)
    test_embs = rng.standard_normal((n_test, dim), dtype=np.float32)

    # 1. Hard rejection if eval IDs leak into fit()
    cm_bad = DialectClusterModel(pca_dim=16, mode="per_region", clusters_per_region=3, seed=42)
    with pytest.raises(AssertionError, match="Anti-leakage"):
        cm_bad.fit(
            train_ids + ["te_0"],
            np.vstack([train_embs, test_embs[:1]]),
            train_regions + ["North"],
            forbidden_ids=set(probe_ids) | set(test_ids),
        )

    # 2. Centroids are invariant to eval splits and assign eval utts without refitting
    cm1 = DialectClusterModel(pca_dim=16, mode="per_region", clusters_per_region=3, seed=42)
    cm1.fit(train_ids, train_embs, train_regions, forbidden_ids=set(probe_ids) | set(test_ids))
    preds_probe = cm1.predict(probe_embs, ["North"] * n_probe)
    preds_test = cm1.predict(test_embs, ["Central"] * n_test)
    assert preds_probe.shape == (n_probe,) and preds_test.shape == (n_test,)
    assert set(preds_probe.tolist()).issubset(set(range(len(cm1.cluster_names))))

    # 3. Sampler upweights minority clusters while preserving exact VI_MONO / CS ratio
    train_rows: List[Dict] = []
    cluster_map: Dict[str, int] = {}
    # Create skewed VI clusters: cluster 0 has 120 items, cluster 1 has 10 items, cluster 2 has 30 items
    vi_counts = {0: 120, 1: 10, 2: 30}
    idx = 0
    for cid, cnt in vi_counts.items():
        for _ in range(cnt):
            uid = f"vi_{idx}"
            train_rows.append({"id": uid, "stratum": "S_VI_ACCENT", "duration": 4.0 + (idx % 5)})
            cluster_map[uid] = cid
            idx += 1
    for j in range(100):
        train_rows.append({"id": f"cs_{j}", "stratum": "S_CS_MIX", "duration": 3.5 + (j % 4)})

    sampler = DialectBalancedSampler(train_rows, cluster_map, batch_size=4, gamma=0.5, seed=42)
    sampled_counts = Counter()
    total_vi = 0
    total_cs = 0
    for ep in range(1, 21):
        batches = sampler.sample_epoch_batches(ep)
        for b in batches:
            assert len(b) <= 4
            for item in b:
                if item["stratum"] == "S_VI_ACCENT":
                    sampled_counts[cluster_map[item["id"]]] += 1
                    total_vi += 1
                else:
                    total_cs += 1

    # Exact VI_MONO / CS preservation (160 VI vs 100 CS per epoch)
    assert total_vi == 20 * 160
    assert total_cs == 20 * 100

    raw_min_frac = 10.0 / 160.0
    sampled_min_frac = sampled_counts[1] / total_vi
    assert sampled_min_frac > raw_min_frac * 1.5, (
        f"Minority cluster fraction not sufficiently increased: raw={raw_min_frac:.3f}, sampled={sampled_min_frac:.3f}"
    )


def test_m3_rf_mask_geometry_and_naive_control() -> None:
    """Assert 80-120ms span bounds [2, 3], short-utt guard, target ratio +-3%, and naive 400ms control."""
    rf = StructuredTimeBlockMask(
        dim=512,
        mask_ratio=0.175,
        min_frames=2,
        max_frames=3,
        min_utt_frames=6,
        max_utt_mask_ratio=0.35,
        replacement="learnable",
    )
    rf.train()
    gen = torch.Generator().manual_seed(42)

    # Short utterance guard (< 6 frames)
    short_x = torch.randn(2, 5, 512)
    short_lens = torch.tensor([4, 5], dtype=torch.int64)
    _, short_mask = rf(short_x, short_lens, generator=gen)
    assert short_mask is not None and not bool(short_mask.any().item())

    # 1,000 samples geometry check
    total_valid = 0
    total_masked = 0
    for _ in range(100):  # 100 * 10 = 1,000 samples
        lens = torch.randint(25, 160, (10,), dtype=torch.int64, generator=gen)
        t_max = int(lens.max().item())
        x = torch.randn(10, t_max, 512)
        _, mask = rf(x, lens, generator=gen)
        assert mask is not None
        for b in range(10):
            L = int(lens[b].item())
            m_b = mask[b, :L]
            n_m = int(m_b.sum().item())
            assert n_m <= int(0.35 * L) + 1
            spans = extract_contiguous_spans(m_b)
            for _st, slen in spans:
                assert 2 <= slen <= 3, f"Span length {slen} outside [2, 3]"
            total_valid += L
            total_masked += n_m

    eff_ratio = total_masked / max(1, total_valid)
    assert abs(eff_ratio - 0.175) <= 0.03, f"Effective mask ratio {eff_ratio:.4f} outside 0.175 +- 0.03"

    # Eval mode must be an exact no-op
    rf.eval()
    x_eval = torch.randn(2, 40, 512)
    x_out, m_eval = rf(x_eval, torch.tensor([40, 35]))
    assert m_eval is None and torch.equal(x_out, x_eval)

    # Negative control: 400ms (10 frames) @ 0.45
    rf_naive = StructuredTimeBlockMask(dim=512, naive_400ms=True)
    rf_naive.train()
    lens_n = torch.full((200,), 100, dtype=torch.int64)
    _, m_naive = rf_naive(torch.randn(200, 100, 512), lens_n, generator=gen)
    assert m_naive is not None
    naive_spans = [slen for b in range(200) for _, slen in extract_contiguous_spans(m_naive[b])]
    assert naive_spans and all(s == 10 for s in naive_spans)
    naive_ratio = float(m_naive.float().mean().item())
    assert abs(naive_ratio - 0.45) <= 0.05, f"Naive 400ms ratio {naive_ratio:.4f} far from 0.45"

    # Pre-subsampling 10ms mask (8-16 frames = 80-160ms)
    pre_rf = PreSubsamplingRFMask()
    pre_rf.train()
    _, m_pre = pre_rf(torch.randn(10, 200, 80), torch.full((10,), 200, dtype=torch.int64), generator=gen)
    assert m_pre is not None
    for b in range(10):
        for _, slen in extract_contiguous_spans(m_pre[b]):
            assert 8 <= slen <= 16


def test_inference_isolation_and_overhead() -> None:
    """Assert ViP-VL/ChunkFormer is never imported at inference and measure param & RTF delta."""
    code = (
        "import sys; "
        "import experiments.vipvl_ablation.eval; "
        "import experiments.vipvl_ablation.mlws; "
        "mods = [m.lower() for m in sys.modules]; "
        "bad = [m for m in mods if ('vipvl_encoder' in m or 'extract_vipvl' in m or 'chunkformer' in m)]; "
        "assert not bad, f'Forbidden offline modules imported at inference: {bad}'; "
        "print('ISOLATION_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ISOLATION_OK" in proc.stdout

    dev = _device()
    model, sp, audit_cfg = load_backbone_model(
        "vietnote78", "track_b", device=dev, warm_start_from_track_a=True, chunk_size=16, left_context_frames=128
    )
    model.eval()
    base_params = sum(p.numel() for p in model.parameters())
    mlws = MultiLayerWeightedSum(get_mlws_layer_dims(model), out_dim=int(audit_cfg["encoder_dim"])).to(dev)
    mlws.eval()
    mlws_params = sum(p.numel() for p in mlws.parameters())
    param_pct = 100.0 * mlws_params / base_params
    assert param_pct < 1.5, f"MLWS overhead unexpectedly large: {param_pct:.3f}%"

    wav = load_audio_16k(_sample_wav_path())
    dur = len(wav) / 16000.0
    fbank = get_fbank_extractor(dev)
    blank_id = int(audit_cfg["blank_id"])
    ctx = int(audit_cfg["context_size"])

    # Warmup
    _ = greedy_decode_utterance_mlws(model, fbank, wav, sp, dev, mlws=None, blank_id=blank_id, context_size=ctx)
    _ = greedy_decode_utterance_mlws(
        model, fbank, wav, sp, dev, mlws=mlws, blank_id=blank_id, context_size=ctx, streaming=True
    )

    t0 = time.perf_counter()
    _ = greedy_decode_utterance_mlws(model, fbank, wav, sp, dev, mlws=None, blank_id=blank_id, context_size=ctx)
    rtf_e0_off = (time.perf_counter() - t0) / dur

    t0 = time.perf_counter()
    _ = greedy_decode_utterance_mlws(model, fbank, wav, sp, dev, mlws=mlws, blank_id=blank_id, context_size=ctx)
    rtf_e1_off = (time.perf_counter() - t0) / dur

    t0 = time.perf_counter()
    _ = greedy_decode_utterance_mlws(
        model, fbank, wav, sp, dev, mlws=None, blank_id=blank_id, context_size=ctx, streaming=True
    )
    rtf_e0_str = (time.perf_counter() - t0) / dur

    t0 = time.perf_counter()
    _ = greedy_decode_utterance_mlws(
        model, fbank, wav, sp, dev, mlws=mlws, blank_id=blank_id, context_size=ctx, streaming=True
    )
    rtf_e1_str = (time.perf_counter() - t0) / dur

    assert rtf_e1_off < 0.5 and rtf_e1_str < 0.5
    print(
        f"Param delta: +{mlws_params} ({param_pct:.3f}%) | "
        f"RTF offline E0={rtf_e0_off:.4f} E1={rtf_e1_off:.4f} | "
        f"RTF stream16 E0={rtf_e0_str:.4f} E1={rtf_e1_str:.4f}"
    )


def test_speaker_clustered_bootstrap_and_guardrail(tmp_path: Path) -> None:
    """Verify speaker-clustered bootstrap math and automatic FAILED GUARDRAIL detection."""
    base_utts = []
    cand_utts = []
    for spk_i in range(20):
        reg = ["North", "Central", "South"][spk_i % 3]
        for u_i in range(2):
            uid = f"u_{spk_i}_{u_i}"
            base_utts.append(
                {
                    "utt_id": uid,
                    "speaker": f"spk_{spk_i}",
                    "speaker_cluster": f"spk_{spk_i}",
                    "stratum": "S_VI_ACCENT" if spk_i < 12 else "S_CS_MIX",
                    "region": reg if spk_i < 12 else "unk",
                    "S": 1,
                    "D": 0,
                    "I": 0,
                    "N": 10,
                    "cs_S": 0 if spk_i < 12 else 2,
                    "cs_D": 0,
                    "cs_I": 0,
                    "cs_N": 0 if spk_i < 12 else 4,
                }
            )
            cand_utts.append(
                {
                    **base_utts[-1],
                    "S": 2 if spk_i < 12 else 1,  # VI_MONO degraded, CS improved
                    "cs_S": 0 if spk_i < 12 else 1,
                }
            )

    res = compare_pair_clustered(base_utts, cand_utts, n_boot=500, seed=42)
    assert res["overall"]["n_speakers"] == 20
    assert res["vi_mono"]["delta_mean"] > 5.0
    assert res["cs_en"]["delta_mean"] < -10.0

    verdict, reasons = evaluate_guardrail(
        cand_vi_mono_mean=10.5,
        base_vi_mono_mean=10.0,
        causal=True,
        has_streaming=True,
        streaming_vi_mono_mean=11.0,
        base_streaming_vi_mono_mean=11.0,
    )
    assert verdict == "FAILED GUARDRAIL" and reasons

    # Synthetic report generation check
    for run_id, vi_wer, ov_wer in [("E0_baseline", 9.5, 15.5), ("E4_full_bundle", 10.2, 15.8)]:
        sdir = tmp_path / "runs" / "vietnote78" / run_id / "seed_42"
        sdir.mkdir(parents=True, exist_ok=True)
        utts = base_utts if run_id == "E0_baseline" else cand_utts
        (sdir / "test_utts_offline.jsonl").write_text(
            "\n".join(json.dumps(u) for u in utts) + "\n", encoding="utf-8"
        )
        (sdir / "test_utts_streaming.jsonl").write_text(
            "\n".join(json.dumps(u) for u in utts) + "\n", encoding="utf-8"
        )
        m_obj = {
            "Overall_WER": ov_wer,
            "VI_Accent_Macro_WER": vi_wer,
            "VI_Accent_North_WER": vi_wer,
            "VI_Accent_Central_WER": vi_wer,
            "VI_Accent_South_WER": vi_wer,
            "VI_MONO_WER": vi_wer,
            "CS_EN_WER": 35.0,
            "English_Term_Recall": 65.0,
            "VI_Phonetic_Failure_Rate": 6.0,
            "Deletion_Rate": 4.5,
            "Mean_Blank_Logit_Drift": 0.0,
            "RTF": 0.03,
        }
        (sdir / "eval_metrics.json").write_text(
            json.dumps(
                {
                    "param_delta": 0 if run_id == "E0_baseline" else 650000,
                    "param_delta_pct": 0.0 if run_id == "E0_baseline" else 0.8,
                    "offline": m_obj,
                    "streaming_chunk16": m_obj,
                }
            ),
            encoding="utf-8",
        )
    rep = build_ablation_report(output_root=tmp_path, n_boot=200)
    assert Path(rep["csv_path"]).is_file() and Path(rep["md_path"]).is_file()
    md_txt = Path(rep["md_path"]).read_text(encoding="utf-8")
    assert "FAILED GUARDRAIL" in md_txt


def test_m2_vipvl_encoder_real_load_and_stats_pooling() -> None:
    """Verify khanhld/vip-vl-base-vie loads strict=True and extracts 1024-dim stats-pooled features."""
    from experiments.vipvl_ablation.vipvl_encoder import load_vipvl_encoder

    dev = _device()
    enc = load_vipvl_encoder(device=dev)
    wav = load_audio_16k(_sample_wav_path())
    fbank_cmvn = enc.compute_cmvn_fbank(wav)
    assert fbank_cmvn.ndim == 2 and fbank_cmvn.shape[1] == 80
    assert abs(float(fbank_cmvn.mean().item())) < 2.5, (
        f"CMVN fbank mean out of expected scale: {float(fbank_cmvn.mean().item())}"
    )
    emb = enc.extract_utterance_embedding(wav)
    assert emb.shape == (1024,) and np.isfinite(emb).all()
