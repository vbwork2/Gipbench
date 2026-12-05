"""Phase 3.2 (Iteration 2): Multi-Backbone Neuron Scoring, CS_FAIL_ALL_SUB Attribution & Circuit Migration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.backbone_loader import (
    get_fbank_extractor,
    load_audio_16k,
    load_backbone_model,
)
from probing.data_utils import load_experiment_config
from probing.hook_engine import NeuronHookManager


class RunningStats:
    """Online mean/variance accumulator per neuron dimension."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = 0
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.sq_sum = torch.zeros(dim, dtype=torch.float64)

    def update(self, vec: torch.Tensor) -> None:
        v = vec.detach().float().cpu().to(torch.float64)
        self.n += 1
        self.sum += v
        self.sq_sum += v * v

    def mean(self) -> torch.Tensor:
        if self.n == 0:
            return torch.zeros(self.dim, dtype=torch.float32)
        return (self.sum / self.n).to(torch.float32)

    def var(self) -> torch.Tensor:
        if self.n <= 1:
            return torch.ones(self.dim, dtype=torch.float32)
        m = self.sum / self.n
        v = (self.sq_sum / self.n - m * m).clamp_min(0.0)
        return v.to(torch.float32)


def get_target_modules(track: str, audit_cfg: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    enc_ffns = list(audit_cfg["modules"]["last_encoder_ffn_hook_points"][-3:])
    if track == "track_a":
        joiner_targets = ["joiner.hook_base_tanh"]
    else:
        joiner_targets = [
            "joiner.mlp_blocks.0.hook_act",
            "joiner.mlp_blocks.1.hook_act",
            "joiner.hook_base_tanh",
        ]
    return enc_ffns, joiner_targets


def _module_dim(model: torch.nn.Module, mod_name: str, audit_cfg: Dict[str, Any]) -> int:
    dim_map = audit_cfg.get("modules", {}).get("last_encoder_ffn_hidden_dims", {})
    if mod_name in dim_map:
        return int(dim_map[mod_name])
    if mod_name.startswith("encoder."):
        parent = mod_name.rsplit(".", 1)[0]
        return int(model.get_submodule(parent + ".in_proj").weight.shape[0])
    if ".mlp_blocks." in mod_name:
        return int(model.joiner.mlp_dim)
    return int(audit_cfg["joiner_dim"])


def _compute_circuit_migration(probe_root: Path, payload_b: Dict[str, Any], suffix: str = "") -> Optional[Path]:
    scores_a_path = probe_root / "track_a/neuron_scores.pt"
    if not scores_a_path.is_file():
        return None
    scores_a = torch.load(str(scores_a_path), map_location="cpu", weights_only=False)
    layers_a = scores_a.get("layers", {})

    migration: Dict[str, Any] = {"encoder_layers": {}}
    for lname, lb in payload_b.items():
        if not lname.startswith("encoder.") or lname not in layers_a:
            continue
        la = layers_a[lname]
        cos_v = float(F.cosine_similarity(la["v_steer"].float(), lb["v_steer"].float(), dim=0).item())
        cos_bias = float(F.cosine_similarity(la["s_bias"].float(), lb["s_bias"].float(), dim=0).item())
        cos_causal = float(F.cosine_similarity(la["s_causal"].float(), lb["s_causal"].float(), dim=0).item())
        top64_a = set(la["rankings_unfiltered"].get("64", []))
        top64_b = set(lb["rankings_unfiltered"].get("64", []))
        union = len(top64_a | top64_b)
        jaccard = float(len(top64_a & top64_b) / union) if union > 0 else 0.0
        migration["encoder_layers"][lname] = {
            "cos_v_steer_A_B": round(cos_v, 6),
            "cos_s_bias_A_B": round(cos_bias, 6),
            "cos_s_causal_A_B": round(cos_causal, 6),
            "top64_jaccard_A_B": round(jaccard, 4),
            "top64_overlap_count": int(len(top64_a & top64_b)),
        }

    out_path = probe_root / f"circuit_migration{suffix}.json"
    out_path.write_text(json.dumps(migration, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def score_neurons(
    model_tag: str,
    track: str,
    checkpoint: Optional[Path],
    cfg: Dict[str, Any],
    device: str = "cuda",
    run_tag: str = "",
) -> Path:
    t_cfg = cfg["training"]
    p_cfg = cfg["probing"]
    suffix = f"_{run_tag}" if run_tag else ""
    probe_root = REPO_ROOT / p_cfg["output_dir"] / model_tag
    track_dir_name = f"{track}{suffix}" if (suffix and track == "track_b") else track
    out_dir = probe_root / track_dir_name
    events_path = out_dir / "events.jsonl"
    if not events_path.is_file():
        raise FileNotFoundError(f"Run align_events.py first; missing {events_path}")

    if checkpoint is None and track == "track_b":
        checkpoint = REPO_ROOT / t_cfg["output_dir"] / model_tag / f"checkpoints/deep_joiner{suffix}_best.pt"

    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_utt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ev in events:
        by_utt[ev["utt_id"]].append(ev)

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model, _, audit_cfg = load_backbone_model(
        model_tag=model_tag,
        track=track,
        checkpoint=checkpoint,
        device=dev,
    )
    model.eval()
    fbank = get_fbank_extractor(dev)

    enc_targets, joiner_targets = get_target_modules(track, audit_cfg)
    all_targets = enc_targets + joiner_targets

    bucket_names = ("CS_FAIL_PHONETIC", "CS_FAIL_SUBWORD_EN", "CS_FAIL_ALL_SUB", "CS_PASS", "VI_MONO_STEP", "BLANK_STEP")
    stats: Dict[str, Dict[str, RunningStats]] = {
        lname: {b: RunningStats(_module_dim(model, lname, audit_cfg)) for b in bucket_names}
        for lname in all_targets
    }
    region_stats: Dict[str, Dict[str, RunningStats]] = {
        lname: {reg: RunningStats(_module_dim(model, lname, audit_cfg)) for reg in ("North", "Central", "South")}
        for lname in all_targets
    }
    causal_sum: Dict[str, torch.Tensor] = {
        lname: torch.zeros(_module_dim(model, lname, audit_cfg), dtype=torch.float64)
        for lname in all_targets
    }
    causal_count: Dict[str, int] = {lname: 0 for lname in all_targets}
    causal_all_sum: Dict[str, torch.Tensor] = {
        lname: torch.zeros(_module_dim(model, lname, audit_cfg), dtype=torch.float64)
        for lname in all_targets
    }
    causal_all_count: Dict[str, int] = {lname: 0 for lname in all_targets}

    am_norms_by_bucket: Dict[str, List[float]] = defaultdict(list)
    lm_norms_by_bucket: Dict[str, List[float]] = defaultdict(list)
    div_by_bucket: Dict[str, List[float]] = defaultdict(list)

    for _utt_id, utt_events in by_utt.items():
        has_cs_sub = any(ev["bucket"] in ("CS_FAIL_PHONETIC", "CS_FAIL_SUBWORD_EN") for ev in utt_events)
        wav = load_audio_16k(REPO_ROOT / utt_events[0]["audio"])
        x, x_lens = fbank([torch.from_numpy(wav)])
        x = x.to(dev)
        x_lens = x_lens.to(dev)

        if has_cs_sub:
            x.requires_grad_(True)
            with torch.enable_grad():
                with NeuronHookManager(model, record_modules=enc_targets, retain_grad=True) as enc_mgr:
                    enc_out, enc_lens = model.forward_encoder(x, x_lens)
                    enc_acts = {k: v[-1] for k, v in enc_mgr.pop_recorded().items()}

                t_max = int(enc_lens[0].item())
                for ev in utt_events:
                    t = min(int(ev["t"]), t_max - 1)
                    ctx = ev["ctx"]
                    dec_in = torch.tensor([ctx], dtype=torch.int64, device=dev)
                    dec_out = model.decoder(dec_in, need_pad=False)
                    is_phonetic_fail = ev["bucket"] == "CS_FAIL_PHONETIC"
                    is_all_sub_fail = ev["bucket"] in ("CS_FAIL_PHONETIC", "CS_FAIL_SUBWORD_EN")

                    with NeuronHookManager(
                        model,
                        record_modules=joiner_targets + ["joiner.hook_am", "joiner.hook_lm"],
                        retain_grad=is_all_sub_fail,
                    ) as j_mgr:
                        logits = model.joiner(enc_out[:, t : t + 1, :], dec_out, project_input=True)
                        j_acts = {k: v[-1] for k, v in j_mgr.pop_recorded().items()}

                    am_vec = j_acts["joiner.hook_am"].detach().float().reshape(-1)
                    lm_vec = j_acts["joiner.hook_lm"].detach().float().reshape(-1)
                    am_norms_by_bucket[ev["bucket"]].append(float(am_vec.norm().item()))
                    lm_norms_by_bucket[ev["bucket"]].append(float(lm_vec.norm().item()))
                    div = float((1.0 - F.cosine_similarity(am_vec, lm_vec, dim=0)).item())
                    div_by_bucket[ev["bucket"]].append(div)

                    for lname in enc_targets:
                        act_t = enc_acts[lname]
                        t_ds = min(int(t * act_t.shape[0] // max(1, t_max)), act_t.shape[0] - 1)
                        vec = act_t[t_ds, 0].detach()
                        if ev["bucket"] in stats[lname]:
                            stats[lname][ev["bucket"]].update(vec)
                        if is_all_sub_fail:
                            stats[lname]["CS_FAIL_ALL_SUB"].update(vec)
                        if ev.get("stratum") == "S_VI_ACCENT" and ev.get("region") in ("North", "Central", "South"):
                            region_stats[lname][ev["region"]].update(vec)
                    for lname in joiner_targets:
                        vec = j_acts[lname].detach().reshape(-1)
                        if ev["bucket"] in stats[lname]:
                            stats[lname][ev["bucket"]].update(vec)
                        if is_all_sub_fail:
                            stats[lname]["CS_FAIL_ALL_SUB"].update(vec)
                        if ev.get("stratum") == "S_VI_ACCENT" and ev.get("region") in ("North", "Central", "South"):
                            region_stats[lname][ev["region"]].update(vec)

                    if is_all_sub_fail and ev.get("y_vi_wrong") is not None and ev.get("y_en_true") is not None:
                        y_vi = int(ev["y_vi_wrong"])
                        y_en = int(ev["y_en_true"])
                        logits_1d = logits.reshape(-1)
                        margin = logits_1d[y_vi] - logits_1d[y_en]

                        for lname in joiner_targets:
                            act_t = j_acts[lname]
                            g = torch.autograd.grad(margin, act_t, retain_graph=True, allow_unused=True)[0]
                            if g is not None:
                                contrib = (act_t.detach() * g.detach()).reshape(-1).cpu().to(torch.float64)
                                if torch.isfinite(contrib).all():
                                    causal_all_sum[lname] += contrib
                                    causal_all_count[lname] += 1
                                    if is_phonetic_fail:
                                        causal_sum[lname] += contrib
                                        causal_count[lname] += 1

                        for lname in enc_targets:
                            act_t = enc_acts[lname]
                            t_ds = min(int(t * act_t.shape[0] // max(1, t_max)), act_t.shape[0] - 1)
                            g = torch.autograd.grad(margin, act_t, retain_graph=True, allow_unused=True)[0]
                            if g is not None:
                                contrib = (act_t[t_ds, 0].detach() * g[t_ds, 0].detach()).cpu().to(torch.float64)
                                if torch.isfinite(contrib).all():
                                    causal_all_sum[lname] += contrib
                                    causal_all_count[lname] += 1
                                    if is_phonetic_fail:
                                        causal_sum[lname] += contrib
                                        causal_count[lname] += 1

            model.zero_grad(set_to_none=True)
            del enc_out, enc_acts
        else:
            with torch.no_grad():
                with NeuronHookManager(model, record_modules=enc_targets, retain_grad=False) as enc_mgr:
                    enc_out, enc_lens = model.forward_encoder(x, x_lens)
                    enc_acts = {k: v[-1] for k, v in enc_mgr.pop_recorded().items()}

                t_max = int(enc_lens[0].item())
                for ev in utt_events:
                    t = min(int(ev["t"]), t_max - 1)
                    ctx = ev["ctx"]
                    dec_in = torch.tensor([ctx], dtype=torch.int64, device=dev)
                    dec_out = model.decoder(dec_in, need_pad=False)
                    with NeuronHookManager(
                        model,
                        record_modules=joiner_targets + ["joiner.hook_am", "joiner.hook_lm"],
                        retain_grad=False,
                    ) as j_mgr:
                        _ = model.joiner(enc_out[:, t : t + 1, :], dec_out, project_input=True)
                        j_acts = {k: v[-1] for k, v in j_mgr.pop_recorded().items()}

                    am_vec = j_acts["joiner.hook_am"].float().reshape(-1)
                    lm_vec = j_acts["joiner.hook_lm"].float().reshape(-1)
                    am_norms_by_bucket[ev["bucket"]].append(float(am_vec.norm().item()))
                    lm_norms_by_bucket[ev["bucket"]].append(float(lm_vec.norm().item()))
                    div = float((1.0 - F.cosine_similarity(am_vec, lm_vec, dim=0)).item())
                    div_by_bucket[ev["bucket"]].append(div)

                    for lname in enc_targets:
                        act_t = enc_acts[lname]
                        t_ds = min(int(t * act_t.shape[0] // max(1, t_max)), act_t.shape[0] - 1)
                        vec = act_t[t_ds, 0]
                        if ev["bucket"] in stats[lname]:
                            stats[lname][ev["bucket"]].update(vec)
                        if ev.get("stratum") == "S_VI_ACCENT" and ev.get("region") in ("North", "Central", "South"):
                            region_stats[lname][ev["region"]].update(vec)
                    for lname in joiner_targets:
                        vec = j_acts[lname].reshape(-1)
                        if ev["bucket"] in stats[lname]:
                            stats[lname][ev["bucket"]].update(vec)
                        if ev.get("stratum") == "S_VI_ACCENT" and ev.get("region") in ("North", "Central", "South"):
                            region_stats[lname][ev["region"]].update(vec)

    k_values = [int(k) for k in p_cfg["k_values"]]
    protect_q = float(p_cfg["accent_protect_quantile"])

    layer_payload: Dict[str, Any] = {}
    summary: Dict[str, Any] = {
        "model_tag": model_tag,
        "track": track,
        "layers": {},
        "am_lm_diagnostics": {},
    }

    for b in bucket_names:
        if div_by_bucket[b]:
            summary["am_lm_diagnostics"][b] = {
                "count": len(div_by_bucket[b]),
                "mean_am_norm": round(float(np.mean(am_norms_by_bucket[b])), 4),
                "mean_lm_norm": round(float(np.mean(lm_norms_by_bucket[b])), 4),
                "mean_am_lm_divergence": round(float(np.mean(div_by_bucket[b])), 4),
                "p25_divergence": round(float(np.quantile(div_by_bucket[b], 0.25)), 4),
                "p50_divergence": round(float(np.quantile(div_by_bucket[b], 0.50)), 4),
                "p75_divergence": round(float(np.quantile(div_by_bucket[b], 0.75)), 4),
            }

    for lname in all_targets:
        mu_fail = stats[lname]["CS_FAIL_PHONETIC"].mean()
        var_fail = stats[lname]["CS_FAIL_PHONETIC"].var()
        mu_all_sub = stats[lname]["CS_FAIL_ALL_SUB"].mean()
        var_all_sub = stats[lname]["CS_FAIL_ALL_SUB"].var()
        mu_pass = stats[lname]["CS_PASS"].mean()
        var_pass = stats[lname]["CS_PASS"].var()
        mu_vi = stats[lname]["VI_MONO_STEP"].mean()
        var_vi = stats[lname]["VI_MONO_STEP"].var()

        sigma_pooled = torch.sqrt(0.5 * (var_fail + var_pass))
        s_bias = (mu_fail - mu_pass) / (sigma_pooled + 1e-6)
        s_bias_all_sub = (mu_all_sub - mu_pass) / (torch.sqrt(0.5 * (var_all_sub + var_pass)) + 1e-6)
        lape_specificity = (mu_vi - mu_pass) / (torch.sqrt(0.5 * (var_vi + var_pass)) + 1e-6)

        s_causal = torch.nan_to_num(
            (causal_sum[lname] / max(1, causal_count[lname])).to(torch.float32), nan=0.0
        )
        s_causal_all_sub = torch.nan_to_num(
            (causal_all_sum[lname] / max(1, causal_all_count[lname])).to(torch.float32), nan=0.0
        )

        reg_means = torch.stack(
            [region_stats[lname][reg].mean() for reg in ("North", "Central", "South")], dim=0
        )
        accent_var = reg_means.var(dim=0, unbiased=False)
        var_thresh = torch.quantile(accent_var, protect_q)
        accent_sensitive_mask = accent_var >= var_thresh

        causal_z = (s_causal - s_causal.mean()) / (s_causal.std() + 1e-6)
        bias_z = (s_bias - s_bias.mean()) / (s_bias.std() + 1e-6)
        combined = causal_z + 0.5 * bias_z + 0.25 * (
            (lape_specificity - lape_specificity.mean()) / (lape_specificity.std() + 1e-6)
        )

        order_unfiltered = torch.argsort(combined, descending=True).tolist()
        protected_scores = combined.clone()
        protected_scores[accent_sensitive_mask] = -1e9
        order_protected = [
            int(i) for i in torch.argsort(protected_scores, descending=True).tolist() if not accent_sensitive_mask[i]
        ]

        v_steer = mu_fail - mu_pass
        v_steer_all_sub = mu_all_sub - mu_pass
        rankings_unfiltered = {str(k): order_unfiltered[:k] for k in k_values}
        rankings_protected = {str(k): order_protected[:k] for k in k_values}

        layer_payload[lname] = {
            "dim": int(mu_fail.numel()),
            "mu_fail": mu_fail,
            "mu_pass": mu_pass,
            "mu_vi": mu_vi,
            "v_steer": v_steer,
            "s_bias": s_bias,
            "s_causal": s_causal,
            "v_steer_all_sub": v_steer_all_sub,
            "s_bias_all_sub": s_bias_all_sub,
            "s_causal_all_sub": s_causal_all_sub,
            "lape_specificity": lape_specificity,
            "accent_var": accent_var,
            "accent_sensitive_mask": accent_sensitive_mask,
            "combined_score": combined,
            "rankings_unfiltered": rankings_unfiltered,
            "rankings_protected": rankings_protected,
            "n_fail_events": int(stats[lname]["CS_FAIL_PHONETIC"].n),
            "n_all_sub_events": int(stats[lname]["CS_FAIL_ALL_SUB"].n),
            "n_pass_events": int(stats[lname]["CS_PASS"].n),
            "n_vi_events": int(stats[lname]["VI_MONO_STEP"].n),
            "n_causal_events": int(causal_count[lname]),
            "n_causal_all_sub_events": int(causal_all_count[lname]),
        }

        top8 = order_unfiltered[:8]
        summary["layers"][lname] = {
            "dim": int(mu_fail.numel()),
            "n_fail_phonetic_ext": int(stats[lname]["CS_FAIL_PHONETIC"].n),
            "n_fail_all_sub": int(stats[lname]["CS_FAIL_ALL_SUB"].n),
            "n_pass": int(stats[lname]["CS_PASS"].n),
            "n_causal": int(causal_count[lname]),
            "n_accent_flagged": int(accent_sensitive_mask.sum().item()),
            "max_s_bias": round(float(s_bias.max().item()), 4),
            "max_s_causal": round(float(s_causal.max().item()), 6),
            "cos_steer_phonetic_vs_allsub": round(
                float(F.cosine_similarity(v_steer, v_steer_all_sub, dim=0).item()), 4
            ),
            "top8_neurons": [
                {
                    "idx": int(i),
                    "s_bias": round(float(s_bias[i].item()), 4),
                    "s_causal": round(float(s_causal[i].item()), 6),
                    "lape_spec": round(float(lape_specificity[i].item()), 4),
                    "accent_flagged": bool(accent_sensitive_mask[i].item()),
                }
                for i in top8
            ],
        }

    fail_divs = div_by_bucket.get("CS_FAIL_PHONETIC", [])
    vi_divs = div_by_bucket.get("VI_MONO_STEP", [])
    if fail_divs and vi_divs:
        candidate_thresholds = sorted(
            {
                round(float(np.quantile(vi_divs, 0.70)), 3),
                round(float(np.quantile(vi_divs, 0.85)), 3),
                round(float(np.quantile(fail_divs, 0.25)), 3),
                round(float(np.quantile(fail_divs, 0.50)), 3),
            }
        )
    else:
        candidate_thresholds = [0.6, 0.8, 1.0]
    summary["candidate_gate_thresholds"] = candidate_thresholds

    pt_path = out_dir / "neuron_scores.pt"
    torch.save(
        {
            "model_tag": model_tag,
            "track": track,
            "layers": layer_payload,
            "candidate_gate_thresholds": candidate_thresholds,
            "am_lm_diagnostics": summary["am_lm_diagnostics"],
        },
        str(pt_path),
    )
    (out_dir / "neuron_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[{model_tag}/{track}] Saved neuron scores -> {pt_path}")

    if track == "track_b":
        mig_path = _compute_circuit_migration(probe_root, layer_payload, suffix=suffix)
        if mig_path is not None:
            print(f"[{model_tag}/{track}] Saved circuit migration -> {mig_path}")

    return pt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--model-tag", choices=["vietnote78", "gipformer15"], default="vietnote78")
    parser.add_argument("--track", choices=["track_a", "track_b"], required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--run-tag", type=str, default="")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    score_neurons(args.model_tag, args.track, args.checkpoint, cfg, device=args.device, run_tag=args.run_tag)


if __name__ == "__main__":
    main()
