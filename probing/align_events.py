"""Phase 3.1 (Iter 2): Decode Probing Set, expand CS_FAIL_PHONETIC taxonomy, and export top-30 errors."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.backbone_loader import (
    encode_text_for_model,
    get_fbank_extractor,
    greedy_decode_utterance,
    load_audio_16k,
    load_backbone_model,
)
from probing.data_utils import (
    levenshtein_align,
    load_experiment_config,
    load_split,
    normalize_words,
    parse_reference_words,
)
from probing.vi_lexicon import classify_cs_error


def map_hyp_tokens_to_word_spans(
    token_ids: List[int],
    token_frames: List[int],
    sp,
) -> List[Dict[str, Any]]:
    """Group emitted BPE tokens into normalized hypothesis words with exact (t, u) spans."""
    raw_groups: List[Dict[str, Any]] = []
    cur_pieces: List[str] = []
    cur_tids: List[int] = []
    cur_frames: List[int] = []
    cur_u: List[int] = []

    for u, (tid, frame_t) in enumerate(zip(token_ids, token_frames)):
        piece = sp.id_to_piece(int(tid))
        starts_word = piece.startswith("\u2581") or (not raw_groups and not cur_pieces)
        if starts_word and cur_pieces:
            raw_groups.append(
                {
                    "raw": "".join(cur_pieces).replace("\u2581", ""),
                    "tids": cur_tids,
                    "frames": cur_frames,
                    "u_indices": cur_u,
                }
            )
            cur_pieces, cur_tids, cur_frames, cur_u = [], [], [], []
        cur_pieces.append(piece)
        cur_tids.append(int(tid))
        cur_frames.append(int(frame_t))
        cur_u.append(u)

    if cur_pieces:
        raw_groups.append(
            {
                "raw": "".join(cur_pieces).replace("\u2581", ""),
                "tids": cur_tids,
                "frames": cur_frames,
                "u_indices": cur_u,
            }
        )

    word_spans: List[Dict[str, Any]] = []
    for grp in raw_groups:
        words = normalize_words(grp["raw"])
        for w in words:
            word_spans.append(
                {
                    "word": w,
                    "t": grp["frames"][0],
                    "u": grp["u_indices"][0],
                    "first_token_id": grp["tids"][0],
                    "token_ids": grp["tids"],
                    "frames": grp["frames"],
                }
            )
    return word_spans


def align_and_tag_utterance(
    row: Dict[str, Any],
    decode_out,
    sp,
    audit_cfg: Dict[str, Any],
    blank_id: int,
    max_blank_steps: int,
    rng: random.Random,
    error_pairs: Counter,
    cs_sub_buckets: Counter,
) -> List[Dict[str, Any]]:
    """Tag decoding events into CS_FAIL_PHONETIC (extended), CS_FAIL_SUBWORD_EN, CS_PASS, VI_MONO_STEP, BLANK_STEP."""
    token_taxonomy = audit_cfg.get("token_taxonomy")
    ref_pairs = parse_reference_words(row)
    ref_words = [w for w, _ in ref_pairs]
    hyp_spans = map_hyp_tokens_to_word_spans(decode_out.token_ids, decode_out.token_frames, sp)
    hyp_words = [s["word"] for s in hyp_spans]

    _, _, _, ops = levenshtein_align(ref_words, hyp_words)
    events: List[Dict[str, Any]] = []

    stratum = row.get("stratum", "")
    region = row.get("region", "unk")

    for idx, (r_idx, h_idx, op) in enumerate(ops):
        if r_idx is None:
            continue
        ref_word, is_en = ref_pairs[r_idx]
        if is_en:
            if op == "DEL" or h_idx is None:
                cs_sub_buckets["CS_FAIL_DELETION"] += 1
                error_pairs[(ref_word, "<DEL>", "CS_FAIL_DELETION")] += 1
                continue

            span = hyp_spans[h_idx]
            t_frame = int(span["t"])
            u_step = int(span["u"])
            ctx = list(decode_out.trace[t_frame].ctx) if t_frame < len(decode_out.trace) else [-1, blank_id]

            if op == "OK":
                cs_sub_buckets["CS_PASS"] += 1
                events.append(
                    {
                        "utt_id": row["id"],
                        "audio": row["audio"],
                        "stratum": stratum,
                        "region": region,
                        "bucket": "CS_PASS",
                        "sub_bucket": "CS_PASS",
                        "t": t_frame,
                        "u": u_step,
                        "ctx": ctx,
                        "ref_word": ref_word,
                        "hyp_word": span["word"],
                        "emitted_id": int(span["first_token_id"]),
                    }
                )
            elif op == "SUB":
                cand_words = [span["word"]]
                for nb in (idx - 1, idx + 1):
                    if 0 <= nb < len(ops) and ops[nb][2] == "INS" and ops[nb][1] is not None:
                        cand_words.append(hyp_spans[ops[nb][1]]["word"])
                cs_cls = classify_cs_error(ref_word, cand_words, sp=sp, token_taxonomy=token_taxonomy)
                cs_sub_buckets[cs_cls] += 1
                hyp_disp = " ".join(cand_words)
                error_pairs[(ref_word, hyp_disp, cs_cls)] += 1

                ref_bpe = encode_text_for_model(sp, ref_word, audit_cfg)
                if not ref_bpe:
                    continue

                if cs_cls in ("CS_FAIL_PHONETIC_ACCENTED", "CS_FAIL_PHONETIC_UNACCENTED"):
                    events.append(
                        {
                            "utt_id": row["id"],
                            "audio": row["audio"],
                            "stratum": stratum,
                            "region": region,
                            "bucket": "CS_FAIL_PHONETIC",
                            "sub_bucket": cs_cls,
                            "t": t_frame,
                            "u": u_step,
                            "ctx": ctx,
                            "ref_word": ref_word,
                            "hyp_word": hyp_disp,
                            "y_vi_wrong": int(span["first_token_id"]),
                            "y_en_true": int(ref_bpe[0]),
                        }
                    )
                elif cs_cls == "CS_FAIL_SUBWORD_EN":
                    events.append(
                        {
                            "utt_id": row["id"],
                            "audio": row["audio"],
                            "stratum": stratum,
                            "region": region,
                            "bucket": "CS_FAIL_SUBWORD_EN",
                            "sub_bucket": cs_cls,
                            "t": t_frame,
                            "u": u_step,
                            "ctx": ctx,
                            "ref_word": ref_word,
                            "hyp_word": hyp_disp,
                            "y_vi_wrong": int(span["first_token_id"]),
                            "y_en_true": int(ref_bpe[0]),
                        }
                    )
        else:
            if op == "OK" and h_idx is not None:
                span = hyp_spans[h_idx]
                t_frame = int(span["t"])
                u_step = int(span["u"])
                ctx = list(decode_out.trace[t_frame].ctx) if t_frame < len(decode_out.trace) else [-1, blank_id]
                events.append(
                    {
                        "utt_id": row["id"],
                        "audio": row["audio"],
                        "stratum": stratum,
                        "region": region,
                        "bucket": "VI_MONO_STEP",
                        "sub_bucket": "VI_MONO_STEP",
                        "t": t_frame,
                        "u": u_step,
                        "ctx": ctx,
                        "ref_word": ref_word,
                        "hyp_word": span["word"],
                        "emitted_id": int(span["first_token_id"]),
                    }
                )

    blank_traces = [tr for tr in decode_out.trace if tr.emitted_id == blank_id]
    if blank_traces:
        sampled = (
            blank_traces
            if len(blank_traces) <= max_blank_steps
            else rng.sample(blank_traces, max_blank_steps)
        )
        for tr in sampled:
            events.append(
                {
                    "utt_id": row["id"],
                    "audio": row["audio"],
                    "stratum": stratum,
                    "region": region,
                    "bucket": "BLANK_STEP",
                    "sub_bucket": "BLANK_STEP",
                    "t": int(tr.t),
                    "u": int(tr.u),
                    "ctx": list(tr.ctx),
                    "emitted_id": blank_id,
                }
            )
    return events


def run_align_events(
    model_tag: str,
    track: str,
    checkpoint: Optional[Path],
    cfg: Dict[str, Any],
    device: str = "cuda",
    max_blank_steps: int = 4,
    run_tag: str = "",
) -> Path:
    m_entry = cfg["models"][model_tag]
    m_cfg = cfg["model"]
    suffix = f"_{run_tag}" if run_tag else ""
    probing_path = REPO_ROOT / cfg["splits"]["output_dir"] / "probing.jsonl"
    probing_rows = load_split(probing_path)

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    ckpt = checkpoint or (
        m_entry["checkpoint_path"]
        if track == "track_a"
        else (REPO_ROOT / cfg["training"]["output_dir"] / model_tag / f"checkpoints/deep_joiner{suffix}_best.pt")
    )
    model, sp, audit_cfg = load_backbone_model(
        model_tag=model_tag,
        track=track,
        checkpoint=ckpt,
        audit_path=m_entry["audit_path"],
        device=dev,
    )
    model.eval()
    fbank = get_fbank_extractor(dev)
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])

    rng = random.Random(int(cfg["seed"]))
    all_events: List[Dict[str, Any]] = []
    error_pairs: Counter = Counter()
    cs_sub_buckets: Counter = Counter()

    for row in probing_rows:
        wav = load_audio_16k(REPO_ROOT / row["audio"])
        out = greedy_decode_utterance(
            model,
            fbank,
            wav,
            sp,
            dev,
            blank_id=blank_id,
            context_size=ctx_size,
            return_trace=True,
        )
        all_events.extend(
            align_and_tag_utterance(
                row,
                out,
                sp,
                audit_cfg,
                blank_id=blank_id,
                max_blank_steps=max_blank_steps,
                rng=rng,
                error_pairs=error_pairs,
                cs_sub_buckets=cs_sub_buckets,
            )
        )

    probe_root = REPO_ROOT / cfg["probing"]["output_dir"] / model_tag
    track_dir_name = f"{track}{suffix}" if (suffix and track == "track_b") else track
    out_dir = probe_root / track_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "events.jsonl"
    events_path.write_text(
        "\n".join(json.dumps(ev, ensure_ascii=False) for ev in all_events) + "\n",
        encoding="utf-8",
    )

    counts = dict(Counter(ev["bucket"] for ev in all_events))
    sub_counts = dict(cs_sub_buckets)
    by_stratum = {}
    for s in ("S_VI_ACCENT", "S_EN_VI_ACCENT", "S_CS_MIX"):
        by_stratum[s] = dict(Counter(ev["bucket"] for ev in all_events if ev["stratum"] == s))
    summary = {
        "model_tag": model_tag,
        "track": track,
        "run_tag": run_tag,
        "total_events": len(all_events),
        "counts": counts,
        "cs_sub_buckets": sub_counts,
        "by_stratum": by_stratum,
    }
    (out_dir / "event_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    top30_path = probe_root / (f"cs_error_top30{suffix}.json" if suffix else "cs_error_top30.json")
    if not top30_path.is_file() and (probe_root / "cs_error_top30.json").is_file():
        top30_data = json.loads((probe_root / "cs_error_top30.json").read_text(encoding="utf-8"))
    else:
        top30_data = json.loads(top30_path.read_text(encoding="utf-8")) if top30_path.is_file() else {}
    top30_data[track] = {
        "cs_sub_buckets": sub_counts,
        "top30_errors": [
            {"ref": r, "hyp": h, "bucket": b, "count": int(c)}
            for (r, h, b), c in error_pairs.most_common(30)
        ],
    }
    top30_path.write_text(json.dumps(top30_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[{model_tag}/{track}] Aligned {len(all_events)} events -> {events_path} | "
        f"counts={counts} | cs_sub_buckets={sub_counts}"
    )
    return events_path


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
    run_align_events(
        args.model_tag, args.track, args.checkpoint, cfg, device=args.device, run_tag=args.run_tag
    )


if __name__ == "__main__":
    main()
