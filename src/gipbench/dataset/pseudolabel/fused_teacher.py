#!/usr/bin/env python3
"""Nhãn giả hợp nhất cho fine-tune VietNote (TODO_pro mục 4.1 / 5.1).

Khung tiếng Việt: Gipformer 1.5 (teacher mạnh nhất cho tiếng Việt phổ thông trên dev_v2_vi). Span tiếng Anh: Whisper
large-v3, ghép bằng gipbench.infer.hybrid.fuse_conf_splice (cùng cổng tin cậy / thời gian của hybrid v2). VietNote
gốc chỉ BỎ PHIẾU, không làm nguồn chữ (VE01 cho thấy để model tự gán nhãn cho chính nó sinh nhãn rác).

Giữ một câu khi:
  - WER(Gipformer, VietNote) <= max_wer_vn (đồng thuận tiếng Việt);
  - MỌI span Anh của nhãn (ghép từ Whisper hoặc Gipformer tự viết) được VietNote "bỏ phiếu": đoạn VietNote căn vào
    span trùng span sau chuẩn hoá, hoặc giống khung ký tự >= min_span_sim (VietNote gốc hay Việt hoá từ Anh, vd
    "cờ líp" ~ "clip", nên không đòi trùng);
  - không có cờ chặn của Whisper (câu rác, lặp, chữ ngoài Latin) nếu câu có gọi Whisper;
  - min_dur <= thời lượng <= max_dur.
WER(nhãn, VietNote) chỉ ghi lại, không lọc: lọc theo nó loại oan câu CS ghép đúng (01/12).
Câu Gipformer thiếu token info thì KHÔNG ghép (fuse_conf_splice sẽ rơi về align_splice không cổng), đếm trong report.

Pool có nhãn gốc (vd VietSpeech: label_source human_or_upstream_unverified) thì truyền --upstream-field text_tagged:
nhãn hợp nhất làm bộ lọc, giữ câu khi WER(nhãn gốc, nhãn hợp nhất) <= --max-wer-upstream; nhãn ra LUÔN là nhãn gốc (01/12: nhãn
gốc VietSpeech khớp Gipformer WER trung bình 4,3%; ở 101 câu có ghép Whisper, nhãn gốc phần lớn đã viết đúng tên Anh,
còn nhãn hợp nhất mang lỗi Việt của Gipformer, vd "chinh phạt" -> "trinh phạt", mất "sang syria", "joel" -> "joe").

  python -m gipbench.dataset.pseudolabel.fused_teacher --manifest <audio.jsonl> --gip <gip_tokens.jsonl> \
      --vn <vn_tokens.jsonl> [--wh <whisper_words.jsonl>] --out <pool_dir> [--cfg-json '{...}']
Ra <pool_dir>/manifest.jsonl (mọi câu giữ lại, có text, text_tagged, label_source, các trường đồng thuận) và
<pool_dir>/report.json (số câu / giờ giữ, loại theo lý do).
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from gipbench.core.align import align
from gipbench.core.manifest import read_jsonl, rebase_row
from gipbench.core.paths import REPO
from gipbench.core.scoring import en_like
from gipbench.core.textnorm import basic_tokens
from gipbench.infer.hybrid import fuse_conf_splice, load_hybrid_cfg, skeleton_similarity, vn_words

CFG_YAML = REPO / "configs/research/pro/hybrid_conf_splice.yaml"


def wer(ref_toks, hyp_toks) -> float:
    if not ref_toks:
        return 0.0 if not hyp_toks else 1.0
    return sum(o[0] != "C" for o in align(ref_toks, hyp_toks)) / len(ref_toks)


def _contiguous_spans(indices):
    spans = []
    for j in indices:
        if spans and spans[-1][1] == j:
            spans[-1][1] = j + 1
        else:
            spans.append([j, j + 1])
    return [tuple(s) for s in spans]


def spliced_spans(backbone_toks, label_toks):
    """Các đoạn [i0, i1) liên tiếp của nhãn gồm token en_like không có ở khung (tức lấy từ Whisper)."""
    new = sorted(j for op, _, j in align(backbone_toks, label_toks) if op in ("S", "I") and en_like(label_toks[j]))
    return _contiguous_spans(new)


def en_runs(label_toks):
    """Các đoạn [i0, i1) liên tiếp gồm token en_like của nhãn (span Anh, kể cả span Gipformer tự viết)."""
    return _contiguous_spans([j for j, t in enumerate(label_toks) if en_like(t)])


def vn_segment(label_toks, vn_toks, span):
    """Token VietNote căn vào span của nhãn (khớp / thay thế trong span, cộng token chèn ở trong hoặc sát span)."""
    i0, i1 = span
    seg, pos = [], 0  # pos: chỉ số token nhãn kế tiếp
    for op, i, j in align(label_toks, vn_toks):
        if op == "I":
            if i0 <= pos <= i1:
                seg.append(vn_toks[j])
            continue
        if op in ("C", "S") and i0 <= i < i1:
            seg.append(vn_toks[j])
        pos = i + 1
    return seg


def span_votes(label_toks, vn_toks, spans, min_sim):
    """Mỗi span: (span text, đoạn VietNote, đồng ý?) — đồng ý khi trùng hoặc giống khung ký tự >= min_sim."""
    out = []
    for s in spans:
        span, seg = label_toks[s[0]:s[1]], vn_segment(label_toks, vn_toks, s)
        ok = seg == span or (bool(seg) and skeleton_similarity(seg, span) >= min_sim)
        out.append((" ".join(span), " ".join(seg), ok))
    return out


def tag_en(label_toks, backbone_toks):
    """Gắn <en> cho token en_like có trong nhãn mà khung Gipformer không có (span lấy từ Whisper), cộng token
    en_like mà Gipformer đã viết đúng chính tả Anh."""
    out, run = [], []
    for t in label_toks:
        if en_like(t):
            run.append(t)
            continue
        if run:
            out.append("<en>" + " ".join(run) + "</en>")
            run = []
        out.append(t)
    if run:
        out.append("<en>" + " ".join(run) + "</en>")
    return " ".join(out)


def _process_row(r, gip, vn, wh, cfg, args, out_dir: Path, drop_info: Counter):
    """Lọc và hợp nhất nhãn giả cho một câu; trả (row_or_None, drop_reason_or_None, spliced)."""
    dur = float(r.get("duration") or 0)
    if not (args.min_dur <= dur <= args.max_dur):
        return None, "duration", False
    g, v = gip.get(r["id"]), vn.get(r["id"])
    if g is None or v is None:
        return None, "missing_teacher", False
    g_toks, v_toks = basic_tokens(g["hyp"]), basic_tokens(v["hyp"])
    if not g_toks:
        return None, "empty_backbone", False
    label_text, log = g["hyp"], {"splices": 0, "guard_reason": None}
    if r["id"] in wh and vn_words(g) is None:
        drop_info["no_token_info_unspliced"] += 1  # không bỏ câu, chỉ không ghép
    elif r["id"] in wh:
        label_text, log = fuse_conf_splice(g, wh[r["id"]], cfg)
        if log.get("guard_reason"):
            return None, "whisper_guard", False
    lab = basic_tokens(label_text)
    w_gv, w_lv = wer(g_toks, v_toks), wer(lab, v_toks)
    if w_gv > args.max_wer_vn:
        return None, "disagree_vietnote", False
    votes = span_votes(lab, v_toks, en_runs(lab), args.min_span_sim)
    if not all(ok for _, _, ok in votes):
        return None, "en_span_disagree", False
    source, w_up = args.label_source, None
    if args.upstream_field:
        up = basic_tokens(re.sub(r"</?en>", " ", r.get(args.upstream_field) or ""))
        w_up = wer(up, lab) if up else 1.0
        if w_up > args.max_wer_upstream:
            return None, "disagree_upstream", False
        lab, source = up, f"{r.get('label_source', 'upstream')}+agree(gip15|vn78)"
        votes = span_votes(lab, v_toks, en_runs(lab), args.min_span_sim)
    row = rebase_row(r, out_dir)
    if args.upstream_field:
        row["text_upstream"] = r.get(args.upstream_field)
    row.update(text=" ".join(lab), text_tagged=tag_en(lab, g_toks), label_source=source,
               pseudo={"wer_gip_vn": round(w_gv, 4), "wer_label_vn": round(w_lv, 4),
                       "wer_upstream_fused": None if w_up is None else round(w_up, 4),
                       "splices": log.get("splices", 0), "whisper": r["id"] in wh,
                       "en_spans": [[s, v_seg] for s, v_seg, _ in votes], "vetoes": log.get("vetoes", {})},
               utterance_type="intra_sentence_cs" if any(en_like(t) for t in lab) else "vi_only")
    return row, None, log.get("splices", 0) > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gip", required=True, help="token info của Gipformer (decode_vietnote_tokens.py)")
    ap.add_argument("--vn", required=True, help="token info của VietNote gốc")
    ap.add_argument("--wh", help="Whisper có word timestamps (chỉ cần cho câu nghi có từ Anh)")
    ap.add_argument("--cfg-json", help="ghi đè cấu hình ghép")
    ap.add_argument("--max-wer-vn", type=float, default=0.20)
    ap.add_argument("--min-span-sim", type=float, default=0.50)
    ap.add_argument("--upstream-field", help="trường nhãn gốc của pool (vd text_tagged); bỏ trống = pool không có nhãn")
    ap.add_argument("--max-wer-upstream", type=float, default=0.15)
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=30.0)
    ap.add_argument("--label-source", default="pseudo:fused(gip15|vn78|fw_large_v3)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_hybrid_cfg(CFG_YAML, overrides=json.loads(args.cfg_json) if args.cfg_json else None)
    rows = read_jsonl(args.manifest)
    gip = {r["id"]: r for r in read_jsonl(args.gip)}
    vn = {r["id"]: r for r in read_jsonl(args.vn)}
    wh = {r["id"]: r for r in read_jsonl(args.wh)} if args.wh else {}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    kept, drop, drop_info = [], Counter(), Counter()
    spliced_utts = 0
    for r in rows:
        row, reason, spliced = _process_row(r, gip, vn, wh, cfg, args, out_dir, drop_info)
        if reason is not None:
            drop[reason] += 1
        else:
            kept.append(row)
            spliced_utts += int(spliced)
    (out_dir / "manifest.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept),
                                            encoding="utf-8")
    rep = {"input_rows": len(rows), "kept_rows": len(kept),
           "kept_hours": round(sum(float(x.get("duration") or 0) for x in kept) / 3600, 4),
           "kept_cs_rows": sum(x["utterance_type"] == "intra_sentence_cs" for x in kept),
           "spliced_utts": spliced_utts, "dropped": dict(drop), "cfg": cfg, "max_wer_vn": args.max_wer_vn,
           "min_span_sim": args.min_span_sim, "info": dict(drop_info), "upstream_field": args.upstream_field,
           "max_wer_upstream": args.max_wer_upstream,
           "label_sources": dict(Counter(x["label_source"] for x in kept)),
           "inputs": {"manifest": args.manifest, "gip": args.gip, "vn": args.vn, "wh": args.wh}}
    (out_dir / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("input_rows", "kept_rows", "kept_hours", "kept_cs_rows", "spliced_utts",
                                          "dropped")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
