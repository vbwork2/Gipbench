"""Dựng hỗn hợp VE05w (TODO_pro lịch 1 tuần, mục 4.1 / 5.1): hỗn hợp VE03-A cộng nhãn giả hợp nhất
(Gipformer cho tiếng Việt, Whisper cho span Anh, VietNote chỉ bỏ phiếu) trên lời nói tự nhiên chưa dùng.

Thay đổi so với conventional_real_cs_local (VE02 / VE03-A):
  - Bỏ DataHive khỏi train (luật L1: DataHive dev dùng được làm bộ quyết định).
  - Thêm nhóm `fused_natural` từ các pool nhãn giả (vd VietSpeech mới, distill_vss gán lại nhãn). Bỏ câu chứa
    thuật ngữ giữ riêng (reserved_terms_v1) trước khi qua leak gate của VE04.
  - Không dùng code_switch_OM, ViMD train, Bud500 train (L1).

  python scripts/dataset/build_ve05w_mixture.py --fused data/work/vietnote/pro/pools/fused_vietspeech \
      --fused data/work/vietnote/pro/pools/fused_distill_vss --name ve05w_fused --epoch-hours 20
"""
import argparse
import json
import sys
from pathlib import Path

from gipbench.core import release as R
from gipbench.core.decontam import find_terms_in_texts, read_lines
from gipbench.core.manifest import read_jsonl
from gipbench.core.paths import REPO
from gipbench.dataset.release.clean_pool import near_hits

sys.path.insert(0, str(REPO / "scripts/dataset"))
from build_ve04_mixtures import EVAL_DIR, RESERVED_PATH, _load_pool_rows, _materialize_mixture  # noqa: E402

REF_RELEASES = ("bench/general-v1.0", "bench/code-switch-v1.0", "bench/code-switch-v1.1", "bench/cs-ggroup-v1.0",
                "bench/external-v1.0", "bench/external-v1.1", "dev/dev_v2_vi@1", "dev/dev_interim_cs@1")


def drop_near_dups(rows, threshold=0.6):
    """Bỏ câu pool gần trùng text (Jaccard shingle >= threshold) với bench / dev khoá, cùng tham chiếu như leak gate."""
    refs = [(bn, read_jsonl(str(R.resolve(bn).manifest))) for bn in REF_RELEASES]
    refs.append(("dev_diag_cs_source_disjoint", read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl"))))
    refs.append(("dev_diag_datahive_conv_vi", read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl"))))
    hits = near_hits(rows, refs, threshold)
    for i in sorted(hits):
        print(f"bỏ câu gần trùng {rows[i]['id']} ({sorted(hits[i])}): {rows[i].get('text_tagged', '')[:80]}", flush=True)
    return [r for i, r in enumerate(rows) if i not in hits], len(hits)


def load_fused(pool_dir: Path):
    rows = read_jsonl(str(pool_dir / "manifest.jsonl"))
    reserved = set(read_lines(str(RESERVED_PATH)))
    keep, dropped = [], 0
    for r in rows:
        if find_terms_in_texts(reserved, [r.get("text_tagged") or r.get("text") or ""]):
            dropped += 1
            continue
        if not Path(r["_audio_path"]).is_file():
            raise FileNotFoundError(r["_audio_path"])
        r["mix_source"] = pool_dir.name
        r["mix_category"] = "fused_natural"
        keep.append(r)
    print(f"{pool_dir.name}: {len(keep)} câu giữ, {dropped} câu bỏ vì thuật ngữ giữ riêng", flush=True)
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fused", action="append", default=[], help="thư mục pool nhãn giả (có manifest.jsonl)")
    ap.add_argument("--name", default="ve05w_fused")
    ap.add_argument("--epoch-hours", type=float, default=20.0)
    ap.add_argument("--w-cs-vss", type=float, default=0.10)
    ap.add_argument("--w-cs-vim", type=float, default=0.10)
    ap.add_argument("--w-vi-conv", type=float, default=0.10)
    ap.add_argument("--w-vi-read", type=float, default=0.20)
    ap.add_argument("--w-fused", type=float, default=0.50)
    ap.add_argument("--max-views", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    vss = _load_pool_rows("vss_cs_clean_tierA", "intra_sentence_cs")
    vim = _load_pool_rows("core_real_cs_vimedcss", "intra_sentence_cs")
    vi_conv = _load_pool_rows("core_vi_conv_vietspeech", "vi_conv") + _load_pool_rows("core_vi_conv_vivoice", "vi_conv")
    vi_read = _load_pool_rows("core_vi_read_replay_4h", "vi_read")
    fused = []
    for d in args.fused:
        fused += load_fused(REPO / d)
    seen = {r["audio_sha256"] for r in vss + vim + vi_conv + vi_read}
    fused = [r for r in fused if r["audio_sha256"] not in seen]  # không đếm hai lần audio đã có trong nhóm khác
    fused, n_near = drop_near_dups(fused)
    groups = [
        ("cs_vss", vss, args.w_cs_vss),
        ("cs_vim", vim, args.w_cs_vim),
        ("vi_conv", vi_conv, args.w_vi_conv),
        ("vi_read", vi_read, args.w_vi_read),
        ("fused_natural", fused, args.w_fused),
    ]
    ver = _materialize_mixture(args.name, groups, epoch_hours=args.epoch_hours, max_views=args.max_views,
                               seed=args.seed)
    ver.update(groups={g: {"rows": len(rs), "weight": w} for g, rs, w in groups}, fused_sources=args.fused,
               excluded_by_rule=["datahive (L1)", "code_switch_OM (L1)", "ViMD train", "Bud500 train"],
               fused_near_dup_dropped=n_near)
    out = REPO / "data/work/vietnote/corpus/mixtures" / args.name / "verification.json"
    out.write_text(json.dumps(ver, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: ver[k] for k in ("rows", "unique_audio_sha256", "total_hours")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
