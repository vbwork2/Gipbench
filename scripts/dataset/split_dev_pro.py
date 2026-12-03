#!/usr/bin/env python3
"""Tách dev thành nửa `select` (chọn checkpoint / ngưỡng) và `report` (đọc một lần) cho TODO_pro (L1, mục 3.1 và 3.4).

  vi: dev_v2_vi@1 -> 50/50 theo speaker_cluster, phân tầng theo vùng × dải thời lượng (cụm theo vùng / dải của câu
      đầu tiên trong cụm, theo thứ tự id).
  cs: 130 câu không phải y khoa của dev_diag_cs_source_disjoint (OM + DataHive) -> ~60/40 theo `source`
      (video YouTube hoặc cuộc gọi). 72 câu ViMedCSS để riêng làm lát chẩn đoán y khoa (cùng dataset với train).
      Nhãn hiện CHƯA nghe duyệt (OM: YouTube + ASR v5 + Gemini, LLM hợp nhất; DataHive: Qwen3 + Whisper), nên mọi
      số trên bản v0 chỉ là khói.

  python scripts/dataset/split_dev_pro.py vi --out data/work/vietnote/pro/dev
  python scripts/dataset/split_dev_pro.py cs --out data/work/vietnote/pro/dev

Ghi manifest mới (đường dẫn audio tính lại theo thư mục ra) và <tên>.lock.json (id, sha256, thống kê, seed).
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from gipbench.core.manifest import duration_band as band, read_jsonl, rebase_row as rebase
from gipbench.core.paths import REPO

VI_SRC = "data/releases/dev/dev_v2_vi@1/manifest.jsonl"
CS_SRC = "data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl"


def h(s: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}:{s}".encode("utf-8")).hexdigest()


def write(out_dir: Path, name: str, rows: list, extra: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.jsonl"
    p.write_text("".join(json.dumps(rebase(r, out_dir), ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    lock = {"name": name, "manifest": str(p.relative_to(REPO)).replace(os.sep, "/"), "manifest_sha256": sha,
            "n_utt": len(rows), "hours": round(sum(float(r.get("duration") or 0) for r in rows) / 3600, 4),
            "ids_sha256": hashlib.sha256("\n".join(sorted(r["id"] for r in rows)).encode()).hexdigest(), **extra}
    (out_dir / f"{name}.lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{name}: {len(rows)} câu, {lock['hours']} giờ -> {p}")
    return lock


def split_vi(out_dir: Path, seed: int):
    rows = read_jsonl(str(REPO / VI_SRC))
    clusters = defaultdict(list)
    for r in rows:
        clusters[r.get("speaker_cluster") or r["id"]].append(r)
    strata = defaultdict(list)
    for c, rs in clusters.items():
        first = sorted(rs, key=lambda x: x["id"])[0]
        strata[(first.get("region"), band(first.get("duration")))].append(c)
    assign = {}
    for key in sorted(strata, key=str):
        cs = sorted(strata[key], key=lambda c: h(c, seed))
        # luân phiên theo số câu để hai nửa gần bằng nhau về số câu trong từng tầng
        tot = {"select": 0, "report": 0}
        for c in cs:
            side = "select" if tot["select"] <= tot["report"] else "report"
            assign[c] = side
            tot[side] += len(clusters[c])
    sel = [r for r in rows if assign[r.get("speaker_cluster") or r["id"]] == "select"]
    rep = [r for r in rows if assign[r.get("speaker_cluster") or r["id"]] == "report"]
    for name, part in (("dev_v2_vi_select", sel), ("dev_v2_vi_report", rep)):
        stats = {"by_region": dict(Counter(r.get("region") for r in part)),
                 "by_band": dict(Counter(band(r.get("duration")) for r in part)),
                 "n_clusters": len({r.get("speaker_cluster") for r in part})}
        write(out_dir, name, part, {"source": VI_SRC, "split_unit": "speaker_cluster", "seed": seed,
                                    "stratify": "region x duration band", **stats})
    inter = {r.get("speaker_cluster") for r in sel} & {r.get("speaker_cluster") for r in rep}
    assert not inter, f"cụm người nói nằm ở cả hai nửa: {sorted(inter)[:5]}"


def split_cs(out_dir: Path, seed: int, frac: float):
    rows = read_jsonl(str(REPO / CS_SRC))
    med = [r for r in rows if r.get("diag_source_group") == "vimedcss_medical_candidates"]
    non = [r for r in rows if r.get("diag_source_group") != "vimedcss_medical_candidates"]
    by_src = defaultdict(list)
    for r in non:
        by_src[r.get("source") or r["id"]].append(r)
    srcs = sorted(by_src, key=lambda s: h(s, seed))
    target = frac * len(non)
    sel, rep = [], []
    for s in srcs:
        (sel if len(sel) + len(by_src[s]) / 2 <= target else rep).extend(by_src[s])
    for name, part in (("dev_cs_v0_select", sel), ("dev_cs_v0_report", rep)):
        stats = {"by_group": dict(Counter(r.get("diag_source_group") for r in part)),
                 "by_domain": dict(Counter(r.get("domain") for r in part)),
                 "n_sources": len({r.get("source") for r in part}),
                 "human_verified": sum(bool(r.get("human_verified")) for r in part),
                 "note": "nhãn chưa nghe duyệt: chỉ dùng làm khói cho tới khi có bản _verified"}
        write(out_dir, name, part, {"source": CS_SRC, "split_unit": "source", "seed": seed, **stats})
    write(out_dir, "dev_med_diag72", med, {"source": CS_SRC, "note": "lát chẩn đoán y khoa, cùng dataset ViMedCSS với "
                                                                     "train: không dùng để quyết định (L1)",
                                           "human_verified": sum(bool(r.get("human_verified")) for r in med)})
    inter = {r.get("source") for r in sel} & {r.get("source") for r in rep}
    assert not inter, f"nguồn nằm ở cả hai nửa: {sorted(inter)[:5]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["vi", "cs"])
    ap.add_argument("--out", default="data/work/vietnote/pro/dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=0.6, help="tỉ lệ câu vào nửa select (chỉ với cs)")
    args = ap.parse_args()
    out = REPO / args.out
    if args.kind == "vi":
        split_vi(out, args.seed)
    else:
        split_cs(out, args.seed, args.frac)


if __name__ == "__main__":
    main()
