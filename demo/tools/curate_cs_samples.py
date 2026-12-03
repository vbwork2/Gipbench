"""Chọn câu code-switch cho demo và xuất transcript tính sẵn của các hệ.

Chỉ đọc hai bộ CS có license cho phép phát lại: C1 `cs_ggroup_v1` (G-Group, CC-BY-NC-4.0) và lát video chưa gặp
của C0 `code_switch_v1_1` (ViMedCSS hard, CC-BY-4.0). Không đọc dev OM/VSS (license chưa rõ) và không đọc E0.

Luật chọn (tất định, không xếp hạng theo việc hệ nào thắng):
  1. Lọc: >= 2 span <en>, 3-10 giây, băng thông >= 6.5 kHz, Whisper không nghi im lặng, audio không vỡ tiếng.
  2. Clip phải "phân biệt được": ít nhất một hệ hiển thị trượt ít nhất một thuật ngữ.
  3. Độ rõ = trung bình WER đơn giản của hai hệ độc lập với VietNote (Gipformer 1.5, Whisper large-v3) so với
     nhãn, cộng SNR ước lượng. Lấy theo thứ tự độ rõ, tối đa 2 câu mỗi miền C1 và 2 câu C0 (khác video).

WER ở đây chỉ để xếp hạng độ rõ, không phải số báo cáo (scorer khoá L7 không bị đụng tới).

Chạy từ gốc repo:  py -3.11 demo/tools/curate_cs_samples.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "demo"
W = REPO / "data" / "work" / "vietnote"
PRO = W / "pro" / "final"

SETS = {
    "c1": {
        "manifest": REPO / "data/benchmarks/cs_ggroup_v1/manifest.jsonl",
        "dataset": "G-Group CS (C1)",
        "license": "CC-BY-NC-4.0",
    },
    "c0": {
        "manifest": REPO / "data/benchmarks/code_switch_v1_1/manifest.jsonl",
        "dataset": "ViMedCSS hard (C0, video chưa gặp)",
        "license": "CC-BY-4.0",
    },
}

# id hệ -> (nhãn, mô tả, loại, {bộ: file hyps}). Thứ tự = thứ tự hiển thị. Theo luật L8, hệ một model và hệ hybrid
# đứng thành hai nhóm riêng.
SYSTEMS = {
    "base": ("VietNote gốc", "Zipformer 78M · offline FP32", "single", {
        "c1": PRO / "tokens/base/c1.jsonl", "c0": PRO / "tokens/base/c0.jsonl"}),
    "gip15": ("GipFormer 1.5", "Zipformer 68M · offline FP32", "single", {
        "c1": PRO / "tokens/gip15/c1.jsonl", "c0": PRO / "tokens/gip15/c0.jsonl"}),
    "whisper": ("Whisper large-v3", "1,55B · GPU INT8 · beam 5", "single", {
        "c1": PRO / "whisper/_all/c1.jsonl", "c0": PRO / "whisper/_all/c0.jsonl"}),
    "viegem": ("VieGem-ASR", "359M · greedy", "single", {
        "c1": REPO / "data/share/gipbench-bench-v1.1.3/baselines/cs_ggroup_v1/viegem_greedy/hyps.jsonl",
        "c0": REPO / "data/share/gipbench-bench-v1.1.3/baselines/code_switch_v1_1/viegem_greedy/hyps.jsonl"}),
    "ve02": ("VietNote ve02", "Full FT · offline FP32", "single", {
        "c1": W / "hybrid_fusion/cs_ggroup_v1/ve02_offline_fp32/hyps.jsonl",
        "c0": W / "benchmarks/code_switch_v1_1/ve02_ep1_avg_wise065/hyps.jsonl"}),
    "ve03a": ("VietNote ve03a", "FT đóng băng tầng thấp (A0, bàn giao) · offline FP32", "single", {
        "c1": PRO / "tokens/ve03a/c1.jsonl", "c0": PRO / "tokens/ve03a/c0.jsonl"}),
    "ve03a_hyb": ("ve03a + Whisper (hybrid v2)", "Ghép theo độ tin cậy · ngưỡng chưa chốt (06/12)", "hybrid", {
        "c1": PRO / "tokens/ve03a+hyb/c1.jsonl", "c0": PRO / "tokens/ve03a+hyb/c0.jsonl"}),
    "router": ("Router R2", "ve03a + GipFormer + Whisper · chưa xác nhận trên dev", "hybrid", {
        "c1": PRO / "tokens/ve03a+router_gip15/c1.jsonl", "c0": PRO / "tokens/ve03a+router_gip15/c0.jsonl"}),
    "align_splice": ("ve02 + Whisper (hybrid v1)", "align_splice, chỉ nhìn chữ", "hybrid", {
        "c1": W / "hybrid_fusion/cs_ggroup_v1/fused/hybrid_align_splice.jsonl",
        "c0": W / "benchmarks/code_switch_v1_1/fused/hybrid_align_splice.jsonl"}),
}
DEFAULT_SHOWN = ["base", "gip15", "whisper", "ve03a", "ve03a_hyb", "router"]
LOWERCASE = {"gip15"}  # bảng chữ của GipFormer chỉ có chữ hoa
PER_C1_DOMAIN = 2
N_C0 = 2
SHORTLIST = 6

EN = re.compile(r"<en>(.*?)</en>")


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


def count_phrase(words: list[str], phrase: list[str]) -> int:
    n = len(phrase)
    return sum(words[i:i + n] == phrase for i in range(len(words) - n + 1)) if n else 0


def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref).split(), norm(hyp).split()
    row = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, row[0] = row[0], i
        for j, hw in enumerate(h, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
    return row[-1] / max(1, len(r))


def term_hits(terms: list[str], hyp: str) -> list[bool]:
    """Mỗi lượt thuật ngữ trong nhãn: đúng nếu hyp có đủ số lần xuất hiện (khớp nguyên từ sau chuẩn hoá)."""
    words = norm(hyp).split()
    seen: dict[str, int] = {}
    hits = []
    for term in terms:
        key = norm(term)
        seen[key] = seen.get(key, 0) + 1
        hits.append(count_phrase(words, key.split()) >= seen[key])
    return hits


def audio_stats(path: Path) -> dict:
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    x = np.frombuffer(pcm, dtype=np.float32)
    frame = 400
    frames = x[: len(x) // frame * frame].reshape(-1, frame)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    loud, quiet = np.percentile(rms, 95), np.percentile(rms, 10)
    return {
        "snr_db": round(float(20 * np.log10(loud / max(quiet, 1e-6))), 1),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)), 1),
        "clip_frac": float((np.abs(x) >= 0.999).mean()),
    }


def whisper_ok(row: dict) -> bool:
    segments = row.get("segments") or []
    if not segments:
        return False
    return max(s["no_speech_prob"] for s in segments) <= 0.3 and min(s["avg_logprob"] for s in segments) >= -0.6




def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEMO / "web" / "samples")
    parser.add_argument("--report", type=Path, default=DEMO / "tools" / "cs_candidates.tsv")
    parser.add_argument("--pinned", type=Path, default=DEMO / "tools" / "cs_picked.txt",
                        help="id đã duyệt, theo thứ tự hiển thị; nếu có thì chỉ làm mới transcript, không chọn lại")
    parser.add_argument("--reselect", action="store_true", help="chọn lại theo luật và ghi đè --pinned")
    args = parser.parse_args()
    pinned = None
    if args.pinned.exists() and not args.reselect:
        lines = args.pinned.read_text(encoding="utf-8").splitlines()
        pinned = [item for item in (line.split("#")[0].strip() for line in lines) if item]

    hyps = {sid: {key: {r["id"]: r for r in load(path)} for key, path in files.items()}
            for sid, (_, _, _, files) in SYSTEMS.items()}
    bandwidth = {key: {r["id"]: r["bandwidth_khz"] for r in load(PRO / "bandwidth" / f"{key}.jsonl")}
                 for key in SETS}

    candidates = []
    for key, meta in SETS.items():
        manifest = meta["manifest"]
        for row in load(manifest):
            if key == "c0" and row.get("train_video_overlap", True):
                continue
            if pinned is not None and row["id"] not in pinned:
                continue
            if any(row["id"] not in hyps[sid][key] for sid in SYSTEMS):
                if pinned is not None:
                    raise SystemExit(f"{row['id']}: thiếu hyps của một hệ")
                continue
            terms = EN.findall(row["text_tagged"])
            texts = {sid: hyps[sid][key][row["id"]]["hyp"] for sid in SYSTEMS}
            hits = {sid: term_hits(terms, texts[sid]) for sid in SYSTEMS}
            if pinned is None:
                if len(terms) < 2 or not 3.0 <= row["duration"] <= 10.0:
                    continue
                if bandwidth[key].get(row["id"], 0) < 6.5:
                    continue
                if not whisper_ok(hyps["whisper"][key][row["id"]]):
                    continue
                if all(all(h) for sid, h in hits.items() if sid in DEFAULT_SHOWN):
                    continue  # mọi hệ đều đúng hết: không cho thấy khác biệt
            reference = EN.sub(r"\1", row["text_tagged"])
            clarity = (wer(reference, texts["gip15"]) + wer(reference, texts["whisper"])) / 2
            candidates.append({
                "set": key, "row": row, "terms": terms, "texts": texts, "hits": hits,
                "audio_path": (manifest.parent / row["audio"]).resolve(),
                "clarity_wer": clarity, "bandwidth_khz": bandwidth[key].get(row["id"]),
                "group": row["domain"] if key == "c1" else "medical",
            })

    if pinned is not None:
        found = {c["row"]["id"] for c in candidates}
        missing = [item for item in pinned if item not in found]
        if missing:
            raise SystemExit(f"Không thấy trong C1 hoặc lát video chưa gặp của C0: {missing}")
        picked = sorted(candidates, key=lambda c: pinned.index(c["row"]["id"]))
        write_samples(args.out, picked, hyps)
        print(f"Làm mới {len(picked)} câu đã ghim trong {args.pinned} (thêm --reselect để chọn lại theo luật)")
        return

    # Đo audio chỉ cho các câu đủ rõ để giữ script nhanh.
    candidates = [c for c in candidates if c["clarity_wer"] <= 0.35]
    for cand in candidates:
        cand.update(audio_stats(cand["audio_path"]))
    candidates = [c for c in candidates if c["clip_frac"] < 1e-4 and c["rms_dbfs"] > -35 and c["snr_db"] >= 20]
    candidates.sort(key=lambda c: (round(c["clarity_wer"], 2), -c["snr_db"], c["row"]["id"]))

    picked, shortlist, by_group, videos = [], [], {}, set()
    for cand in candidates:
        group = cand["group"]
        limit = N_C0 if cand["set"] == "c0" else PER_C1_DOMAIN
        rank = by_group.get(group, 0)
        if rank < SHORTLIST:
            shortlist.append(cand)
        if rank < limit and cand["row"]["source"] not in videos:
            picked.append(cand)
            videos.add(cand["row"]["source"])
        by_group[group] = rank + 1

    args.report.parent.mkdir(parents=True, exist_ok=True)
    picked_ids = {c["row"]["id"] for c in picked}
    with args.report.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["picked", "id", "group", "duration", "n_en", "clarity_wer", "snr_db", "bandwidth_khz",
                         "terms", "reference"])
        for cand in shortlist:
            row = cand["row"]
            writer.writerow([int(row["id"] in picked_ids), row["id"], cand["group"], row["duration"],
                             len(cand["terms"]), f"{cand['clarity_wer']:.3f}", cand["snr_db"], cand["bandwidth_khz"],
                             " | ".join(cand["terms"]), EN.sub(r"\1", row["text_tagged"])])

    order = {"edu": 0, "finance": 1, "tech": 2, "pubadmin": 3, "medical": 4}
    picked.sort(key=lambda c: (order.get(c["group"], 9), c["clarity_wer"]))
    args.pinned.write_text(
        "# Câu mẫu của demo, theo thứ tự hiển thị. Thay id bằng id khác trong cs_candidates.tsv rồi chạy lại script.\n"
        + "".join(f"{c['row']['id']}\n" for c in picked), encoding="utf-8")
    write_samples(args.out, picked, hyps)
    print(f"{len(candidates)} ứng viên qua lọc · chọn {len(picked)} · shortlist {args.report} · ghim {args.pinned}")
    for cand in picked:
        print(f"  {cand['row']['id']:28s} {cand['group']:8s} {cand['row']['duration']:5.1f}s "
              f"rõ={cand['clarity_wer']:.2f} snr={cand['snr_db']} terms={cand['terms']}")


def write_samples(out: Path, picked: list[dict], hyps: dict) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    samples = []
    for cand in picked:
        row = cand["row"]
        name = f"{row['id']}.mp3"
        if cand["audio_path"].suffix.lower() == ".mp3":
            shutil.copyfile(cand["audio_path"], out / name)
        else:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cand["audio_path"]), "-ac", "1",
                            "-ar", "16000", "-b:a", "64k", str(out / name)], check=True)
        samples.append({
            "id": row["id"],
            "set": cand["set"],
            "dataset": SETS[cand["set"]]["dataset"],
            "license": SETS[cand["set"]]["license"],
            "upstream_id": row.get("upstream_id"),
            "source": row.get("source"),
            "domain": cand["group"],
            "duration": row["duration"],
            "audio": f"samples/{name}",
            "reference_tagged": row["text_tagged"],
            "terms": cand["terms"],
            "results": {
                sid: {
                    "text": cand["texts"][sid].lower() if sid in LOWERCASE else cand["texts"][sid],
                    "hits": cand["hits"][sid],
                    **({"splices": hyps[sid][cand["set"]][row["id"]].get("splices")} if sid == "ve03a_hyb" else {}),
                    **({"route": hyps[sid][cand["set"]][row["id"]].get("src")} if sid == "router" else {}),
                }
                for sid in SYSTEMS
            },
        })
    systems = [{"id": sid, "label": label, "detail": detail, "kind": kind, "default": sid in DEFAULT_SHOWN}
               for sid, (label, detail, kind, _) in SYSTEMS.items()]
    (out / "samples.json").write_text(
        json.dumps({"systems": systems, "samples": samples}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
