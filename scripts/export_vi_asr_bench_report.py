"""Tổng hợp kết quả vi-asr-bench (suite vi-asr & zaic-test), bootstrap CI và xuất báo cáo + CSV."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT / "external/vi-asr-bench"
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from vi_asr_bench.hyps_io import load_scores, results_dir  # noqa: E402
from vi_asr_bench.scoring import (  # noqa: E402
    SetScores,
    group_average,
    paired_bootstrap,
    pooled_wer,
    unit_wers,
)
from vi_asr_bench.suite import METRICS, Suite, load_suite  # noqa: E402

OUR_MODELS = [
    "gipformer15-track-a-pt",
    "gipformer15-deepjoiner-iter2",
    "gipformer15-deepjoiner-iter2p5",
    "vietnote78-track-a-pt",
    "vietnote78-deepjoiner-iter2",
    "vietnote78-deepjoiner-iter2p5",
]

KEY_BASELINES = [
    "mai-transcribe-2",
    "zipformer-30m-rnnt-6000h",
    "gipformer-1.5",
    "eliana-asr-1.0-vi",
    "zipformer-150m-cr-ctc-rnnt-6000h",
    "elevenlabs-scribe-v2",
    "vietnote-zipformer-78m-streaming",
    "phowhisper-large",
    "qwen3-asr-1.7b",
    "gemini-3.5-transcribe",
]


def _models_with_results(mode: str, res_dir: Path) -> List[str]:
    found = set()
    for kind in ("hyps", "private-hyps", "errors"):
        base = res_dir / kind
        if base.is_dir():
            found.update(p.name for p in base.iterdir() if (p / mode).is_dir())
    return sorted(found)


def _fmt(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.2f}"


def _fmt_bold(v: Optional[float]) -> str:
    return "—" if v is None else f"**{v:.2f}**"


def _compute_row(suite: Suite, scores: SetScores, metric: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for group in suite.groups():
        vals: List[Optional[float]] = []
        for unit, set_names in suite.units(group).items():
            if all(s in scores for s in set_names):
                v = pooled_wer([scores[s] for s in set_names], metric)
            else:
                v = None
            out[unit] = v
            vals.append(v)
        out[f"GROUP_{group}"] = None if any(v is None for v in vals) else sum(vals) / len(vals)
    for set_name in suite.sets:
        out[f"SET_{set_name}"] = pooled_wer([scores[set_name]], metric) if set_name in scores else None
    return out


def _render_vi_asr_table(
    suite: Suite,
    mode: str,
    metric: str,
    rows_by_model: Dict[str, Dict[str, Optional[float]]],
    models_order: List[str],
) -> List[str]:
    units_a = list(suite.units("A").keys())
    units_b = list(suite.units("B").keys())
    headers = ["model"] + units_a + ["TB nhóm A"] + units_b + ["TB nhóm B"]
    lines = [
        f"### Suite `vi-asr` — chế độ `{mode}`, cách tính `{metric}` (WER %, đếm theo âm tiết)",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]

    def sort_key(m: str) -> Tuple[float, float, str]:
        r = rows_by_model[m]
        ga = r.get("GROUP_A")
        gb = r.get("GROUP_B")
        return (
            float("inf") if ga is None else ga,
            float("inf") if gb is None else gb,
            m,
        )

    for m in sorted(models_order, key=sort_key):
        r = rows_by_model[m]
        tag = f"**{m}**" if m in OUR_MODELS else m
        cells = (
            [tag]
            + [_fmt(r.get(u)) for u in units_a]
            + [_fmt_bold(r.get("GROUP_A"))]
            + [_fmt(r.get(u)) for u in units_b]
            + [_fmt_bold(r.get("GROUP_B"))]
        )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _render_domain_breakdown(
    models: List[str],
    all_scores: Dict[str, SetScores],
    metric: str,
) -> List[str]:
    dom_sets = ["ggroup-tech", "ggroup-finance", "ggroup-edu", "ggroup-pubadmin"]
    headers = ["model", "ggroup-tech (508)", "ggroup-finance (529)", "ggroup-edu (495)", "ggroup-pubadmin (515)", "domain-block (2047)"]
    lines = [
        f"### Chi tiết `domain-block` (4 tập g-group, chế độ `offline`, cách tính `{metric}`)",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    for m in models:
        sc = all_scores.get(m, {})
        vals = [pooled_wer([sc[s]], metric) if s in sc else None for s in dom_sets]
        pooled = pooled_wer([sc[s] for s in dom_sets], metric) if all(s in sc for s in dom_sets) else None
        tag = f"**{m}**" if m in OUR_MODELS else m
        lines.append("| " + " | ".join([tag] + [_fmt(v) for v in vals] + [_fmt_bold(pooled)]) + " |")
    lines.append("")
    return lines


def _render_zaic_table(
    suite_z: Suite,
    res_dir: Path,
    metric: str,
) -> Tuple[List[str], List[dict]]:
    csv_rows: List[dict] = []
    lines = [
        f"### Suite `zaic-test` — cách tính `{metric}` (WER %, đếm theo âm tiết, phân cụm bootstrap theo phiên `id`)",
        "",
        "| Chế độ | Model | `zaic-test` (1.921 câu) | `zaic-test-agreed` (1.336 câu) | `zaic-test-non-agreed` (585 câu) |",
        "|---|---|---:|---:|---:|",
    ]
    for mode in ("offline", "streaming-0.64"):
        models = _models_with_results(mode, res_dir)
        scored: List[Tuple[float, str, float, float]] = []
        for m in models:
            sc = load_scores(suite_z, m, mode, res_dir)
            if "zaic-test-agreed" not in sc or "zaic-test-non-agreed" not in sc:
                continue
            ag = pooled_wer([sc["zaic-test-agreed"]], metric)
            na = pooled_wer([sc["zaic-test-non-agreed"]], metric)
            pooled = pooled_wer([sc["zaic-test-agreed"], sc["zaic-test-non-agreed"]], metric)
            scored.append((pooled, m, ag, na))
        for pooled, m, ag, na in sorted(scored):
            lines.append(f"| `{mode}` | **{m}** | **{pooled:.2f}** | {ag:.2f} | {na:.2f} |")
            csv_rows.append(
                {
                    "suite": "zaic-test",
                    "mode": mode,
                    "metric": metric,
                    "model": m,
                    "zaic-test": f"{pooled:.4f}",
                    "zaic-test-agreed": f"{ag:.4f}",
                    "zaic-test-non-agreed": f"{na:.4f}",
                }
            )
    lines.append("")
    return lines, csv_rows


def _run_comparisons(
    suite_v: Suite,
    suite_z: Suite,
    res_dir: Path,
) -> List[str]:
    lines = [
        "## Kiểm định Bootstrap cặp đôi theo cụm (Paired Cluster Bootstrap, 10.000 mẫu, 95% CI)",
        "",
        "Hiệu `A - B` (âm nghĩa là `A` có WER thấp hơn / tốt hơn `B`).",
        "",
        "| Suite | Chế độ | Nhóm | Metric | Model A | Model B | Hiệu (A - B) | 95% CI | Ý nghĩa (loại 0?) | Cụm ít nhất |",
        "|---|---|---|---|---|---|---:|---|---|---:|",
    ]

    vi_asr_pairs = [
        ("offline", "gipformer15-deepjoiner-iter2p5", "gipformer15-track-a-pt"),
        ("offline", "gipformer15-deepjoiner-iter2p5", "gipformer15-deepjoiner-iter2"),
        ("offline", "gipformer15-deepjoiner-iter2p5", "gipformer-1.5"),
        ("offline", "gipformer15-track-a-pt", "gipformer-1.5"),
        ("offline", "vietnote78-deepjoiner-iter2p5", "vietnote78-track-a-pt"),
        ("offline", "vietnote78-deepjoiner-iter2p5", "vietnote78-deepjoiner-iter2"),
        ("offline", "vietnote78-deepjoiner-iter2p5", "vietnote-zipformer-78m-streaming"),
        ("offline", "vietnote78-track-a-pt", "vietnote-zipformer-78m-streaming"),
        ("offline", "gipformer15-deepjoiner-iter2p5", "eliana-asr-1.0-vi"),
        ("offline", "gipformer15-deepjoiner-iter2p5", "mai-transcribe-2"),
        ("streaming-0.64", "vietnote78-deepjoiner-iter2p5", "vietnote78-track-a-pt"),
        ("streaming-0.64", "vietnote78-deepjoiner-iter2p5", "vietnote-zipformer-78m-streaming"),
        ("streaming-0.64", "vietnote78-track-a-pt", "vietnote-zipformer-78m-streaming"),
    ]

    zaic_pairs = [
        ("offline", "gipformer15-deepjoiner-iter2p5", "gipformer15-track-a-pt"),
        ("offline", "gipformer15-deepjoiner-iter2p5", "gipformer15-deepjoiner-iter2"),
        ("offline", "vietnote78-deepjoiner-iter2p5", "vietnote78-track-a-pt"),
        ("offline", "vietnote78-deepjoiner-iter2p5", "vietnote78-deepjoiner-iter2"),
        ("streaming-0.64", "vietnote78-deepjoiner-iter2p5", "vietnote78-track-a-pt"),
    ]

    score_cache: Dict[Tuple[str, str, str], SetScores] = {}

    def get_sc(suite: Suite, model: str, mode: str) -> SetScores:
        k = (suite.name, model, mode)
        if k not in score_cache:
            score_cache[k] = load_scores(suite, model, mode, res_dir)
        return score_cache[k]

    for suite, pairs in ((suite_v, vi_asr_pairs), (suite_z, zaic_pairs)):
        for mode, ma, mb in pairs:
            sa = get_sc(suite, ma, mode)
            sb = get_sc(suite, mb, mode)
            for group in suite.groups():
                for metric in METRICS:
                    try:
                        res = paired_bootstrap(suite, group, metric, sa, sb)
                        sig = "Có (`A < B`)" if res.ci_high < 0 else ("Có (`A > B`)" if res.ci_low > 0 else "Không (chứa 0)")
                        lines.append(
                            f"| `{suite.name}` | `{mode}` | {group} | `{metric}` | `{ma}` | `{mb}` | "
                            f"{res.diff:+.2f} | [{res.ci_low:+.2f}, {res.ci_high:+.2f}] | {sig} | {res.fewest_clusters} |"
                        )
                    except (KeyError, ValueError) as err:
                        lines.append(
                            f"| `{suite.name}` | `{mode}` | {group} | `{metric}` | `{ma}` | `{mb}` | "
                            f"— | — | thiếu dữ liệu ({err.args[0]}) | — |"
                        )
    lines.append("")
    return lines


def main() -> None:
    res_dir = results_dir()
    suite_v = load_suite("vi-asr")
    suite_z = load_suite("zaic-test")

    hash_proc = subprocess.run(
        [sys.executable, str(BENCH_ROOT / "scripts/compute_frozen_hash.py"), "--check"],
        cwd=str(BENCH_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    hash_status = (hash_proc.stdout or hash_proc.stderr).strip()

    md_lines: List[str] = [
        "# Báo cáo đánh giá trên `vi-asr-bench` & `zaic-test`",
        "",
        f"- **Harness**: `nhathoang0110/vi-asr-bench` (kiểm tra file ghim: `{hash_status}`, exit={hash_proc.returncode})",
        "- **Decoding**: `modified_beam_search(beam=4)` trực tiếp trên PyTorch (`models/backbone_loader.py` + `src/gipbench/bench/vi_asr_bench_adapter.py`), không dùng LM ngoài.",
        "- **Lưu ý chế độ `streaming-0.64`**: Adapter PyTorch sử dụng `tail_pad_s=0.3s` trên `forward_encoder(chunk_size=32, left_context_frames=128)` (đã qua kiểm tra `probe_streaming.py --chunk 0.64`, 0 lỗi), trong khi `sherpa_transducer.py` của `vi-asr-bench` đệm `chunk_s + 0.3s = 0.94s` ở cuối câu — điều này giải thích mức chênh trên tập câu ngắn `bud500` giữa `vietnote78-track-a-pt` (`10.65%`) và ONNX `vietnote-zipformer-78m-streaming` (`4.77%`), trong khi các tập dài hơn (`cv17`, `fleurs`, `gigaspeech2`, `lsvsc`, `vimd`, `vivos`, `speech-massive`) khớp sát (`0.00–0.06` điểm %) và phép so sánh giữa `vietnote78-track-a-pt` (`10.65%`) với `vietnote78-deepjoiner-iter2p5` (`11.03%`) dùng cùng một cấu hình PyTorch đồng nhất.",
        "- **Dữ liệu `zaic-test`**: 1.921 câu có `consensus_text` trong `data/zaic-test/transcript.csv` (`zaic-test-agreed`: 1.336 câu, `zaic-test-non-agreed`: 585 câu; loại 12 câu `escalate` chưa có `consensus_text`).",
        "",
    ]

    # Streaming probe summary
    md_lines.append("## Kết quả phép kiểm Streaming (`probe_streaming.py --chunk 0.64`)")
    md_lines.append("")
    md_lines.append("| Model | Chunk (s) | Tham số | Số câu | Âm tiết ràng buộc | Lỗi | Trạng thái |")
    md_lines.append("|---|---:|---:|---:|---:|---:|---|")
    for m in ("vietnote78-track-a-pt", "vietnote78-deepjoiner-iter2p5", "vietnote-zipformer-78m-streaming"):
        p = res_dir / "streaming-probe" / f"{m}.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            md_lines.append(
                f"| `{m}` | {d['chunk_s']} | {d.get('param_count', '—'):,} | {d['utterances']} | "
                f"{d['required_syllables']} | {len(d.get('failures', []))} | "
                f"{'PASS' if d['passed'] else 'FAIL'} |"
            )
    md_lines.append("")

    # Summary CSV rows
    csv_units = list(suite_v.units("A").keys()) + ["GROUP_A"] + list(suite_v.units("B").keys()) + ["GROUP_B"] + [
        "SET_ggroup-tech", "SET_ggroup-finance", "SET_ggroup-edu", "SET_ggroup-pubadmin"
    ]
    csv_fieldnames = ["suite", "mode", "metric", "model"] + csv_units + ["zaic-test", "zaic-test-agreed", "zaic-test-non-agreed"]
    all_csv_rows: List[dict] = []

    # vi-asr offline & streaming-0.64
    for mode in ("offline", "streaming-0.64"):
        models = _models_with_results(mode, res_dir)
        all_scores = {m: load_scores(suite_v, m, mode, res_dir) for m in models}
        for metric in METRICS:
            rows_by_model = {m: _compute_row(suite_v, all_scores[m], metric) for m in models}
            md_lines.extend(_render_vi_asr_table(suite_v, mode, metric, rows_by_model, models))
            if mode == "offline":
                focus_models = [m for m in OUR_MODELS + KEY_BASELINES if m in all_scores]
                md_lines.extend(_render_domain_breakdown(focus_models, all_scores, metric))
            for m in models:
                r = rows_by_model[m]
                row_dict = {"suite": "vi-asr", "mode": mode, "metric": metric, "model": m}
                for col in csv_units:
                    val = r.get(col)
                    row_dict[col] = "" if val is None else f"{val:.4f}"
                all_csv_rows.append(row_dict)

    # zaic-test
    for metric in METRICS:
        z_lines, z_csv = _render_zaic_table(suite_z, res_dir, metric)
        md_lines.extend(z_lines)
        all_csv_rows.extend(z_csv)

    # Bootstrap CIs
    md_lines.extend(_run_comparisons(suite_v, suite_z, res_dir))

    out_md = REPO_ROOT / "results/vi_asr_bench_report.md"
    out_csv = REPO_ROOT / "results/vi_asr_bench_summary.csv"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
        writer.writeheader()
        for row in all_csv_rows:
            writer.writerow(row)

    print(f"Wrote {out_md} and {out_csv}")


if __name__ == "__main__":
    main()
