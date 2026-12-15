"""Chuyển bộ D:\\code\\ZAIC\\gipbench\\data\\zaic-test thành suite `zaic-test` của vi-asr-bench."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SAMPLE_RATE = 16000
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = REPO_ROOT / "data/zaic-test"
DEFAULT_SUITE_YAML = REPO_ROOT / "external/vi-asr-bench/suites/zaic-test.yaml"


def _resolve_audio(src_root: Path, row: dict[str, str]) -> tuple[str, Path]:
    uid = row["id"].strip()
    turn = row["turn"].strip()
    if turn == "final":
        utt_id = uid
        wav_path = src_root / "audio" / uid / f"{uid}.wav"
    else:
        utt_id = f"{uid}_{turn}"
        wav_path = src_root / "audio" / uid / f"{uid}_{turn}.wav"
    if not wav_path.is_file():
        raise FileNotFoundError(f"Thiếu file audio cho {utt_id}: {wav_path}")
    return utt_id, wav_path


def _to_mono_16k_flac(src_wav: Path, dst_flac: Path) -> float:
    audio, rate = sf.read(src_wav, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if audio.size == 0:
        raise ValueError(f"Audio rỗng: {src_wav}")
    if rate != SAMPLE_RATE:
        audio = soxr.resample(audio, rate, SAMPLE_RATE)
    audio = np.asarray(audio, dtype=np.float32)
    dst_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst_flac, audio, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    return round(len(audio) / SAMPLE_RATE, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("VI_ASR_BENCH_DATA") or "/home/goose/vi-asr-bench-data"),
    )
    parser.add_argument("--suite-yaml", type=Path, default=DEFAULT_SUITE_YAML)
    args = parser.parse_args()

    csv_path = args.src / "transcript.csv"
    with open(csv_path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    sets_rows: dict[str, list[dict[str, str]]] = {
        "zaic-test-agreed": [],
        "zaic-test-non-agreed": [],
    }
    excluded: list[tuple[str, str, str]] = []

    for row in rows:
        status = (row.get("status") or "").strip()
        text = (row.get("consensus_text") or "").strip()
        utt_id, wav_path = _resolve_audio(args.src, row)
        if not text:
            excluded.append((utt_id, status, "empty consensus_text"))
            continue
        bucket = "zaic-test-agreed" if status == "agreed" else "zaic-test-non-agreed"
        sets_rows[bucket].append(
            {
                "id": utt_id,
                "wav_path": str(wav_path),
                "ref_raw": text,
                "cluster": row["id"].strip(),
                "status": status,
            }
        )

    out_base = args.data_root / "zaic-test"
    for set_name, items in sets_rows.items():
        set_dir = out_base / set_name
        audio_dir = set_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = set_dir / "manifest.jsonl"

        existing_ok = False
        if manifest_path.is_file():
            existing_lines = [ln for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(existing_lines) == len(items):
                existing_ok = True
        if existing_ok:
            print(f"{set_name}: đã có {len(items)} câu ở {set_dir}, bỏ qua chuyển đổi")
            continue

        partial = set_dir / "manifest.jsonl.partial"
        with open(partial, "w", encoding="utf-8") as mf:
            for item in items:
                utt_id = item["id"]
                rel_audio = f"audio/{utt_id}.flac"
                dst_flac = set_dir / rel_audio
                seconds = _to_mono_16k_flac(Path(item["wav_path"]), dst_flac)
                if seconds <= 0:
                    raise ValueError(f"{utt_id}: duration <= 0 ({seconds})")
                mf.write(
                    json.dumps(
                        {
                            "id": utt_id,
                            "audio": rel_audio,
                            "seconds": seconds,
                            "ref_raw": item["ref_raw"],
                            "cluster": item["cluster"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        os.replace(partial, manifest_path)
        print(f"{set_name}: đã chuẩn bị {len(items)} câu tại {set_dir}")

    yaml_text = f"""# Suite cục bộ zaic-test (chuẩn hóa 16 kHz mono FLAC, phân cụm bootstrap theo phiên hội thoại `id`).
# Hai tập tách rời hoàn toàn dựa trên trạng thái đồng thuận của transcript.csv; gộp chung unit `zaic-test`
# để tính WER gộp trên toàn bộ {sum(len(v) for v in sets_rows.values())} câu có `consensus_text` (loại {len(excluded)} câu escalate rỗng).
suite: zaic-test
version: 1
data_subdir: zaic-test
primary_metric: full
primary_metric_chosen_on: "2026-12-07"
sets:
  zaic-test-agreed:
    group: Z
    unit: zaic-test
    repo: local/zaic-test
    revision: local
    split: agreed
    license: internal
    gated: false
    no_redistribution: false
    publish_hyps: true
    expected_utterances: {len(sets_rows['zaic-test-agreed'])}
    source:
      format: local_csv
  zaic-test-non-agreed:
    group: Z
    unit: zaic-test
    repo: local/zaic-test
    revision: local
    split: non-agreed
    license: internal
    gated: false
    no_redistribution: false
    publish_hyps: true
    expected_utterances: {len(sets_rows['zaic-test-non-agreed'])}
    source:
      format: local_csv
"""
    args.suite_yaml.write_text(yaml_text, encoding="utf-8")
    print(f"Đã ghi {args.suite_yaml}")
    print(f"Đã loại {len(excluded)} câu không có consensus_text: {[e[0] for e in excluded]}")


if __name__ == "__main__":
    main()
