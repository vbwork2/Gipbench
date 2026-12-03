#!/usr/bin/env python3
"""Run an A/B pilot comparing plain English text vs tts_lexicon.tsv phoneticized readings for VieNeu-TTS.

Arm A: plain_text(text_tagged) (mirrors the baseline vietnote_neural_tts.py pilot)
Arm B: tts_text built via tts_lexicon.tsv + multi-voice regional assignment

Optionally executes ASR triage (gipbench.dataset.synth.verify) when --asr-hyps-a and --asr-hyps-b are given,
and generates a blinded listening CSV for human verification.
"""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List

from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import read_jsonl, write_jsonl
from gipbench.core.textnorm import plain_text
from gipbench.dataset.synth.backends import (
    TARGET_SR,
    coerce,
    load_voices,
    make_backend,
    postprocess,
    read_audio,
    span_levels,
    write_wav16,
)
from gipbench.dataset.synth.synth import assign_voices


def _synth_arm(
    rows: List[Dict],
    voices,
    backend,
    out_dir: Path,
    *,
    use_lexicon: bool,
    max_clip_frac: float,
    seed: int,
    workers: int,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audio").mkdir(exist_ok=True)
    assign, _ = assign_voices(rows, voices, min_voices=1, max_share=1.0, seed=seed)

    def _run_one(ln: Dict, td: str):
        sid = ln["id"]
        v = assign[sid] if use_lexicon else voices[0]
        text = ln["tts_text"] if use_lexicon else plain_text(ln["text_tagged"])
        raw = str(Path(td) / f"{sid}{backend.raw_ext}")
        try:
            backend.synth(text, v, raw)
            x, sr = read_audio(raw)
            y, st = postprocess(x, sr, TARGET_SR, keep_sil=0.15, peak_target=0.9)
            if max_clip_frac > 0 and st["clip_frac"] > max_clip_frac:
                return {"ok": False, "id": sid, "error": f"clipping {st['clip_frac']:.4f} > {max_clip_frac}"}
            dest = out_dir / "audio" / f"{sid}.wav"
            write_wav16(str(dest), y, TARGET_SR)
            row = {
                "id": sid,
                "split": "train",
                "audio": f"audio/{sid}.wav",
                "duration": round(len(y) / TARGET_SR, 3),
                "text_tagged": ln["text_tagged"],
                "speaker": f"tts:{backend.name}:{v.id}",
                "source": f"tts:{sid}",
                "region": v.region,
                "gender": v.gender,
                "channel": "wideband",
                "domain": ln.get("domain") or "other",
                "dataset": "tts",
                "synthetic": True,
                "train_only": True,
                "en_meta": span_levels(ln["text_tagged"], ln.get("readings") or []),
                "audio_sha256": sha256_file(dest),
                "tts": {
                    "backend": backend.name,
                    "voice": v.id,
                    "tts_text": text,
                    "readings": ln.get("readings") or [],
                    "category": ln.get("category", ""),
                    "flags": ln.get("flags", []),
                    "stats": st,
                },
            }
            return {"ok": True, "row": row}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "id": sid, "error": f"{exc.__class__.__name__}: {exc}"}

    with tempfile.TemporaryDirectory(prefix="tts_ab_") as td:
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(lambda r: _run_one(r, td), rows))
        else:
            outcomes = [_run_one(r, td) for r in rows]

    manifest_rows = [o["row"] for o in outcomes if o["ok"]]
    errors = [o for o in outcomes if not o["ok"]]
    man_path = out_dir / "manifest.jsonl"
    write_jsonl(man_path, manifest_rows)
    return {
        "manifest": str(man_path),
        "n_total": len(rows),
        "n_ok": len(manifest_rows),
        "n_err": len(errors),
        "errors": errors[:20],
        "hours": round(sum(r["duration"] for r in manifest_rows) / 3600, 4),
        "mean_clip_frac": round(
            sum(r["tts"]["stats"]["clip_frac"] for r in manifest_rows) / max(1, len(manifest_rows)), 6
        ),
        "rows": manifest_rows,
    }


def _run_triage(manifest_path: str, hyps_specs: List[str], catalog: str, out_path: Path) -> Dict:
    from gipbench.dataset.synth import verify

    verify.main(
        [
            "--manifest",
            manifest_path,
            "--hyps",
            *hyps_specs,
            "--catalog",
            catalog,
            "--out",
            str(out_path),
            "--min-agree",
            "1",
        ]
    )
    kept = read_jsonl(str(out_path))
    total = len(read_jsonl(manifest_path))
    return {"kept": len(kept), "total": total, "pass_rate": round(len(kept) / max(1, total), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", required=True, help="tts_script.jsonl (must include tts_text and readings)")
    ap.add_argument("--voices", required=True, help="voices TSV (at least 1 voice; >=3 recommended for Arm B)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--backend", default="vieneu_lite", choices=["mock", "vieneu_lite", "command", "python"])
    ap.add_argument("--command", default="")
    ap.add_argument("--python-fn", default="")
    ap.add_argument("--backend-opt", action="append", default=[])
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-clip-frac", type=float, default=0.001)
    ap.add_argument("--catalog", help="Optional catalog.tsv for ASR triage if hyps are provided")
    ap.add_argument("--asr-hyps-a", action="append", default=[], help="name=hyps.jsonl for Arm A")
    ap.add_argument("--asr-hyps-b", action="append", default=[], help="name=hyps.jsonl for Arm B")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    script = read_jsonl(args.script)[: args.limit]
    if not script:
        raise SystemExit("Empty script")
    voices = load_voices(args.voices)
    opts = {}
    for kv in args.backend_opt:
        k, _, v = kv.partition("=")
        opts[k.strip()] = coerce(v.strip())
    backend = make_backend(args.backend, args.command, args.python_fn, opts)

    arm_a = _synth_arm(
        script,
        voices,
        backend,
        out / "arm_a_plain",
        use_lexicon=False,
        max_clip_frac=args.max_clip_frac,
        seed=args.seed,
        workers=args.workers,
    )
    arm_b = _synth_arm(
        script,
        voices,
        backend,
        out / "arm_b_lexicon",
        use_lexicon=True,
        max_clip_frac=args.max_clip_frac,
        seed=args.seed,
        workers=args.workers,
    )

    summary = {
        "backend": args.backend,
        "n_script": len(script),
        "arm_a_plain": {k: v for k, v in arm_a.items() if k != "rows"},
        "arm_b_lexicon": {k: v for k, v in arm_b.items() if k != "rows"},
    }
    if args.catalog and args.asr_hyps_a:
        summary["arm_a_plain"]["triage"] = _run_triage(
            arm_a["manifest"], args.asr_hyps_a, args.catalog, out / "arm_a_triage.jsonl"
        )
    if args.catalog and args.asr_hyps_b:
        summary["arm_b_lexicon"]["triage"] = _run_triage(
            arm_b["manifest"], args.asr_hyps_b, args.catalog, out / "arm_b_triage.jsonl"
        )

    # Prepare blinded listening review sheet mixing Arm A & Arm B.
    blind = [("arm_a_plain", r) for r in arm_a["rows"]] + [("arm_b_lexicon", r) for r in arm_b["rows"]]
    blind.sort(key=lambda item: hashlib.sha256(f"{args.seed}:{item[1]['audio_sha256']}".encode("utf-8")).hexdigest())
    blind_dir = out / "blind_audio"
    blind_dir.mkdir(exist_ok=True)
    dims = ["accented_english_pronunciation", "english_span_correctness", "naturalness_1_to_5", "transcript_alignment"]
    with ((out / "blind_review.csv").open("w", encoding="utf-8-sig", newline="") as sf,
          (out / "blind_key.csv").open("w", encoding="utf-8-sig", newline="") as kf):
        sw, kw = csv.writer(sf), csv.writer(kf)
        sw.writerow(["id", "audio", "text_tagged", *dims, "decision"])
        kw.writerow(["id", "arm", "script_id", "voice", "tts_text"])
        for idx, (arm, row) in enumerate(blind, 1):
            sample_id = f"ab-{idx:03d}"
            src_wav = Path(out / arm / row["audio"])
            dst_wav = blind_dir / f"{sample_id}.wav"
            shutil.copyfile(src_wav, dst_wav)
            sw.writerow([sample_id, f"blind_audio/{dst_wav.name}", row["text_tagged"], *[""] * (len(dims) + 1)])
            kw.writerow([sample_id, arm, row["id"], row["tts"]["voice"], row["tts"]["tts_text"]])

    (out / "ab_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [
        "# VieNeu-TTS Lexicon A/B Pilot",
        "",
        f"- Backend: `{args.backend}`, n={len(script)}, max_clip_frac={args.max_clip_frac}",
        f"- Arm A (plain_text): {arm_a['n_ok']}/{arm_a['n_total']} OK, errors={arm_a['n_err']}, hours={arm_a['hours']}",
        f"- Arm B (tts_lexicon + multi-voice): {arm_b['n_ok']}/{arm_b['n_total']} OK, errors={arm_b['n_err']}, hours={arm_b['hours']}",
        "",
        f"Blinded listening sheet: `{out / 'blind_review.csv'}`",
    ]
    (out / "ab_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
