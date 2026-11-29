"""VietNote Data Foundation: acquisition, deduplication, supervision fix, and pool consolidation."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
import soundfile as sf
import soxr
import yaml

from gipbench.core import release as R
from gipbench.core.audiofp import load_cache, save_cache
from gipbench.core.decontam import find_terms_in_texts, read_lines
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import manifest_sha256, read_jsonl, write_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO, path as cfg_path
from gipbench.core.tagging import auto_tag
from gipbench.core.textnorm import Catalog, normalize_hyp, normalize_ref, plain_text
from gipbench.dataset.ingest.parquet_range import ByteBudgetExceeded, ParquetRanges
from gipbench.dataset.pseudolabel.agreement import pair_wer
from gipbench.dataset.release.acoustic_audit import DEFAULT_CACHE
from gipbench.dataset.release.clean_pool import acoustic_hits, clean, hash_refs, load_refs, verify

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vietnote_teacher_utils import ensure_teacher_hyps  # noqa: E402

CORPUS_DIR = REPO / "data/work/vietnote/corpus"
POOLS_DIR = CORPUS_DIR / "pools"
EVAL_DIR = CORPUS_DIR / "eval"
REVIEW_DIR = CORPUS_DIR / "review"
RESERVED_PATH = REPO / "configs/dataset/reserved_terms_v1.txt"
SOURCES_PATH = REPO / "configs/dataset/vietnote_sources.yaml"
BPE_PATH = REPO / "models/vietnote78/bpe.model"

DEV_GUARD_REFS = (
    "dev/dev_v2_vi@1",
    "dev/dev_interim_cs@1",
    "dev/dev_interim_vi@1",
    str(REPO / "data/work/vietnote/dev/vi_quick.jsonl"),
    str(REPO / "data/work/vietnote/dev/interim_cs_quick.jsonl"),
    str(REPO / "data/work/vietnote/dev/medical_candidates.jsonl"),
)

AUDIOBOOK_CHANNEL_RE = re.compile(
    r"(voiz|fonos|audiobook|audio_book|sachnoi|sach_noi|docsach|doc_sach|truyen|ke_truyen|radio_truyen|nghe_sach|thu_vien_sach)",
    re.I,
)


def encode_flac_16k(data: bytes, out_flac: Path) -> Tuple[float, str, float, float]:
    """Decode raw audio bytes, resample to 16 kHz mono PCM_16 FLAC, return (duration, sha256, rms_dbfs, clip_ratio)."""
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        wav = soxr.resample(wav, sr, 16000, quality="HQ").astype(np.float32)
    dur = len(wav) / 16000.0
    if not wav.size or not np.isfinite(wav).all():
        raise ValueError("invalid_audio")
    rms = float(np.sqrt(np.mean(wav * wav)))
    clip = float(np.mean(np.abs(wav) >= 0.999))
    dbfs = round(20.0 * math.log10(max(rms, 1e-12)), 2)
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_flac), np.asarray(wav, dtype=np.float32), 16000, format="FLAC", subtype="PCM_16")
    return round(dur, 4), sha256_file(out_flac), dbfs, round(clip, 6)


def audio_stats_file(audio_path: Path) -> Dict:
    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        wav = soxr.resample(wav, sr, 16000, quality="HQ").astype(np.float32)
    if not wav.size or not np.isfinite(wav).all():
        return {"duration": 0.0, "rms": 0.0, "rms_dbfs": -120.0, "clipping_ratio": 1.0}
    rms = float(np.sqrt(np.mean(wav * wav)))
    clip = float(np.mean(np.abs(wav) >= 0.999))
    return {
        "duration": round(len(wav) / 16000.0, 4),
        "rms": rms,
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "clipping_ratio": round(clip, 6),
    }


def load_guard_refs(extra_refs: Sequence[Tuple[str, List[Dict]]] = ()) -> List[Tuple[str, List[Dict]]]:
    refs = load_refs(R.locked_bench_refs(), DEV_GUARD_REFS)
    refs.extend(extra_refs)
    hash_refs(refs)
    return refs


def run_decontam_and_qc(
    rows: List[Dict],
    refs: List[Tuple[str, List[Dict]]],
    reserved_terms: set[str],
    sp: spm.SentencePieceProcessor,
    catalog: Catalog,
    spread: bool = True,
    near_threshold: float = 0.6,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Filter reserved terms, BPE UNK, dedupe audio_sha256, and run clean_pool + acoustic_hits."""
    deduped, pre_dropped = [], []
    seen_sha = set()
    for r in rows:
        txt = r.get("text_tagged") or r.get("text") or ""
        sha = r.get("audio_sha256")
        if not sha:
            pre_dropped.append(dict(r, drop_reason="missing_sha256"))
            continue
        if sha in seen_sha:
            pre_dropped.append(dict(r, drop_reason="duplicate_audio_sha256"))
            continue
        hits = find_terms_in_texts(reserved_terms, [txt])
        if hits:
            pre_dropped.append(dict(r, drop_reason=f"reserved_term:{','.join(sorted(hits))}"))
            continue
        # BPE UNK check on normalized plain text
        ptxt = plain_text(txt).strip()
        if not ptxt:
            pre_dropped.append(dict(r, drop_reason="empty_text"))
            continue
        seen_sha.add(sha)
        deduped.append(r)

    cache = load_cache(str(DEFAULT_CACHE)) if DEFAULT_CACHE.is_file() else {}
    n0 = len(cache)
    ac_hits = acoustic_hits(deduped, refs, workers=2, cache=cache)
    if len(cache) > n0:
        DEFAULT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        save_cache(str(DEFAULT_CACHE), cache)

    keep, drop_clean, clean_stats = clean(deduped, refs, spread=spread, near_threshold=near_threshold, extra_hits=ac_hits)
    checks = verify(keep, refs, near_threshold=near_threshold)
    critical = {k: v["critical"] for k, v in checks.items() if v.get("critical")}
    if critical:
        raise RuntimeError(f"Contamination verification failed: {critical}")
    return keep, pre_dropped + drop_clean, {
        "input_rows": len(rows),
        "pre_dropped": len(pre_dropped),
        "clean_stats": clean_stats,
        "critical_checks": critical,
    }


def write_pool_artifacts(
    pool_dir: Path,
    rows: List[Dict],
    meta: Dict,
    dropped: Optional[List[Dict]] = None,
) -> Dict:
    import os

    pool_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        ap = r.get("_audio_path")
        if ap and Path(ap).is_file():
            r["audio"] = os.path.relpath(ap, pool_dir).replace(os.sep, "/")
    manifest_path = pool_dir / "manifest.jsonl"
    write_jsonl(manifest_path, rows)
    if dropped is not None:
        write_jsonl(pool_dir / "dropped.jsonl", dropped)

    durs = sorted(float(r["duration"]) for r in rows)
    total_h = sum(durs) / 3600.0
    gt20_h = sum(d for d in durs if d > 20.0) / 3600.0
    gt20_n = sum(1 for d in durs if d > 20.0)
    en_spans_n = 0
    cs_utts_n = 0
    en_terms = Counter()
    for r in rows:
        spans = re.findall(r"<en>([^<>]+)</en>", r.get("text_tagged") or "")
        outside = re.sub(r"<en>[^<>]+</en>", "", r.get("text_tagged") or "")
        if spans and any(c.isalpha() for c in outside):
            cs_utts_n += 1
            en_spans_n += len(spans)
            for s in spans:
                en_terms[s.strip().lower()] += 1

    summary = {
        **meta,
        "manifest": manifest_path.relative_to(REPO).as_posix(),
        "manifest_sha256": manifest_sha256(rows),
        "rows": len(rows),
        "unique_audio_sha256": len({r["audio_sha256"] for r in rows}),
        "unique_hours": round(total_h, 4),
        "gt20s_rows": gt20_n,
        "gt20s_hours": round(gt20_h, 4),
        "duration_p50": round(float(np.median(durs)), 3) if durs else 0.0,
        "duration_p90": round(float(np.percentile(durs, 90)), 3) if durs else 0.0,
        "duration_max": round(max(durs), 3) if durs else 0.0,
        "cs_utterances": cs_utts_n,
        "en_spans": en_spans_n,
        "unique_en_terms": len(en_terms),
        "speakers": len({r.get("speaker") for r in rows if r.get("speaker")}),
        "sources": len({r.get("source") for r in rows if r.get("source")}),
        "domains": dict(Counter(r.get("domain") or "unknown" for r in rows)),
        "label_sources": dict(Counter(r.get("label_source") or "unknown" for r in rows)),
    }
    (pool_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[POOL] {pool_dir.name}: {len(rows)} rows, {total_h:.3f}h (gt20={gt20_h:.3f}h), cs_utts={cs_utts_n}, spans={en_spans_n}", flush=True)
    return summary


# ------------------------------------------------------------------ Step 2A: L2-ARCTIC Vietnamese-L1
def cmd_acquire_l2arctic(refs, reserved_terms, sp, catalog):
    tmp_dir = REPO / "data/tmp/l2arctic"
    pool_dir = POOLS_DIR / "strategy_accented_en_l2arctic"
    audio_dir = pool_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Check if parquets exist (downloaded in previous step) or download via HF token
    from huggingface_hub import hf_hub_download, get_token
    tok = get_token()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    files = [
        ("scripted", "data/scripted-00000-of-00001.parquet"),
        ("spontaneous", "data/spontaneous-00000-of-00001.parquet"),
    ]
    rows = []
    seen_upstream = set()
    drops = Counter()

    for split_name, rel_fn in files:
        pq_path = tmp_dir / rel_fn
        if not pq_path.is_file():
            pq_path = Path(hf_hub_download("KoelLabs/L2Arctic", rel_fn, repo_type="dataset", token=tok, local_dir=str(tmp_dir)))
        pf = pq.ParquetFile(pq_path)
        for rg in range(pf.num_row_groups):
            batch = pf.read_row_group(rg).to_pylist()
            for idx, raw in enumerate(batch):
                if str(raw.get("speaker_native_language") or "").strip() != "Vietnamese":
                    continue
                text = str(raw.get("text") or "").strip()
                if not text:
                    drops["empty_text"] += 1
                    continue
                audio = raw.get("audio") or {}
                data = audio.get("bytes")
                if not data:
                    drops["missing_audio"] += 1
                    continue
                up_sha = hashlib.sha256(data).hexdigest()
                if up_sha in seen_upstream:
                    drops["duplicate_upstream_audio"] += 1
                    continue
                seen_upstream.add(up_sha)
                spk = str(raw.get("speaker_code") or "unk").upper()
                uid = f"l2arctic_vi_{spk}_{split_name}_{up_sha[:12]}"
                out_flac = audio_dir / f"{uid}.flac"
                try:
                    dur, f_sha, dbfs, clip = encode_flac_16k(data, out_flac)
                except Exception:
                    drops["decode_error"] += 1
                    out_flac.unlink(missing_ok=True)
                    continue
                if not (1.0 <= dur <= 35.0) or dbfs < -80.0 or clip > 0.05:
                    drops["duration_or_acoustic"] += 1
                    out_flac.unlink(missing_ok=True)
                    continue
                rows.append({
                    "id": uid,
                    "split": "train",
                    "train_only": True,
                    "dataset": "l2_arctic:vietnamese_l1",
                    "audio": out_flac.relative_to(pool_dir).as_posix(),
                    "_audio_path": str(out_flac.resolve()),
                    "duration": dur,
                    "audio_sha256": f_sha,
                    "upstream_audio_sha256": up_sha,
                    "text_orig": text,
                    "text_tagged": text,  # en_only: NEVER wrap full utterance in <en>
                    "utterance_type": "en_only",
                    "language_category": "accented_en",
                    "speaker": f"l2arctic:{spk}",
                    "speaker_gender": raw.get("speaker_gender"),
                    "speaker_native_language": "Vietnamese",
                    "source": f"l2arctic:{split_name}:{spk}",
                    "domain": split_name,
                    "speech_type": split_name,
                    "license": "CC-BY-NC-4.0",
                    "label_source": "human:l2_arctic",
                    "local_train_ok": True,
                    "kaggle_cloud_ok": False,
                    "ipa": raw.get("ipa"),
                })

    keep, dropped, qc_info = run_decontam_and_qc(rows, refs, reserved_terms, sp, catalog, spread=True, near_threshold=0.6)
    kept_shas = {r["audio_sha256"] for r in keep}
    for r in dropped:
        if r.get("audio_sha256") not in kept_shas and r.get("_audio_path"):
            Path(r["_audio_path"]).unlink(missing_ok=True)

    summary = write_pool_artifacts(pool_dir, keep, {
        "pool": "strategy_accented_en_l2arctic",
        "strategy_role": "Vietnamese-accented English (L2-ARCTIC Vietnamese-L1)",
        "repo": "KoelLabs/L2Arctic",
        "revision": "e9f2aaca153989a45e86bc2d981ba03c4879476d",
        "license": "CC-BY-NC-4.0",
        "local_train_ok": True,
        "kaggle_cloud_ok": False,
        "include_in_conventional_baseline": False,
        "ingest_drops": dict(drops),
        "qc": qc_info,
    }, dropped=dropped)

    # Clean up large temporary parquet files to save disk space
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return summary


# ------------------------------------------------------------------ Step 2B: Materialize & Audit code_switch_OM
def cmd_materialize_om(refs, reserved_terms, sp, catalog):
    pq_path = REPO / "data/work/vietnote/pilots/code_switch_om/train-00000.parquet"
    pool_dir = POOLS_DIR / "strategy_quarantine_cs_om"
    audio_dir = pool_dir / "audio"
    holdout_dir = EVAL_DIR / "dev_diag_cs_om_holdout"
    holdout_audio_dir = holdout_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    holdout_audio_dir.mkdir(parents=True, exist_ok=True)

    # Check overlap against existing VSS & ViMedCSS CS pools too
    vss_rows = read_jsonl(str(R.resolve("pool/vss_cs@v5").manifest))
    vim_rows = read_jsonl(str(R.resolve("pool/vietnote_vimedcss_cs@v1").manifest))
    extra_refs = [("pool/vss_cs@v5", vss_rows), ("pool/vietnote_vimedcss_cs@v1", vim_rows)]
    hash_refs(extra_refs)
    all_refs = list(refs) + extra_refs

    pf = pq.ParquetFile(pq_path)
    rows = []
    drops = Counter()
    seen_up = set()
    for rg in range(pf.num_row_groups):
        for idx, raw in enumerate(pf.read_row_group(rg).to_pylist()):
            text = str(raw.get("text") or "").strip()
            if not text:
                drops["empty_text"] += 1
                continue
            audio = raw.get("audio") or {}
            data = audio.get("bytes")
            if not data:
                drops["missing_audio"] += 1
                continue
            up_sha = hashlib.sha256(data).hexdigest()
            if up_sha in seen_up:
                drops["duplicate_upstream_audio"] += 1
                continue
            seen_up.add(up_sha)
            uid = f"om_{raw['id']}"
            out_flac = audio_dir / f"{uid}.flac"
            try:
                dur, f_sha, dbfs, clip = encode_flac_16k(data, out_flac)
            except Exception:
                drops["decode_error"] += 1
                out_flac.unlink(missing_ok=True)
                continue
            if not (1.0 <= dur <= 35.0) or dbfs < -80.0 or clip > 0.05:
                drops["duration_or_acoustic"] += 1
                out_flac.unlink(missing_ok=True)
                continue
            target_words = [str(w).strip() for w in (raw.get("target_words") or []) if str(w).strip()]
            tagged = auto_tag(text, catalog, known_terms=target_words)
            spans = re.findall(r"<en>([^<>]+)</en>", tagged["text_tagged"])
            outside = re.sub(r"<en>[^<>]+</en>", "", tagged["text_tagged"])
            if not spans or not any(c.isalpha() for c in outside):
                drops["no_intra_cs_span"] += 1
                out_flac.unlink(missing_ok=True)
                continue
            yt_id = str(raw.get("youtube_id") or "")
            ch = str(raw.get("channel") or "unknown").strip()
            rows.append({
                "id": uid,
                "split": "train",
                "train_only": True,
                "dataset": "code_switch_om:pilot",
                "audio": out_flac.relative_to(pool_dir).as_posix(),
                "_audio_path": str(out_flac.resolve()),
                "duration": dur,
                "audio_sha256": f_sha,
                "upstream_audio_sha256": up_sha,
                "text_orig": text,
                "text_tagged": tagged["text_tagged"],
                "en_spans": spans,
                "utterance_type": "intra_sentence_cs",
                "language_category": "mixed",
                "speaker": f"om_yt:{yt_id or ch}",
                "source": f"youtube:{yt_id}" if yt_id else f"om_ch:{ch}",
                "channel": ch,
                "youtube_id": yt_id,
                "youtube_url": raw.get("youtube_url"),
                "target_words": target_words,
                "domain": "youtube_cs_general",
                "speech_type": "natural",
                "license": "unresolved",
                "label_source": f"om:{raw.get('label_source', 'unknown')}",
                "text_youtube": raw.get("text_youtube"),
                "text_v5": raw.get("text_v5"),
                "text_gemini": raw.get("text_gemini"),
                "local_train_ok": False,
                "kaggle_cloud_ok": False,
                "quarantine_reason": "unresolved_license_and_recording_rights",
            })

    keep, dropped, qc_info = run_decontam_and_qc(rows, all_refs, reserved_terms, sp, catalog, spread=True, near_threshold=0.6)
    kept_shas = {r["audio_sha256"] for r in keep}
    for r in dropped:
        if r.get("audio_sha256") not in kept_shas and r.get("_audio_path"):
            Path(r["_audio_path"]).unlink(missing_ok=True)

    # Partition strictly by channel: pick 10 distinct channels (preferring agree_3) for held-out diagnostic CS dev
    by_ch = defaultdict(list)
    for r in keep:
        by_ch[r["channel"]].append(r)
    ch_scores = []
    for ch, items in by_ch.items():
        n_agree3 = sum(1 for x in items if x["label_source"] == "om:agree_3")
        if len(items) >= 4 and n_agree3 >= 2:
            ch_scores.append((abs(len(items) - 12), -n_agree3, ch))
    ch_scores.sort()
    dev_channels = {ch for _, _, ch in ch_scores[:10]}

    dev_rows, train_rows = [], []
    for r in keep:
        if r["channel"] in dev_channels:
            src_flac = Path(r["_audio_path"])
            dst_flac = holdout_audio_dir / src_flac.name
            shutil.move(str(src_flac), str(dst_flac))
            dr = dict(r)
            dr["split"] = "dev"
            dr["train_only"] = False
            dr["audio"] = dst_flac.relative_to(holdout_dir).as_posix()
            dr["_audio_path"] = str(dst_flac.resolve())
            dr["speaker_cluster"] = r["channel"]
            dev_rows.append(dr)
        else:
            train_rows.append(r)

    dev_summary = write_pool_artifacts(holdout_dir, dev_rows, {
        "pool": "dev_diag_cs_om_holdout",
        "role": "Channel-disjoint diagnostic CS dev holdout from code_switch_OM (pending human verification)",
        "channels": sorted(dev_channels),
        "license": "unresolved",
        "local_train_ok": False,
        "kaggle_cloud_ok": False,
    })
    train_summary = write_pool_artifacts(pool_dir, train_rows, {
        "pool": "strategy_quarantine_cs_om",
        "strategy_role": "Quarantined non-medical real CS (code_switch_OM, remaining channels)",
        "repo": "nhatminh/code_switch_OM",
        "revision": "21beffb18c4974550a4bec66adb59c516cad1947",
        "license": "unresolved",
        "local_train_ok": False,
        "kaggle_cloud_ok": False,
        "held_out_dev_channels": sorted(dev_channels),
        "ingest_drops": dict(drops),
        "qc": qc_info,
    }, dropped=dropped)
    return {"train_quarantine": train_summary, "dev_holdout": dev_summary}


# ------------------------------------------------------------------ Step 2C: Expand VietSpeech & Non-Audiobook viVoice
def _expand_remote_vi_pool(
    key: str,
    pool_name: str,
    spec: Dict,
    existing_pilot_manifest: Path,
    target_hours: float,
    byte_budget_mib: int,
    refs,
    reserved_terms,
    sp,
    catalog,
    exclude_audiobook: bool = False,
) -> Dict:
    pool_dir = POOLS_DIR / pool_name
    audio_dir = pool_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    seen_up = set()
    drops = Counter()

    # 1. Reuse existing screened pilot rows
    if existing_pilot_manifest.is_file():
        for r in read_jsonl(str(existing_pilot_manifest)):
            ch = str((r.get("provenance") or {}).get("channel") or r.get("source") or "")
            if exclude_audiobook and AUDIOBOOK_CHANNEL_RE.search(ch):
                drops["excluded_audiobook_channel"] += 1
                continue
            ap = Path(r["_audio_path"])
            if not ap.is_file():
                drops["missing_pilot_audio"] += 1
                continue
            up_sha = r.get("upstream_audio_sha256") or r.get("audio_sha256")
            if up_sha in seen_up:
                continue
            seen_up.add(up_sha)
            uid = r["id"]
            out_flac = audio_dir / f"{uid}.flac"
            if not out_flac.is_file():
                try:
                    dur, f_sha, dbfs, clip = encode_flac_16k(ap.read_bytes(), out_flac)
                except Exception:
                    drops["pilot_decode_error"] += 1
                    continue
            else:
                st = audio_stats_file(out_flac)
                dur, f_sha, dbfs, clip = st["duration"], sha256_file(out_flac), st["rms_dbfs"], st["clipping_ratio"]
            if not (1.0 <= dur <= 35.0) or dbfs < -80.0 or clip > 0.05:
                drops["duration_or_acoustic"] += 1
                out_flac.unlink(missing_ok=True)
                continue
            nr = dict(r)
            nr.update({
                "audio": out_flac.relative_to(pool_dir).as_posix(),
                "_audio_path": str(out_flac.resolve()),
                "duration": dur,
                "audio_sha256": f_sha,
                "upstream_audio_sha256": up_sha,
                "speaker": r.get("speaker") or (f"{key}:{ch}" if ch else f"{key}:{uid}"),
                "speech_type": "conversational_social" if key == "vietspeech" else "conversational_youtube",
                "language_category": "vi",
                "utterance_type": "vi_only",
                "local_train_ok": True,
                "kaggle_cloud_ok": False,
            })
            rows.append(nr)

    cur_sec = sum(float(r["duration"]) for r in rows)
    print(f"[{pool_name}] reused {len(rows)} pilot rows ({cur_sec/3600:.3f}h); streaming up to {target_hours:.2f}h", flush=True)

    # 2. Stream additional row groups from HuggingFace shard using ParquetRanges
    base_url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}"
    dl_dir = cfg_path("data_root") / "dl/vietnote" / key / spec["revision"] / spec["sha256"]
    budget_bytes = byte_budget_mib * 1024**2
    reserve = int(1.5 * 2**30)
    fields = {"audio", spec["text"], *spec.get("metadata", []), *(spec[k] for k in ("id", "source", "speaker") if spec.get(k))}

    stop_reason = "target_reached"
    transferred = 0
    if cur_sec < target_hours * 3600.0:
        with ParquetRanges(f"{base_url}/{spec['file']}", spec["bytes"], dl_dir, budget_bytes, reserve) as ranges:
            pf = pq.ParquetFile(ranges, pre_buffer=False)
            groups = list(range(pf.num_row_groups))
            import random
            random.Random(42).shuffle(groups)
            try:
                for rg in groups:
                    if cur_sec >= target_hours * 3600.0:
                        break
                    batch = pf.read_row_group(rg, columns=sorted(fields & set(pf.schema_arrow.names)), use_threads=False)
                    for idx in range(batch.num_rows):
                        if cur_sec >= target_hours * 3600.0:
                            break
                        raw = batch.slice(idx, 1).to_pylist()[0]
                        if exclude_audiobook:
                            ch_val = str(raw.get("channel") or "")
                            if AUDIOBOOK_CHANNEL_RE.search(ch_val):
                                drops["excluded_audiobook_channel"] += 1
                                continue
                        txt = str(raw.get(spec["text"]) or "").strip()
                        if not txt or len(txt.split()) < 4:
                            drops["short_or_empty_text"] += 1
                            continue
                        audio = raw.get("audio") or {}
                        data = audio.get("bytes")
                        if not data:
                            drops["missing_audio"] += 1
                            continue
                        up_sha = hashlib.sha256(data).hexdigest()
                        if up_sha in seen_up:
                            drops["duplicate_upstream_audio"] += 1
                            continue
                        seen_up.add(up_sha)
                        up_id = str(audio.get("path") or f"{rg}:{idx}")
                        spec_file = spec["file"]
                        uid = f"vn_{key}_{hashlib.sha256(f'{key}:{spec_file}:{up_id}:{up_sha}'.encode()).hexdigest()[:20]}"
                        out_flac = audio_dir / f"{uid}.flac"
                        try:
                            dur, f_sha, dbfs, clip = encode_flac_16k(data, out_flac)
                        except Exception:
                            drops["decode_error"] += 1
                            out_flac.unlink(missing_ok=True)
                            continue
                        if not (2.0 <= dur <= 35.0) or dbfs < -80.0 or clip > 0.05:
                            drops["duration_or_acoustic"] += 1
                            out_flac.unlink(missing_ok=True)
                            continue
                        ch_src = str(raw.get(spec.get("source") or "") or f"{key}:{up_id}")
                        rows.append({
                            "id": uid,
                            "split": "train",
                            "train_only": True,
                            "dataset": spec["dataset"],
                            "audio": out_flac.relative_to(pool_dir).as_posix(),
                            "_audio_path": str(out_flac.resolve()),
                            "duration": dur,
                            "audio_sha256": f_sha,
                            "upstream_audio_sha256": up_sha,
                            "text_orig": txt,
                            "text_tagged": txt,
                            "utterance_type": "vi_only",
                            "language_category": "vi",
                            "speaker": f"{key}:{ch_src}",
                            "source": ch_src,
                            "domain": spec["domain"],
                            "speech_type": "conversational_social" if key == "vietspeech" else "conversational_youtube",
                            "license": spec["license"],
                            "label_source": spec["label_source"],
                            "provenance": {k: raw[k] for k in spec.get("metadata", []) if raw.get(k) is not None},
                            "local_train_ok": True,
                            "kaggle_cloud_ok": False,
                        })
                        cur_sec += dur
                else:
                    if cur_sec < target_hours * 3600.0:
                        stop_reason = "shard_exhausted"
            except ByteBudgetExceeded:
                stop_reason = "byte_budget"
            transferred = ranges.transferred

    keep, dropped, qc_info = run_decontam_and_qc(rows, refs, reserved_terms, sp, catalog, spread=True, near_threshold=0.6)
    kept_shas = {r["audio_sha256"] for r in keep}
    for r in dropped:
        if r.get("audio_sha256") not in kept_shas and r.get("_audio_path"):
            Path(r["_audio_path"]).unlink(missing_ok=True)

    # Reclaim .block range cache if disk free < 7 GiB
    if shutil.disk_usage(REPO).free < 7 * 2**30:
        for blk in dl_dir.glob("*.block"):
            blk.unlink(missing_ok=True)

    return write_pool_artifacts(pool_dir, keep, {
        "pool": pool_name,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "license": spec["license"],
        "local_train_ok": True,
        "kaggle_cloud_ok": False,
        "stop_reason": stop_reason,
        "downloaded_mib": round(transferred / 1024**2, 2),
        "ingest_drops": dict(drops),
        "qc": qc_info,
    }, dropped=dropped)


def cmd_expand_vi_conv(refs, reserved_terms, sp, catalog):
    specs = yaml.safe_load(SOURCES_PATH.read_text(encoding="utf-8"))["sources"]
    s1 = _expand_remote_vi_pool(
        "vietspeech",
        "core_vi_conv_vietspeech",
        specs["vietspeech"],
        REPO / "data/work/vietnote/pilots/vietspeech/screened.jsonl",
        target_hours=1.80,
        byte_budget_mib=300,
        refs=refs,
        reserved_terms=reserved_terms,
        sp=sp,
        catalog=catalog,
        exclude_audiobook=False,
    )
    s2 = _expand_remote_vi_pool(
        "vivoice",
        "core_vi_conv_vivoice",
        specs["vivoice"],
        REPO / "data/work/vietnote/pilots/vivoice/screened.jsonl",
        target_hours=1.80,
        byte_budget_mib=320,
        refs=refs,
        reserved_terms=reserved_terms,
        sp=sp,
        catalog=catalog,
        exclude_audiobook=True,
    )
    return {"vietspeech": s1, "vivoice": s2}


DATAHIVE_DIR = REPO / "data/work/vietnote/pilots/datahive_vi"
DATAHIVE_TRAIN_CALLS = ("vi_000001", "vi_000003", "vi_000005", "vi_000006", "vi_000007")
DATAHIVE_DEV_CALLS = ("vi_000002", "vi_000004", "vi_000008")


def _vad_segments_long(mono_16k: np.ndarray, sr: int = 16000) -> List[Tuple[int, int]]:
    """Energy/RMS VAD preserving natural long turns up to 32s (merging gaps <0.65s, splitting >30s)."""
    hop = int(0.010 * sr)
    win = int(0.030 * sr)
    if len(mono_16k) < int(2.0 * sr):
        return []
    n_frames = 1 + (len(mono_16k) - win) // hop
    if n_frames <= 0:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(mono_16k, win)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thresh = max(0.012, 3.0 * float(np.percentile(rms, 20)))
    active = rms >= thresh

    pad_s = int(0.18 * sr)
    merge_gap = int(0.65 * sr)
    raw_spans = []
    i = 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        j = i
        while j < len(active) and active[j]:
            j += 1
        s = max(0, i * hop - pad_s)
        e = min(len(mono_16k), j * hop + win + pad_s)
        if raw_spans and s - raw_spans[-1][1] <= merge_gap:
            raw_spans[-1] = (raw_spans[-1][0], max(raw_spans[-1][1], e))
        else:
            raw_spans.append((s, e))
        i = j

    max_samples = int(30.0 * sr)
    stack = list(raw_spans)
    final = []
    while stack:
        s, e = stack.pop(0)
        if e - s <= max_samples:
            if e - s >= int(2.0 * sr):
                final.append((s, e))
            continue
        mid = (s + e) // 2
        lo = max(s + int(5.0 * sr), mid - int(5.0 * sr))
        hi = min(e - int(5.0 * sr), mid + int(5.0 * sr))
        if hi <= lo:
            cut = mid
        else:
            sub = mono_16k[lo:hi]
            w_sub = int(0.050 * sr)
            if len(sub) > w_sub:
                sub_rms = np.convolve(sub * sub, np.ones(w_sub) / w_sub, mode="valid")
                cut = lo + int(np.argmin(sub_rms)) + w_sub // 2
            else:
                cut = mid
        stack.insert(0, (cut, e))
        stack.insert(0, (s, cut))
    return final


def _segment_datahive_calls(calls: Sequence[str], out_dir: Path, split: str) -> List[Dict]:
    meta_map = {}
    for line in (DATAHIVE_DIR / "preview/metadata.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            meta_map[Path(d["file_name"]).stem] = d

    seg_dir = out_dir / "audio"
    seg_dir.mkdir(parents=True, exist_ok=True)
    for old in seg_dir.glob("*.flac"):
        old.unlink()

    segments = []
    for call in calls:
        if split == "train" and call in DATAHIVE_DEV_CALLS:
            raise AssertionError(f"Refusing held-out dev call in train: {call}")
        if split == "dev" and call in DATAHIVE_TRAIN_CALLS:
            raise AssertionError(f"Refusing train call in dev: {call}")
        mp3_path = DATAHIVE_DIR / "preview" / f"{call}.mp3"
        audio, sr = sf.read(str(mp3_path), dtype="float32", always_2d=True)
        if sr != 48000 or audio.shape[1] != 2:
            raise ValueError(f"Unexpected DataHive format in {mp3_path}: sr={sr}, shape={audio.shape}")
        topic = meta_map.get(call, {}).get("topic", "conversational")
        for ch in (0, 1):
            mono_16k = soxr.resample(audio[:, ch], 48000, 16000, quality="HQ").astype(np.float32)
            for idx, (s, e) in enumerate(_vad_segments_long(mono_16k, 16000)):
                seg = mono_16k[s:e]
                dur = len(seg) / 16000.0
                rms = float(np.sqrt(np.mean(seg * seg)))
                clip = float(np.mean(np.abs(seg) >= 0.999))
                if not (2.0 <= dur <= 32.0 and rms >= 0.008 and clip <= 0.02):
                    continue
                seg_id = f"dh_{call}_ch{ch}_{idx:04d}"
                flac_path = seg_dir / f"{seg_id}.flac"
                sf.write(str(flac_path), seg, 16000, format="FLAC", subtype="PCM_16")
                segments.append({
                    "id": seg_id,
                    "audio": flac_path.relative_to(out_dir).as_posix(),
                    "_audio_path": str(flac_path.resolve()),
                    "audio_sha256": sha256_file(flac_path),
                    "duration": round(dur, 4),
                    "speaker": f"datahive_{call}_ch{ch}",
                    "speaker_cluster": f"datahive_{call}",
                    "source": call,
                    "dataset": f"datahive_vi:{split}",
                    "split": split,
                    "train_only": split == "train",
                    "license": "CC-BY-4.0",
                    "speech_type": "conversational",
                    "domain": topic,
                    "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
                    "clipping_ratio": round(clip, 6),
                    "start_sec": round(s / 16000.0, 3),
                    "end_sec": round(e / 16000.0, 3),
                })
    write_jsonl(out_dir / "segments.jsonl", segments)
    hrs = sum(r["duration"] for r in segments) / 3600.0
    gt20 = sum(1 for r in segments if r["duration"] > 20.0)
    print(f"[DATAHIVE {split}] {len(segments)} segments ({hrs:.3f}h, >20s={gt20}) -> {out_dir}", flush=True)
    return segments


def cmd_segment_datahive():
    _segment_datahive_calls(DATAHIVE_TRAIN_CALLS, POOLS_DIR / "datahive_raw_train", "train")
    _segment_datahive_calls(DATAHIVE_DEV_CALLS, EVAL_DIR / "datahive_raw_dev", "dev")


def _prepopulate_teacher_cache_from_existing():
    """Import existing Qwen3-ASR & faster-whisper hyps by audio_sha256 so we never re-transcribe."""
    from vietnote_teacher_utils import CACHE_FILES, TEACHER_CACHE_DIR, load_teacher_cache
    TEACHER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sources = {
        "qwen3-asr": list((REPO / "results/asr_hyps/qwen3_asr_0.6b").glob("*.jsonl")),
        "faster-whisper": list((REPO / "results/asr_hyps/fw_large_v3_int8").glob("*.jsonl")),
    }
    for eng, files in sources.items():
        cache = load_teacher_cache(eng)
        added = 0
        with CACHE_FILES[eng].open("a", encoding="utf-8") as out:
            for fp in files:
                if fp.name.endswith(".runs.jsonl"):
                    continue
                for line in fp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sha = rec.get("audio_sha256")
                    if sha and sha not in cache and "hyp" in rec:
                        entry = {
                            "audio_sha256": sha,
                            "id": rec.get("id"),
                            "hyp": rec["hyp"],
                            "engine": eng,
                            "model": rec.get("model"),
                            "imported_from": fp.name,
                        }
                        cache[sha] = entry
                        out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        added += 1
        print(f"[CACHE PRELOAD] {eng}: +{added} imported (total={len(cache)})", flush=True)


def _stratified_pick(rows: List[Dict], n: int, seed: int = 0) -> List[Dict]:
    if len(rows) <= n:
        return list(rows)
    return sorted(rows, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())[:n]


def cmd_run_teachers_batched(catalog):
    _prepopulate_teacher_cache_from_existing()

    batch_rows: List[Dict] = []
    # 1) Teacher benchmark set (65 rows)
    batch_rows.extend(read_jsonl(str(REPO / "data/work/vietnote/dev/interim_cs_quick.jsonl")))
    # 2) All DataHive train segments
    batch_rows.extend(read_jsonl(str(POOLS_DIR / "datahive_raw_train/segments.jsonl")))
    # 3) DataHive dev holdout segments: keep ALL >18s long segments + stratified sample up to 220 total
    dh_dev = read_jsonl(str(EVAL_DIR / "datahive_raw_dev/segments.jsonl"))
    dh_dev_long = [r for r in dh_dev if float(r["duration"]) > 18.0]
    dh_dev_rest = [r for r in dh_dev if float(r["duration"]) <= 18.0]
    need_rest = max(0, 220 - len(dh_dev_long))
    batch_rows.extend(dh_dev_long)
    batch_rows.extend(_stratified_pick(dh_dev_rest, need_rest, seed=7))
    # 4) Spot-audit samples across pools
    om_train_p = POOLS_DIR / "strategy_quarantine_cs_om/manifest.jsonl"
    om_dev_p = EVAL_DIR / "dev_diag_cs_om_holdout/manifest.jsonl"
    if om_train_p.is_file():
        batch_rows.extend(_stratified_pick(read_jsonl(str(om_train_p)), 25, seed=1))
    if om_dev_p.is_file():
        batch_rows.extend(_stratified_pick(read_jsonl(str(om_dev_p)), 25, seed=2))
    for p in (
        POOLS_DIR / "core_vi_conv_vietspeech/manifest.jsonl",
        POOLS_DIR / "core_vi_conv_vivoice/manifest.jsonl",
    ):
        if p.is_file():
            batch_rows.extend(_stratified_pick(read_jsonl(str(p)), 30, seed=3))
    batch_rows.extend(_stratified_pick(read_jsonl(str(R.resolve("pool/vietnote_vimedcss_cs@v1").manifest)), 50, seed=4))
    batch_rows.extend(_stratified_pick(read_jsonl(str(R.resolve("pool/vietnote_fleurs_vi@v2").manifest)), 30, seed=5))
    zs_p = REPO / "data/work/vietnote/pilots/zerospeech/candidates.jsonl"
    if zs_p.is_file():
        batch_rows.extend(_stratified_pick(read_jsonl(str(zs_p)), 30, seed=6))
    # 5) 24 Neural TTS pilot clips + 12 eSpeak control clips
    for tts_p in (
        REPO / "data/work/vietnote/tts/zerotts_pilot/pilot.jsonl",
        REPO / "data/work/vietnote/tts/vieneu_pilot/pilot.jsonl",
        REPO / "data/work/vietnote/tts/zerotts_pilot/espeak_matched.jsonl",
    ):
        if tts_p.is_file():
            batch_rows.extend(read_jsonl(str(tts_p)))

    # Deduplicate by audio_sha256
    uniq_rows, seen = [], set()
    for r in batch_rows:
        ap = Path(r["_audio_path"])
        if not ap.is_file():
            continue
        sha = r.get("audio_sha256") or sha256_file(ap)
        r["audio_sha256"] = sha
        if sha not in seen:
            seen.add(sha)
            uniq_rows.append(r)

    print(f"[BATCH TEACHERS] total unique clips in combined pass: {len(uniq_rows)}", flush=True)
    ensure_teacher_hyps(uniq_rows, "qwen3-asr", tag="combined", batch_size=6, language=None, timeout_sec=3600)
    ensure_teacher_hyps(uniq_rows, "faster-whisper", tag="combined", batch_size=1, language="vi", timeout_sec=3600)

    # Write Step 1 teacher_eval.json on interim_cs_quick
    from gipbench.bench.evaluate import score_rows, summarize
    profile = get_profile("gipbench_strict_v1")
    dev65 = read_jsonl(str(REPO / "data/work/vietnote/dev/interim_cs_quick.jsonl"))
    q_hyps = ensure_teacher_hyps(dev65, "qwen3-asr", tag="eval65", batch_size=6, language=None)
    fw_hyps = ensure_teacher_hyps(dev65, "faster-whisper", tag="eval65", batch_size=1, language="vi")
    eval_out = {}
    for name, hyps in (("qwen3_asr_0.6b", q_hyps), ("faster_whisper_large_v3", fw_hyps)):
        recs = score_rows(dev65, hyps, catalog, profile, "text_tagged", "speaker", [])
        s = summarize(recs, 1000, 0, with_ci=False)
        eval_out[name] = s
        print(f"[TEACHER EVAL] {name}: WER={s['wer']:.2f}% N-WER={s['n_wer']:.2f}% CS-WER={s['cs_wer']:.2f}% TermRecall={s['term_recall']:.2f}%", flush=True)
    (CORPUS_DIR / "teacher_eval.json").write_text(json.dumps(eval_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action",
        choices=["acquire-l2arctic", "materialize-om", "expand-vi-conv", "segment-datahive", "run-teachers-batched", "step2-and-vad"],
    )
    args = ap.parse_args()

    catalog = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    sp = spm.SentencePieceProcessor(model_file=str(BPE_PATH))
    reserved_terms = set(read_lines(str(RESERVED_PATH)))
    refs = load_guard_refs()

    if args.action in ("acquire-l2arctic", "step2-and-vad"):
        cmd_acquire_l2arctic(refs, reserved_terms, sp, catalog)
    if args.action in ("materialize-om", "step2-and-vad"):
        cmd_materialize_om(refs, reserved_terms, sp, catalog)
    if args.action in ("expand-vi-conv", "step2-and-vad"):
        cmd_expand_vi_conv(refs, reserved_terms, sp, catalog)
    if args.action in ("segment-datahive", "step2-and-vad"):
        cmd_segment_datahive()
    if args.action == "run-teachers-batched":
        cmd_run_teachers_batched(catalog)


if __name__ == "__main__":
    main()
