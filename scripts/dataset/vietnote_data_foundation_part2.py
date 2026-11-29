"""VietNote Data Foundation Part 2: supervision fix, pool consolidation, diagnostic dev sets, and mixtures/bundles."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from zipfile import ZipFile

import numpy as np
import sentencepiece as spm

from gipbench.bench.evaluate import score_rows, summarize
from gipbench.core import release as R
from gipbench.core.decontam import dup_key, find_terms_in_texts, read_lines
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import manifest_sha256, read_jsonl, write_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.tagging import auto_tag
from gipbench.core.textnorm import Catalog, basic_tokens, normalize_hyp, plain_text
from gipbench.dataset.pseudolabel.agreement import agree, pair_wer, vi_wer
from gipbench.dataset.release.clean_pool import verify
from gipbench.infer.cache import HashIndex, HypLookup
from gipbench.model.execution.kaggle.bundle import (
    _authorized_dev_splits,
    _common_diag_files,
    _portable_flac_rows,
    add_bundle_members,
    write_zip,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vietnote_data_foundation import (  # noqa: E402
    BPE_PATH,
    CORPUS_DIR,
    DATAHIVE_DEV_CALLS,
    DATAHIVE_TRAIN_CALLS,
    EVAL_DIR,
    POOLS_DIR,
    RESERVED_PATH,
    REVIEW_DIR,
    load_guard_refs,
    run_decontam_and_qc,
    write_pool_artifacts,
)
from vietnote_teacher_utils import load_teacher_cache  # noqa: E402

MIXTURES_DIR = CORPUS_DIR / "mixtures"


def _norm_en_spans(text_tagged: str, catalog: Catalog) -> List[str]:
    spans = re.findall(r"<en>([^<>]+)</en>", text_tagged or "")
    out = []
    for s in spans:
        toks = normalize_hyp(s, catalog, "strict")
        if toks:
            out.append(" ".join(toks))
    return out


def _norm_pair_wer(a: str, b: str, catalog: Catalog, profile) -> float:
    ta = normalize_hyp(profile.pre(a or ""), catalog, profile.catalog_mode)
    tb = normalize_hyp(profile.pre(b or ""), catalog, profile.catalog_mode)
    return pair_wer(ta, tb)


def _load_tsv_first_col(path: Path) -> set[str]:
    out = set()
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        col = s.split("\t")[0].strip().lower()
        if col and col not in {"term", "name", "word", "abbr"}:
            out.add(col)
    return out


def _spot_eval(rows: List[Dict], q_cache: Dict, fw_cache: Dict, catalog: Catalog, profile) -> Dict:
    sub_q, sub_fw = [], []
    hyps_q, hyps_fw = {}, {}
    for r in rows:
        sha = r.get("audio_sha256")
        if sha in q_cache:
            hyps_q[r["id"]] = q_cache[sha]["hyp"]
            sub_q.append(r)
        if sha in fw_cache:
            hyps_fw[r["id"]] = fw_cache[sha]["hyp"]
            sub_fw.append(r)
    out = {}
    for name, sub, hyps in (("qwen3_asr_0.6b", sub_q, hyps_q), ("fw_large_v3", sub_fw, hyps_fw)):
        if not sub:
            continue
        recs = score_rows(sub, hyps, catalog, profile, "text_tagged", "speaker", [])
        s = summarize(recs, 100, 0, with_ci=False)
        out[name] = {
            "n": len(sub),
            "wer": round(s["wer"], 2) if s.get("wer") is not None else None,
            "n_wer": round(s["n_wer"], 2) if s.get("n_wer") is not None else None,
            "cs_wer": round(s["cs_wer"], 2) if s.get("cs_wer") is not None else None,
            "term_recall": round(s["term_recall"], 2) if s.get("term_recall") is not None else None,
        }
    return out


def _fix_datahive_supervision(refs, reserved_terms, sp, catalog, profile, q_cache, fw_cache) -> Dict:
    raw_rows = read_jsonl(str(POOLS_DIR / "datahive_raw_train/segments.jsonl"))
    dev_raw = read_jsonl(str(EVAL_DIR / "datahive_raw_dev/segments.jsonl"))
    if any(r.get("source") in DATAHIVE_DEV_CALLS for r in raw_rows):
        raise AssertionError("Held-out dev call detected in DataHive raw train segments")

    # Select primary teacher based on interim_cs_quick benchmark if available
    primary_eng = "qwen3-asr"
    te_path = CORPUS_DIR / "teacher_eval.json"
    if te_path.is_file():
        te = json.loads(te_path.read_text(encoding="utf-8"))
        q_w = te.get("qwen3_asr_0.6b", {}).get("wer", 999.0)
        fw_w = te.get("faster_whisper_large_v3", {}).get("wer", 999.0)
        primary_eng = "qwen3-asr" if q_w <= fw_w else "faster-whisper"

    enriched = []
    missing_teacher = 0
    for r in raw_rows:
        sha = r["audio_sha256"]
        if sha not in q_cache or sha not in fw_cache:
            missing_teacher += 1
            continue
        hq = q_cache[sha]["hyp"].strip()
        hfw = fw_cache[sha]["hyp"].strip()
        primary_hyp = hq if primary_eng == "qwen3-asr" else hfw
        if not primary_hyp:
            continue
        tq = auto_tag(hq, catalog)
        tfw = auto_tag(hfw, catalog)
        q_spans = _norm_en_spans(tq["text_tagged"], catalog)
        fw_spans = _norm_en_spans(tfw["text_tagged"], catalog)
        p_wer = _norm_pair_wer(hq, hfw, catalog, profile)
        # Also compute VI-only pair WER
        vi_q = re.sub(r"<en>[^<>]+</en>", "", tq["text_tagged"])
        vi_fw = re.sub(r"<en>[^<>]+</en>", "", tfw["text_tagged"])
        vi_p_wer = _norm_pair_wer(vi_q, vi_fw, catalog, profile)
        toks = normalize_hyp(profile.pre(primary_hyp), catalog, profile.catalog_mode)

        item = dict(r)
        item.update({
            "text": primary_hyp,
            "text_tagged": (tq["text_tagged"] if primary_eng == "qwen3-asr" else tfw["text_tagged"]),
            "qwen3_hyp": hq,
            "fw_large_v3_hyp": hfw,
            "qwen3_spans": q_spans,
            "fw_spans": fw_spans,
            "teacher_pair_wer": round(p_wer, 4),
            "vi_pair_wer": round(vi_p_wer, 4),
            "n_tokens": len(toks),
            "label_source": f"pseudo:qwen3+fw_large_v3_agreed(primary={primary_eng})",
            "pseudo_labeled": True,
            "human_reviewed": False,
            "local_train_ok": True,
            "kaggle_cloud_ok": True,
        })
        enriched.append(item)

    extra_dev = list(refs) + [("datahive_raw_dev", dev_raw)]
    keep, dropped, qc_info = run_decontam_and_qc(enriched, extra_dev, reserved_terms, sp, catalog, spread=False, near_threshold=0.6)

    vi_conv, cs_verified, review_rows, dropped_sup = [], [], [], []
    for r in keep:
        if r["n_tokens"] < 4:
            dropped_sup.append(dict(r, drop_reason="short_lt4_tokens"))
            continue
        qs, fws = r["qwen3_spans"], r["fw_spans"]
        if not qs and not fws:
            if r["teacher_pair_wer"] <= 0.20:
                nr = dict(r, language_category="vi", utterance_type="vi_only", en_spans=[])
                vi_conv.append(nr)
            else:
                dropped_sup.append(dict(r, drop_reason="vi_teacher_disagreement_gt20"))
                if r["teacher_pair_wer"] <= 0.35:
                    review_rows.append({
                        "id": r["id"], "audio": r["audio"], "duration": r["duration"],
                        "qwen3_hyp": r["qwen3_hyp"], "fw_large_v3_hyp": r["fw_large_v3_hyp"],
                        "qwen3_spans": "", "fw_spans": "", "teacher_pair_wer": r["teacher_pair_wer"],
                        "reason": "vi_borderline_disagreement", "decision": "", "corrected_text_tagged": "",
                    })
        else:
            outside = re.sub(r"<en>[^<>]+</en>", "", r["text_tagged"])
            if qs and fws and qs == fws and r["vi_pair_wer"] <= 0.25 and any(c.isalpha() for c in outside):
                nr = dict(r, language_category="mixed", utterance_type="intra_sentence_cs", en_spans=qs)
                cs_verified.append(nr)
                review_rows.append({
                    "id": r["id"], "audio": r["audio"], "duration": r["duration"],
                    "qwen3_hyp": r["qwen3_hyp"], "fw_large_v3_hyp": r["fw_large_v3_hyp"],
                    "qwen3_spans": "|".join(qs), "fw_spans": "|".join(fws), "teacher_pair_wer": r["teacher_pair_wer"],
                    "reason": "cs_agreed_spot_check", "decision": "", "corrected_text_tagged": "",
                })
            else:
                dropped_sup.append(dict(r, drop_reason="unverified_or_disagreed_en_span"))
                review_rows.append({
                    "id": r["id"], "audio": r["audio"], "duration": r["duration"],
                    "qwen3_hyp": r["qwen3_hyp"], "fw_large_v3_hyp": r["fw_large_v3_hyp"],
                    "qwen3_spans": "|".join(qs), "fw_spans": "|".join(fws), "teacher_pair_wer": r["teacher_pair_wer"],
                    "reason": "en_span_uncertain_or_disagreed", "decision": "", "corrected_text_tagged": "",
                })

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rev_csv = REVIEW_DIR / "datahive_en_selective_review.csv"
    with rev_csv.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["id", "audio", "duration", "qwen3_hyp", "fw_large_v3_hyp", "qwen3_spans", "fw_spans",
                  "teacher_pair_wer", "reason", "decision", "corrected_text_tagged"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rr in review_rows:
            w.writerow(rr)

    vi_sum = write_pool_artifacts(POOLS_DIR / "core_vi_conv_datahive", vi_conv, {
        "pool": "core_vi_conv_datahive",
        "repo": "datahiveai/multilingual-conversations-sample",
        "license": "CC-BY-4.0",
        "local_train_ok": True,
        "kaggle_cloud_ok": True,
        "primary_teacher": primary_eng,
        "verifier_teacher": "faster-whisper" if primary_eng == "qwen3-asr" else "qwen3-asr",
        "vietnote_self_labeled_rows": 0,
        "qc": qc_info,
    }, dropped=dropped + dropped_sup)

    cs_sum = write_pool_artifacts(POOLS_DIR / "core_real_cs_datahive_verified", cs_verified, {
        "pool": "core_real_cs_datahive_verified",
        "repo": "datahiveai/multilingual-conversations-sample",
        "license": "CC-BY-4.0",
        "local_train_ok": True,
        "kaggle_cloud_ok": True,
        "primary_teacher": primary_eng,
        "verifier_teacher": "faster-whisper" if primary_eng == "qwen3-asr" else "qwen3-asr",
        "vietnote_self_labeled_rows": 0,
        "requires_exact_en_span_agreement": True,
    })

    # Compare against old noisy VietNote self-labeled DataHive manifest
    old_dh = read_jsonl(str(REPO / "data/work/vietnote/curation/datahive_train_curated.jsonl"))
    old_en = [r for r in old_dh if r.get("has_en_span") or "<en>" in (r.get("text_tagged") or "")]
    old_vi = [r for r in old_dh if r not in old_en]
    fix_report = {
        "primary_teacher": primary_eng,
        "raw_segments_total": len(raw_rows),
        "missing_teacher_rows": missing_teacher,
        "old_vietnote_self_labeled": {
            "total_rows": len(old_dh),
            "total_hours": round(sum(float(r["duration"]) for r in old_dh) / 3600, 4),
            "noisy_en_rows": len(old_en),
            "noisy_en_hours": round(sum(float(r["duration"]) for r in old_en) / 3600, 4),
            "vi_only_rows": len(old_vi),
            "vi_only_hours": round(sum(float(r["duration"]) for r in old_vi) / 3600, 4),
            "removed_noisy_examples": [r.get("text_tagged") for r in old_en[:8]],
        },
        "new_independent_dual_teacher": {
            "vi_conv_rows": vi_sum["rows"],
            "vi_conv_hours": vi_sum["unique_hours"],
            "vi_conv_gt20s_hours": vi_sum["gt20s_hours"],
            "verified_cs_rows": cs_sum["rows"],
            "verified_cs_hours": cs_sum["unique_hours"],
            "selective_review_queued": len(review_rows),
            "selective_review_csv": rev_csv.relative_to(REPO).as_posix(),
        },
    }
    (CORPUS_DIR / "supervision_fix_report.json").write_text(json.dumps(fix_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"vi_conv": vi_sum, "cs_verified": cs_sum, "fix_report": fix_report}


def _build_read_replay_4h(refs, reserved_terms, sp, catalog, q_cache, fw_cache) -> Dict:
    """Select ~4.000h clean VI read replay from FLEURS v2 + speaker-disjoint CV_other_curated, disjoint from authorized_dev."""
    splits = _authorized_dev_splits()
    valid_sel = splits["valid_sel"]
    valid_ids = {r["id"] for r in valid_sel}
    valid_sources = {str(r.get("source") or "") for r in valid_sel}
    valid_shas = {r.get("audio_sha256") for r in valid_sel if r.get("audio_sha256")}

    cv_curated = [
        dict(r, utterance_type="vi_only", language_category="vi", speech_type="read", local_train_ok=True, kaggle_cloud_ok=True)
        for r in read_jsonl(str(REPO / "data/work/vietnote/curation/cv_other_curated.jsonl"))
        if str(r.get("speaker") or "") not in splits["dev_cv_speakers"]
        and r["id"] not in valid_ids
        and r.get("audio_sha256") not in valid_shas
        and float(r["duration"]) >= 1.5
    ]
    cv_hrs = sum(float(r["duration"]) for r in cv_curated) / 3600.0

    # Take ALL 44 train >20s FLEURS clips + deterministic 2-20s source-disjoint clips to hit 4.000h total
    fleurs_gt20 = [
        dict(r, utterance_type="vi_only", language_category="vi", speech_type="read", local_train_ok=True, kaggle_cloud_ok=True)
        for r in splits["train_fleurs_gt20"]
        if float(r["duration"]) <= 35.0
    ]
    fleurs_le20 = []
    by_src = splits["fleurs_le20_by_src"]
    for k in splits["fleurs_src_keys"][26:]:
        r = dict(by_src[k][0], utterance_type="vi_only", language_category="vi", speech_type="read", local_train_ok=True, kaggle_cloud_ok=True)
        if r["id"] not in valid_ids and str(r.get("source") or "") not in valid_sources and r.get("audio_sha256") not in valid_shas:
            fleurs_le20.append(r)

    chosen = list(cv_curated) + list(fleurs_gt20)
    cur_sec = sum(float(r["duration"]) for r in chosen)
    target_sec = 4.0 * 3600.0
    for r in sorted(fleurs_le20, key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest()):
        if cur_sec >= target_sec:
            break
        chosen.append(r)
        cur_sec += float(r["duration"])

    # Normalize _audio_path relative to pool dir as absolute or repo-relative? write_jsonl keeps `audio`, let's set audio relative to pool_dir!
    pool_dir = POOLS_DIR / "core_vi_read_replay_4h"
    pool_dir.mkdir(parents=True, exist_ok=True)
    import os
    for r in chosen:
        r["audio"] = os.path.relpath(r["_audio_path"], pool_dir).replace(os.sep, "/")

    profile = get_profile("gipbench_strict_v1")
    fleurs_spot = [r for r in chosen if "fleurs" in str(r.get("dataset") or "") and r.get("audio_sha256") in q_cache]
    if not fleurs_spot:
        fleurs_all = read_jsonl(str(R.resolve("pool/vietnote_fleurs_vi@v2").manifest))
        fleurs_spot = [r for r in fleurs_all if r.get("audio_sha256") in q_cache][:30]
    spot_metrics = _spot_eval(fleurs_spot[:30], q_cache, fw_cache, catalog, profile)

    return write_pool_artifacts(pool_dir, chosen, {
        "pool": "core_vi_read_replay_4h",
        "sources": ["pool/vietnote_fleurs_vi@v2 (disjoint from authorized_dev, includes all <=35s >20s train clips)", "cv_other_curated.jsonl"],
        "license": "CC-BY-4.0 / CC0-1.0",
        "local_train_ok": True,
        "kaggle_cloud_ok": True,
        "cv_hours": round(cv_hrs, 4),
        "fleurs_hours": round((cur_sec / 3600.0) - cv_hrs, 4),
        "spot_audit_fleurs_30": spot_metrics,
    })


def _consolidate_existing_and_strategy_pools(refs, reserved_terms, sp, catalog, profile, q_cache, fw_cache) -> Dict[str, Dict]:
    import os
    pools_meta: Dict[str, Dict] = {}

    # 1) core_real_cs_vimedcss (reuse pool/vietnote_vimedcss_cs@v1)
    vim_rows = read_jsonl(str(R.resolve("pool/vietnote_vimedcss_cs@v1").manifest))
    vim_dir = POOLS_DIR / "core_real_cs_vimedcss"
    vim_dir.mkdir(parents=True, exist_ok=True)
    vim_out = []
    for r in vim_rows:
        nr = dict(r)
        nr["audio"] = os.path.relpath(r["_audio_path"], vim_dir).replace(os.sep, "/")
        nr["utterance_type"] = "intra_sentence_cs"
        nr["local_train_ok"] = True
        nr["kaggle_cloud_ok"] = False
        vim_out.append(nr)
    vim_spot = sorted(vim_out, key=lambda r: hashlib.sha256(f"4:{r['id']}".encode()).hexdigest())[:50]
    pools_meta["core_real_cs_vimedcss"] = write_pool_artifacts(vim_dir, vim_out, {
        "pool": "core_real_cs_vimedcss",
        "parent_release": "pool/vietnote_vimedcss_cs@v1",
        "license": "CC-BY-4.0 card (pending YouTube recording/cloud transfer rights)",
        "local_train_ok": True,
        "kaggle_cloud_ok": False,
        "spot_audit_50": _spot_eval(vim_spot, q_cache, fw_cache, catalog, profile),
    })

    # 2) core_real_cs_vss (reuse pool/vss_cs@v5 + cached Qwen3 & FW span-level audit + 163 tiny human review tags)
    vss_rows = read_jsonl(str(R.resolve("pool/vss_cs@v5").manifest))
    tiny_ids = {r["id"]: r for r in read_jsonl(str(REPO / "data/work/vietnote/v02/tiny/train.jsonl"))}
    vss_dir = POOLS_DIR / "core_real_cs_vss"
    vss_dir.mkdir(parents=True, exist_ok=True)
    vss_out, distilled_indep = [], []
    span_both, span_qwen_only, span_disagree = 0, 0, 0
    for r in vss_rows:
        sha = r.get("audio_sha256")
        hq = q_cache[sha]["hyp"] if sha in q_cache else None
        hfw = fw_cache[sha]["hyp"] if sha in fw_cache else None
        ref_spans = _norm_en_spans(r["text_tagged"], catalog)
        q_spans = _norm_en_spans(auto_tag(hq, catalog)["text_tagged"], catalog) if hq else []
        fw_spans = _norm_en_spans(auto_tag(hfw, catalog)["text_tagged"], catalog) if hfw else []
        dual_span_ok = bool(ref_spans and hq and hfw and q_spans == ref_spans and fw_spans == ref_spans)
        q_span_ok = bool(ref_spans and hq and q_spans == ref_spans)
        if dual_span_ok:
            span_both += 1
        elif q_span_ok:
            span_qwen_only += 1
        else:
            span_disagree += 1
        nr = dict(r)
        nr["audio"] = os.path.relpath(r["_audio_path"], vss_dir).replace(os.sep, "/")
        nr["utterance_type"] = "intra_sentence_cs"
        nr["human_reviewed_tiny163"] = r["id"] in tiny_ids
        nr["dual_teacher_span_verified"] = dual_span_ok
        nr["qwen3_span_verified"] = q_span_ok
        nr["local_train_ok"] = True
        nr["kaggle_cloud_ok"] = False
        vss_out.append(nr)
        if dual_span_ok:
            dr = dict(nr)
            dr["audio"] = os.path.relpath(r["_audio_path"], POOLS_DIR / "strategy_distilled_cs_independent").replace(os.sep, "/")
            distilled_indep.append(dr)

    pools_meta["core_real_cs_vss"] = write_pool_artifacts(vss_dir, vss_out, {
        "pool": "core_real_cs_vss",
        "parent_release": "pool/vss_cs@v5",
        "license": "MIT card (pending YouTube recording/cloud transfer rights)",
        "local_train_ok": True,
        "kaggle_cloud_ok": False,
        "span_audit": {
            "total": len(vss_out),
            "human_reviewed_tiny163": sum(1 for r in vss_out if r["human_reviewed_tiny163"]),
            "dual_teacher_span_verified": span_both,
            "qwen3_only_span_verified": span_qwen_only,
            "span_disagree_or_partial": span_disagree,
        },
    })

    # 3) core_vi_conv_distill_vss (reuse pool/distill@v6)
    dist_rows = read_jsonl(str(R.resolve("pool/distill@v6").manifest))
    dist_dir = POOLS_DIR / "core_vi_conv_distill_vss"
    dist_dir.mkdir(parents=True, exist_ok=True)
    dist_out = []
    for r in dist_rows:
        nr = dict(r)
        nr["audio"] = os.path.relpath(r["_audio_path"], dist_dir).replace(os.sep, "/")
        nr["utterance_type"] = "vi_only"
        nr["local_train_ok"] = True
        nr["kaggle_cloud_ok"] = False
        dist_out.append(nr)
    pools_meta["core_vi_conv_distill_vss"] = write_pool_artifacts(dist_dir, dist_out, {
        "pool": "core_vi_conv_distill_vss",
        "parent_release": "pool/distill@v6",
        "license": "MIT card (pending YouTube recording/cloud transfer rights)",
        "local_train_ok": True,
        "kaggle_cloud_ok": False,
    })

    # 4) strategy_distilled_cs_independent (dual-teacher verified VSS CS + DataHive CS)
    dh_cs_p = POOLS_DIR / "core_real_cs_datahive_verified/manifest.jsonl"
    if dh_cs_p.is_file():
        for r in read_jsonl(str(dh_cs_p)):
            dr = dict(r)
            dr["audio"] = os.path.relpath(r["_audio_path"], POOLS_DIR / "strategy_distilled_cs_independent").replace(os.sep, "/")
            distilled_indep.append(dr)
    pools_meta["strategy_distilled_cs_independent"] = write_pool_artifacts(
        POOLS_DIR / "strategy_distilled_cs_independent",
        distilled_indep,
        {
            "pool": "strategy_distilled_cs_independent",
            "strategy_role": "Independently dual-teacher (Qwen3+Whisper large-v3) span-verified CS supervision",
            "audio_overlap_with": ["core_real_cs_vss", "core_real_cs_datahive_verified"],
            "local_train_ok": True,
            "kaggle_cloud_ok": False,
            "include_in_conventional_baseline": False,
        },
    )

    # 5) strategy_rare_terms_entities & 6) strategy_confusables_cs (derived from core_real_cs_vimedcss + core_real_cs_vss)
    all_cs = vim_out + vss_out
    term_counts = Counter()
    for r in all_cs:
        for t in _norm_en_spans(r["text_tagged"], catalog):
            term_counts[t] += 1
    sp_proc = spm.SentencePieceProcessor(model_file=str(BPE_PATH))
    en_names = _load_tsv_first_col(REPO / "configs/dataset/labeling/en_names.tsv")
    confusables = _load_tsv_first_col(REPO / "configs/dataset/labeling/confusables.tsv")

    rare_rows, conf_rows = [], []
    rare_dir = POOLS_DIR / "strategy_rare_terms_entities"
    conf_dir = POOLS_DIR / "strategy_confusables_cs"
    for r in all_cs:
        spans = _norm_en_spans(r["text_tagged"], catalog)
        is_rare_or_ent = False
        is_conf = False
        for t in spans:
            pieces = len(sp_proc.encode(t, out_type=int))
            toks = t.split()
            if (term_counts[t] <= 4 and pieces >= 3) or any(w in en_names for w in toks):
                is_rare_or_ent = True
            if t in confusables or any(w in confusables for w in toks) or (len(toks) == 1 and len(t) <= 5):
                is_conf = True
        if is_rare_or_ent:
            rr = dict(r)
            rr["audio"] = os.path.relpath(r["_audio_path"], rare_dir).replace(os.sep, "/")
            rare_rows.append(rr)
        if is_conf:
            cr = dict(r)
            cr["audio"] = os.path.relpath(r["_audio_path"], conf_dir).replace(os.sep, "/")
            conf_rows.append(cr)

    pools_meta["strategy_rare_terms_entities"] = write_pool_artifacts(rare_dir, rare_rows, {
        "pool": "strategy_rare_terms_entities",
        "strategy_role": "Rare English terms (freq<=4, BPE>=3) & named entities",
        "audio_overlap_with": ["core_real_cs_vimedcss", "core_real_cs_vss"],
        "local_train_ok": True,
        "kaggle_cloud_ok": False,
        "include_in_conventional_baseline": False,
    })
    pools_meta["strategy_confusables_cs"] = write_pool_artifacts(conf_dir, conf_rows, {
        "pool": "strategy_confusables_cs",
        "strategy_role": "Genuine CS utterances with confusable/short EN spans (replaces non-CS VIVOS confusable_train@v3)",
        "audio_overlap_with": ["core_real_cs_vimedcss", "core_real_cs_vss"],
        "local_train_ok": True,
        "kaggle_cloud_ok": False,
        "include_in_conventional_baseline": False,
    })

    # 7) strategy_external_synth_zerospeech (quarantined, with Qwen3+FW spot audit)
    zs_rows = read_jsonl(str(REPO / "data/work/vietnote/pilots/zerospeech/candidates.jsonl"))
    zs_dir = POOLS_DIR / "strategy_external_synth_zerospeech"
    zs_dir.mkdir(parents=True, exist_ok=True)
    zs_out = []
    for r in zs_rows:
        nr = dict(r)
        nr["audio"] = os.path.relpath(r["_audio_path"], zs_dir).replace(os.sep, "/")
        nr["local_train_ok"] = False
        nr["kaggle_cloud_ok"] = False
        nr["quarantine_reason"] = "unresolved_blossomsai_source_text_license_and_unreviewed_pronunciation"
        zs_out.append(nr)
    zs_spot = sorted(zs_out, key=lambda r: hashlib.sha256(f"6:{r['id']}".encode()).hexdigest())[:30]
    for sr in zs_spot:
        sr["text_tagged"] = auto_tag(sr.get("text_tagged") or sr.get("text_orig") or "", catalog)["text_tagged"]
    pools_meta["strategy_external_synth_zerospeech"] = write_pool_artifacts(zs_dir, zs_out, {
        "pool": "strategy_external_synth_zerospeech",
        "strategy_role": "External synthetic CS pilot (ZeroSpeech)",
        "license": "CC-BY-NC-4.0 (BlossomsAI source text license unresolved)",
        "local_train_ok": False,
        "kaggle_cloud_ok": False,
        "include_in_conventional_baseline": False,
        "spot_audit_30": _spot_eval(zs_spot, q_cache, fw_cache, catalog, profile),
    })

    # 8) strategy_custom_tts_pilot (24 samples, independent Qwen3+FW ASR check, still blocked on human blind review)
    tts_dir = POOLS_DIR / "strategy_custom_tts_pilot"
    tts_dir.mkdir(parents=True, exist_ok=True)
    tts_rows = []
    for p in (REPO / "data/work/vietnote/tts/zerotts_pilot/pilot.jsonl", REPO / "data/work/vietnote/tts/vieneu_pilot/pilot.jsonl"):
        for r in read_jsonl(str(p)):
            nr = dict(r)
            nr["audio"] = os.path.relpath(r["_audio_path"], tts_dir).replace(os.sep, "/")
            nr["local_train_ok"] = False
            nr["kaggle_cloud_ok"] = False
            nr["quarantine_reason"] = "pending_24_sample_human_blind_listening_review"
            tts_rows.append(nr)
    pools_meta["strategy_custom_tts_pilot"] = write_pool_artifacts(tts_dir, tts_rows, {
        "pool": "strategy_custom_tts_pilot",
        "strategy_role": "Custom Neural TTS pilot (ZeroTTS 12 + VieNeu 12; scaling blocked pending human listening)",
        "human_blind_reviewed": 0,
        "local_train_ok": False,
        "kaggle_cloud_ok": False,
        "include_in_conventional_baseline": False,
        "teacher_asr_check_24": _spot_eval(tts_rows, q_cache, fw_cache, catalog, profile),
    })

    # 9) control_native_en_librispeech (reuse pool/vietnote_librispeech_en@v2, fixed en_only tagging)
    lib_rows = read_jsonl(str(R.resolve("pool/vietnote_librispeech_en@v2").manifest))
    lib_dir = POOLS_DIR / "control_native_en_librispeech"
    lib_dir.mkdir(parents=True, exist_ok=True)
    lib_out = []
    for r in lib_rows:
        nr = dict(r)
        nr["audio"] = os.path.relpath(r["_audio_path"], lib_dir).replace(os.sep, "/")
        nr["text_tagged"] = re.sub(r"</?en>", "", nr.get("text_tagged") or nr.get("text_orig") or "")
        nr["utterance_type"] = "en_only"
        nr["local_train_ok"] = True
        nr["kaggle_cloud_ok"] = True
        lib_out.append(nr)
    pools_meta["control_native_en_librispeech"] = write_pool_artifacts(lib_dir, lib_out, {
        "pool": "control_native_en_librispeech",
        "parent_release": "pool/vietnote_librispeech_en@v2",
        "license": "CC-BY-4.0",
        "role": "Native EN audiobook control/ablation ONLY (NOT CS supervision)",
        "local_train_ok": True,
        "kaggle_cloud_ok": True,
        "include_in_conventional_baseline": False,
    })
    return pools_meta


def _enrich_existing_new_pools_spot_audit(q_cache, fw_cache, catalog, profile):
    """Attach spot_audit_30/50 stats to VietSpeech, viVoice, and OM summaries built in Step 2."""
    for name, n_samp, seed in (
        ("core_vi_conv_vietspeech", 30, 3),
        ("core_vi_conv_vivoice", 30, 3),
    ):
        p = POOLS_DIR / name
        rows = read_jsonl(str(p / "manifest.jsonl"))
        spot = sorted(rows, key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())[:n_samp]
        summ_p = p / "summary.json"
        summ = json.loads(summ_p.read_text(encoding="utf-8"))
        summ["spot_audit_30"] = _spot_eval(spot, q_cache, fw_cache, catalog, profile)
        summ_p.write_text(json.dumps(summ, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    om_train_p = POOLS_DIR / "strategy_quarantine_cs_om/manifest.jsonl"
    om_dev_p = EVAL_DIR / "dev_diag_cs_om_holdout/manifest.jsonl"
    if om_train_p.is_file() and om_dev_p.is_file():
        s1 = sorted(read_jsonl(str(om_train_p)), key=lambda r: hashlib.sha256(f"1:{r['id']}".encode()).hexdigest())[:25]
        s2 = sorted(read_jsonl(str(om_dev_p)), key=lambda r: hashlib.sha256(f"2:{r['id']}".encode()).hexdigest())[:25]
        summ_p = POOLS_DIR / "strategy_quarantine_cs_om/summary.json"
        summ = json.loads(summ_p.read_text(encoding="utf-8"))
        summ["spot_audit_50"] = _spot_eval(s1 + s2, q_cache, fw_cache, catalog, profile)
        summ_p.write_text(json.dumps(summ, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cmd_finalize_supervision_and_pools(refs, reserved_terms, sp, catalog):
    profile = get_profile("gipbench_strict_v1")
    q_cache = load_teacher_cache("qwen3-asr")
    fw_cache = load_teacher_cache("faster-whisper")

    _fix_datahive_supervision(refs, reserved_terms, sp, catalog, profile, q_cache, fw_cache)
    _build_read_replay_4h(refs, reserved_terms, sp, catalog, q_cache, fw_cache)
    _consolidate_existing_and_strategy_pools(refs, reserved_terms, sp, catalog, profile, q_cache, fw_cache)
    _enrich_existing_new_pools_spot_audit(q_cache, fw_cache, catalog, profile)

    # Build global deduplicated index across all pools in POOLS_DIR
    all_summaries = {}
    sha_sets = {"local_usable": set(), "local_core": set(), "kaggle_core": set(), "kaggle_all": set(), "quarantined": set(), "all_acquired": set()}
    dur_by_sha: Dict[str, float] = {}
    for p in sorted(POOLS_DIR.iterdir()):
        if not (p.is_dir() and (p / "summary.json").is_file() and (p / "manifest.jsonl").is_file()):
            continue
        summ = json.loads((p / "summary.json").read_text(encoding="utf-8"))
        all_summaries[p.name] = summ
        rows = read_jsonl(str(p / "manifest.jsonl"))
        for r in rows:
            sha = r["audio_sha256"]
            dur_by_sha[sha] = float(r["duration"])
            sha_sets["all_acquired"].add(sha)
            if summ.get("local_train_ok"):
                sha_sets["local_usable"].add(sha)
                if p.name.startswith("core_"):
                    sha_sets["local_core"].add(sha)
            else:
                sha_sets["quarantined"].add(sha)
            if summ.get("kaggle_cloud_ok"):
                sha_sets["kaggle_all"].add(sha)
                if p.name.startswith("core_"):
                    sha_sets["kaggle_core"].add(sha)

    # Include VIVOS local-only read reservoir in global counts without double-counting
    vivos_rows = read_jsonl(str(R.resolve("pool/vivos_train@v3").manifest))
    for r in vivos_rows:
        sha = r["audio_sha256"]
        dur_by_sha[sha] = float(r["duration"])
        sha_sets["all_acquired"].add(sha)
        sha_sets["local_usable"].add(sha)

    index = {
        "unique_deduplicated_hours": {
            k: round(sum(dur_by_sha[s] for s in shas) / 3600.0, 4)
            for k, shas in sha_sets.items()
        },
        "vivos_train_v3_local_nc_hours": round(sum(float(r["duration"]) for r in vivos_rows) / 3600.0, 4),
        "blocked_or_pending": {
            "vietprism": {"hours": 0.0, "status": "pending_author_approval"},
            "canvec": {"hours": 0.0, "status": "blocked_audio_by_author_request"},
            "vimd_train": {"hours": 0.0, "status": "CC-BY-NC-ND-4.0_dev_holdout_only"},
        },
        "pools": all_summaries,
    }
    (CORPUS_DIR / "corpus_manifest_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[INDEX] unique hours:", index["unique_deduplicated_hours"], flush=True)


# ------------------------------------------------------------------ Step 5: Independent Diagnostic Dev Sets
def cmd_build_eval(refs, reserved_terms, sp, catalog):
    profile = get_profile("gipbench_strict_v1")
    q_cache = load_teacher_cache("qwen3-asr")
    fw_cache = load_teacher_cache("faster-whisper")

    dev_raw = read_jsonl(str(EVAL_DIR / "datahive_raw_dev/segments.jsonl"))
    if any(r.get("source") in DATAHIVE_TRAIN_CALLS for r in dev_raw):
        raise AssertionError("Train call detected in DataHive dev segments")

    dh_vi, dh_cs = [], []
    for r in dev_raw:
        sha = r["audio_sha256"]
        if sha not in q_cache or sha not in fw_cache:
            continue
        hq = q_cache[sha]["hyp"].strip()
        hfw = fw_cache[sha]["hyp"].strip()
        if not hq:
            continue
        tq = auto_tag(hq, catalog)
        tfw = auto_tag(hfw, catalog)
        qs = _norm_en_spans(tq["text_tagged"], catalog)
        fws = _norm_en_spans(tfw["text_tagged"], catalog)
        p_wer = _norm_pair_wer(hq, hfw, catalog, profile)
        nr = dict(r)
        nr["text"] = hq
        nr["text_tagged"] = tq["text_tagged"]
        nr["qwen3_hyp"] = hq
        nr["fw_large_v3_hyp"] = hfw
        nr["teacher_pair_wer"] = round(p_wer, 4)
        nr["label_source"] = "pseudo:qwen3+fw_large_v3_dev_candidate"
        nr["local_eval_only"] = True
        nr["kaggle_cloud_ok"] = True
        if qs and fws and qs == fws:
            outside = re.sub(r"<en>[^<>]+</en>", "", tq["text_tagged"])
            if any(c.isalpha() for c in outside):
                nr["utterance_type"] = "intra_sentence_cs"
                nr["language_category"] = "mixed"
                nr["en_spans"] = qs
                dh_cs.append(nr)
                continue
        if not qs and not fws and p_wer <= 0.20 and len(hq.split()) >= 4:
            nr["utterance_type"] = "vi_only"
            nr["language_category"] = "vi"
            dh_vi.append(nr)

    import os
    for r in dh_vi:
        r["audio"] = os.path.relpath(r["_audio_path"], EVAL_DIR).replace(os.sep, "/")
    for r in dh_cs:
        r["audio"] = os.path.relpath(r["_audio_path"], EVAL_DIR).replace(os.sep, "/")

    write_jsonl(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl", dh_vi)
    write_jsonl(EVAL_DIR / "dev_diag_datahive_cs_candidates.jsonl", dh_cs)

    # Combine source-disjoint diagnostic CS dev: 72 human medical_candidates + 10-channel OM holdout + DataHive dev CS
    med_rows = read_jsonl(str(REPO / "data/work/vietnote/dev/medical_candidates.jsonl"))
    om_dev = read_jsonl(str(EVAL_DIR / "dev_diag_cs_om_holdout/manifest.jsonl"))
    combined_cs = []
    human_verify_rows = []
    for src_name, src_rows, is_human in (
        ("vimedcss_medical_candidates", med_rows, True),
        ("code_switch_om_holdout", om_dev, False),
        ("datahive_dev_cs", dh_cs, False),
    ):
        for r in src_rows:
            nr = dict(r)
            nr["audio"] = os.path.relpath(r["_audio_path"], EVAL_DIR).replace(os.sep, "/")
            nr["utterance_type"] = "intra_sentence_cs"
            nr["diag_source_group"] = src_name
            nr["human_verified"] = is_human
            combined_cs.append(nr)
            if not is_human:
                human_verify_rows.append({
                    "id": nr["id"],
                    "diag_source_group": src_name,
                    "audio": nr["audio"],
                    "duration": nr["duration"],
                    "channel_or_speaker": nr.get("channel") or nr.get("speaker"),
                    "text_tagged": nr["text_tagged"],
                    "qwen3_hyp": q_cache.get(nr["audio_sha256"], {}).get("hyp", ""),
                    "fw_large_v3_hyp": fw_cache.get(nr["audio_sha256"], {}).get("hyp", ""),
                    "decision": "",
                    "corrected_text_tagged": "",
                })

    write_jsonl(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl", combined_cs)
    with (EVAL_DIR / "dev_diag_cs_human_verify.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["id", "diag_source_group", "audio", "duration", "channel_or_speaker", "text_tagged",
                  "qwen3_hyp", "fw_large_v3_hyp", "decision", "corrected_text_tagged"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for hr in human_verify_rows:
            w.writerow(hr)

    eval_meta = {
        "preserved_dev_v2_vi": {"rows": 1691, "hours": 9.060, "ref": "dev/dev_v2_vi@1"},
        "preserved_dev_interim_cs": {"rows": 323, "hours": 1.183, "ref": "dev/dev_interim_cs@1"},
        "dev_diag_datahive_conv_vi": {
            "rows": len(dh_vi),
            "hours": round(sum(r["duration"] for r in dh_vi) / 3600.0, 4),
            "gt20s_hours": round(sum(r["duration"] for r in dh_vi if r["duration"] > 20.0) / 3600.0, 4),
            "license": "CC-BY-4.0",
        },
        "dev_diag_cs_source_disjoint": {
            "rows": len(combined_cs),
            "hours": round(sum(r["duration"] for r in combined_cs) / 3600.0, 4),
            "human_verified_rows": sum(1 for r in combined_cs if r["human_verified"]),
            "pending_human_verify_rows": len(human_verify_rows),
            "groups": dict(Counter(r["diag_source_group"] for r in combined_cs)),
        },
        "confirmatory_dev_v2_cs_target": {"min_rows": 1500, "min_domains": 4, "min_verified_speakers": 100, "status": "pending_expansion_and_human_review"},
    }
    (EVAL_DIR / "eval_summary.json").write_text(json.dumps(eval_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[EVAL]", json.dumps(eval_meta, ensure_ascii=False), flush=True)


# ------------------------------------------------------------------ Step 6: Local Conventional Mixture & Kaggle Corpus Bundle
def _duration_stats(rows: List[Dict]) -> Dict:
    durs = [float(r["duration"]) for r in rows]
    total = sum(durs) / 3600.0 if durs else 0.0
    lt10 = sum(d for d in durs if d < 10.0) / 3600.0
    b10_20 = sum(d for d in durs if 10.0 <= d <= 20.0) / 3600.0
    gt20 = sum(d for d in durs if d > 20.0) / 3600.0
    return {
        "rows": len(rows),
        "unique_hours": round(total, 4),
        "p50_sec": round(float(np.median(durs)), 2) if durs else 0.0,
        "p90_sec": round(float(np.percentile(durs, 90)), 2) if durs else 0.0,
        "max_sec": round(max(durs), 2) if durs else 0.0,
        "lt10s_hours": round(lt10, 4),
        "10_20s_hours": round(b10_20, 4),
        "gt20s_hours": round(gt20, 4),
    }


def _verify_mixture(rows: List[Dict], guard_refs, reserved_terms: set[str], extra_dev_rows: List[Dict], name: str) -> Dict:
    all_refs = list(guard_refs) + [("extra_dev", extra_dev_rows)]
    from gipbench.dataset.release.clean_pool import hash_refs
    hash_refs([("extra_dev", extra_dev_rows)])
    checks = verify(rows, all_refs, near_threshold=0.6)
    critical = {k: v["critical"] for k, v in checks.items() if v.get("critical")}
    res_hits = find_terms_in_texts(reserved_terms, (r.get("text_tagged") or r.get("text") or "" for r in rows))

    total_h = sum(float(r["duration"]) for r in rows) / 3600.0
    by_cat = defaultdict(float)
    by_ds = defaultdict(float)
    by_prov = Counter()
    cs_utts, en_spans, en_terms = 0, 0, Counter()
    shas = set()
    for r in rows:
        shas.add(r["audio_sha256"])
        h = float(r["duration"]) / 3600.0
        cat_lbl = r.get("mix_category") or r.get("utterance_type") or "unknown"
        by_cat[cat_lbl] += h
        by_ds[r.get("mix_source") or r.get("dataset") or "unknown"] += h
        by_prov[r.get("label_source") or "unknown"] += 1
        spans = re.findall(r"<en>([^<>]+)</en>", r.get("text_tagged") or "")
        outside = re.sub(r"<en>[^<>]+</en>", "", r.get("text_tagged") or "")
        if spans and any(c.isalpha() for c in outside):
            cs_utts += 1
            en_spans += len(spans)
            for s in spans:
                en_terms[s.strip().lower()] += 1

    return {
        "name": name,
        "duration_stats": _duration_stats(rows),
        "unique_audio_sha256": len(shas),
        "duplicate_audio_rows": len(rows) - len(shas),
        "category_hours": {k: round(v, 4) for k, v in sorted(by_cat.items())},
        "category_shares": {k: round(v / total_h, 4) if total_h else 0.0 for k, v in sorted(by_cat.items())},
        "source_hours": {k: round(v, 4) for k, v in sorted(by_ds.items())},
        "source_shares": {k: round(v / total_h, 4) if total_h else 0.0 for k, v in sorted(by_ds.items())},
        "label_provenance_rows": dict(by_prov),
        "cs_utterances": cs_utts,
        "en_spans": en_spans,
        "unique_en_terms": len(en_terms),
        "reserved_term_hits": res_hits,
        "critical_leak_checks": critical,
        "all_kaggle_eligible": all(bool(r.get("kaggle_cloud_ok")) for r in rows),
        "all_local_eligible": all(bool(r.get("local_train_ok")) for r in rows),
    }


def _select_hours(rows: List[Dict], target_h: float, seed: int = 0) -> List[Dict]:
    picked, sec = [], 0.0
    for r in sorted(rows, key=lambda x: hashlib.sha256(f"{seed}:{x['id']}".encode()).hexdigest()):
        if sec >= target_h * 3600.0:
            break
        picked.append(r)
        sec += float(r["duration"])
    return picked


def _build_lhotse_cuts(rows: List[Dict], out_dir: Path, name: str, normalizer_mode: str = "vietnote"):
    from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet
    vnasr_src = str((REPO / "models/vietnote78/upstream/src").resolve())
    if vnasr_src not in sys.path:
        sys.path.insert(0, vnasr_src)
    from vnasr.text import normalize_text

    recs, sups = [], []
    for r in rows:
        txt = normalize_text(plain_text(r.get("text_tagged") or r.get("text") or ""))
        if not txt:
            continue
        rid = f"{name}-{r['id']}"
        rec = Recording.from_file(r["_audio_path"], recording_id=rid)
        recs.append(rec)
        sups.append(SupervisionSegment(
            id=rid, recording_id=rid, start=0.0, duration=rec.duration, channel=0,
            text=txt, speaker=r.get("speaker") or r["id"], language="vi",
        ))
    cuts = CutSet.from_manifests(recordings=RecordingSet.from_recordings(recs), supervisions=SupervisionSet.from_segments(sups))
    if any(r.sampling_rate != 16000 for r in recs):
        cuts = cuts.resample(16000)
    out_path = out_dir / f"{name}_cuts_raw.jsonl.gz"
    cuts.to_file(out_path)
    return out_path, len(cuts), round(sum(c.duration for c in cuts) / 3600.0, 4)


def cmd_build_mixtures(refs, reserved_terms, sp, catalog):
    import os
    import subprocess

    # 1) Local Conventional Real-CS Mixture (~10.0h / epoch)
    local_dir = MIXTURES_DIR / "conventional_real_cs_local"
    local_dir.mkdir(parents=True, exist_ok=True)

    vim_rows = read_jsonl(str(POOLS_DIR / "core_real_cs_vimedcss/manifest.jsonl"))
    vss_rows = read_jsonl(str(POOLS_DIR / "core_real_cs_vss/manifest.jsonl"))
    dh_cs_rows = read_jsonl(str(POOLS_DIR / "core_real_cs_datahive_verified/manifest.jsonl"))
    dh_vi_rows = read_jsonl(str(POOLS_DIR / "core_vi_conv_datahive/manifest.jsonl"))
    vs_rows = read_jsonl(str(POOLS_DIR / "core_vi_conv_vietspeech/manifest.jsonl"))
    vv_rows = read_jsonl(str(POOLS_DIR / "core_vi_conv_vivoice/manifest.jsonl"))
    read_rows = read_jsonl(str(POOLS_DIR / "core_vi_read_replay_4h/manifest.jsonl"))

    # Real CS 4.0h: all verified DataHive CS + ~2.0h VSS CS (prioritizing human tiny163 & dual-teacher verified) + remaining to 4.0h from ViMedCSS CS
    vss_prioritized = sorted(
        vss_rows,
        key=lambda r: (
            0 if r.get("human_reviewed_tiny163") else (1 if r.get("dual_teacher_span_verified") else 2),
            hashlib.sha256(r["id"].encode()).hexdigest(),
        ),
    )
    sel_dh_cs = [dict(r, mix_category="intra_sentence_cs", mix_source="datahive_cs_verified") for r in dh_cs_rows]
    dh_cs_h = sum(float(r["duration"]) for r in sel_dh_cs) / 3600.0
    vss_target = max(0.0, 2.0 - dh_cs_h * 0.5)
    sel_vss, vss_sec = [], 0.0
    for r in vss_prioritized:
        if vss_sec >= vss_target * 3600.0:
            break
        sel_vss.append(dict(r, mix_category="intra_sentence_cs", mix_source="vss_cs"))
        vss_sec += float(r["duration"])
    vim_target = max(0.0, 4.0 - dh_cs_h - vss_sec / 3600.0)
    sel_vim = [dict(r, mix_category="intra_sentence_cs", mix_source="vimedcss_cs") for r in _select_hours(vim_rows, vim_target, seed=0)]

    # Natural VI Conv 2.0h: ALL clean DataHive VI conv (prioritized) + VietSpeech + viVoice
    sel_dh_vi = [dict(r, mix_category="vi_conv", mix_source="datahive_vi_conv") for r in dh_vi_rows]
    dh_vi_h = sum(float(r["duration"]) for r in sel_dh_vi) / 3600.0
    rem_conv = max(0.0, 2.0 - dh_vi_h)
    sel_vs = [dict(r, mix_category="vi_conv", mix_source="vietspeech_conv") for r in _select_hours(vs_rows, rem_conv * 0.6, seed=1)]
    rem_conv2 = max(0.0, rem_conv - sum(float(r["duration"]) for r in sel_vs) / 3600.0)
    sel_vv = [dict(r, mix_category="vi_conv", mix_source="vivoice_conv") for r in _select_hours(vv_rows, rem_conv2, seed=2)]

    # Reliable VI Read Replay 4.0h
    sel_read = [dict(r, mix_category="vi_read", mix_source="fleurs_cv_read_4h") for r in read_rows]

    # Materialize per-group raw cuts & mix with mix_cuts.py
    cs_group = sel_dh_cs + sel_vss + sel_vim
    conv_group = sel_dh_vi + sel_vs + sel_vv
    read_group = sel_read
    local_all = cs_group + conv_group + read_group

    for r in local_all:
        r["audio"] = os.path.relpath(r["_audio_path"], local_dir).replace(os.sep, "/")
    write_jsonl(local_dir / "train.jsonl", local_all)

    cuts_dir = local_dir / "cuts"
    cuts_dir.mkdir(exist_ok=True)
    p_cs, _, h_cs = _build_lhotse_cuts(cs_group, cuts_dir, "cs_real")
    p_conv, _, h_conv = _build_lhotse_cuts(conv_group, cuts_dir, "vi_conv")
    p_read, _, h_read = _build_lhotse_cuts(read_group, cuts_dir, "vi_read")

    mix_out = local_dir / "train_cuts.jsonl.gz"
    total_h = round(h_cs + h_conv + h_read, 4)
    subprocess.run([
        sys.executable, "-m", "gipbench.model.features.mix_cuts",
        "--group", f"cs_real={p_cs}:{h_cs / total_h:.6f}",
        "--group", f"vi_conv={p_conv}:{h_conv / total_h:.6f}",
        "--group", f"vi_read={p_read}:{h_read / total_h:.6f}",
        "--epoch-hours", f"{total_h:.4f}",
        "--epochs", "1",
        "--max-views", "1",
        "--seed", "0",
        "--out", str(mix_out),
    ], check=True)

    diag_cs_dev = read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl"))
    dh_dev_vi = read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl"))
    auth_dev = read_jsonl(str(REPO / "data/work/vietnote/kaggle/gipbench-expl-ft-d477aaa0766addac/output/valid.jsonl"))
    extra_dev = diag_cs_dev + dh_dev_vi + auth_dev

    local_ver = _verify_mixture(local_all, refs, reserved_terms, extra_dev, "conventional_real_cs_local")
    local_ver["declared_target_shares"] = {"intra_sentence_cs": 0.40, "vi_conv": 0.20, "vi_read": 0.40, "native_en": 0.00}
    local_ver["mix_cuts_summary"] = json.loads(Path(str(mix_out) + ".json").read_text(encoding="utf-8"))
    (local_dir / "verification.json").write_text(json.dumps(local_ver, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[LOCAL MIXTURE]", local_ver["duration_stats"], "shares=", local_ver["category_shares"], flush=True)

    # 2) Concrete Kaggle-Authorized Corpus & Local Verified Bundle (NO upload, NO training)
    kag_dir = MIXTURES_DIR / "kaggle_authorized_corpus"
    kag_dir.mkdir(parents=True, exist_ok=True)
    kag_train = sel_dh_cs + sel_dh_vi + sel_read
    if not all(r.get("kaggle_cloud_ok") for r in kag_train):
        raise ValueError("Non-Kaggle row detected in kaggle_authorized_corpus")

    splits = _authorized_dev_splits()
    # Fix valid.jsonl: remove LibriSpeech en_only rows from valid_sel OR keep them cleanly marked en_only without <en> wrap, plus add dh_dev_vi & dh_cs!
    kag_valid = []
    for r in splits["valid_sel"]:
        nr = dict(r)
        if str(nr.get("language_category") or "") == "native_en" or "librispeech" in str(nr.get("dataset") or ""):
            nr["text_tagged"] = re.sub(r"</?en>", "", nr.get("text_tagged") or "")
            nr["utterance_type"] = "en_only"
        else:
            nr["utterance_type"] = "vi_only"
        kag_valid.append(nr)
    for r in dh_dev_vi:
        if r.get("kaggle_cloud_ok"):
            kag_valid.append(dict(r))

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    files = _common_diag_files(commit, include_logged_cli=True)
    train_portable = _portable_flac_rows(kag_train, files)
    valid_portable = _portable_flac_rows(kag_valid, files)
    files["train.jsonl"] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_portable).encode("utf-8")
    files["valid.jsonl"] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in valid_portable).encode("utf-8")
    members = add_bundle_members(files)
    bundle_zip = kag_dir / "bundle.zip"
    write_zip(bundle_zip, files)

    # Verify ZIP archive integrity directly
    with ZipFile(bundle_zip, "r") as zf:
        z_names = set(zf.namelist())
        z_train = [json.loads(l) for l in zf.read("train.jsonl").decode("utf-8").splitlines() if l.strip()]
        z_valid = [json.loads(l) for l in zf.read("valid.jsonl").decode("utf-8").splitlines() if l.strip()]
        missing_audio = [r["audio"] for r in (z_train + z_valid) if r["audio"] not in z_names]
        if missing_audio:
            raise ValueError(f"Bundle missing audio files: {missing_audio[:5]}")

    for r in kag_train:
        r["audio"] = os.path.relpath(r["_audio_path"], kag_dir).replace(os.sep, "/")
    write_jsonl(kag_dir / "train.jsonl", kag_train)
    for r in kag_valid:
        r["audio"] = os.path.relpath(r["_audio_path"], kag_dir).replace(os.sep, "/")
    write_jsonl(kag_dir / "valid.jsonl", kag_valid)

    kag_ver = _verify_mixture(kag_train, refs, reserved_terms, kag_valid, "kaggle_authorized_corpus")
    kag_ver.update({
        "bundle_zip": bundle_zip.relative_to(REPO).as_posix(),
        "bundle_sha256": sha256_file(bundle_zip),
        "bundle_bytes": bundle_zip.stat().st_size,
        "members_manifest_sha256": hashlib.sha256(members).hexdigest(),
        "valid_rows": len(z_valid),
        "valid_hours": round(sum(float(r["duration"]) for r in z_valid) / 3600.0, 4),
        "missing_audio_in_zip": len(missing_audio),
        "uploaded_to_kaggle": False,
        "training_launched": False,
    })
    (kag_dir / "bundle_verification.json").write_text(json.dumps(kag_ver, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[KAGGLE BUNDLE]", kag_ver["duration_stats"], "zip_mb=", round(kag_ver["bundle_bytes"] / 1024**2, 2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["finalize-pools", "build-eval", "build-mixtures", "all"])
    args = ap.parse_args()

    catalog = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    sp = spm.SentencePieceProcessor(model_file=str(BPE_PATH))
    reserved_terms = set(read_lines(str(RESERVED_PATH)))
    refs = load_guard_refs()

    if args.action in ("finalize-pools", "all"):
        cmd_finalize_supervision_and_pools(refs, reserved_terms, sp, catalog)
    if args.action in ("build-eval", "all"):
        cmd_build_eval(refs, reserved_terms, sp, catalog)
    if args.action in ("build-mixtures", "all"):
        cmd_build_mixtures(refs, reserved_terms, sp, catalog)


if __name__ == "__main__":
    main()
