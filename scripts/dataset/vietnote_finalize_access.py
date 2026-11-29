"""Finalize VietNote training data access: dev quality audit, DataHive queue audit, rights ledger, and RTX 3050 probe prep."""

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from lhotse import CutSet

from gipbench.bench.evaluate import score_rows, summarize
from gipbench.core import release as R
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import read_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.tagging import auto_tag
from gipbench.core.textnorm import Catalog, normalize_hyp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vietnote_teacher_utils import ensure_teacher_hyps, load_teacher_cache  # noqa: E402

CORPUS_DIR = REPO / "data/work/vietnote/corpus"
EVAL_DIR = CORPUS_DIR / "eval"
REVIEW_DIR = CORPUS_DIR / "review"
MIXTURE_DIR = CORPUS_DIR / "mixtures/conventional_real_cs_local"
PROBE_MANIFEST_DIR = REPO / "data/work/vietnote/probes/rtx3050_manifests"


def _norm_spans(text_tagged: str, catalog: Catalog) -> List[str]:
    spans = re.findall(r"<en>([^<>]+)</en>", text_tagged or "")
    out = []
    for s in spans:
        toks = normalize_hyp(s, catalog, "strict")
        if toks:
            out.append(" ".join(toks))
    return out


def _group_metrics(rows: List[Dict], hyps_q: Dict[str, str], hyps_fw: Dict[str, str], catalog: Catalog, profile) -> Dict:
    out = {}
    for eng, hyps in (("qwen3_asr_0.6b", hyps_q), ("fw_large_v3", hyps_fw)):
        sub = [r for r in rows if r["id"] in hyps]
        if not sub:
            continue
        recs = score_rows(sub, hyps, catalog, profile, "text_tagged", "speaker", [])
        s = summarize(recs, 100, 0, with_ci=False)
        out[eng] = {
            "n": len(sub),
            "wer": round(s["wer"], 2) if s.get("wer") is not None else None,
            "n_wer": round(s["n_wer"], 2) if s.get("n_wer") is not None else None,
            "cs_wer": round(s["cs_wer"], 2) if s.get("cs_wer") is not None else None,
            "term_recall": round(s["term_recall"], 2) if s.get("term_recall") is not None else None,
            "ref_terms": int(sum(r["ref_terms"] for r in recs)),
            "matched_terms": int(sum(r["matched_terms"] for r in recs)),
        }
    return out


def _index_records(rows: List[Dict], hyps: Dict[str, str], catalog: Catalog, profile) -> Dict[str, Dict]:
    sub = [r for r in rows if r["id"] in hyps]
    if not sub:
        return {}
    recs = score_rows(sub, hyps, catalog, profile, "text_tagged", "speaker", [])
    return {r["id"]: r for r in recs}


def cmd_audit_dev_and_review() -> None:
    dev_path = EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl"
    rows = read_jsonl(str(dev_path))
    for r in rows:
        ap = (EVAL_DIR / r["audio"]).resolve()
        if not ap.is_file():
            raise FileNotFoundError(f"Missing dev audio: {ap}")
        r["_audio_path"] = str(ap)
        if not r.get("audio_sha256"):
            r["audio_sha256"] = sha256_file(ap)
        r.setdefault("speaker", r.get("channel") or r.get("source") or "spk")

    # Run dual teachers on any uncached rows among the 202 dev rows
    hyps_q = ensure_teacher_hyps(rows, "qwen3-asr", tag="diag_dev_finalize", batch_size=4)
    hyps_fw = ensure_teacher_hyps(rows, "faster-whisper", tag="diag_dev_finalize", batch_size=4)

    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")

    overall_metrics = _group_metrics(rows, hyps_q, hyps_fw, cat, prof)
    by_group: Dict[str, Dict] = {}
    for grp in ("vimedcss_medical_candidates", "code_switch_om_holdout", "datahive_dev_cs"):
        sub = [r for r in rows if r.get("diag_source_group") == grp]
        by_group[grp] = {
            "rows": len(sub),
            "hours": round(sum(float(r["duration"]) for r in sub) / 3600.0, 4),
            "human_verified_rows": sum(1 for r in sub if r.get("human_verified")),
            "metrics": _group_metrics(sub, hyps_q, hyps_fw, cat, prof),
        }

    om_by_label: Dict[str, Dict] = {}
    om_rows = [r for r in rows if r.get("diag_source_group") == "code_switch_om_holdout"]
    for ls in sorted({r.get("label_source", "unknown") for r in om_rows}):
        sub = [r for r in om_rows if r.get("label_source", "unknown") == ls]
        om_by_label[ls] = {
            "rows": len(sub),
            "hours": round(sum(float(r["duration"]) for r in sub) / 3600.0, 4),
            "metrics": _group_metrics(sub, hyps_q, hyps_fw, cat, prof),
        }

    q_recs = _index_records(rows, hyps_q, cat, prof)
    fw_recs = _index_records(rows, hyps_fw, cat, prof)

    tier_counts = Counter()
    tier_by_group = defaultdict(Counter)
    span_tag_anomalies = []
    verify_csv_rows = []
    pending_hours_by_tier = defaultdict(float)

    # Preserve existing manual decisions if any exist in dev_diag_cs_human_verify.csv
    existing_decisions = {}
    csv_path = EVAL_DIR / "dev_diag_cs_human_verify.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for er in csv.DictReader(f):
                if er.get("decision") or er.get("corrected_text_tagged"):
                    existing_decisions[er["id"]] = (er.get("decision", ""), er.get("corrected_text_tagged", ""))

    for r in rows:
        rid = r["id"]
        qr = q_recs[rid]
        fwr = fw_recs[rid]
        ref_spans = _norm_spans(r["text_tagged"], cat)
        hq = hyps_q[rid]
        hfw = hyps_fw[rid]
        q_spans = _norm_spans(auto_tag(hq, cat)["text_tagged"], cat)
        fw_spans = _norm_spans(auto_tag(hfw, cat)["text_tagged"], cat)

        q_wer = (qr["err"] / qr["n"]) if qr["n"] > 0 else 1.0
        fw_wer = (fwr["err"] / fwr["n"]) if fwr["n"] > 0 else 1.0
        q_span_rec = (qr["matched_terms"] / qr["ref_terms"]) if qr["ref_terms"] > 0 else 0.0
        fw_span_rec = (fwr["matched_terms"] / fwr["ref_terms"]) if fwr["ref_terms"] > 0 else 0.0

        # Flag malformed/non-lexical <en> spans (e.g., numbers like <en>14k</en> when norm profile normalizes away)
        if qr["ref_terms"] == 0:
            span_tag_anomalies.append({"id": rid, "group": r.get("diag_source_group"), "text_tagged": r["text_tagged"]})

        if r.get("human_verified"):
            tier = "human_verified_baseline"
        else:
            if qr["ref_terms"] > 0 and q_span_rec == 1.0 and fw_span_rec == 1.0 and q_wer <= 0.25 and fw_wer <= 0.25:
                tier = "tier1_dual_teacher_span_agree"
            elif fwr["ref_terms"] > 0 and fw_span_rec == 1.0 and fw_wer <= 0.30:
                tier = "tier2_whisper_span_agree"
            else:
                tier = "tier3_needs_human_listening"

            dec, corr = existing_decisions.get(rid, ("", ""))
            verify_csv_rows.append({
                "id": rid,
                "diag_source_group": r.get("diag_source_group", ""),
                "label_source": r.get("label_source", ""),
                "audio": r["audio"],
                "duration": r["duration"],
                "channel_or_speaker": r.get("channel") or r.get("speaker"),
                "text_tagged": r["text_tagged"],
                "ref_en_spans": "|".join(ref_spans),
                "qwen3_hyp": hq,
                "qwen3_en_spans": "|".join(q_spans),
                "qwen3_utt_wer": round(q_wer, 4),
                "fw_large_v3_hyp": hfw,
                "fw_en_spans": "|".join(fw_spans),
                "fw_utt_wer": round(fw_wer, 4),
                "fw_span_recall": round(fw_span_rec, 4),
                "qwen3_span_recall": round(q_span_rec, 4),
                "review_priority": tier,
                "decision": dec,
                "corrected_text_tagged": corr,
            })
            pending_hours_by_tier[tier] += float(r["duration"]) / 3600.0

        tier_counts[tier] += 1
        tier_by_group[r.get("diag_source_group", "")][tier] += 1

    # Write updated prioritized human verification CSV sorted by review priority (tier3 first for attention)
    prio_order = {"tier3_needs_human_listening": 0, "tier2_whisper_span_agree": 1, "tier1_dual_teacher_span_agree": 2}
    verify_csv_rows.sort(key=lambda x: (prio_order.get(x["review_priority"], 9), x["diag_source_group"], x["id"]))
    fields = [
        "id", "diag_source_group", "label_source", "audio", "duration", "channel_or_speaker",
        "text_tagged", "ref_en_spans", "qwen3_hyp", "qwen3_en_spans", "qwen3_utt_wer",
        "fw_large_v3_hyp", "fw_en_spans", "fw_utt_wer", "fw_span_recall", "qwen3_span_recall",
        "review_priority", "decision", "corrected_text_tagged",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for vr in verify_csv_rows:
            w.writerow(vr)

    # Audit DataHive selective review CSV (313 rows)
    dh_rev_path = REVIEW_DIR / "datahive_en_selective_review.csv"
    with dh_rev_path.open("r", encoding="utf-8-sig", newline="") as f:
        dh_rev = list(csv.DictReader(f))
    dh_reasons = Counter(r["reason"] for r in dh_rev)
    uncertain = [r for r in dh_rev if r["reason"] == "en_span_uncertain_or_disagreed"]
    fw_candidates_all = [r for r in uncertain if r["fw_spans"].strip()]
    fw_candidates_low_wer = [r for r in fw_candidates_all if float(r["teacher_pair_wer"]) <= 0.25]
    fw_candidates_mid_wer = [r for r in fw_candidates_all if float(r["teacher_pair_wer"]) <= 0.35]

    audit_report = {
        "dev_diag_cs_source_disjoint": {
            "total_rows": len(rows),
            "total_hours": round(sum(float(r["duration"]) for r in rows) / 3600.0, 4),
            "human_verified_rows": tier_counts["human_verified_baseline"],
            "pending_human_verification_rows": len(verify_csv_rows),
            "overall_teacher_metrics": overall_metrics,
            "by_group": by_group,
            "code_switch_om_by_label_source": om_by_label,
            "review_tiers": {k: int(v) for k, v in tier_counts.items()},
            "pending_hours_by_tier": {k: round(v, 4) for k, v in pending_hours_by_tier.items()},
            "review_tiers_by_group": {g: dict(c) for g, c in tier_by_group.items()},
            "span_tag_anomalies": span_tag_anomalies,
            "policy_note": (
                "Teacher agreement is NOT treated as human ground truth. Difficult medical CS terms in "
                "vimedcss_medical_candidates (72 human-verified rows) are preserved even when ASR teachers fail "
                "(e.g. Qwen3 CS-WER vs human medical refs). The 130 pending rows remain human_verified=False "
                "until reviewed via dev_diag_cs_human_verify.csv before confirmatory checkpoint selection."
            ),
        },
        "datahive_selective_rescue_potential": {
            "review_csv": str(dh_rev_path.relative_to(REPO)).replace("\\", "/"),
            "total_queued_rows": len(dh_rev),
            "total_queued_hours": round(sum(float(r["duration"]) for r in dh_rev) / 3600.0, 4),
            "by_reason": dict(dh_reasons),
            "en_span_uncertain_rows": len(uncertain),
            "fw_detected_en_span_rows": len(fw_candidates_all),
            "fw_detected_en_span_hours": round(sum(float(r["duration"]) for r in fw_candidates_all) / 3600.0, 4),
            "high_yield_fw_span_pair_wer_le_025_rows": len(fw_candidates_low_wer),
            "high_yield_fw_span_pair_wer_le_025_hours": round(sum(float(r["duration"]) for r in fw_candidates_low_wer) / 3600.0, 4),
            "high_yield_fw_span_pair_wer_le_035_rows": len(fw_candidates_mid_wer),
            "high_yield_fw_span_pair_wer_le_035_hours": round(sum(float(r["duration"]) for r in fw_candidates_mid_wer) / 3600.0, 4),
            "note": (
                "Unverified rows remain excluded from training. Because faster-whisper large-v3 achieved 88.57% "
                "CS Term Recall vs Qwen3 72.38%, human spot-review of the high-yield DataHive subset can rescue "
                "additional CC-BY-4.0 Kaggle-cleared CS turns if needed."
            ),
        },
    }
    out_path = EVAL_DIR / "dev_diag_cs_quality_audit.json"
    out_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[AUDIT] saved", out_path)
    print(json.dumps(audit_report["dev_diag_cs_source_disjoint"]["review_tiers"], ensure_ascii=False))
    print("[AUDIT] anomalies:", span_tag_anomalies)
    print("[AUDIT] datahive rescue:", audit_report["datahive_selective_rescue_potential"])


def cmd_build_rights_ledger() -> None:
    idx = json.loads((CORPUS_DIR / "corpus_manifest_index.json").read_text(encoding="utf-8"))
    mix_ver = json.loads((MIXTURE_DIR / "verification.json").read_text(encoding="utf-8"))

    # Exact legal decomposition of the preserved 10.0039h conventional_real_cs_local mixture
    sh = mix_ver["source_hours"]
    cleared_mix_h = round(sh["datahive_cs_verified"] + sh["datahive_vi_conv"] + sh["fleurs_cv_read_4h"], 4)
    research_card_pending_rights_h = round(
        sh["vss_cs"] + sh["vimedcss_cs"] + sh["vietspeech_conv"] + sh["vivoice_conv"], 4
    )

    datasets = {
        "VietSuperSpeech": {
            "hf_repo": "thanhnew2001/VietSuperSpeech",
            "local_pool_hours": {"core_real_cs_vss": idx["pools"]["core_real_cs_vss"]["unique_hours"], "core_vi_conv_distill_vss": idx["pools"]["core_vi_conv_distill_vss"]["unique_hours"]},
            "mixture_hours": sh["vss_cs"],
            "original_recording_rights": "Unresolved — crawled from third-party YouTube channels (e.g. vietcetera, nguoivietdailynews, nguyenkhangofficial, trinhlieu) without documented creator consent.",
            "dataset_license": "MIT declared in README markdown only (HuggingFace YAML metadata has no license tag).",
            "local_model_training_status": "research_only_unresolved_recording_rights",
            "local_training_note": "MIT text in README cannot waive third-party YouTube copyright; internal/research use carries unresolved original recording rights caveat.",
            "kaggle_cloud_transfer_status": "blocked_no_cloud_transfer",
            "kaggle_private_dataset_note": "Private Kaggle dataset does NOT cure third-party copyright or YouTube ToS restrictions; Kaggle ToS requires uploader to hold transfer/storage rights.",
            "exact_permissions_or_evidence_needed": [
                "Documented permission or license clearance from underlying YouTube channel copyright holders OR formal institutional copyright-research determination.",
                "Explicit confirmation allowing redistribution/upload of extracted audio segments before any Kaggle dataset upload."
            ],
        },
        "ViMedCSS": {
            "hf_repo": "tensorxt/ViMedCSS",
            "local_pool_hours": {"core_real_cs_vimedcss": idx["pools"]["core_real_cs_vimedcss"]["unique_hours"]},
            "mixture_hours": sh["vimedcss_cs"],
            "original_recording_rights": "Unresolved — paper (arXiv:2602.12911) crawled >13,000 public YouTube medical videos; underlying Meddict lexicon IP owned by VinUniversity (Copyright Cert. 3365/2024/QTG).",
            "dataset_license": "CC-BY-4.0 on HF card, accompanied by explicit card disclaimer: 'Please verify usage rights for your setting before redistribution or commercial use' and paper restriction to academic research.",
            "local_model_training_status": "research_only_unresolved_recording_rights",
            "local_training_note": "Dataset authors intend academic research use, but card explicitly shifts underlying audio rights verification to the downstream user.",
            "kaggle_cloud_transfer_status": "blocked_no_cloud_transfer",
            "kaggle_private_dataset_note": "Redistribution/uploading third-party YouTube audio segments to Kaggle without channel owner clearance violates the card warning and YouTube ToS, even if marked private.",
            "exact_permissions_or_evidence_needed": [
                "Written clarification from ViMedCSS/VinUniversity authors on raw YouTube audio redistribution rights vs text/lexicon CC-BY-4.0 scope.",
                "Channel-owner clearance or institutional legal sign-off for cloud transfer before Kaggle upload."
            ],
        },
        "VietSpeech": {
            "hf_repo": "NhutP/VietSpeech",
            "local_pool_hours": {"core_vi_conv_vietspeech": idx["pools"]["core_vi_conv_vietspeech"]["unique_hours"]},
            "mixture_hours": sh["vietspeech_conv"],
            "original_recording_rights": "Unresolved — gated dataset collected by MMLab-UIT from 'a variety of social resources' with no documented source provenance or speaker release forms.",
            "dataset_license": "Apache-2.0 in HF card (gated access).",
            "local_model_training_status": "research_only_unresolved_recording_rights",
            "local_training_note": "Apache-2.0 covers the repo packaging, not documented speaker/creator releases from unenumerated social-media sources.",
            "kaggle_cloud_transfer_status": "blocked_no_cloud_transfer",
            "kaggle_private_dataset_note": "Private Kaggle upload is prohibited while underlying social-media source provenance and redistribution rights remain undocumented.",
            "exact_permissions_or_evidence_needed": [
                "Source provenance documentation from MMLab-UIT confirming underlying social-platform recording rights.",
                "Explicit confirmation that redistributing segmented audio onto third-party cloud platforms complies with original collection terms."
            ],
        },
        "viVoice": {
            "hf_repo": "capleaf/viVoice",
            "local_pool_hours": {"core_vi_conv_vivoice": idx["pools"]["core_vi_conv_vivoice"]["unique_hours"]},
            "mixture_hours": sh["vivoice_conv"],
            "original_recording_rights": "Unresolved — gated dataset compiled from 186 YouTube channels (audiobooks already filtered out from our subset, leaving conversational/vlog channels).",
            "dataset_license": "CC-BY-NC-SA-4.0 (strictly gated, 'research purposes only' access agreement).",
            "local_model_training_status": "research_only_nc_sa_unresolved_yt_rights",
            "local_training_note": "Dataset card explicitly permits non-commercial research locally subject to ShareAlike obligations, but underlying YouTube creator rights remain unresolved.",
            "kaggle_cloud_transfer_status": "blocked_no_cloud_transfer",
            "kaggle_private_dataset_note": "Blocked from Kaggle upload due to both YouTube-sourced audio redistribution limits and CC-BY-NC-SA gated access terms.",
            "exact_permissions_or_evidence_needed": [
                "Respect non-commercial + ShareAlike (`NC-SA`) obligations locally.",
                "Creator clearance / written platform authorization required before any cloud upload (Kaggle remains blocked)."
            ],
        },
        "code_switch_OM": {
            "hf_repo": "nhatminh/code_switch_OM",
            "local_pool_hours": {"strategy_quarantine_cs_om": idx["pools"]["strategy_quarantine_cs_om"]["unique_hours"], "dev_diag_cs_om_holdout": 0.2894},
            "mixture_hours": 0.0,
            "original_recording_rights": "Unresolved — raw AAC streams sliced directly from YouTube channels (gaming/finance podcasts).",
            "dataset_license": "NONE / unresolved (no license field on HF card or repo).",
            "local_model_training_status": "blocked_quarantined_no_license",
            "local_training_note": "Strictly quarantined out of ALL training mixtures (0.0h in mixture). Without any license grant, even local model training is unauthorized.",
            "kaggle_cloud_transfer_status": "blocked_quarantined_no_license",
            "kaggle_private_dataset_note": "No license + YouTube-ripped audio = strictly prohibited on Kaggle.",
            "exact_permissions_or_evidence_needed": [
                "Explicit OSI/research license from dataset author AND underlying YouTube creator recording consent.",
                "Human review of pseudo-labels before any training use."
            ],
        },
        "L2-ARCTIC": {
            "hf_repo": "KoelLabs/L2Arctic",
            "local_pool_hours": {"strategy_accented_en_l2arctic": idx["pools"]["strategy_accented_en_l2arctic"]["unique_hours"]},
            "mixture_hours": 0.0,
            "original_recording_rights": "First-party university-recorded corpus (Texas A&M PSI Lab) with documented IRB/participant consent (Vietnamese-L1 speakers HQTV, PNV, THV, TLV).",
            "dataset_license": "CC-BY-NC-4.0 (confirmed by Texas A&M PSI Lab & HF card).",
            "local_model_training_status": "cleared_noncommercial_research_en_only",
            "local_training_note": "Legally cleared for non-commercial ASR training with attribution; pure English (`en_only`), NOT Vietnamese-English CS, so kept in strategy_accented_en_l2arctic only.",
            "kaggle_cloud_transfer_status": "eligible_for_noncommercial_private_research_with_attribution_not_cs",
            "kaggle_private_dataset_note": "CC-BY-NC-4.0 permits copying/redistribution for non-commercial research with attribution; still excluded from Kaggle CS bundle because it contains 0h CS and carries NC restriction.",
            "exact_permissions_or_evidence_needed": [
                "None for non-commercial research with attribution; commercial deployment requires separate licensing from Texas A&M / PSI Lab."
            ],
        },
        "DataHive": {
            "hf_repo": "datahiveai/multilingual-conversations-sample",
            "local_pool_hours": {"core_real_cs_datahive_verified": idx["pools"]["core_real_cs_datahive_verified"]["unique_hours"], "core_vi_conv_datahive": idx["pools"]["core_vi_conv_datahive"]["unique_hours"]},
            "mixture_hours": round(sh["datahive_cs_verified"] + sh["datahive_vi_conv"], 4),
            "original_recording_rights": "First-party paid consented natural telephone conversations.",
            "dataset_license": "CC-BY-4.0.",
            "local_model_training_status": "cleared_permissive",
            "kaggle_cloud_transfer_status": "cleared_kaggle_cloud",
            "exact_permissions_or_evidence_needed": ["None for cleared 0.2216h; brief human review needed to rescue ~0.18-0.27h extra CS from 313-row queue."],
        },
        "FLEURS_and_CV27": {
            "hf_repo": "google/fleurs (vi_vn) + Mozilla Common Voice 27.0 (vi)",
            "local_pool_hours": {"core_vi_read_replay_4h": idx["pools"]["core_vi_read_replay_4h"]["unique_hours"]},
            "mixture_hours": sh["fleurs_cv_read_4h"],
            "original_recording_rights": "First-party consented read speech recordings.",
            "dataset_license": "CC-BY-4.0 (FLEURS) / CC0-1.0 (Common Voice 27.0).",
            "local_model_training_status": "cleared_permissive",
            "kaggle_cloud_transfer_status": "cleared_kaggle_cloud",
            "exact_permissions_or_evidence_needed": ["None."],
        },
        "VIVOS": {
            "hf_repo": "AILAB-VNUHCM/vivos",
            "local_pool_hours": {"vivos_train_v3": idx["vivos_train_v3_local_nc_hours"]},
            "mixture_hours": 0.0,
            "original_recording_rights": "First-party university read corpus (HCMUS AILAB).",
            "dataset_license": "CC-BY-NC-SA-4.0.",
            "local_model_training_status": "cleared_noncommercial_nc_sa_research",
            "kaggle_cloud_transfer_status": "excluded_by_policy_nc_sa",
            "exact_permissions_or_evidence_needed": ["None for non-commercial local research; NC-SA restriction."],
        },
        "VietPrism": {
            "hf_repo": "pending_author_approval",
            "local_pool_hours": {},
            "mixture_hours": 0.0,
            "original_recording_rights": "Pending author response.",
            "dataset_license": "Restricted / author approval required.",
            "local_model_training_status": "pending_author_approval",
            "kaggle_cloud_transfer_status": "pending_author_approval",
            "exact_permissions_or_evidence_needed": ["Written author approval granting training + cloud-processing rights."],
        },
    }

    ledger = {
        "unique_corpus_hours_summary": idx["unique_deduplicated_hours"],
        "kaggle_option_a_summary": {
            "core_cloud_cleared_hours": idx["unique_deduplicated_hours"]["kaggle_core"],
            "real_cs_hours": idx["pools"]["core_real_cs_datahive_verified"]["unique_hours"],
            "real_cs_pilot_target_hours": 4.0,
            "real_cs_shortage_hours": round(4.0 - idx["pools"]["core_real_cs_datahive_verified"]["unique_hours"], 4),
            "vi_conv_hours": idx["pools"]["core_vi_conv_datahive"]["unique_hours"],
            "vi_read_hours": idx["pools"]["core_vi_read_replay_4h"]["unique_hours"],
            "additional_cleared_non_cs_pools": {
                "control_native_en_librispeech_cc_by": idx["pools"]["control_native_en_librispeech"]["unique_hours"],
                "strategy_accented_en_l2arctic_cc_by_nc": idx["pools"]["strategy_accented_en_l2arctic"]["unique_hours"],
            },
            "verdict": "NO_GO_FOR_CS_ADAPTATION (only 0.0264h real CS vs 4.0h target; 4.2239h bundle MUST NOT be submitted as CS adaptation)",
        },
        "local_option_b_mixture_legal_breakdown": {
            "total_mixture_hours": mix_ver["duration_stats"]["unique_hours"],
            "fully_cleared_first_party_hours": cleared_mix_h,
            "research_card_pending_underlying_yt_or_social_rights_hours": research_card_pending_rights_h,
            "quarantined_or_blocked_hours_in_mixture": 0.0,
            "note": (
                "Local training does NOT become legally unrestricted merely because Kaggle cloud transfer is avoided. "
                "Of the 10.0039h mixture, 4.2239h are 100% cleared first-party CC-BY-4.0/CC0-1.0, while 5.7800h rely on "
                "academic/research dataset cards whose underlying YouTube or social-platform recording rights remain unresolved."
            ),
        },
        "huggingface_open_search_finding": {
            "checked_datasets": [
                "doof-ferb/LSVSC (scripted/smartphone VI commands, CC-BY-4.0, non-CS)",
                "leduckhai/VietMed & MultiMed (medical YT crawl; VietMed already reserved for dev_v2_vi@1)",
                "speechcolab/gigaspeech2 & sarulab-speech/yodas2_sidon & LEMAS-Project (web/YouTube crawls, unverified CS)",
                "doof-ferb/vlsp2020_vinai_100h & qhuy242/VNAVC (read/audiobook/mis-tagged mirrors)",
            ],
            "conclusion": "No alternative public first-party consented CC-BY-4.0 / CC0-1.0 Vietnamese-English intra-sentence CS corpus with >=1h was found beyond DataHive.",
        },
        "datasets": datasets,
    }
    out = CORPUS_DIR / "training_access_rights.json"
    out.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[RIGHTS] saved", out)
    print("[RIGHTS] local breakdown:", ledger["local_option_b_mixture_legal_breakdown"])
    print("[RIGHTS] kaggle breakdown:", ledger["kaggle_option_a_summary"])


def _win_to_wsl_path(p: str) -> str:
    resolved = Path(p).resolve()
    drv = resolved.drive.rstrip(":").lower()
    if not drv:
        return p.replace("\\", "/")
    return f"/mnt/{drv}/{resolved.relative_to(resolved.anchor).as_posix()}"


def _rewrite_cuts_for_wsl(cuts) -> CutSet:
    out = []
    for c in cuts:
        c2 = c.copy() if hasattr(c, "copy") else c
        for src in c2.recording.sources:
            src.source = _win_to_wsl_path(src.source)
        out.append(c2)
    return CutSet.from_cuts(out)


def cmd_prepare_probe_manifests() -> None:
    """Prepare WSL-readable probe manifest directory referencing the 10.004h train_cuts without duplicating audio."""
    from lhotse import Recording, SupervisionSegment
    sys.path.insert(0, str(REPO / "models/vietnote78/upstream/src"))
    from vnasr.text import normalize_text
    from gipbench.core.textnorm import plain_text

    PROBE_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    src_train = MIXTURE_DIR / "train_cuts.jsonl.gz"
    dst_train = PROBE_MANIFEST_DIR / "train.jsonl.gz"
    train_cuts = _rewrite_cuts_for_wsl(CutSet.from_file(src_train))
    train_cuts.to_file(dst_train)

    # Build a small 16-cut valid.jsonl.gz from verified diagnostic dev rows on disk (for Lhotse valid_cuts loader)
    dev_rows = [r for r in read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl")) if r.get("human_verified")][:16]
    valid_cuts = []
    for r in dev_rows:
        ap = (EVAL_DIR / r["audio"]).resolve()
        if not ap.is_file():
            continue
        rec = Recording.from_file(ap, recording_id=r["id"])
        for src in rec.sources:
            src.source = _win_to_wsl_path(str(ap))
        cut = rec.to_cut()
        txt = normalize_text(plain_text(r["text_tagged"]))
        cut.supervisions = [SupervisionSegment(id=r["id"], recording_id=rec.id, start=0.0, duration=cut.duration, text=txt)]
        valid_cuts.append(cut)
    if not valid_cuts:
        raise RuntimeError("Could not build valid.jsonl.gz for RTX 3050 probe")
    dst_valid = PROBE_MANIFEST_DIR / "valid.jsonl.gz"
    CutSet.from_cuts(valid_cuts).to_file(dst_valid)
    print(f"[PROBE_PREP] wrote {len(train_cuts)} train cuts -> {dst_train} and {len(valid_cuts)} valid cuts -> {dst_valid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit-dev", "rights-ledger", "prep-probe", "all"])
    args = ap.parse_args()
    if args.cmd in ("audit-dev", "all"):
        cmd_audit_dev_and_review()
    if args.cmd in ("rights-ledger", "all"):
        cmd_build_rights_ledger()
    if args.cmd in ("prep-probe", "all"):
        cmd_prepare_probe_manifests()


if __name__ == "__main__":
    main()
