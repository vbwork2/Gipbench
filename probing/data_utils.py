"""Dataset split builder, word-level alignment, and metric calculation utilities."""

import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np
import yaml

from probing.vi_lexicon import classify_cs_error

REPO_ROOT = Path(__file__).resolve().parents[1]

_EN_SPAN_RE = re.compile(r"<en>(.*?)</en>", re.DOTALL)
_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)

VI_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậ"
    "èéẻẽẹêềếểễệ"
    "ìíỉĩị"
    "òóỏõọôồốổỗộơờớởỡợ"
    "ùúủũụưừứửữự"
    "ỳýỷỹỵ"
    "đ"
)


def load_experiment_config(path: Path = REPO_ROOT / "configs/deepjoiner_experiment.yaml") -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_words(text: str) -> List[str]:
    s = unicodedata.normalize("NFC", text or "").lower()
    s = s.replace("-", " ").replace("_", " ")
    s = _PUNCT_RE.sub(" ", s)
    return [w for w in s.split() if w]


def parse_reference_words(row: Dict[str, Any]) -> List[Tuple[str, bool]]:
    """Return list of (word, is_english) from a manifest row."""
    stratum = row.get("stratum", "")
    raw = row.get("text_tagged") or row.get("text") or ""
    if stratum == "S_EN_VI_ACCENT":
        return [(w, True) for w in normalize_words(raw)]

    words: List[Tuple[str, bool]] = []
    pos = 0
    for m in _EN_SPAN_RE.finditer(raw):
        before = raw[pos : m.start()]
        for w in normalize_words(before):
            words.append((w, False))
        for w in normalize_words(m.group(1)):
            words.append((w, True))
        pos = m.end()
    for w in normalize_words(raw[pos:]):
        words.append((w, False))
    return words


def levenshtein_align(
    ref_words: Sequence[str], hyp_words: Sequence[str]
) -> Tuple[int, int, int, List[Tuple[Optional[int], Optional[int], str]]]:
    """Compute word-level Levenshtein alignment returning (sub, del, ins, ops)."""
    n, m = len(ref_words), len(hyp_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = "DEL"
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = "INS"

    for i in range(1, n + 1):
        ri = ref_words[i - 1]
        for j in range(1, m + 1):
            hj = hyp_words[j - 1]
            if ri == hj:
                dp[i][j] = dp[i - 1][j - 1]
                bt[i][j] = "OK"
            else:
                sub_c = dp[i - 1][j - 1] + 1
                del_c = dp[i - 1][j] + 1
                ins_c = dp[i][j - 1] + 1
                best = min(sub_c, del_c, ins_c)
                dp[i][j] = best
                if best == sub_c:
                    bt[i][j] = "SUB"
                elif best == del_c:
                    bt[i][j] = "DEL"
                else:
                    bt[i][j] = "INS"

    ops: List[Tuple[Optional[int], Optional[int], str]] = []
    i, j = n, m
    sub_n = del_n = ins_n = 0
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in ("OK", "SUB"):
            if op == "SUB":
                sub_n += 1
            ops.append((i - 1, j - 1, op))
            i -= 1
            j -= 1
        elif op == "DEL":
            del_n += 1
            ops.append((i - 1, None, "DEL"))
            i -= 1
        else:
            ins_n += 1
            ops.append((None, j - 1, "INS"))
            j -= 1
    ops.reverse()
    return sub_n, del_n, ins_n, ops


def word_has_vi_diacritic(
    word: str,
    sp=None,
    token_taxonomy: Optional[Sequence[str]] = None,
) -> bool:
    if any(ch in VI_DIACRITIC_CHARS for ch in unicodedata.normalize("NFC", word)):
        return True
    if sp is not None and token_taxonomy is not None:
        ids = sp.encode(word)
        return any(token_taxonomy[tid] == "VI_DIACRITIC" for tid in ids if 0 <= tid < len(token_taxonomy))
    return False


def compute_corpus_metrics(
    records: Sequence[Dict[str, Any]],
    sp=None,
    token_taxonomy: Optional[Sequence[str]] = None,
    return_utterance_stats: bool = False,
) -> Any:
    """Compute all mandatory metrics + extended LCR + optional per-utterance alignment stats."""
    tot_sub = tot_del = tot_ins = tot_ref = 0
    en_ref = en_err = 0
    cs_counts = {
        "CS_PASS": 0,
        "CS_FAIL_PHONETIC_ACCENTED": 0,
        "CS_FAIL_PHONETIC_UNACCENTED": 0,
        "CS_FAIL_SUBWORD_EN": 0,
        "CS_FAIL_DELETION": 0,
    }
    region_stats: Dict[str, List[int]] = {
        "North": [0, 0],
        "Central": [0, 0],
        "South": [0, 0],
    }  # [errs, refs]
    total_audio_s = 0.0
    total_infer_s = 0.0
    chunk_lats: List[float] = []
    drifts: List[float] = []
    utt_stats: List[Dict[str, Any]] = []

    for rec in records:
        ref_pairs = parse_reference_words(rec)
        ref_words = [w for w, _ in ref_pairs]
        hyp_words = normalize_words(rec.get("hyp_text", ""))

        sub_n, del_n, ins_n, ops = levenshtein_align(ref_words, hyp_words)
        tot_sub += sub_n
        tot_del += del_n
        tot_ins += ins_n
        tot_ref += len(ref_words)

        if rec.get("stratum") == "S_VI_ACCENT":
            reg = rec.get("region")
            if reg in region_stats:
                region_stats[reg][0] += sub_n + del_n + ins_n
                region_stats[reg][1] += len(ref_words)

        cs_s = cs_d = cs_i = cs_n = 0
        cs_correct_bools: List[bool] = []
        for idx, (r_idx, h_idx, op) in enumerate(ops):
            if r_idx is not None and ref_pairs[r_idx][1]:
                en_ref += 1
                cs_n += 1
                if op == "OK":
                    cs_counts["CS_PASS"] += 1
                    cs_correct_bools.append(True)
                else:
                    en_err += 1
                    cs_correct_bools.append(False)
                    if op == "DEL":
                        cs_d += 1
                        cs_counts["CS_FAIL_DELETION"] += 1
                    else:
                        cs_s += 1
                        cand_words: List[str] = []
                        if h_idx is not None:
                            cand_words.append(hyp_words[h_idx])
                        for nb in (idx - 1, idx + 1):
                            if 0 <= nb < len(ops) and ops[nb][2] == "INS" and ops[nb][1] is not None:
                                cand_words.append(hyp_words[ops[nb][1]])
                        cs_cls = classify_cs_error(
                            ref_pairs[r_idx][0], cand_words, sp=sp, token_taxonomy=token_taxonomy
                        )
                        cs_counts[cs_cls] += 1

        if return_utterance_stats:
            utt_stats.append(
                {
                    "utt_id": rec["id"],
                    "stratum": rec.get("stratum", ""),
                    "region": rec.get("region", "unk"),
                    "ref_words": ref_words,
                    "hyp_words": hyp_words,
                    "S": int(sub_n),
                    "D": int(del_n),
                    "I": int(ins_n),
                    "N": int(len(ref_words)),
                    "cs_S": int(cs_s),
                    "cs_D": int(cs_d),
                    "cs_I": int(cs_i),
                    "cs_N": int(cs_n),
                    "per_cs_word_correct_bools": cs_correct_bools,
                }
            )

        total_audio_s += float(rec.get("duration", 0.0))
        total_infer_s += (float(rec.get("encode_ms", 0.0)) + float(rec.get("decode_ms", 0.0))) / 1000.0
        chunk_lats.extend(float(x) for x in rec.get("chunk_latencies_ms", []))
        if "mean_blank_logit_drift" in rec:
            drifts.append(float(rec["mean_blank_logit_drift"]))

    overall_wer = 100.0 * (tot_sub + tot_del + tot_ins) / max(1, tot_ref)
    sub_rate = 100.0 * tot_sub / max(1, tot_ref)
    deletion_rate = 100.0 * tot_del / max(1, tot_ref)
    ins_rate = 100.0 * tot_ins / max(1, tot_ref)
    cs_en_wer = 100.0 * en_err / max(1, en_ref)
    lcr_strict = 100.0 * cs_counts["CS_FAIL_PHONETIC_ACCENTED"] / max(1, en_ref)
    lcr_extended = (
        100.0
        * (cs_counts["CS_FAIL_PHONETIC_ACCENTED"] + cs_counts["CS_FAIL_PHONETIC_UNACCENTED"])
        / max(1, en_ref)
    )

    vi_wer_by_region = {
        reg: (100.0 * errs / max(1, refs)) if refs > 0 else 0.0
        for reg, (errs, refs) in region_stats.items()
    }
    vi_macro = sum(vi_wer_by_region.values()) / max(1, len(vi_wer_by_region))
    rtf = total_infer_s / max(1e-6, total_audio_s)
    p95_chunk_ms = float(np.percentile(chunk_lats, 95)) if chunk_lats else 0.0
    mean_drift = float(np.mean(drifts)) if drifts else 0.0

    metrics = {
        "Overall_WER": round(overall_wer, 3),
        "Sub_Rate": round(sub_rate, 3),
        "Del_Rate": round(deletion_rate, 3),
        "Ins_Rate": round(ins_rate, 3),
        "Sub": int(tot_sub),
        "Del": int(tot_del),
        "Ins": int(tot_ins),
        "Ref_Words": int(tot_ref),
        "CS_EN_WER": round(cs_en_wer, 3),
        "CS_EN_Ref_Words": int(en_ref),
        "LCR": round(lcr_strict, 3),
        "LCR_strict": round(lcr_strict, 3),
        "LCR_extended": round(lcr_extended, 3),
        "VI_Accent_North_WER": round(vi_wer_by_region["North"], 3),
        "VI_Accent_Central_WER": round(vi_wer_by_region["Central"], 3),
        "VI_Accent_South_WER": round(vi_wer_by_region["South"], 3),
        "VI_Accent_Macro_WER": round(vi_macro, 3),
        "Deletion_Rate": round(deletion_rate, 3),
        "Mean_Blank_Logit_Drift": round(mean_drift, 5),
        "RTF": round(rtf, 4),
        "P95_Chunk_Latency_ms": round(p95_chunk_ms, 3),
    }
    if return_utterance_stats:
        return metrics, utt_stats
    return metrics


def _load_manifest_rows(rel_path: str) -> Tuple[Path, List[Dict[str, Any]]]:
    manifest_path = REPO_ROOT / rel_path
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return manifest_path.parent, rows


def _prepare_row(
    row: Dict[str, Any],
    base_dir: Path,
    stratum: str,
    region: Optional[str] = None,
) -> Dict[str, Any]:
    audio_abs = (base_dir / row["audio"]).resolve()
    audio_rel = audio_abs.relative_to(REPO_ROOT.resolve()).as_posix()
    text_tagged = row.get("text_tagged") or row.get("text") or ""
    speaker = row.get("speaker") or row.get("speaker_cluster") or row["id"]
    return {
        "id": row["id"],
        "audio": audio_rel,
        "duration": float(row.get("duration", 0.0)),
        "speaker": str(speaker),
        "speaker_cluster": str(row.get("speaker_cluster") or speaker),
        "audio_sha256": row.get("audio_sha256", ""),
        "text_tagged": text_tagged,
        "stratum": stratum,
        "region": region or row.get("region", "unk"),
        "dataset": row.get("dataset", ""),
    }


def _eligible_meta(row: Dict[str, Any], min_sec: float, max_sec: float) -> bool:
    dur = float(row.get("duration", 0.0))
    if not (min_sec <= dur <= max_sec):
        return False
    text = row.get("text_tagged") or row.get("text") or ""
    return bool(normalize_words(re.sub(r"</?en>", "", text)))


def _sample_existing(
    rows: List[Dict[str, Any]],
    base_dir: Path,
    limit: int,
    stratum: str,
    region: Optional[str] = None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        if len(out) >= limit:
            break
        if (base_dir / r["audio"]).is_file():
            out.append(_prepare_row(r, base_dir, stratum, region))
    return out


def ensure_disjoint_splits(cfg: Dict[str, Any], force_rebuild: bool = False) -> Dict[str, Path]:
    """Create or verify speaker-disjoint Train, Probing, and Held-out Test splits."""
    splits_dir = REPO_ROOT / cfg["splits"]["output_dir"]
    paths = {
        "train": splits_dir / "train.jsonl",
        "probing": splits_dir / "probing.jsonl",
        "test": splits_dir / "test.jsonl",
        "summary": splits_dir / "split_summary.json",
    }
    if not force_rebuild and all(p.is_file() for p in paths.values()):
        return paths

    rng = random.Random(int(cfg["seed"]))
    min_sec = float(cfg["training"]["min_utt_sec"])
    max_sec = float(cfg["training"]["max_utt_sec"])
    src = cfg["splits"]["sources"]
    cnt = cfg["splits"]["counts"]

    # 1. Multi-accent Vietnamese (dev_v2_vi -> Train & Probing by disjoint speaker; vimd -> Held-out Test)
    vi_dev_dir, vi_dev_rows = _load_manifest_rows(src["vi_dev"])
    vi_dev_rows = [r for r in vi_dev_rows if _eligible_meta(r, min_sec, max_sec)]
    by_spk: Dict[str, List[Dict[str, Any]]] = {}
    for r in vi_dev_rows:
        by_spk.setdefault(str(r["speaker"]), []).append(r)

    spks = sorted(by_spk.keys())
    rng.shuffle(spks)
    n_probe_spks = max(1, len(spks) // 4)
    probe_spk_set = set(spks[:n_probe_spks])
    train_spk_set = set(spks[n_probe_spks:])

    probing_vi: List[Dict[str, Any]] = []
    for reg in ("North", "Central", "South"):
        cands = [
            r for r in vi_dev_rows if str(r["speaker"]) in probe_spk_set and r.get("region") == reg
        ]
        rng.shuffle(cands)
        probing_vi.extend(_sample_existing(cands, vi_dev_dir, int(cnt["probing_vi_per_region"]), "S_VI_ACCENT", reg))

    train_vi: List[Dict[str, Any]] = []
    per_reg_train = int(cnt["train_vi_accent"]) // 3
    for reg in ("North", "Central", "South"):
        cands = [
            r for r in vi_dev_rows if str(r["speaker"]) in train_spk_set and r.get("region") == reg
        ]
        rng.shuffle(cands)
        train_vi.extend(_sample_existing(cands, vi_dev_dir, per_reg_train, "S_VI_ACCENT", reg))
    rem_vi = [
        r
        for r in vi_dev_rows
        if str(r["speaker"]) in train_spk_set and r["id"] not in {x["id"] for x in train_vi}
    ]
    rng.shuffle(rem_vi)
    need_vi = int(cnt["train_vi_accent"]) - len(train_vi)
    if need_vi > 0:
        for r in rem_vi:
            if len(train_vi) >= int(cnt["train_vi_accent"]):
                break
            if (vi_dev_dir / r["audio"]).is_file():
                train_vi.append(_prepare_row(r, vi_dev_dir, "S_VI_ACCENT", r.get("region")))

    vi_test_dir, vi_test_rows = _load_manifest_rows(src["vi_test"])
    vi_test_rows = [r for r in vi_test_rows if _eligible_meta(r, min_sec, max_sec)]
    test_vi: List[Dict[str, Any]] = []
    for reg in ("North", "Central", "South"):
        cands = [r for r in vi_test_rows if r.get("region") == reg]
        rng.shuffle(cands)
        test_vi.extend(_sample_existing(cands, vi_test_dir, int(cnt["test_vi_per_region"]), "S_VI_ACCENT", reg))

    # 2. Vietnamese-accented English (L2-ARCTIC: HQTV+PNV -> Train, THV -> Probing, TLV -> Test)
    l2_dir, l2_rows = _load_manifest_rows(src["en_vi_accent"])
    l2_rows = [r for r in l2_rows if _eligible_meta(r, min_sec, max_sec)]
    l2_train_cands = [r for r in l2_rows if r.get("speaker") in ("l2arctic:HQTV", "l2arctic:PNV")]
    l2_probe_cands = [r for r in l2_rows if r.get("speaker") == "l2arctic:THV"]
    l2_test_cands = [r for r in l2_rows if r.get("speaker") == "l2arctic:TLV"]
    rng.shuffle(l2_train_cands)
    rng.shuffle(l2_probe_cands)
    rng.shuffle(l2_test_cands)

    train_en = _sample_existing(l2_train_cands, l2_dir, int(cnt["train_en_vi_accent"]), "S_EN_VI_ACCENT")
    probing_en = _sample_existing(l2_probe_cands, l2_dir, int(cnt["probing_en_vi_accent"]), "S_EN_VI_ACCENT")
    test_en = _sample_existing(l2_test_cands, l2_dir, int(cnt["test_en_vi_accent"]), "S_EN_VI_ACCENT")

    # 3. Code-switching (Probing -> dev_interim_cs; Test -> code_switch_v1_1 + cs_ggroup_v1; Train -> vimedcss + vss)
    cs_probe_dir, cs_probe_rows = _load_manifest_rows(src["cs_probing"])
    cs_probe_rows = [
        r for r in cs_probe_rows if "<en>" in (r.get("text_tagged") or "") and _eligible_meta(r, min_sec, max_sec)
    ]
    rng.shuffle(cs_probe_rows)
    probing_cs = _sample_existing(cs_probe_rows, cs_probe_dir, int(cnt["probing_cs_mix"]), "S_CS_MIX")

    cs_t1_dir, cs_t1_rows = _load_manifest_rows(src["cs_test_v1"])
    cs_t1_rows = [
        r for r in cs_t1_rows if "<en>" in (r.get("text_tagged") or "") and _eligible_meta(r, min_sec, max_sec)
    ]
    rng.shuffle(cs_t1_rows)
    cs_t2_dir, cs_t2_rows = _load_manifest_rows(src["cs_test_ggroup"])
    cs_t2_rows = [
        r for r in cs_t2_rows if "<en>" in (r.get("text_tagged") or "") and _eligible_meta(r, min_sec, max_sec)
    ]
    rng.shuffle(cs_t2_rows)
    test_cs = _sample_existing(cs_t1_rows, cs_t1_dir, int(cnt["test_cs_v1"]), "S_CS_MIX") + _sample_existing(
        cs_t2_rows, cs_t2_dir, int(cnt["test_cs_ggroup"]), "S_CS_MIX"
    )

    probing_all = probing_vi + probing_en + probing_cs
    test_all = test_vi + test_en + test_cs

    forbidden_spks = {r["speaker"] for r in probing_all + test_all} | {
        r["speaker_cluster"] for r in probing_all + test_all
    }
    forbidden_shas = {r["audio_sha256"] for r in probing_all + test_all if r.get("audio_sha256")}

    def _filter_train_cs(rel_path: str, limit: int) -> List[Dict[str, Any]]:
        d, rows = _load_manifest_rows(rel_path)
        cands = []
        for r in rows:
            if "<en>" not in (r.get("text_tagged") or ""):
                continue
            if not _eligible_meta(r, min_sec, max_sec):
                continue
            spks_row = {str(r.get("speaker", "")), str(r.get("speaker_cluster", ""))}
            if spks_row & forbidden_spks:
                continue
            sha = r.get("audio_sha256", "")
            if sha and sha in forbidden_shas:
                continue
            cands.append(r)
        rng.shuffle(cands)
        return _sample_existing(cands, d, limit, "S_CS_MIX")

    train_cs = _filter_train_cs(src["cs_train_vimedcss"], int(cnt["train_cs_vimedcss"])) + _filter_train_cs(
        src["cs_train_vss"], int(cnt["train_cs_vss"])
    )
    train_all = train_vi + train_cs + train_en

    # Strict disjointness assertions.
    def _spk_set(rows: Sequence[Dict[str, Any]]) -> set:
        return {r["speaker"] for r in rows} | {r["speaker_cluster"] for r in rows}

    def _sha_set(rows: Sequence[Dict[str, Any]]) -> set:
        return {r["audio_sha256"] for r in rows if r.get("audio_sha256")}

    assert len(_spk_set(train_all) & _spk_set(probing_all)) == 0, "Speaker overlap train & probing"
    assert len(_spk_set(train_all) & _spk_set(test_all)) == 0, "Speaker overlap train & test"
    assert len(_spk_set(probing_all) & _spk_set(test_all)) == 0, "Speaker overlap probing & test"
    assert len(_sha_set(train_all) & _sha_set(probing_all)) == 0, "Audio sha overlap train & probing"
    assert len(_sha_set(train_all) & _sha_set(test_all)) == 0, "Audio sha overlap train & test"
    assert len(_sha_set(probing_all) & _sha_set(test_all)) == 0, "Audio sha overlap probing & test"

    vi_ratio = len(train_vi) / max(1, len(train_all))
    assert vi_ratio >= float(cfg["training"]["min_vi_replay_ratio"]), (
        f"Train VI replay ratio {vi_ratio:.3f} < {cfg['training']['min_vi_replay_ratio']}"
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_all), ("probing", probing_all), ("test", test_all)):
        paths[name].write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )

    summary = {
        "counts": {"train": len(train_all), "probing": len(probing_all), "test": len(test_all)},
        "train_vi_replay_ratio": round(vi_ratio, 4),
        "strata": {
            name: {
                s: sum(1 for r in rows if r["stratum"] == s)
                for s in ("S_VI_ACCENT", "S_EN_VI_ACCENT", "S_CS_MIX")
            }
            for name, rows in (("train", train_all), ("probing", probing_all), ("test", test_all))
        },
        "speaker_overlap_checks": {
            "train_probing": 0,
            "train_test": 0,
            "probing_test": 0,
        },
    }
    paths["summary"].write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return paths


def load_split(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
