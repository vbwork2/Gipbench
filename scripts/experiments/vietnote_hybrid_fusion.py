#!/usr/bin/env python3
"""Hybrid Two-Pass Fusion (VietNote + Whisper-large-v3) and DEV/Held-out Evaluation.

Implements:
  - Shared Whisper hallucination guard & selective English-token trigger gate
  - Method 1A (`align_splice`): local deterministic alignment + consonant/edit-similarity splice
  - Method 1B (`llm_ger`): selective OpenAI gpt-4o-mini transcript fusion with strict guardrails
  - Standardized GipBench evaluation + paired cluster bootstrap (iters=1000, seed=0)
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from gipbench.bench.evaluate import score_rows, scorer_code_sha256
from gipbench.core import release as R
from gipbench.core.align import align, char_edit_distance
from gipbench.core.evalstats import paired_bootstrap
from gipbench.core.manifest import read_jsonl, write_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.scoring import en_like
from gipbench.core.textnorm import Catalog, basic_tokens

sys.path.insert(0, str(REPO / "scripts/diagnostics"))
from vietnote_diag_ft_eval import score_records  # noqa: E402

_BOILERPLATE_RE = re.compile(
    r"(?:hãy\s+subscribe|đăng\s+ký\s+kênh|cảm\s+ơn\s+các\s+bạn\s+đã\s+theo\s+dõi|ghiền\s+mì\s+gõ|la\s+la\s+school)",
    re.IGNORECASE,
)
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0e00-\u0e7f\u0400-\u04ff]"
)
_CONSONANT_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]")

LLM_SYSTEM_PROMPT = """Bạn là bộ hợp nhất transcript ASR chuyển mã Việt–Anh (Two-Pass ASR Fusion).
Bạn nhận hai bản nhận dạng cho CÙNG một đoạn âm thanh:
- A (VietNote): rất chính xác phần tiếng Việt (thanh điệu, từ ngữ, cấu trúc câu), nhưng hay nghe nhầm/phiên âm Việt hóa hoặc làm mất các từ tiếng Anh.
- B (Whisper): bắt từ tiếng Anh/thuật ngữ chuyên ngành tốt hơn, nhưng phần tiếng Việt đôi khi sai chính tả, sai dấu, hoặc lặp/chèn nhầm từ.

Nhiệm vụ: Tạo ra MỘT bản transcript cuối cùng tốt nhất bằng cách:
1. Giữ NGUYÊN cấu trúc câu, thanh điệu và các từ tiếng Việt của A.
2. CHỈ mượn từ/cụm từ tiếng Anh, từ viết tắt hoặc tên riêng từ B tại đúng vị trí mà A phiên âm sai sang âm tiếng Việt/ký tự vô nghĩa hoặc bỏ sót từ tiếng Anh đó.
3. Nếu A có chèn từ tiếng Anh/ký tự Latin vô nghĩa trong khi B nghe ra tiếng Việt mạch lạc tự nhiên ở chỗ đó, có thể sửa lại theo B.
4. TUYỆT ĐỐI không dịch nghĩa, không viết lại câu, không giải thích, không thêm dấu ngoặc kép hay nhãn, không chép các câu rác YouTube (subscribe/đăng ký kênh).
5. Chỉ trả về duy nhất một dòng transcript hợp nhất."""


def load_openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    env_path = REPO / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "OPENAI_API_KEY":
                return v.strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_API_KEY not found in environment or .env")


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d")


def _has_degenerate_repeat(toks: Sequence[str], min_run: int = 4) -> bool:
    for n in (1, 2, 3):
        if len(toks) < n * min_run:
            continue
        for i in range(len(toks) - n * min_run + 1):
            gram = tuple(toks[i : i + n])
            run = 1
            j = i + n
            while j + n <= len(toks) and tuple(toks[j : j + n]) == gram:
                run += 1
                j += n
            if run >= min_run:
                return True
    return False


def sanitize_whisper_hyp(hyp_w: str, hyp_v: str) -> Tuple[str, Optional[str]]:
    """Strip known Whisper boilerplate or fall back on degenerate repetition."""
    cleaned = _BOILERPLATE_RE.sub(" ", hyp_w or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return hyp_v, "whisper_empty_after_boilerplate_strip"
    w_toks = basic_tokens(cleaned)
    v_toks = basic_tokens(hyp_v or "")
    if _has_degenerate_repeat(w_toks) and not _has_degenerate_repeat(v_toks):
        return hyp_v, "whisper_degenerate_repeat"
    if _NON_LATIN_SCRIPT_RE.search(cleaned) and not _NON_LATIN_SCRIPT_RE.search(hyp_v or ""):
        # Remove foreign-script tokens if isolated; if mostly foreign, fall back
        latin_toks = [t for t in cleaned.split() if not _NON_LATIN_SCRIPT_RE.search(t)]
        if len(latin_toks) < max(1, len(cleaned.split()) // 2):
            return hyp_v, "whisper_non_latin_script"
        cleaned = " ".join(latin_toks)
    return cleaned, None


def _skeleton_similarity(v_span: Sequence[str], w_span: Sequence[str]) -> float:
    a = strip_accents("".join(v_span))
    b = strip_accents("".join(w_span))
    if not a or not b:
        return 0.0
    dist = char_edit_distance(a, b)
    norm_sim = 1.0 - dist / max(len(a), len(b))
    if norm_sim >= 0.30:
        return norm_sim
    # Check consonant skeleton or prefix/bigram overlap for Vietnamese phonetic approximations
    ca = "".join(_CONSONANT_RE.findall(a))
    cb = "".join(_CONSONANT_RE.findall(b))
    if ca and cb:
        cdist = char_edit_distance(ca, cb)
        csim = 1.0 - cdist / max(len(ca), len(cb))
        if csim >= 0.40 or (len(ca) >= 2 and len(cb) >= 2 and ca[0] == cb[0] and len(set(ca) & set(cb)) >= 2):
            return max(norm_sim, csim)
    return norm_sim


def fuse_align_splice(hyp_v: str, hyp_w_raw: str) -> Tuple[str, Dict]:
    """Method 1A: Deterministic alignment + conservative English-span splice."""
    hyp_w, guard_reason = sanitize_whisper_hyp(hyp_w_raw, hyp_v)
    if guard_reason:
        return hyp_v, {"triggered": False, "guard_reason": guard_reason, "splices": 0}

    v_toks = basic_tokens(hyp_v)
    w_toks = basic_tokens(hyp_w)
    v_en = {t for t in v_toks if en_like(t)}
    w_en = {t for t in w_toks if en_like(t)}
    if not (w_en - v_en):
        return hyp_v, {"triggered": False, "guard_reason": None, "splices": 0}

    v_keys = [strip_accents(t) for t in v_toks]
    w_keys = [strip_accents(t) for t in w_toks]
    ops = align(v_keys, w_keys)

    out_toks: List[str] = []
    splices = 0
    i = 0
    while i < len(ops):
        op, vi, wj = ops[i]
        if op == "C":
            out_toks.append(v_toks[vi])
            i += 1
            continue
        # Group contiguous non-match ops into one hunk
        v_span: List[str] = []
        w_span: List[str] = []
        while i < len(ops) and ops[i][0] != "C":
            _, o_vi, o_wj = ops[i]
            if o_vi is not None:
                v_span.append(v_toks[o_vi])
            if o_wj is not None:
                w_span.append(w_toks[o_wj])
            i += 1

        new_en = [t for t in w_span if en_like(t) and t not in v_span]
        replace = False
        if new_en:
            if len(v_span) == 0:
                if 1 <= len(w_span) <= 2 and all(en_like(t) for t in w_span):
                    replace = True
            elif len(w_span) <= max(4, 2 * len(v_span) + 1):
                sim = _skeleton_similarity(v_span, w_span)
                if sim >= 0.30:
                    replace = True

        if replace:
            out_toks.extend(w_span)
            splices += 1
        else:
            out_toks.extend(v_span)

    fused = " ".join(out_toks).strip() or hyp_v
    return fused, {"triggered": True, "guard_reason": None, "splices": splices}


def _call_openai_fusion(hyp_v: str, hyp_w: str, api_key: str, model: str = "gpt-4o-mini") -> Tuple[str, int, int, float]:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "seed": 0,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": f"A (VietNote): {hyp_v}\nB (Whisper): {hyp_w}"},
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_err: Optional[Exception] = None
    for attempt in range(3):
        t0 = time.perf_counter()
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            content = body["choices"][0]["message"]["content"].strip()
            usage = body.get("usage") or {}
            return content, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), latency_ms
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (401, 402, 403):
                raise RuntimeError(f"OpenAI API auth/quota error HTTP {exc.code}") from exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise RuntimeError(f"OpenAI API HTTP {exc.code}") from exc
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < 2:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise RuntimeError(f"OpenAI API request failed: {exc}") from exc
    raise RuntimeError(f"OpenAI API request failed: {last_err}")


def _clean_llm_output(raw: str, hyp_v: str, hyp_w: str) -> Tuple[str, Optional[str]]:
    text = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    text = re.sub(r"^(?:Transcript(?:\s*hợp\s*nhất)?|Output|Result)\s*:\s*", "", text, flags=re.IGNORECASE)
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1].strip()
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return hyp_v, "empty_llm_output"
    if _NON_LATIN_SCRIPT_RE.search(text):
        return hyp_v, "non_latin_script_in_llm_output"
    if _BOILERPLATE_RE.search(text) and not _BOILERPLATE_RE.search(hyp_v):
        return hyp_v, "boilerplate_in_llm_output"
    v_len = len(basic_tokens(hyp_v))
    w_len = len(basic_tokens(hyp_w))
    f_len = len(basic_tokens(text))
    ref_max = max(v_len, w_len, 1)
    ref_min = max(1, min(v_len, w_len))
    if f_len > int(1.4 * ref_max) + 2 or f_len < max(1, int(0.6 * ref_min) - 1):
        return hyp_v, f"length_deviation(f={f_len},v={v_len},w={w_len})"
    return text, None


def run_llm_ger_dataset(
    rows: List[Dict],
    v_map: Dict[str, str],
    w_map: Dict[str, str],
    cache_path: Path,
    api_key: str,
    model: str = "gpt-4o-mini",
) -> Tuple[Dict[str, str], Dict]:
    """Run Method 1B on a dataset with full per-utterance resumable caching."""
    cache: Dict[str, Dict] = {}
    if cache_path.is_file():
        for rec in read_jsonl(str(cache_path)):
            if rec.get("id"):
                cache[rec["id"]] = rec

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fused_map: Dict[str, str] = {}
    pending_calls = 0
    for r in rows:
        rid = r["id"]
        hyp_v = v_map.get(rid, "")
        hyp_w_raw = w_map.get(rid, "")
        hyp_w, guard_reason = sanitize_whisper_hyp(hyp_w_raw, hyp_v)
        v_en = {t for t in basic_tokens(hyp_v) if en_like(t)}
        w_en = {t for t in basic_tokens(hyp_w) if en_like(t)}
        triggered = (guard_reason is None) and (v_en != w_en)
        if triggered and rid not in cache:
            pending_calls += 1

    print(f"[LLM_GER] cache={cache_path.name} total={len(rows)} cached={len(cache)} pending_api={pending_calls}", flush=True)

    done_new = 0
    with open(cache_path, "a", encoding="utf-8") as cf:
        for r in rows:
            rid = r["id"]
            hyp_v = v_map.get(rid, "")
            hyp_w_raw = w_map.get(rid, "")
            hyp_w, guard_reason = sanitize_whisper_hyp(hyp_w_raw, hyp_v)
            v_en = {t for t in basic_tokens(hyp_v) if en_like(t)}
            w_en = {t for t in basic_tokens(hyp_w) if en_like(t)}
            triggered = (guard_reason is None) and (v_en != w_en)

            if not triggered:
                fused_map[rid] = hyp_v
                if rid not in cache:
                    rec = {
                        "id": rid,
                        "hyp_fused": hyp_v,
                        "triggered": False,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "latency_ms": 0.0,
                        "fallback_reason": guard_reason,
                    }
                    cache[rid] = rec
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cf.flush()
                continue

            if rid in cache:
                fused_map[rid] = cache[rid]["hyp_fused"]
                continue

            raw_out, p_tok, c_tok, lat_ms = _call_openai_fusion(hyp_v, hyp_w, api_key=api_key, model=model)
            cleaned, fb_reason = _clean_llm_output(raw_out, hyp_v, hyp_w)
            rec = {
                "id": rid,
                "hyp_fused": cleaned,
                "triggered": True,
                "raw_llm": raw_out if fb_reason else None,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "latency_ms": round(lat_ms, 2),
                "fallback_reason": fb_reason,
            }
            cache[rid] = rec
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf.flush()
            fused_map[rid] = cleaned
            done_new += 1
            if done_new % 25 == 0 or done_new == pending_calls:
                print(f"[LLM_GER] {done_new}/{pending_calls} API calls completed", flush=True)

    # Re-write cache in manifest order
    ordered_cache = [cache[r["id"]] for r in rows]
    write_jsonl(str(cache_path), ordered_cache)

    stats = {
        "total": len(rows),
        "triggered": sum(1 for c in ordered_cache if c.get("triggered")),
        "fallbacks": sum(1 for c in ordered_cache if c.get("triggered") and c.get("fallback_reason")),
        "guard_skips": sum(1 for c in ordered_cache if (not c.get("triggered")) and c.get("fallback_reason")),
        "prompt_tokens": sum(int(c.get("prompt_tokens") or 0) for c in ordered_cache),
        "completion_tokens": sum(int(c.get("completion_tokens") or 0) for c in ordered_cache),
        "mean_latency_ms": round(
            sum(float(c.get("latency_ms") or 0.0) for c in ordered_cache if c.get("triggered"))
            / max(1, sum(1 for c in ordered_cache if c.get("triggered"))),
            2,
        ),
    }
    return fused_map, stats


def load_hyp_map(path: Path) -> Dict[str, str]:
    return {r["id"]: (r.get("hyp") or "") for r in read_jsonl(str(path))}


def eval_dev(args: argparse.Namespace) -> None:
    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")
    api_key = load_openai_key() if not args.skip_llm else ""

    dev_specs = {
        "dev_diag_cs_verified": {
            "rows": [
                r
                for r in read_jsonl(str(REPO / "data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl"))
                if r.get("human_verified")
            ],
            "v_hyps": REPO / "data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/ve02_ep1_avg_wise065/dev_diag_cs_verified_offline_fp32.jsonl",
            "w_hyps": args.whisper_dev_dir / "dev_diag_cs_verified.jsonl",
            "metrics": ("wer", "cs_wer", "cs_wer_sd", "boundary_ins_rate", "term_recall", "n_wer"),
        },
        "dev_interim_cs": {
            "rows": read_jsonl(str(R.resolve("dev/dev_interim_cs@1").manifest)),
            "v_hyps": REPO / "data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/ve02_ep1_avg_wise065/dev_interim_cs_offline_fp32.jsonl",
            "w_hyps": args.whisper_dev_dir / "dev_interim_cs.jsonl",
            "metrics": ("wer", "cs_wer", "cs_wer_sd", "boundary_ins_rate", "term_recall", "n_wer"),
        },
        "dev_v2_vi_strat300": {
            "rows": read_jsonl(str(REPO / "data/work/vietnote/ve01/dev_v2_vi_strat300.jsonl")),
            "v_hyps": REPO / "data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/ve02_ep1_avg_wise065/dev_v2_vi_offline_fp32.jsonl",
            "w_hyps": args.whisper_dev_dir / "dev_v2_vi_strat300.jsonl",
            "metrics": ("wer", "cer", "en_hallucination_per100"),
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    report: Dict = {
        "scorer_code_sha256": scorer_code_sha256(),
        "profile": "gipbench_strict_v1",
        "llm_model": args.llm_model if not args.skip_llm else None,
        "datasets": {},
    }

    for ds_name, spec in dev_specs.items():
        rows = spec["rows"]
        for r in rows:
            r.setdefault("speaker", r.get("channel") or r.get("source") or "spk")

        v_map = load_hyp_map(spec["v_hyps"])
        w_map = load_hyp_map(spec["w_hyps"])
        missing_v = [r["id"] for r in rows if r["id"] not in v_map]
        missing_w = [r["id"] for r in rows if r["id"] not in w_map]
        if missing_v or missing_w:
            raise RuntimeError(f"{ds_name}: missing hyps (vietnote={len(missing_v)}, whisper={len(missing_w)})")

        ds_dir = args.out / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)

        # Method 1A: align_splice
        a_map: Dict[str, str] = {}
        a_triggers = 0
        a_splices = 0
        a_guards = 0
        for r in rows:
            rid = r["id"]
            fused, meta = fuse_align_splice(v_map[rid], w_map[rid])
            a_map[rid] = fused
            a_triggers += int(bool(meta["triggered"]))
            a_splices += int(meta["splices"] > 0)
            a_guards += int(bool(meta["guard_reason"]))

        write_jsonl(str(ds_dir / "hybrid_align_splice.jsonl"), [{"id": r["id"], "hyp": a_map[r["id"]]} for r in rows])

        systems = {
            "ve02_ep1_avg_wise065": v_map,
            "whisper_large_v3": w_map,
            "hybrid_align_splice": a_map,
        }
        ops_stats: Dict[str, Dict] = {
            "hybrid_align_splice": {
                "total": len(rows),
                "triggered": a_triggers,
                "spliced_utts": a_splices,
                "guard_skips": a_guards,
            }
        }

        if not args.skip_llm:
            b_map, b_stats = run_llm_ger_dataset(
                rows,
                v_map,
                w_map,
                cache_path=ds_dir / "llm_ger_cache.jsonl",
                api_key=api_key,
                model=args.llm_model,
            )
            write_jsonl(str(ds_dir / "hybrid_llm_ger.jsonl"), [{"id": r["id"], "hyp": b_map[r["id"]]} for r in rows])
            systems["hybrid_llm_ger"] = b_map
            ops_stats["hybrid_llm_ger"] = b_stats

        summary_map: Dict[str, Dict] = {}
        recs_map: Dict[str, List[Dict]] = {}
        for sys_name, hmap in systems.items():
            records = [{"id": r["id"], "hyp": hmap[r["id"]]} for r in rows]
            summary_map[sys_name] = score_records(rows, records, cat, prof)
            recs_map[sys_name] = score_rows(rows, hmap, cat, prof, "text_tagged", "speaker", [])

        paired_vs_vietnote: Dict[str, Dict] = {}
        paired_vs_whisper: Dict[str, Dict] = {}
        for sys_name in systems:
            if sys_name != "ve02_ep1_avg_wise065":
                paired_vs_vietnote[sys_name] = {
                    m: paired_bootstrap(recs_map["ve02_ep1_avg_wise065"], recs_map[sys_name], m, "unit", iters=1000, seed=0)
                    for m in spec["metrics"]
                }
            if sys_name != "whisper_large_v3":
                paired_vs_whisper[sys_name] = {
                    m: paired_bootstrap(recs_map["whisper_large_v3"], recs_map[sys_name], m, "unit", iters=1000, seed=0)
                    for m in spec["metrics"]
                }

        # Utterance error analysis: top CS wins & regressions of fused methods vs ve02
        analysis: Dict[str, Dict] = {}
        v_by_id = {x["id"]: x for x in recs_map["ve02_ep1_avg_wise065"]}
        row_by_id = {r["id"]: r for r in rows}
        for sys_name in [s for s in ("hybrid_align_splice", "hybrid_llm_ger") if s in recs_map]:
            diffs = []
            for srec in recs_map[sys_name]:
                rid = srec["id"]
                vrec = v_by_id[rid]
                d_en = (srec.get("err_en") or 0) - (vrec.get("err_en") or 0)
                d_err = (srec.get("err") or 0) - (vrec.get("err") or 0)
                if d_en != 0 or d_err != 0:
                    diffs.append({
                        "id": rid,
                        "delta_err_en": d_en,
                        "delta_err": d_err,
                        "ref": row_by_id[rid].get("text_tagged") or row_by_id[rid].get("text") or "",
                        "hyp_vietnote": v_map[rid],
                        "hyp_whisper": w_map[rid],
                        "hyp_fused": systems[sys_name][rid],
                    })
            wins = sorted([d for d in diffs if d["delta_err_en"] < 0 or (d["delta_err_en"] == 0 and d["delta_err"] < 0)],
                          key=lambda x: (x["delta_err_en"], x["delta_err"]))[:15]
            regs = sorted([d for d in diffs if d["delta_err_en"] > 0 or d["delta_err"] > 0],
                          key=lambda x: (-x["delta_err_en"], -x["delta_err"]))[:15]
            analysis[sys_name] = {"changed_utts": len(diffs), "top_wins": wins, "top_regressions": regs}

        report["datasets"][ds_name] = {
            "n_utts": len(rows),
            "systems": summary_map,
            "ops_stats": ops_stats,
            "paired_vs_vietnote": paired_vs_vietnote,
            "paired_vs_whisper": paired_vs_whisper,
            "error_analysis": analysis,
        }

        print(f"\n=== DEV SUMMARY: {ds_name} (n={len(rows)}) ===", flush=True)
        for sys_name, sm in summary_map.items():
            print(
                f"  {sys_name:22s} | WER={sm['wer']:.2f}% | CS-WER={sm.get('cs_wer')} | "
                f"CS-WER_sd={sm.get('cs_wer_sd')} | Recall={sm.get('term_recall')} | "
                f"Hall/100={sm.get('en_hallucination_per100')}",
                flush=True,
            )

    out_json = args.out / "dev_fusion_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DEV_EVAL_DONE] -> {out_json}", flush=True)


def fuse_only(args: argparse.Namespace) -> None:
    rows = read_jsonl(str(args.manifest))
    v_map = load_hyp_map(args.vietnote_hyps)
    w_map = load_hyp_map(args.whisper_hyps)
    missing_v = [r["id"] for r in rows if r["id"] not in v_map]
    missing_w = [r["id"] for r in rows if r["id"] not in w_map]
    if missing_v or missing_w:
        raise RuntimeError(f"Missing hyps for fuse-only: vietnote={len(missing_v)}, whisper={len(missing_w)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 1A: align_splice
    a_recs = []
    a_triggers = 0
    a_splices = 0
    a_guards = 0
    for r in rows:
        rid = r["id"]
        fused, meta = fuse_align_splice(v_map[rid], w_map[rid])
        a_recs.append({"id": rid, "hyp": fused})
        a_triggers += int(bool(meta["triggered"]))
        a_splices += int(meta["splices"] > 0)
        a_guards += int(bool(meta["guard_reason"]))
    write_jsonl(str(args.out_dir / "hybrid_align_splice.jsonl"), a_recs)

    stats = {
        "manifest": str(args.manifest),
        "n_utts": len(rows),
        "hybrid_align_splice": {
            "total": len(rows),
            "triggered": a_triggers,
            "spliced_utts": a_splices,
            "guard_skips": a_guards,
        },
    }

    if not args.skip_llm:
        api_key = load_openai_key()
        b_map, b_stats = run_llm_ger_dataset(
            rows,
            v_map,
            w_map,
            cache_path=args.out_dir / "llm_ger_cache.jsonl",
            api_key=api_key,
            model=args.llm_model,
        )
        write_jsonl(str(args.out_dir / "hybrid_llm_ger.jsonl"), [{"id": r["id"], "hyp": b_map[r["id"]]} for r in rows])
        stats["hybrid_llm_ger"] = b_stats

    (args.out_dir / "fusion_ops_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[FUSE_ONLY_DONE] -> {args.out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dev = sub.add_parser("eval-dev")
    p_dev.add_argument("--whisper-dev-dir", type=Path, default=REPO / "data/work/vietnote/hybrid_fusion/whisper_dev")
    p_dev.add_argument("--out", type=Path, default=REPO / "data/work/vietnote/hybrid_fusion/dev_eval")
    p_dev.add_argument("--llm-model", default="gpt-4o-mini")
    p_dev.add_argument("--skip-llm", action="store_true")

    p_fuse = sub.add_parser("fuse")
    p_fuse.add_argument("--manifest", type=Path, required=True)
    p_fuse.add_argument("--vietnote-hyps", type=Path, required=True)
    p_fuse.add_argument("--whisper-hyps", type=Path, required=True)
    p_fuse.add_argument("--out-dir", type=Path, required=True)
    p_fuse.add_argument("--llm-model", default="gpt-4o-mini")
    p_fuse.add_argument("--skip-llm", action="store_true")

    args = ap.parse_args()
    if args.cmd == "eval-dev":
        eval_dev(args)
    else:
        fuse_only(args)


if __name__ == "__main__":
    main()
