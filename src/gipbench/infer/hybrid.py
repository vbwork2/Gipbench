"""Hybrid hai lượt VietNote + Whisper: ghép span tiếng Anh của Whisper vào bản chép tiếng Việt (TODO_pro mục 3.8).

`fuse_align_splice` là method 1A cũ (chỉ nhìn chữ, chép từ scripts/experiments/vietnote_hybrid_fusion.py để giữ đúng
hành vi). `fuse_conf_splice` thêm các cổng: xác suất từ của Whisper, logprob token của khung (VietNote hoặc
Gipformer), khớp thời gian, băng tần và các cờ ảo giác theo đoạn của Whisper. Mọi ngưỡng lấy từ cfg
(configs/research/pro/hybrid_conf_splice.yaml); không dùng nhãn tham chiếu hay catalog của bench.

Đầu vào một câu:
  v: {"hyp", "tokens", "timestamps", "ys_log_probs"}   (scripts/experiments/decode_vietnote_tokens.py)
  w: {"hyp", "words": [{w, start, end, p}], "segments": [{start, end, avg_logprob, no_speech_prob, compression_ratio}]}
"""
from pathlib import Path
import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from gipbench.core.align import align, char_edit_distance
from gipbench.core.paths import REPO
from gipbench.core.scoring import en_like
from gipbench.core.textnorm import basic_tokens
from gipbench.core.viet_syllable import parse_syllable, split_tone

DEFAULT_CFG_YAML = REPO / "configs/research/pro/hybrid_conf_splice.yaml"

BOILERPLATE_RE = re.compile(
    r"(?:hãy\s+subscribe|đăng\s+ký\s+kênh|cảm\s+ơn\s+các\s+bạn\s+đã\s+theo\s+dõi|ghiền\s+mì\s+gõ|la\s+la\s+school)",
    re.IGNORECASE,
)
NON_LATIN_RE = re.compile(r"[一-鿿぀-ヿ가-힯฀-๿Ѐ-ӿ]")
CONSONANT_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]")
DEFAULT_CFG = {"sim_min": 0.30, "tau_w": 0.30, "tau_ins": 0.50, "tau_ven": -0.10, "tau_vvi": None, "time_tol": 0.75,
               "bw_min_khz": 5.0, "tau_w_narrow": 0.80, "seg_no_speech_max": 0.60, "seg_logprob_min": -1.0,
               "seg_compression_max": 2.4, "written_form_guard": False, "vi_dict_guard": None,
               "vi_dict_path": "data/dl/lexicons/Viet74K.txt", "tau_w_en": None}
# Dạng viết Whisper hay ra mà nhãn (dạng đọc) không dùng: viết tắt hành chính, đơn vị đo, số La Mã (đã qua basic_tokens).
WRITTEN_FORMS = {
    "ubnd", "hđnd", "tp", "tphcm", "bch", "bchtw", "chxhcn", "lhq", "nsnd", "nsưt", "thpt", "thcs", "đh", "cđ", "gs",
    "pgs", "ts", "ths", "bs", "ks", "tnhh", "ctcp", "qđ", "nđ", "bhxh", "bhyt", "csgt", "cand", "qđnd", "vksnd", "tand",
    "đbscl", "kcn", "kcx", "bđs", "gtvt", "nxb", "vnđ", "tw", "ttxvn", "hcm", "hn",
    "kg", "km", "cm", "mm", "ml", "mg", "kw", "kwh", "mw", "ha", "hectare", "hectares", "m2", "m3", "km2", "kv",
    "ii", "iii", "iv", "vii", "viii", "ix", "xii", "xiii", "xiv", "xvi", "xvii", "xviii", "xix", "xx", "xxi",
}
_VI_DICT = None
_VI_DICT_PATH = None
_VI_VOWEL_CHARS = set("aăâeêioôơuưy")
_FORBIDDEN_VI_CHARS = set("fjwz")


def whisper_trigger(vn_hyp: Optional[str]) -> bool:
    """Luật kích hoạt Whisper khi triển khai (TODO_pro mục 3.8 / 10): câu nghi là câu mà khung VietNote ra ít nhất một
    token en_like (tách theo khoảng trắng; khung VietNote ra chữ thường). Chỉ câu nghi mới gọi Whisper và mới được ghép;
    câu không nghi giữ nguyên khung, kể cả khi có sẵn Whisper (C1 / C0 chạy Whisper trên mọi câu chỉ để tiết kiệm công)."""
    return any(en_like(t) for t in (vn_hyp or "").split())


def is_valid_vi_syllable(tok: str) -> bool:
    """Check whether ``tok`` conforms to basic Vietnamese syllable phonotactics."""
    if not tok:
        return False
    base, _ = split_tone(tok.lower())
    if not base or not base.isalpha() or any(ch in _FORBIDDEN_VI_CHARS for ch in base):
        return False
    parsed = parse_syllable(base)
    if parsed is None:
        return False
    _, nucleus, _ = parsed
    return bool(nucleus) and len(nucleus) <= 3 and all(ch in _VI_VOWEL_CHARS for ch in nucleus)


def whisper_trigger_v21(
    vn_hyp: Optional[str],
    *,
    vi_dict_path: Optional[str] = None,
    min_oov_run: int = 2,
) -> bool:
    """Opt-in Hybrid v2.1 trigger catching both ``en_like`` tokens and Vietnamese-transliterated foreign spans."""
    if whisper_trigger(vn_hyp):
        return True
    toks = basic_tokens(vn_hyp or "")
    if not toks:
        return False
    for tok in toks:
        if tok.isalpha() and not is_valid_vi_syllable(tok):
            return True

    resolved_path = vi_dict_path
    if resolved_path is None:
        cand = REPO / DEFAULT_CFG["vi_dict_path"]
        if cand.is_file():
            resolved_path = str(cand)
    if resolved_path is None:
        return False

    lex = vi_dict(resolved_path)
    run = 0
    for tok in toks:
        if tok.isalpha() and dict_key(tok) not in lex:
            run += 1
            if run >= min_oov_run:
                return True
        else:
            run = 0
    return False


def load_hybrid_cfg(yaml_path: Optional[Path] = None, *, preset: Optional[str] = None,
                    overrides: Optional[Dict] = None) -> Dict:
    """Đọc cấu hình hybrid v2 mặc định từ YAML, gộp thêm preset (vd deliverable) và ghi đè tuỳ chọn."""
    path = Path(yaml_path) if yaml_path else DEFAULT_CFG_YAML
    y = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = dict(DEFAULT_CFG)
    cfg.update(y.get("default") or {})
    if preset:
        for k, vals in ((y.get(preset) or {}).get("grid") or {}).items():
            cfg[k] = vals[0]
    if overrides:
        cfg.update(overrides)
    return cfg


def vi_dict(path: str):
    """Tập từ / cụm tiếng Việt (Viet74K) sau basic_tokens, nạp một lần (theo path)."""
    global _VI_DICT, _VI_DICT_PATH
    p = Path(path)
    if not p.is_absolute():
        p = REPO / p
    norm_p = str(p.resolve())
    if _VI_DICT is None or _VI_DICT_PATH != norm_p:
        _VI_DICT = set()
        with open(p, encoding="utf-8") as f:
            for line in f:
                t = dict_key(line.strip())
                if t:
                    _VI_DICT.add(t)
        _VI_DICT_PATH = norm_p
    return _VI_DICT


def dict_key(text: str) -> str:
    """Khoá tra từ điển: chuẩn chính tả v1 của scorer (vị trí dấu thanh, y/i) rồi basic_tokens."""
    from gipbench.core.normprofiles import canon_v1
    return " ".join(basic_tokens(canon_v1(text)))


def strip_accents(s: str) -> str:
    """Như bản gốc trong vietnote_hybrid_fusion.py: chữ thường, bỏ dấu, đ -> d."""
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d")


def has_degenerate_repeat(toks: Sequence[str], min_run: int = 4) -> bool:
    """Như bản gốc: có n-gram (n = 1..3) lặp liền nhau ≥ min_run lần ở bất kỳ vị trí nào."""
    for n in (1, 2, 3):
        if len(toks) < n * min_run:
            continue
        for i in range(len(toks) - n * min_run + 1):
            gram = tuple(toks[i: i + n])
            run = 1
            j = i + n
            while j + n <= len(toks) and tuple(toks[j: j + n]) == gram:
                run += 1
                j += n
            if run >= min_run:
                return True
    return False


def sanitize_whisper_hyp(hyp_w: str, hyp_v: str) -> Tuple[str, Optional[str]]:
    """Bỏ câu rác YouTube; trả lại hyp_v (kèm lý do) nếu Whisper lặp vô hạn hoặc chủ yếu là chữ ngoài Latin."""
    cleaned = BOILERPLATE_RE.sub(" ", hyp_w or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return hyp_v, "whisper_empty_after_boilerplate_strip"
    if has_degenerate_repeat(basic_tokens(cleaned)) and not has_degenerate_repeat(basic_tokens(hyp_v or "")):
        return hyp_v, "whisper_degenerate_repeat"
    if NON_LATIN_RE.search(cleaned) and not NON_LATIN_RE.search(hyp_v or ""):
        latin = [t for t in cleaned.split() if not NON_LATIN_RE.search(t)]
        if len(latin) < max(1, len(cleaned.split()) // 2):
            return hyp_v, "whisper_non_latin_script"
        cleaned = " ".join(latin)
    return cleaned, None


def skeleton_similarity(v_span: Sequence[str], w_span: Sequence[str]) -> float:
    a = strip_accents("".join(v_span))
    b = strip_accents("".join(w_span))
    if not a or not b:
        return 0.0
    norm_sim = 1.0 - char_edit_distance(a, b) / max(len(a), len(b))
    if norm_sim >= 0.30:
        return norm_sim
    ca = "".join(CONSONANT_RE.findall(a))
    cb = "".join(CONSONANT_RE.findall(b))
    if ca and cb:
        csim = 1.0 - char_edit_distance(ca, cb) / max(len(ca), len(cb))
        if csim >= 0.40 or (len(ca) >= 2 and len(cb) >= 2 and ca[0] == cb[0] and len(set(ca) & set(cb)) >= 2):
            return max(norm_sim, csim)
    return norm_sim


def _hunks(v_toks: List[str], w_toks: List[str]):
    """Các đoạn khác nhau liền nhau giữa hai chuỗi, căn theo khoá bỏ dấu. Trả list (kind, v_idx, w_idx)."""
    ops = align([strip_accents(t) for t in v_toks], [strip_accents(t) for t in w_toks])
    out, i = [], 0
    while i < len(ops):
        op, vi, wj = ops[i]
        if op == "C":
            out.append(("C", [vi], [wj]))
            i += 1
            continue
        vs, ws = [], []
        while i < len(ops) and ops[i][0] != "C":
            _, a, b = ops[i]
            if a is not None:
                vs.append(a)
            if b is not None:
                ws.append(b)
            i += 1
        out.append(("H", vs, ws))
    return out


def fuse_align_splice(hyp_v: str, hyp_w_raw: str, sim_min: float = 0.30) -> Tuple[str, Dict]:
    """Method 1A cũ: căn chữ + ghép span Anh bảo thủ (không cổng tin cậy)."""
    hyp_w, guard = sanitize_whisper_hyp(hyp_w_raw, hyp_v)
    if guard:
        return hyp_v, {"triggered": False, "guard_reason": guard, "splices": 0}
    v_toks, w_toks = basic_tokens(hyp_v), basic_tokens(hyp_w)
    if not ({t for t in w_toks if en_like(t)} - {t for t in v_toks if en_like(t)}):
        return hyp_v, {"triggered": False, "guard_reason": None, "splices": 0}
    out, splices = [], 0
    for kind, vs, ws in _hunks(v_toks, w_toks):
        v_span, w_span = [v_toks[k] for k in vs], [w_toks[k] for k in ws]
        if kind == "C":
            out.extend(v_span)
            continue
        replace = False
        if [t for t in w_span if en_like(t) and t not in v_span]:
            if not v_span:
                replace = 1 <= len(w_span) <= 2 and all(en_like(t) for t in w_span)
            elif len(w_span) <= max(4, 2 * len(v_span) + 1):
                replace = skeleton_similarity(v_span, w_span) >= sim_min
        out.extend(w_span if replace else v_span)
        splices += int(replace)
    return " ".join(out).strip() or hyp_v, {"triggered": True, "guard_reason": None, "splices": splices}


def vn_words(v: Dict) -> Optional[List[Dict]]:
    """Gộp token BPE (token mở đầu bằng khoảng trắng / '▁' là đầu từ) thành từ có thời gian và logprob.
    None nếu không dựng lại được đúng chuỗi từ của hyp (khi đó dùng chế độ chỉ-chữ)."""
    toks, ts, lps = v.get("tokens") or [], v.get("timestamps") or [], v.get("ys_log_probs") or []
    if not toks or len(toks) != len(ts) or (lps and len(lps) != len(toks)):
        return None
    words: List[Dict] = []
    for k, tok in enumerate(toks):
        lp = lps[k] if lps else 0.0
        piece = tok.replace("▁", " ")
        if piece.startswith(" ") or not words:
            words.append({"w": piece.strip(), "start": ts[k], "end": ts[k], "lps": [lp]})
        else:
            words[-1]["w"] += piece
            words[-1]["end"] = ts[k]
            words[-1]["lps"].append(lp)
    words = [w for w in words if w["w"]]
    for w in words:  # chuẩn hoá như basic_tokens (chữ thường, NFC); mỗi từ phải ra đúng một token
        bt = basic_tokens(w["w"])
        if len(bt) != 1:
            return None
        w["w"] = bt[0]
    if [w["w"] for w in words] != basic_tokens(v.get("hyp") or ""):
        return None
    for w in words:
        w["lp_min"] = min(w["lps"])
    return words


def wh_words(w: Dict, cfg: Dict) -> Tuple[Optional[List[Dict]], Optional[str]]:
    """Từ Whisper (đã chuẩn hoá như basic_tokens) kèm thời gian và xác suất; bỏ từ thuộc đoạn nghi ảo giác hoặc câu rác."""
    segs = w.get("segments") or []
    bad = [s for s in segs if (s.get("no_speech_prob", 0) > cfg["seg_no_speech_max"]
                               and s.get("avg_logprob", 0) < cfg["seg_logprob_min"])
           or s.get("compression_ratio", 0) > cfg["seg_compression_max"]]
    out: List[Dict] = []
    for x in w.get("words") or []:
        mid = (x["start"] + x["end"]) / 2
        if any(s["start"] - 0.01 <= mid <= s["end"] + 0.01 for s in bad):
            continue
        if NON_LATIN_RE.search(x["w"]):
            continue
        for t in basic_tokens(x["w"]):
            out.append({"w": t, "start": x["start"], "end": x["end"], "p": x["p"]})
    text = " ".join(t["w"] for t in out)
    m = BOILERPLATE_RE.search(text)
    if m:  # bỏ đúng các từ của cụm rác (theo vị trí ký tự)
        keep, pos = [], 0
        for t in out:
            s, e = pos, pos + len(t["w"])
            if not (s < m.end() and e > m.start()):
                keep.append(t)
            pos = e + 1
        out = keep
    if has_degenerate_repeat([t["w"] for t in out]):
        return None, "whisper_degenerate_repeat"
    return out, None


def _splice_veto_reason(vs: List[int], ws: List[int], vw: List[Dict], ww: List[Dict],
                        here: int, narrow: bool, cfg: Dict) -> Optional[str]:
    """Trả lý do chặn một đoạn ghép Whisper -> VietNote, hoặc None nếu đạt mọi cổng."""
    v_span = [vw[k]["w"] for k in vs]
    w_span = [ww[k]["w"] for k in ws]
    new_en = [k for k in ws if en_like(ww[k]["w"]) and ww[k]["w"] not in v_span]
    if not new_en:
        return "no_new_en"
    if not v_span:
        if not (1 <= len(w_span) <= 2 and all(en_like(t) for t in w_span)):
            return "insert_shape"
    elif len(w_span) > max(4, 2 * len(v_span) + 1):
        return "length_ratio"
    elif skeleton_similarity(v_span, w_span) < cfg["sim_min"]:
        return "skeleton"

    p_min = min(ww[k]["p"] for k in new_en)
    need_base = cfg["tau_ins"] if not v_span else cfg["tau_w"]
    need = max(need_base, cfg["tau_w_narrow"]) if narrow else need_base
    if p_min < need:
        return "narrowband" if p_min >= need_base else "low_wh_conf"

    # Anh thay Anh: VietNote đã chép cả đoạn thành token en_like, chỉ thay khi Whisper rất chắc (amendment 2).
    if cfg.get("tau_w_en") is not None and v_span and all(en_like(t) for t in v_span) and p_min < cfg["tau_w_en"]:
        return "en_en_low_conf"
    if cfg.get("written_form_guard") and any(t in WRITTEN_FORMS for t in w_span):
        return "written_form"
    if (cfg.get("vi_dict_guard") == "multi" and len(v_span) >= 2
            and not any(en_like(t) for t in v_span) and dict_key(" ".join(v_span)) in vi_dict(cfg["vi_dict_path"])):
        return "vi_dict"
    if cfg.get("tau_ven") is not None and v_span:
        en_v = [vw[k]["lp_min"] for k in vs if en_like(vw[k]["w"])]
        if en_v and min(en_v) >= cfg["tau_ven"]:
            return "vn_en_confident"
    if cfg.get("tau_vvi") is not None and v_span:
        if all(not en_like(vw[k]["w"]) for k in vs) and min(vw[k]["lp_min"] for k in vs) >= cfg["tau_vvi"]:
            return "vn_vi_confident"
    if cfg.get("time_tol") is not None:
        ws_t = (min(ww[k]["start"] for k in ws), max(ww[k]["end"] for k in ws))
        if v_span:
            vs_t = (min(vw[k]["start"] for k in vs), max(vw[k]["end"] for k in vs))
        else:  # chèn: khe giữa từ VietNote ngay trước và ngay sau đoạn
            left = vw[here - 1]["end"] if here > 0 else 0.0
            right = vw[here]["start"] if here < len(vw) else ws_t[1] + cfg["time_tol"]
            vs_t = (left, right)
        gap = max(vs_t[0] - ws_t[1], ws_t[0] - vs_t[1], 0.0)
        if gap > cfg["time_tol"]:
            return "time_mismatch"
    return None


def fuse_conf_splice(v: Dict, w: Dict, cfg: Optional[Dict] = None, bandwidth_khz: Optional[float] = None
                     ) -> Tuple[str, Dict]:
    """Method 2 (hybrid v2): align_splice cộng các cổng tin cậy / thời gian / băng tần. Trả (text, log)."""
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    hyp_v = v.get("hyp") or ""
    log = {"triggered": False, "guard_reason": None, "splices": 0, "vetoes": {}, "mode": "conf"}
    vw = vn_words(v)
    if vw is None:  # không có token info: quay về method 1A
        text, l1 = fuse_align_splice(hyp_v, w.get("hyp") or "", cfg["sim_min"])
        return text, dict(l1, mode="text_only_fallback", vetoes={})
    ww, guard = wh_words(w, cfg)
    if guard or ww is None:
        log["guard_reason"] = guard
        return hyp_v, log
    v_toks, w_toks = [x["w"] for x in vw], [x["w"] for x in ww]
    if not ({t for t in w_toks if en_like(t)} - {t for t in v_toks if en_like(t)}):
        return hyp_v, log
    log["triggered"] = True
    narrow = bandwidth_khz is not None and bandwidth_khz < cfg["bw_min_khz"]
    out: List[str] = []
    v_cursor = 0  # chỉ số từ VietNote kế tiếp chưa xử lý
    for kind, vs, ws in _hunks(v_toks, w_toks):
        v_span, w_span = [v_toks[k] for k in vs], [w_toks[k] for k in ws]
        here = v_cursor
        if vs:
            v_cursor = max(vs) + 1
        if kind == "C":
            out.extend(v_span)
            continue
        reason = _splice_veto_reason(vs, ws, vw, ww, here, narrow, cfg)
        if reason is None:
            out.extend(w_span)
            log["splices"] += 1
        else:
            out.extend(v_span)
            if reason != "no_new_en":
                log["vetoes"][reason] = log["vetoes"].get(reason, 0) + 1
    return " ".join(out).strip() or hyp_v, log
