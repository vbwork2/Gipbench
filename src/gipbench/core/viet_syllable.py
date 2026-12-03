"""Phân tích âm tiết tiếng Việt cho phân loại lỗi: tách thanh, tách âm đầu / nguyên âm / âm cuối, phân loại một cặp
lỗi thay thế (ref -> hyp). Không thuộc bộ scorer khoá (bench.evaluate.SCORER_FILES); chỉ dùng cho chẩn đoán.

Quy ước: thanh lấy từ dấu kết hợp NFD (huyền U+0300, sắc U+0301, ngã U+0303, hỏi U+0309, nặng U+0323). Dấu mũ, trăng
và móc (U+0302, U+0306, U+031B) thuộc nguyên âm, nên `a`, `ă`, `â` là ba nguyên âm khác nhau.
"""

import unicodedata
from typing import Optional, Tuple

from gipbench.core.scoring import en_like

TONE_MARKS = {"̀": "huyen", "́": "sac", "̃": "nga", "̉": "hoi", "̣": "nang"}
TONES = ("ngang", "huyen", "sac", "hoi", "nga", "nang")
ONSETS = sorted(["ngh", "ng", "nh", "ch", "tr", "th", "ph", "kh", "gh", "gi", "qu", "b", "c", "d", "đ", "g", "h",
                 "k", "l", "m", "n", "p", "r", "s", "t", "v", "x"], key=len, reverse=True)
FINALS = sorted(["ng", "nh", "ch", "c", "m", "n", "p", "t", "i", "y", "o", "u"], key=len, reverse=True)
FINAL_MERGE = {frozenset(p) for p in (("n", "ng"), ("t", "c"), ("n", "nh"), ("t", "ch"), ("ng", "nh"), ("c", "ch"))}
# Cặp biến thể nói/viết theo vùng mà người nghe coi là cùng một từ (không phải lỗi âm học). Hai chiều.
VARIANTS = {frozenset(p) for p in (
    ("tui", "tôi"), ("ngàn", "nghìn"), ("lăm", "năm"), ("nhăm", "năm"), ("hổng", "không"), ("hông", "không"),
    ("dzậy", "vậy"), ("dầy", "vậy"), ("nhứt", "nhất"), ("thiệt", "thật"), ("nhơn", "nhân"), ("vô", "vào"),
    ("rứa", "vậy"), ("răng", "sao"), ("mô", "đâu"), ("chi", "gì"), ("ni", "này"), ("nớ", "đó"), ("tê", "kia"),
    ("chừ", "giờ"), ("mần", "làm"), ("ổng", "ông"), ("bả", "bà"), ("ảnh", "anh"), ("chỉ", "chị"),
)}
SUB_CLASSES = ("lexical_variant", "label_no_diacritic", "non_vi", "identical", "tone_only", "onset_only",
               "final_merge", "nucleus_or_nucleus_tone", "other")


def split_tone(tok: str) -> Tuple[str, str]:
    """(âm tiết bỏ thanh, tên thanh). Giữ dấu mũ / trăng / móc."""
    tone = "ngang"
    kept = []
    for ch in unicodedata.normalize("NFD", tok):
        if ch in TONE_MARKS:
            tone = TONE_MARKS[ch]
        else:
            kept.append(ch)
    return unicodedata.normalize("NFC", "".join(kept)), tone


def strip_all_marks(tok: str) -> str:
    """Bỏ mọi dấu (cả thanh lẫn mũ / trăng / móc), đ -> d."""
    nfd = unicodedata.normalize("NFD", tok.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def is_ascii_alpha(tok: str) -> bool:
    return tok.isascii() and tok.isalpha()


def parse_syllable(base: str) -> Optional[Tuple[str, str, str]]:
    """Tách thô (âm đầu, nguyên âm, âm cuối) của âm tiết đã bỏ thanh. None nếu không phải chuỗi chữ cái."""
    if not base or not base.isalpha():
        return None
    onset = ""
    for o in ONSETS:
        if base.startswith(o) and len(base) > len(o):
            onset = o
            break
    rest = base[len(onset):]
    final = ""
    for f in FINALS:
        if rest.endswith(f) and len(rest) > len(f):
            final = f
            break
    nucleus = rest[: len(rest) - len(final)] if final else rest
    return onset, nucleus, final


def classify_sub(ref: str, hyp: str) -> str:
    """Lớp của một lỗi thay thế ref -> hyp (xem SUB_CLASSES)."""
    if frozenset((ref, hyp)) in VARIANTS:
        return "lexical_variant"
    if is_ascii_alpha(ref) and not hyp.isascii() and strip_all_marks(hyp) == ref:
        return "label_no_diacritic"  # nhãn gõ thiếu dấu; cận trên vì vài từ không dấu là từ thật
    if en_like(ref) or en_like(hyp) or not ref.isalpha() or not hyp.isalpha():
        return "non_vi"
    rb, rt = split_tone(ref)
    hb, ht = split_tone(hyp)
    if rb == hb:
        return "tone_only" if rt != ht else "identical"
    pr, ph = parse_syllable(rb), parse_syllable(hb)
    if not pr or not ph:
        return "other"
    (ro, rn, rf), (ho, hn, hf) = pr, ph
    if rt == ht and rn == hn and rf == hf and ro != ho:
        return "onset_only"
    if rt == ht and ro == ho and rn == hn and frozenset((rf, hf)) in FINAL_MERGE:
        return "final_merge"
    if ro == ho and rf == hf and rn != hn:
        return "nucleus_or_nucleus_tone"
    return "other"


def tone_pair(ref: str, hyp: str) -> Optional[Tuple[str, str]]:
    """(thanh ref, thanh hyp) nếu hai âm tiết chỉ khác thanh, không thì None."""
    rb, rt = split_tone(ref)
    hb, ht = split_tone(hyp)
    return (rt, ht) if rb == hb and rt != ht else None
