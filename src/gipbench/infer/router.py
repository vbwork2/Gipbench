"""Router R2 VietNote / Gipformer (đăng ký ở configs/research/pro/router.yaml, chọn 01/12/2026 trên nửa chọn).

Câu mà VietNote HOẶC Gipformer ra token en_like -> VietNote + hybrid v2 (Whisper); câu mà cả hai đều thuần Việt ->
Gipformer. Kiểm en_like sau basic_tokens, vì Gipformer ra chữ in hoa (en_like trên chữ hoa không bắt được gì).
"""
from gipbench.core.scoring import en_like
from gipbench.core.textnorm import basic_tokens


def has_en_like(hyp: str) -> bool:
    return any(en_like(t) for t in basic_tokens(hyp or ""))


def r2_use_gipformer(vn_hyp: str, gip_hyp: str) -> bool:
    """True khi câu đi nhánh Gipformer (cả hai hệ đều không có token en_like)."""
    return not has_en_like(vn_hyp) and not has_en_like(gip_hyp)
