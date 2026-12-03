"""Đọc manifest JSONL của bench (1 utterance / dòng). Đặc tả: xem SCHEMA.md."""
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REQUIRED = ["id", "split", "audio", "duration", "text_tagged", "speaker", "source"]
META = ["region", "gender", "channel", "domain"]
BENCH_SPLITS = ["B1", "B2", "B3", "B4", "B5"]
CS_SPLITS = ["B1", "B2", "B3", "B4"]
TARGET_HOURS = {"B1": 3.0, "B2": 2.0, "B3": 1.5, "B4": 2.5, "B5": 2.0}


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    base = Path(path).resolve().parent
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{ln}: JSON lỗi: {e}")
            r["_line"] = ln
            if "audio" in r:
                p = Path(r["audio"])
                r["_audio_path"] = str(p if p.is_absolute() else base / p)
            rows.append(r)
    return rows


def write_jsonl(path: str, rows: Iterable[Dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")


def canonical_row(r: Dict) -> Dict:
    """Dòng manifest bỏ trường "_" (thêm lúc đọc) và `audio` (đường dẫn phụ thuộc máy)."""
    return {k: v for k, v in r.items() if not k.startswith("_") and k != "audio"}


def manifest_sha256(rows: List[Dict]) -> str:
    """sha256 của các dòng đã chuẩn hoá (canonical_row, JSON sort_keys), xếp theo id. Không phụ thuộc máy / thứ tự dòng."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: str(x["id"])):
        h.update(json.dumps(canonical_row(r), sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def span_meta(r: Dict, i: int) -> Dict:
    m = r.get("en_meta") or []
    return m[i] if i < len(m) and isinstance(m[i], dict) else {}


def filter_splits(rows: List[Dict], splits: Optional[List[str]]) -> List[Dict]:
    if not splits:
        return rows
    s = set(splits)
    return [r for r in rows if r.get("split") in s]


def duration_band(duration) -> str:
    """Phân dải thời lượng câu (giây): <10s, 10-20s, >20s."""
    d = float(duration or 0)
    return "<10s" if d < 10 else ("10-20s" if d < 20 else ">20s")


def rebase_row(row: Dict, out_dir, *, drop_prefixes: Tuple[str, ...] = ("_",)) -> Dict:
    """Bỏ trường nội bộ theo tiền tố và tính lại `audio` tương đối theo `out_dir`."""
    out = {k: v for k, v in row.items() if not any(k.startswith(p) for p in drop_prefixes)}
    src = row.get("_audio_path")
    if src:
        out["audio"] = os.path.relpath(os.path.abspath(src), os.path.abspath(out_dir)).replace(os.sep, "/")
    return out
