"""Build DataHive Top-20 & TTS-24 blind review kits and ingest completed human annotations cleanly."""

import argparse
import csv
import html
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

from gipbench.core import release as R
from gipbench.core.decontam import find_terms_in_texts, read_lines
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import read_jsonl, write_jsonl
from gipbench.core.paths import REPO
from gipbench.core.tagging import auto_tag
from gipbench.core.textnorm import Catalog
from gipbench.dataset.release.clean_pool import verify

CORPUS_DIR = REPO / "data/work/vietnote/corpus"
REVIEW_DIR = CORPUS_DIR / "review"
POOLS_DIR = CORPUS_DIR / "pools"
RESERVED_PATH = REPO / "configs/dataset/reserved_terms_v1.txt"

DH_SRC_CSV = REVIEW_DIR / "datahive_en_selective_review.csv"
DH_TOP20_CSV = REVIEW_DIR / "datahive_top20_cs_review.csv"
DH_TOP20_HTML = REVIEW_DIR / "datahive_top20_review.html"

TTS_MANIFEST = POOLS_DIR / "strategy_custom_tts_pilot/manifest.jsonl"
TTS_BLIND_DIR = REVIEW_DIR / "tts_24_blind_listening"
TTS_BLIND_CSV = TTS_BLIND_DIR / "tts_24_blind_review.csv"
TTS_KEY_CSV = TTS_BLIND_DIR / "tts_24_blind_key.csv"
TTS_HTML = TTS_BLIND_DIR / "tts_24_blind_player.html"

VI_K_SLANG_RE = re.compile(
    r"^(?:[0-9]+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|trăm|nghìn|ngàn|triệu|tỷ|mươi|lăm|tư|mốt|\s)+k$",
    re.IGNORECASE,
)


def _select_top20_datahive() -> List[Dict]:
    with DH_SRC_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    cands = []
    for r in rows:
        if r["reason"] != "en_span_uncertain_or_disagreed":
            continue
        spans = [s.strip() for s in r["fw_spans"].split("|") if s.strip()]
        real_spans = [s for s in spans if not VI_K_SLANG_RE.fullmatch(s)]
        if not real_spans:
            continue
        ap = (POOLS_DIR / "datahive_raw_train" / "audio" / Path(r["audio"]).name).resolve()
        if not ap.is_file():
            # Fallback relative to REVIEW_DIR/CORPUS_DIR
            ap2 = (CORPUS_DIR / r["audio"]).resolve()
            ap = ap2 if ap2.is_file() else (POOLS_DIR / r["audio"]).resolve()
        if not ap.is_file():
            raise FileNotFoundError(f"Missing DataHive audio for {r['id']}: {r['audio']}")
        cands.append((float(r["teacher_pair_wer"]), -float(r["duration"]), r, real_spans, ap))
    cands.sort(key=lambda x: (x[0], x[1]))
    top = []
    for rank, (_wer, _negdur, r, real_spans, ap) in enumerate(cands[:20], 1):
        rel_html = os.path.relpath(ap, REVIEW_DIR).replace(os.sep, "/")
        top.append({
            "priority_rank": rank,
            "id": r["id"],
            "audio": rel_html,
            "duration": float(r["duration"]),
            "qwen3_hyp": r["qwen3_hyp"],
            "fw_large_v3_hyp": r["fw_large_v3_hyp"],
            "qwen3_spans": r["qwen3_spans"],
            "fw_spans": "|".join(real_spans),
            "teacher_pair_wer": float(r["teacher_pair_wer"]),
            "suggested_text_tagged": "",
            "decision": "",
            "corrected_text_tagged": "",
        })
    return top


def _build_top20_html(rows: List[Dict]) -> str:
    data_json = json.dumps(rows, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>DataHive Top-20 Real-CS Review (CC-BY-4.0)</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:20px auto;padding:0 16px;background:#f7f8fa;color:#111}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px;margin:12px 0}}
.meta{{font-size:13px;color:#555;margin-bottom:6px}}
.hyp{{background:#f3f5f8;padding:8px;border-radius:6px;margin:4px 0;font-size:14px}}
textarea{{width:100%;min-height:54px;font-family:inherit;font-size:14px;padding:6px;box-sizing:border-box}}
button{{padding:6px 12px;margin-right:6px;cursor:pointer;border-radius:5px;border:1px solid #888;background:#fff}}
button.sel-accept{{background:#d4edda;border-color:#28a745;font-weight:600}}
button.sel-edit{{background:#fff3cd;border-color:#ffc107;font-weight:600}}
button.sel-reject{{background:#f8d7da;border-color:#dc3545;font-weight:600}}
.bar{{position:sticky;top:0;background:#111;color:#fff;padding:10px 14px;border-radius:8px;display:flex;justify-content:space-between;align-items:center;z-index:10}}
</style>
</head>
<body>
<div class="bar">
  <div><b>DataHive Top-20 CS Review (CC-BY-4.0)</b> · <span id="stat">0/20 đã chọn</span></div>
  <button onclick="exportCSV()" style="background:#28a745;color:#fff;border:none;font-weight:600">Tải về datahive_top20_cs_review.csv</button>
</div>
<p>Ghi chú: Không dùng đồng thuận teacher làm ground truth. Nghe audio, kiểm tra từ tiếng Anh trong thẻ <code>&lt;en&gt;...&lt;/en&gt;</code> (ví dụ <code>chuyển qua &lt;en&gt;tab&lt;/en&gt; mới</code>). Chọn <b>Accept (dùng FW)</b>, <b>Edit</b>, hoặc <b>Reject</b>.</p>
<div id="list"></div>
<script>
const ROWS = {data_json};
const state = ROWS.map(r => ({{...r}}));
function render() {{
  const root = document.getElementById('list');
  root.innerHTML = '';
  let done = 0;
  state.forEach((r, i) => {{
    if (r.decision) done++;
    const div = document.createElement('div');
    div.className = 'card';
    div.innerHTML = `
      <div class="meta"><b>#${{r.priority_rank}}</b> · <code>${{r.id}}</code> · ${{r.duration}}s · pair_wer=${{r.teacher_pair_wer}} · FW spans: <b>${{r.fw_spans}}</b></div>
      <audio controls preload="none" src="${{r.audio}}" style="width:100%;margin:6px 0"></audio>
      <div class="hyp"><b>Qwen3:</b> ${{r.qwen3_hyp}}</div>
      <div class="hyp"><b>Whisper large-v3:</b> ${{r.fw_large_v3_hyp}}</div>
      <div style="margin:8px 0">
        <button class="${{r.decision==='accept'?'sel-accept':''}}" onclick="pick(${{i}},'accept')">Accept FW</button>
        <button class="${{r.decision==='edit'?'sel-edit':''}}" onclick="pick(${{i}},'edit')">Edit thủ công</button>
        <button class="${{r.decision==='reject'?'sel-reject':''}}" onclick="pick(${{i}},'reject')">Reject / Không CS</button>
      </div>
      <textarea placeholder="Nhập bản sửa kèm thẻ <en>...</en> nếu chọn Edit (hoặc Accept FW sẽ tự điền)..." oninput="state[${{i}}].corrected_text_tagged=this.value">${{r.corrected_text_tagged||''}}</textarea>
    `;
    root.appendChild(div);
  }});
  document.getElementById('stat').textContent = `${{done}}/${{state.length}} đã chọn`;
}}
function pick(i, d) {{
  state[i].decision = d;
  if (d === 'accept' && !state[i].corrected_text_tagged) {{
    state[i].corrected_text_tagged = state[i].fw_large_v3_hyp;
  }}
  render();
}}
function csvEsc(v) {{
  const s = String(v ?? '');
  return (s.includes(',') || s.includes('"') || s.includes('\\n')) ? '"' + s.replace(/"/g, '""') + '"' : s;
}}
function exportCSV() {{
  const cols = ['priority_rank','id','audio','duration','qwen3_hyp','fw_large_v3_hyp','qwen3_spans','fw_spans','teacher_pair_wer','decision','corrected_text_tagged'];
  const lines = [cols.join(',')];
  state.forEach(r => lines.push(cols.map(c => csvEsc(r[c])).join(',')));
  const blob = new Blob(['\\ufeff' + lines.join('\\n')], {{type:'text/csv;charset=utf-8;'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'datahive_top20_cs_review.csv';
  a.click();
}}
render();
</script>
</body>
</html>"""


def _build_tts_blind_kit() -> Dict:
    TTS_BLIND_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(str(TTS_MANIFEST))
    items = []
    for r in rows:
        ap = (POOLS_DIR / "strategy_custom_tts_pilot" / r["audio"]).resolve()
        if not ap.is_file():
            raise FileNotFoundError(f"Missing TTS audio: {ap}")
        rel = os.path.relpath(ap, TTS_BLIND_DIR).replace(os.sep, "/")
        items.append({"orig": r, "audio_rel": rel})

    rng = random.Random(2026)
    rng.shuffle(items)

    blind_rows, key_rows = [], []
    for idx, it in enumerate(items, 1):
        bid = f"tts_blind_{idx:02d}"
        r = it["orig"]
        blind_rows.append({
            "blind_id": bid,
            "audio_rel": it["audio_rel"],
            "duration": r["duration"],
            "text_tagged": r["text_tagged"],
            "en_pronunciation_ok": "",
            "naturalness_1_to_5": "",
            "decision": "",
            "notes": "",
        })
        key_rows.append({
            "blind_id": bid,
            "engine": r["dataset"],
            "speaker": r["speaker"],
            "weights_license": r.get("weights_license", ""),
            "orig_id": r["id"],
            "audio_rel": it["audio_rel"],
        })

    with TTS_BLIND_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["blind_id", "audio_rel", "duration", "text_tagged", "en_pronunciation_ok", "naturalness_1_to_5", "decision", "notes"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(blind_rows)

    with TTS_KEY_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["blind_id", "engine", "speaker", "weights_license", "orig_id", "audio_rel"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(key_rows)

    data_json = json.dumps(blind_rows, ensure_ascii=False)
    html_txt = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>TTS 24-Sample Blind Listening Evaluation</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1000px;margin:20px auto;padding:0 16px;background:#f7f8fa}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px;margin:12px 0}}
.bar{{position:sticky;top:0;background:#1b2838;color:#fff;padding:10px 14px;border-radius:8px;display:flex;justify-content:space-between;align-items:center;z-index:10}}
label{{margin-right:14px}}
button{{padding:6px 12px;cursor:pointer;border-radius:5px;border:none;background:#0d6efd;color:#fff;font-weight:600}}
</style>
</head>
<body>
<div class="bar">
  <div><b>Nghe mù 24 mẫu TTS CS (Ẩn danh Engine)</b> · <span id="stat">0/24 đã chấm</span></div>
  <button onclick="exportCSV()">Tải về tts_24_blind_review.csv</button>
</div>
<p>Chấm độc lập 24 mẫu đã xáo trộn ngẫu nhiên: phát âm từ <code>&lt;en&gt;...&lt;/en&gt;</code> đúng/tự nhiên hay không, độ tự nhiên (1–5), và quyết định <code>pass</code> / <code>fail</code>.</p>
<div id="list"></div>
<script>
const ROWS = {data_json}.map(r => ({{...r}}));
function render() {{
  const root = document.getElementById('list');
  root.innerHTML = '';
  let done = 0;
  ROWS.forEach((r, i) => {{
    if (r.decision && r.en_pronunciation_ok && r.naturalness_1_to_5) done++;
    const div = document.createElement('div');
    div.className = 'card';
    div.innerHTML = `
      <div><b>${{r.blind_id}}</b> (${{r.duration}}s) — <code>${{r.text_tagged.replace(/</g,'&lt;')}}</code></div>
      <audio controls preload="none" src="${{r.audio_rel}}" style="width:100%;margin:8px 0"></audio>
      <div>
        <label>EN phát âm chuẩn?
          <select onchange="ROWS[${{i}}].en_pronunciation_ok=this.value;upd()">
            <option value="">--</option><option value="yes">Yes</option><option value="no">No</option>
          </select>
        </label>
        <label>Tự nhiên (1-5):
          <select onchange="ROWS[${{i}}].naturalness_1_to_5=this.value;upd()">
            <option value="">--</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option>
          </select>
        </label>
        <label>Quyết định:
          <select onchange="ROWS[${{i}}].decision=this.value;upd()">
            <option value="">--</option><option value="pass">pass</option><option value="fail">fail</option>
          </select>
        </label>
        <input placeholder="Ghi chú..." style="width:220px" oninput="ROWS[${{i}}].notes=this.value"/>
      </div>`;
    root.appendChild(div);
  }});
  upd();
}}
function upd() {{
  const done = ROWS.filter(r => r.decision && r.en_pronunciation_ok && r.naturalness_1_to_5).length;
  document.getElementById('stat').textContent = `${{done}}/${{ROWS.length}} đã chấm`;
}}
function csvEsc(v) {{
  const s = String(v ?? '');
  return (s.includes(',') || s.includes('"') || s.includes('\\n')) ? '"' + s.replace(/"/g, '""') + '"' : s;
}}
function exportCSV() {{
  const cols = ['blind_id','audio_rel','duration','text_tagged','en_pronunciation_ok','naturalness_1_to_5','decision','notes'];
  const lines = [cols.join(',')];
  ROWS.forEach(r => lines.push(cols.map(c => csvEsc(r[c])).join(',')));
  const blob = new Blob(['\\ufeff' + lines.join('\\n')], {{type:'text/csv;charset=utf-8;'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'tts_24_blind_review.csv';
  a.click();
}}
render();
</script>
</body>
</html>"""
    TTS_HTML.write_text(html_txt, encoding="utf-8")
    return {"total": len(blind_rows), "hours": round(sum(float(x["duration"]) for x in blind_rows) / 3600.0, 4)}


def cmd_build_kits() -> None:
    top20 = _select_top20_datahive()
    with DH_TOP20_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        cols = [
            "priority_rank", "id", "audio", "duration", "qwen3_hyp", "fw_large_v3_hyp",
            "qwen3_spans", "fw_spans", "teacher_pair_wer", "decision", "corrected_text_tagged",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in top20:
            w.writerow({k: r[k] for k in cols})
    DH_TOP20_HTML.write_text(_build_top20_html(top20), encoding="utf-8")
    tts_info = _build_tts_blind_kit()
    print(f"[BUILD] DataHive top-20: {len(top20)} rows ({round(sum(r['duration'] for r in top20)/3600.0, 4)}h) -> {DH_TOP20_CSV}")
    print(f"[BUILD] TTS 24 blind kit: {tts_info} -> {TTS_BLIND_CSV}")


def cmd_ingest_datahive(dry_run: bool = False) -> None:
    if not DH_TOP20_CSV.is_file():
        raise FileNotFoundError(DH_TOP20_CSV)
    with DH_TOP20_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rev_rows = list(csv.DictReader(f))
    accepted = [r for r in rev_rows if (r.get("decision") or "").strip().lower() in {"accept", "edit"}]
    print(f"[INGEST_DATAHIVE] reviewed={len(accepted)}/{len(rev_rows)} dry_run={dry_run}")
    if not accepted:
        print("[INGEST_DATAHIVE] 0 completed human annotations yet; core_real_cs_datahive_verified unchanged.")
        return

    reserved = set(read_lines(str(RESERVED_PATH)))
    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    dh_pool = POOLS_DIR / "core_real_cs_datahive_verified"
    existing = read_jsonl(str(dh_pool / "manifest.jsonl"))
    seen_ids = {r["id"] for r in existing}
    raw_by_id = {r["id"]: r for r in read_jsonl(str(POOLS_DIR / "datahive_raw_train/segments.jsonl"))}

    new_rows = []
    for r in accepted:
        rid = r["id"]
        if rid in seen_ids:
            continue
        raw = raw_by_id.get(rid)
        if not raw:
            raise KeyError(f"Missing raw DataHive row for {rid}")
        txt = (r.get("corrected_text_tagged") or "").strip()
        if not txt or "<en>" not in txt:
            raise ValueError(f"Accepted row {rid} missing corrected_text_tagged with <en> spans")
        tagged = txt if "<en>" in txt else auto_tag(txt, cat)["text_tagged"]
        hits = find_terms_in_texts(reserved, [tagged])
        if hits:
            raise ValueError(f"Reserved terms found in {rid}: {hits}")
        item = dict(raw)
        item.update({
            "text_tagged": tagged,
            "text": re.sub(r"</?en>", "", tagged),
            "language_category": "mixed",
            "utterance_type": "intra_sentence_cs",
            "label_source": "human_reviewed:datahive_selective",
            "human_reviewed": True,
            "local_train_ok": True,
            "kaggle_cloud_ok": True,
            "audio": os.path.relpath((POOLS_DIR / "datahive_raw_train" / "audio" / Path(raw["audio"]).name), dh_pool).replace(os.sep, "/"),
        })
        new_rows.append(item)

    print(f"[INGEST_DATAHIVE] valid_new={len(new_rows)} hours={round(sum(float(x['duration']) for x in new_rows)/3600.0, 4)}")
    if not dry_run and new_rows:
        write_jsonl(dh_pool / "manifest.jsonl", existing + new_rows)
        print("[INGEST_DATAHIVE] updated", dh_pool / "manifest.jsonl")


def cmd_eval_tts_blind(dry_run: bool = False) -> None:
    with TTS_BLIND_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rev = list(csv.DictReader(f))
    with TTS_KEY_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        keys = {r["blind_id"]: r for r in csv.DictReader(f)}

    scored = [r for r in rev if (r.get("decision") or "").strip().lower() in {"pass", "fail"}]
    print(f"[EVAL_TTS_BLIND] scored={len(scored)}/{len(rev)} dry_run={dry_run}")
    if len(scored) < len(rev):
        print("[EVAL_TTS_BLIND] Blind listening incomplete (<24/24); targeted TTS scaling remains LOCKED (0.000h usable).")
        return

    by_eng: Dict[str, List[Dict]] = {}
    for r in scored:
        k = keys[r["blind_id"]]
        by_eng.setdefault(k["engine"], []).append({**r, **k})

    summary = {}
    for eng, items in by_eng.items():
        n = len(items)
        en_ok = sum(1 for x in items if x["en_pronunciation_ok"].strip().lower() == "yes") / n
        nat_mean = sum(float(x["naturalness_1_to_5"]) for x in items) / n
        pass_rate = sum(1 for x in items if x["decision"].strip().lower() == "pass") / n
        passed = en_ok >= 0.70 and nat_mean >= 3.5 and pass_rate >= 0.70
        summary[eng] = {
            "n": n,
            "weights_license": items[0]["weights_license"],
            "en_ok_rate": round(en_ok, 3),
            "naturalness_mean": round(nat_mean, 2),
            "pass_rate": round(pass_rate, 3),
            "unlocked": passed,
        }
    print("[EVAL_TTS_BLIND]", json.dumps(summary, ensure_ascii=False))


def cmd_ingest_pilot(dry_run: bool = False) -> None:
    raw_root = CORPUS_DIR / "collection_pilot/raw_recordings"
    consent_files = list(raw_root.rglob("consent.json")) if raw_root.is_dir() else []
    audio_files = [p for p in raw_root.rglob("*") if p.suffix.lower() in {".wav", ".flac"}] if raw_root.is_dir() else []
    print(f"[INGEST_PILOT] consent_files={len(consent_files)} audio_files={len(audio_files)} dry_run={dry_run}")
    if not audio_files:
        print("[INGEST_PILOT] No consented recordings found yet under", raw_root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-kits", "ingest-datahive", "eval-tts-blind", "ingest-pilot"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.cmd == "build-kits":
        cmd_build_kits()
    elif args.cmd == "ingest-datahive":
        cmd_ingest_datahive(dry_run=args.dry_run)
    elif args.cmd == "eval-tts-blind":
        cmd_eval_tts_blind(dry_run=args.dry_run)
    elif args.cmd == "ingest-pilot":
        cmd_ingest_pilot(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
