"""Build VE04 data-centric mixtures (ve04a_clean_cs_rare & ve04b_clean_cs_l2arctic) using mix_cuts.py + leak gates."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import sentencepiece as spm

from gipbench.core import release as R
from gipbench.core.decontam import find_terms_in_texts, read_lines
from gipbench.core.manifest import manifest_sha256, read_jsonl, write_jsonl
from gipbench.core.paths import REPO
from gipbench.core.textnorm import plain_text
from gipbench.dataset.release.clean_pool import verify

CORPUS_DIR = REPO / "data/work/vietnote/corpus"
POOLS_DIR = CORPUS_DIR / "pools"
EVAL_DIR = CORPUS_DIR / "eval"
MIXTURES_DIR = CORPUS_DIR / "mixtures"
RESERVED_PATH = REPO / "configs/dataset/reserved_terms_v1.txt"
BPE_MODEL = REPO / "models/vietnote78/bpe.model"
WSL_FT_PYTHON = "/home/goose/.venvs/gipbench-ft/bin/python"


def to_wsl(p: Path | str) -> str:
    r = Path(p).resolve()
    drv = r.drive.rstrip(":").lower()
    return f"/mnt/{drv}/{r.relative_to(r.anchor).as_posix()}"


def _load_pool_rows(pool_name: str, mix_category: str) -> List[Dict]:
    p_dir = POOLS_DIR / pool_name
    rows = read_jsonl(str(p_dir / "manifest.jsonl"))
    for r in rows:
        ap = Path(r["_audio_path"]).resolve()
        if not ap.is_file():
            raise FileNotFoundError(f"Missing audio in {pool_name}: {ap}")
        r["mix_source"] = pool_name
        r["mix_category"] = mix_category
    return rows


def _tag_rare_confusable(rows: List[Dict], sp: spm.SentencePieceProcessor, confusable_shas: set[str], rare_shas: set[str]) -> List[Dict]:
    """Identify high-value CS utterances (BPE>=3, rare/confusable spans, or non-medical tech/biz/edu/fin)."""
    high, std = [], []
    for r in rows:
        sha = r["audio_sha256"]
        txt = r.get("text_tagged") or ""
        spans = re.findall(r"<en>([^<>]+)</en>", txt)
        max_bpe = max((len(sp.encode(s.lower(), out_type=str)) for s in spans), default=0)
        dom = str(r.get("domain") or "").lower()
        is_target_dom = dom in {"tech", "business", "finance", "edu", "entertainment", "business_finance"}
        if sha in confusable_shas or sha in rare_shas or max_bpe >= 3 or is_target_dom:
            high.append(r)
        else:
            std.append(r)
    return high, std


def _verify_no_leaks(rows: List[Dict]) -> None:
    reserved = set(read_lines(str(RESERVED_PATH)))
    res_hits = find_terms_in_texts(reserved, [r.get("text_tagged") or r.get("text") or "" for r in rows])
    if res_hits:
        raise AssertionError(f"Reserved terms hit: {res_hits}")
    refs = [
        (bn, read_jsonl(str(R.resolve(bn).manifest)))
        for bn in (
            "bench/general-v1.0", "bench/code-switch-v1.0", "bench/code-switch-v1.1",
            "bench/cs-ggroup-v1.0", "bench/external-v1.0", "bench/external-v1.1",
            "dev/dev_v2_vi@1", "dev/dev_interim_cs@1",
        )
    ]
    refs.append(("dev_diag_cs_source_disjoint", read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl"))))
    refs.append(("dev_diag_datahive_conv_vi", read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl"))))
    checks = verify(rows, refs, near_threshold=0.6)
    crit = {k: v["critical"] for k, v in checks.items() if v.get("critical")}
    if crit:
        raise AssertionError(f"Critical leaks detected: {crit}")


def _materialize_mixture(name: str, group_specs: List[tuple[str, List[Dict], float]], epoch_hours: float, max_views: float, seed: int = 0) -> Dict:
    from lhotse import CutSet, Recording, SupervisionSegment
    sys.path.insert(0, str(REPO / "models/vietnote78/upstream/src"))
    from vnasr.text import normalize_text

    out_dir = MIXTURES_DIR / name
    cuts_dir = out_dir / "cuts"
    cuts_dir.mkdir(parents=True, exist_ok=True)

    all_rows_dedup = {}
    group_args = []
    for g_name, g_rows, weight in group_specs:
        if not g_rows:
            continue
        # Deduplicate inside group by audio_sha256
        seen = set()
        uniq = []
        for r in g_rows:
            if r["audio_sha256"] in seen:
                continue
            seen.add(r["audio_sha256"])
            uniq.append(r)
            all_rows_dedup.setdefault(r["audio_sha256"], r)
        lhotse_cuts = []
        for r in uniq:
            ap = Path(r["_audio_path"]).resolve()
            rec = Recording.from_file(ap, recording_id=r["id"])
            for src in rec.sources:
                src.source = to_wsl(ap)
            cut = rec.to_cut()
            if cut.sampling_rate != 16000:
                cut = cut.resample(16000)
            txt = normalize_text(plain_text(r.get("text_tagged") or r.get("text") or ""))
            cut.supervisions = [SupervisionSegment(id=r["id"], recording_id=rec.id, start=0.0, duration=cut.duration, text=txt)]
            lhotse_cuts.append(cut)
        g_cut_path = cuts_dir / f"{g_name}.jsonl.gz"
        CutSet.from_cuts(lhotse_cuts).to_file(g_cut_path)
        group_args.append(f"{g_name}={g_cut_path}:{weight}")

    all_rows = list(all_rows_dedup.values())
    _verify_no_leaks(all_rows)

    mix_cut_path = out_dir / "train_cuts.jsonl.gz"
    cmd = [
        sys.executable, "-m", "gipbench.model.features.mix_cuts",
        *[x for spec in group_args for x in ("--group", spec)],
        "--epoch-hours", str(epoch_hours),
        "--epochs", "1",
        "--max-views", str(max_views),
        "--seed", str(seed),
        "--out", str(mix_cut_path),
    ]
    subprocess.run(cmd, cwd=REPO, check=True)

    # Extract actual sampled rows (preserving mix_cuts ordering/multiplicities) into train.jsonl for runner
    from lhotse import load_manifest_lazy
    sampled_cuts = list(load_manifest_lazy(mix_cut_path))
    by_id = {r["id"]: r for r in all_rows}
    out_rows = []
    for c in sampled_cuts:
        orig_id = re.sub(r"__e\d+_\d+$", "", c.id)
        base_r = dict(by_id[orig_id])
        base_r["id"] = c.id
        base_r["audio"] = os.path.relpath(Path(base_r["_audio_path"]).resolve(), out_dir).replace(os.sep, "/")
        out_rows.append(base_r)
    write_jsonl(out_dir / "train.jsonl", out_rows)

    mix_stats = json.loads(Path(str(mix_cut_path) + ".json").read_text(encoding="utf-8"))
    ver = {
        "name": name,
        "rows": len(out_rows),
        "unique_audio_sha256": len(all_rows),
        "total_hours": round(sum(float(r["duration"]) for r in out_rows) / 3600.0, 4),
        "train_manifest_sha256": manifest_sha256(out_rows),
        "mix_cuts_summary": mix_stats,
        "all_local_eligible": True,
        "all_kaggle_eligible": False,
    }
    (out_dir / "verification.json").write_text(json.dumps(ver, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[VE04_MIX] {name}: rows={ver['rows']} unique_sha={ver['unique_audio_sha256']} hours={ver['total_hours']}", flush=True)
    return ver


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=str(BPE_MODEL))
    vss_tier_a = _load_pool_rows("vss_cs_clean_tierA", "intra_sentence_cs")
    vimed_cs = _load_pool_rows("core_real_cs_vimedcss", "intra_sentence_cs")
    dh_cs = _load_pool_rows("core_real_cs_datahive_verified", "intra_sentence_cs")

    conf_shas = {r["audio_sha256"] for r in read_jsonl(str(POOLS_DIR / "strategy_confusables_cs/manifest.jsonl"))}
    rare_shas = {r["audio_sha256"] for r in read_jsonl(str(POOLS_DIR / "strategy_rare_terms_entities/manifest.jsonl"))}

    vss_high, vss_std = _tag_rare_confusable(vss_tier_a, sp, conf_shas, rare_shas)
    vim_high, vim_std = _tag_rare_confusable(vimed_cs, sp, conf_shas, rare_shas)

    vi_conv = (
        _load_pool_rows("core_vi_conv_datahive", "vi_conv")
        + _load_pool_rows("core_vi_conv_vietspeech", "vi_conv")
        + _load_pool_rows("core_vi_conv_vivoice", "vi_conv")
    )
    vi_read = _load_pool_rows("core_vi_read_replay_4h", "vi_read")
    l2_arctic = _load_pool_rows("strategy_accented_en_l2arctic", "accented_en")

    # VE04-A (~10.0h): 42% Clean Real-CS (non-medical prioritized + rare/confusable capped <=2x, medical <=20%) + 20% VI Conv + 38% VI Read
    groups_a = [
        ("cs_vss_high", vss_high + dh_cs, 0.14),
        ("cs_vss_std", vss_std, 0.08),
        ("cs_vim_high", vim_high, 0.12),
        ("cs_vim_std", vim_std, 0.08),
        ("vi_conv", vi_conv, 0.20),
        ("vi_read", vi_read, 0.38),
    ]
    _materialize_mixture("ve04a_clean_cs_rare", groups_a, epoch_hours=10.0, max_views=2.0, seed=args.seed)

    # VE04-B (~10.55h): VE04-A + ~5.2% L2-ARCTIC Vietnamese-L1 accented English (16 kHz, en_only)
    groups_b = [
        ("cs_vss_high", vss_high + dh_cs, 0.133),
        ("cs_vss_std", vss_std, 0.076),
        ("cs_vim_high", vim_high, 0.114),
        ("cs_vim_std", vim_std, 0.076),
        ("vi_conv", vi_conv, 0.190),
        ("vi_read", vi_read, 0.359),
        ("accented_en_l2", l2_arctic, 0.052),
    ]
    _materialize_mixture("ve04b_clean_cs_l2arctic", groups_b, epoch_hours=10.55, max_views=2.0, seed=args.seed)


if __name__ == "__main__":
    main()
