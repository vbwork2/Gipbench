#!/usr/bin/env python3
"""Train VietNote trên Colab bằng gói một thư mục Drive (scripts/colab/pack_vietnote_colab.py).

Cùng dòng lệnh với runner cục bộ (scripts/dataset/vietnote_ft_args.finetune_cmd), cùng manifest train (bản cut đã dựng ở
máy, chỉ đổi tiền tố đường dẫn audio sang gốc gói trên Colab), cùng 24 câu valid. Train ở đĩa máy Colab (nhanh), xong
thì chép kết quả về Drive: weights/*.pt (trọng số gọn), training_report.json, train.log, file exposure, colab_env.json.
Chỉ dùng thư viện chuẩn + PyYAML + lhotse (không cần cài gói gipbench).

  python scripts/colab/vietnote_colab_train.py --root /content/vietnote \
      --config configs/model/experiments/vietnote_ve05w_fused_20h.yaml \
      --out /content/drive/MyDrive/vietnote_colab/runs/ve05w_fused_20h_s1 --seed 1
  --max-steps 20: chạy thử vài bước (không cần chép về Drive: --out trỏ ra /content/...).
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

ICEFALL_DIR = "models/vietnote78/upstream/icefall/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e"
_SP_SUFFIX_RE = re.compile(r"_sp\d+(?:\.\d+)?$")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _swap(obj, old: str, new: str):
    if isinstance(obj, str):
        return new + obj[len(old):] if obj.startswith(old) else obj
    if isinstance(obj, list):
        return [_swap(x, old, new) for x in obj]
    if isinstance(obj, dict):
        return {k: _swap(v, old, new) for k, v in obj.items()}
    return obj


def rewrite_cuts(src: Path, dst: Path, old_prefix: str, new_prefix: str) -> int:
    """Chép file cut lhotse (jsonl.gz), đổi mọi chuỗi bắt đầu bằng old_prefix (đường dẫn audio ở máy) sang new_prefix.
    Dừng nếu còn audio thiếu."""
    n, missing = 0, []
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rt", encoding="utf-8") as fi, gzip.open(dst, "wt", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            cut = _swap(json.loads(line), old_prefix, new_prefix)
            for s in (cut.get("recording") or {}).get("sources") or []:
                if s.get("type") == "file" and not os.path.isfile(s["source"]):
                    missing.append(s["source"])
            fo.write(json.dumps(cut, ensure_ascii=False) + "\n")
            n += 1
    if missing:
        raise SystemExit(f"LỖI {len(missing)} audio không có trong gói, vd {missing[:2]}")
    return n


def parse_log_stats(log_text: str) -> dict:  # như run_vietnote_cs_ft._parse_log_stats
    steps = []
    pat = re.compile(r"Epoch (\d+), batch (\d+), loss\[([^\]]+)\].*?lr:\s*([0-9.eE+-]+)(?:,\s*grad_scale:\s*([0-9.eE+-]+))?")
    for m in pat.finditer(log_text):
        ep, b, body, lr, gs = m.groups()

        def grab(key):
            km = re.search(rf"\b{key}=([0-9.eE+-]+)", body)
            return float(km.group(1)) if km else None
        steps.append({"epoch": int(ep), "batch": int(b), "frames": grab("frames"), "loss": grab("loss"),
                      "simple_loss": grab("simple_loss"), "pruned_loss": grab("pruned_loss"), "lr": float(lr),
                      "grad_scale": float(gs) if gs else None})
    finite = bool(steps) and all(s[k] is not None and abs(s[k]) < 1e9 and s[k] == s[k]
                                 for s in steps for k in ("loss", "simple_loss", "pruned_loss"))
    return {"logged_points": len(steps), "first_step": steps[0] if steps else None,
            "last_step": steps[-1] if steps else None, "finite_all_logged": finite,
            "grad_scale_warning": ("Grad scale is small" in log_text or "GradScaleIsTooSmall" in log_text)}


def report(cfg, config_rel, work: Path, wall: float, log_text: str) -> dict:  # như cmd_train cục bộ
    exp, weights = work / "exp", work / "weights"
    meta = {}
    for line in (work / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            meta[r["id"]] = r
    steps, sec, by_src, by_cat, uniq = 0, 0.0, defaultdict(float), defaultdict(float), set()
    for ef in sorted(exp.glob("exposure-epoch-*.jsonl")):
        for line in ef.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            steps += 1
            for c in rec["cuts"]:
                s = float(c["seconds"])
                sec += s
                bid = c.get("base_recording_id") or _SP_SUFFIX_RE.sub("", str(c["recording_id"]))
                uniq.add(bid)
                mr = meta.get(bid, {})
                by_src[mr.get("mix_source", mr.get("dataset", "unknown"))] += s
                by_cat[mr.get("mix_category", mr.get("utterance_type", "unknown"))] += s

    def rd(n):
        p = exp / n
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    cuda = rd("cuda-memory.json")
    return {
        "experiment": cfg["name"], "config": config_rel, "runner": "colab", "wall_seconds": round(wall, 2),
        "peak_allocated_mb": round(cuda.get("max_memory_allocated_bytes", 0) / 1048576.0, 1),
        "peak_reserved_mb": round(cuda.get("max_memory_reserved_bytes", 0) / 1048576.0, 1),
        "duration_filter": rd("duration-filter.json"), "adaptation_summary": rd("adaptation-summary.json"),
        "log_stats": parse_log_stats(log_text),
        "actual_exposure": {"total_optimizer_steps": steps, "unique_recordings_seen": len(uniq),
                            "total_audio_hours_consumed": round(sec / 3600.0, 4),
                            "by_source_hours": {k: round(v / 3600.0, 4) for k, v in by_src.items()},
                            "by_category_hours": {k: round(v / 3600.0, 4) for k, v in by_cat.items()}},
        "compact_checkpoints": {p.stem: {"path": f"weights/{p.name}", "sha256": sha256_file(p),
                                         "size_mb": round(p.stat().st_size / 1048576.0, 2)}
                                for p in sorted(weights.glob("*.pt"))},
    }


def ensure_recipe_links(root: Path, meta: dict):
    """Dựng lại symlink của recipe vào icefall đã bung (gói chỉ mang file thật của recipe; xem packer)."""
    ice = root / meta.get("icefall_dir", ICEFALL_DIR)
    if not (ice / "icefall").is_dir():
        tar = ice.parent / (ice.name.replace("icefall-", "") + ".tar.gz")
        subprocess.run(["tar", "-xzf", str(tar), "-C", str(ice.parent)], check=True)
    for name, rel in (meta.get("recipe_symlinks") or {}).items():
        link, target = root / meta["recipe_dir"] / name, ice / rel
        if not target.is_file():
            raise SystemExit(f"LỖI thiếu {target} trong icefall đã bung")
        if link.is_symlink() or link.exists():
            if link.resolve() == target.resolve():
                continue
            link.unlink()
        link.symlink_to(target)


def env_info() -> dict:
    out = {"python": sys.version.split()[0]}
    try:
        import torch
        out.update(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        import k2
        out["k2"] = getattr(k2, "__dev_version__", getattr(k2, "__version__", "?"))
        import lhotse
        out["lhotse"] = lhotse.__version__
    except Exception as e:  # chỉ để ghi lại môi trường
        out["error"] = repr(e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/content/vietnote"), help="gốc gói đã giải nén")
    ap.add_argument("--config", required=True, help="đường dẫn cấu hình thí nghiệm, tương đối theo --root")
    ap.add_argument("--out", type=Path, required=True, help="thư mục kết quả (Drive)")
    ap.add_argument("--work", type=Path, default=None, help="thư mục train trên đĩa Colab (mặc định /content/runs/<tên>)")
    ap.add_argument("--seed", type=int, default=None, help="ghi đè train.seed của cấu hình")
    ap.add_argument("--max-steps", type=int, default=None, help="chạy thử N bước")
    args = ap.parse_args()
    root = args.root.resolve()
    meta = json.loads((root / "colab_meta.json").read_text(encoding="utf-8"))
    ensure_recipe_links(root, meta)
    cfg = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    work = (args.work or Path("/content/runs") / args.out.name).resolve()
    if (work / "exp").exists():
        shutil.rmtree(work / "exp")
    for d in ("exp", "weights", "manifests"):
        (work / d).mkdir(parents=True, exist_ok=True)

    mix = root / cfg["corpus"]["mixture_dir"]
    shutil.copyfile(mix / "train.jsonl", work / "train.jsonl")
    old, new = meta["path_prefix"], str(root) + "/"
    n_tr = rewrite_cuts(mix / "wsl_train_cuts.jsonl.gz", work / "manifests/train.jsonl.gz", old, new)
    n_va = rewrite_cuts(root / meta["valid_cuts"], work / "manifests/valid.jsonl.gz", old, new)
    from lhotse import CutSet
    bad = [c.id for c in CutSet.from_file(work / "manifests/train.jsonl.gz") if c.sampling_rate != 16000]
    if bad:
        raise SystemExit(f"LỖI cut không phải 16 kHz: {bad[:5]}")
    print(f"[PREP] {n_tr} cut train (16 kHz), {n_va} cut valid; {cfg['name']} -> {work}", flush=True)

    sys.path.insert(0, str(root / "scripts/dataset"))
    from vietnote_ft_args import finetune_cmd
    cmd = finetune_cmd(cfg, python=sys.executable, logged_cli=str(root / "scripts/diagnostics/vietnote_logged_cli.py"),
                       finetune_py=str(root / "data/work/vietnote/recipe/finetune.py"), exp_dir=str(work / "exp"),
                       manifest_dir=str(work / "manifests"), weights_dir=str(work / "weights"),
                       bpe_model=str(root / "models/vietnote78/bpe.model"),
                       pretrained_pt=str(root / "models/vietnote78/pytorch/pretrained.pt"),
                       max_steps=args.max_steps, seed=args.seed)
    env = dict(os.environ, PYTHONPATH=":".join(str(root / p) for p in (
        "data/work/vietnote/recipe", ICEFALL_DIR, "src", "models/vietnote78/upstream/src")))
    (work / "command.json").write_text(json.dumps(cmd, indent=1), encoding="utf-8")
    t0 = time.time()
    lines = []
    with subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            lines.append(line)
            if "INFO [finetune.py" in line or "Error" in line or "Traceback" in line or "rror:" in line:
                print(line, end="", flush=True)
    wall = time.time() - t0
    train_logs = sorted((work / "exp/log").glob("log-train-*")) if (work / "exp/log").is_dir() else []
    log_text = "".join(lines) + "\n" + "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in train_logs)
    (work / "train.log").write_text(log_text, encoding="utf-8")
    for pt in list((work / "exp").glob("epoch-*.pt")) + list((work / "exp").glob("checkpoint-*.pt")):
        pt.unlink(missing_ok=True)  # checkpoint đầy đủ (1,2 GB): chỉ giữ trọng số gọn, như runner cục bộ
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "train.log", args.out / "train.log")
    if proc.returncode != 0:
        raise SystemExit(f"LỖI train thoát mã {proc.returncode}; xem {args.out / 'train.log'}")
    rep = report(cfg, args.config, work, wall, log_text)
    rep.update(seed=args.seed if args.seed is not None else cfg["train"].get("seed", 0), max_steps=args.max_steps,
               colab_env=env_info(), bundle_created=meta.get("created"))
    (work / "training_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "weights").mkdir(exist_ok=True)
    for p in sorted((work / "weights").glob("*.pt")):
        shutil.copyfile(p, args.out / "weights" / p.name)
    for name in ("training_report.json", "train.jsonl", "command.json"):
        shutil.copyfile(work / name, args.out / name)
    for p in sorted((work / "exp").glob("*.json*")):
        shutil.copyfile(p, args.out / p.name)
    print(f"[TRAIN_DONE] {cfg['name']} {wall:.0f}s | {rep['actual_exposure']['total_audio_hours_consumed']} giờ audio | "
          f"loss cuối {(rep['log_stats']['last_step'] or {}).get('loss')} | kết quả: {args.out}", flush=True)


if __name__ == "__main__":
    main()
