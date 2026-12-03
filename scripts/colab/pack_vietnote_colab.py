#!/usr/bin/env python3
"""Đóng gói MỘT thư mục cho fine-tune VietNote trên Google Colab (TODO_pro; quyết định 01/12: Drive riêng của
buiquangvinh.work, người dùng tự upload thư mục). Không cần git clone hay token: code, model gốc, manifest và audio đều
nằm trong gói.

Thư mục ra (upload NGUYÊN thư mục vào MyDrive, giữ tên):
  README.md, vietnote_ft_colab.ipynb, unpack_ft_bundle.py, colab_meta.json, bundle_index.json, vietnote_colab-NNN.tar
Trong các file tar (đường dẫn tương đối theo gốc repo, như ở máy):
  - code: recipe Icefall (data/work/vietnote/recipe), icefall ghim commit 9c966762 (tar.gz), vnasr, logged CLI,
    vietnote_ft_args.py (dòng lệnh dùng chung với runner cục bộ), runner Colab, cấu hình thí nghiệm;
  - model gốc: models/vietnote78/pytorch/pretrained.pt, bpe.model (+ thẻ model / NOTICE);
  - dữ liệu: mỗi hỗn hợp có train.jsonl, wsl_train_cuts.jsonl.gz (cut đã dựng ở máy) và audio đúng các cut đó; 24 câu
    valid (cut + audio).
Cổng quyền: configs/dataset/colab_drive_private.yaml. Dòng có kaggle_cloud_ok=true với license CC-BY / CC0 luôn được;
dòng khác chỉ được khi quyết định Drive riêng còn hiệu lực và local_train_ok khác false. Có dòng không đạt thì dừng.

Chạy lại được: file đã có trong bundle_index.json với cùng sha256 thì bỏ qua; thêm hỗn hợp mới thì chỉ thêm shard mới
(upload thêm các shard mới + bundle_index.json + colab_meta.json lên cùng thư mục Drive).

  python scripts/colab/pack_vietnote_colab.py --out C:/Users/goose/vietnote_colab            # 3 hỗn hợp mặc định
  python scripts/colab/pack_vietnote_colab.py --out ... --mixtures ve05w_fused_20h --dry-run
"""
import argparse
import datetime as dt
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/colab"))
sys.path.insert(0, str(REPO / "src"))
from pack_ft_bundle import pack  # noqa: E402

from gipbench.core.manifest import read_jsonl  # noqa: E402

PREFIX = "/mnt/d/code/ZAIC/gipbench/"  # tiền tố đường dẫn audio trong cut dựng ở máy (WSL)
ICEFALL_DIR = "models/vietnote78/upstream/icefall/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e"
RECIPE = "data/work/vietnote/recipe"
MIX_DIR = REPO / "data/work/vietnote/corpus/mixtures"
STAGE = REPO / "data/work/vietnote/colab"
DEFAULT_MIXTURES = ["ve05w_fused", "ve05w_fused_20h", "conventional_real_cs_local"]
VALID_SRC = "data/work/vietnote/runs/ve05w_fused/manifests/valid.jsonl.gz"  # 24 câu DataHive conv, như runner cục bộ
CLEARED = {"CC-BY-4.0", "CC0-1.0", "CC-BY-4.0 / CC0-1.0"}
CODE_FILES = ["scripts/diagnostics/vietnote_logged_cli.py", "scripts/dataset/vietnote_ft_args.py",
              "scripts/colab/vietnote_colab_train.py", "scripts/colab/unpack_ft_bundle.py",
              "models/vietnote78/upstream/icefall/9c966762e058bd7ba79d9da71e42fc06b64b703e.tar.gz",
              "configs/dataset/colab_drive_private.yaml", "configs/research/pro/ve05w.yaml"]
MODEL_FILES = ["models/vietnote78/pytorch/pretrained.pt", "models/vietnote78/bpe.model", "models/vietnote78/tokens.txt",
               "models/vietnote78/README.md", "models/vietnote78/NOTICE", "models/vietnote78/LICENSE_EVIDENCE.json",
               "models/vietnote78/model_card.json"]
TOP_LEVEL = {"vietnote_ft_colab.ipynb": "scripts/colab/vietnote_ft_colab.ipynb",
             "unpack_ft_bundle.py": "scripts/colab/unpack_ft_bundle.py",
             "README.md": "scripts/colab/VIETNOTE_COLAB_README.md"}


def tree(rel: str, skip=("__pycache__",), links=()):
    root = REPO / rel
    out = []
    for p in root.rglob("*"):
        if any(s in p.parts for s in skip) or p.suffix == ".pyc" or (p.parent == root and p.name in links):
            continue
        if p.is_file():
            out.append(p.relative_to(REPO).as_posix())
    return sorted(out)


def recipe_symlinks():
    """{tên file: đường dẫn đích tương đối theo gốc icefall} cho các symlink (tạo từ WSL) trong thư mục recipe.
    Windows không đọc được symlink WSL, nên gói chỉ mang file thật; notebook dựng lại symlink vào icefall đã bung
    từ đúng tar ghim commit (đã kiểm 01/12: 46 / 46 file đích trùng byte với tar)."""
    res = subprocess.run(["wsl", "-e", "bash", "-lc", f"cd {PREFIX}{RECIPE} && find . -maxdepth 1 -type l -printf '%f\t%l\n'"],
                         capture_output=True, text=True, check=True)
    base = f"{PREFIX}{ICEFALL_DIR}/"
    out = {}
    for line in res.stdout.splitlines():
        name, _, tgt = line.partition("	")
        if not tgt.startswith(base):
            raise SystemExit(f"LỖI symlink {name} trỏ ra ngoài icefall ghim: {tgt}")
        out[name] = tgt[len(base):]
    return out


def cut_audio(cuts_gz: Path):
    """Đường dẫn audio (tương đối theo gốc repo) của mọi cut trong file jsonl.gz dựng ở máy."""
    out = []
    with gzip.open(cuts_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                for s in json.loads(line)["recording"]["sources"]:
                    src = s["source"]
                    if not src.startswith(PREFIX):
                        raise SystemExit(f"LỖI audio ngoài gốc repo trong {cuts_gz}: {src}")
                    out.append(src[len(PREFIX):])
    return out


def policy_check(rows, policy):
    allow = bool(policy.get("allow_private_drive_upload"))
    bad, why = [], {}
    for r in rows:
        lic = str(r.get("license") or "").strip()
        if r.get("kaggle_cloud_ok") is True and lic in CLEARED:
            continue
        if allow and r.get("local_train_ok") is not False:
            why[str(r.get("mix_source") or r.get("dataset"))] = why.get(str(r.get("mix_source") or r.get("dataset")), 0) + 1
            continue
        bad.append(r["id"])
    return bad, why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="thư mục gói trên máy (người dùng upload nguyên thư mục lên MyDrive)")
    ap.add_argument("--mixtures", nargs="*", default=DEFAULT_MIXTURES)
    ap.add_argument("--shard-gb", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    pol_path = REPO / "configs/dataset/colab_drive_private.yaml"
    policy = yaml.safe_load(pol_path.read_text(encoding="utf-8")) if pol_path.is_file() else {}

    items, audio = [], set()
    configs = []
    for p in sorted((REPO / "configs/model/experiments").glob("vietnote_*.yaml")):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        md = str(((cfg.get("corpus") or {}).get("mixture_dir")) or "")
        if any(md.rstrip("/").endswith("/" + m) for m in args.mixtures):
            configs.append(p.relative_to(REPO).as_posix())
    summary = {}
    for m in args.mixtures:
        d = MIX_DIR / m
        rows = read_jsonl(str(d / "train.jsonl"))
        bad, via_private = policy_check(rows, policy)
        if bad:
            raise SystemExit(f"LỖI {m}: {len(bad)} dòng không được phép lên Drive (vd {bad[:3]}); xem {pol_path}")
        cuts = d / "wsl_train_cuts.jsonl.gz"
        if not cuts.is_file():
            raise SystemExit(f"LỖI {m}: thiếu {cuts}; train cục bộ một lần (run_vietnote_cs_ft.py train --max-steps 1) "
                             "hoặc dựng cut trước khi đóng gói")
        ca = cut_audio(cuts)
        jl = {Path(r["_audio_path"]).resolve().relative_to(REPO.resolve()).as_posix() for r in rows}
        if set(ca) != jl:
            raise SystemExit(f"LỖI {m}: audio trong cut khác audio trong train.jsonl ({len(set(ca) ^ jl)} khác)")
        audio |= set(ca)
        for f in ("train.jsonl", "wsl_train_cuts.jsonl.gz", "verification.json"):
            items.append((d / f, (d / f).relative_to(REPO).as_posix()))
        summary[m] = {"rows": len(rows), "audio": len(set(ca)), "via_private_drive_decision": via_private}

    STAGE.mkdir(parents=True, exist_ok=True)
    valid = STAGE / "colab_valid_cuts.jsonl.gz"
    shutil.copyfile(REPO / VALID_SRC, valid)
    audio |= set(cut_audio(valid))
    items.append((valid, valid.relative_to(REPO).as_posix()))
    links = recipe_symlinks()
    for rel in CODE_FILES + MODEL_FILES + configs + tree(RECIPE, links=links) + tree("models/vietnote78/upstream/src"):
        p = REPO / rel
        if not p.is_file():
            raise SystemExit(f"LỖI thiếu {p}")
        items.append((p, rel))
    for rel in sorted(audio):
        p = REPO / rel
        if not p.is_file():
            raise SystemExit(f"LỖI thiếu audio {p}")
        items.append((p, rel))
    meta = {"created": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "path_prefix": PREFIX,
            "icefall_dir": ICEFALL_DIR, "recipe_dir": RECIPE, "recipe_symlinks": links,
            "valid_cuts": valid.relative_to(REPO).as_posix(), "mixtures": summary, "configs": configs,
            "policy": {"file": pol_path.relative_to(REPO).as_posix(), "decided": str(policy.get("decided")),
                       "scope": policy.get("scope"), "not_for": policy.get("not_for")},
            "train_env_local": {"python": "3.11", "torch": "2.15.0+cu132", "k2": "1.24.4.dev20261112", "lhotse": "1.33.0"}}
    meta_path = STAGE / "colab_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    items.append((meta_path, "colab_meta.json"))
    seen, uniq = set(), []
    for p, rp in items:
        if rp not in seen:
            seen.add(rp)
            uniq.append((p, rp))
    plan = pack(uniq, out, int(args.shard_gb * 1e9), prefix="vietnote_colab", note=" ".join(args.mixtures),
                dry=args.dry_run)
    if not args.dry_run:
        for name, src in TOP_LEVEL.items():
            shutil.copyfile(REPO / src, out / name)
        shutil.copyfile(meta_path, out / "colab_meta.json")
    print(json.dumps({"out": str(out), "files": len(uniq), "configs": configs, "mixtures": summary, **plan},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
