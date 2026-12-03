#!/usr/bin/env python3
"""Sinh notebook Colab scripts/colab/vietnote_ft_colab.ipynb (train VietNote trên Colab từ một thư mục Drive).
Sửa nội dung ô ở đây rồi chạy lại; sau đó chép notebook vào thư mục gói (C:/Users/goose/vietnote_colab) để upload.

  python scripts/colab/make_colab_notebook.py
"""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# Fine-tune VietNote trên Colab (gói một thư mục Drive)

1. Upload **nguyên thư mục** `vietnote_colab` vào **MyDrive** (giữ tên thư mục). Chờ upload xong mọi file `.tar`.
2. Runtime > Change runtime type > **GPU** (T4 trở lên).
3. Sửa ô **Tham số** bên dưới rồi **Run all**. Mặc định chỉ chạy thử `SMOKE_STEPS` bước; đặt `RUN_TRAIN = True` để train thật.
4. Kết quả: `MyDrive/vietnote_colab/runs/<RUN_NAME>/` gồm `weights/epoch-1_avg.pt`, `weights/epoch-1_model.pt`,
   `training_report.json`, `train.log`. Chép thư mục này về máy để quét WiSE và sàng lọc như các lượt cục bộ.

Gói chứa code, model gốc, manifest và audio. Không cần token GitHub. Dữ liệu chỉ dùng trong Drive riêng của tài khoản này: **không chia sẻ thư mục**.
Lệnh train giống hệt runner ở máy (`scripts/dataset/vietnote_ft_args.py`).
""")

code(r"""
from pathlib import Path
import json, os, re, shutil, subprocess, sys, urllib.request

# ---- Tham số ----
# 01/12: VE05w (ve05w_fused, ve05w_fused_20h) TRƯỢT cổng, không cần train lại. Mặc định là cấu hình của A0
# (VE03-A, model bàn giao hiện tại) để chạy seed lặp đo phương sai; đổi sang cấu hình mới khi có thí nghiệm mới.
EXPERIMENT = "configs/model/experiments/vietnote_ve03a_freeze_low_enc.yaml"  # xem colab_meta.json -> configs
SEED = None          # None = seed trong cấu hình; đặt 1, 2 khi chạy seed lặp
RUN_NAME = None      # None = <tên cấu hình>_s<seed>_colab
SMOKE_STEPS = 20     # chạy thử vài bước trước (0 = bỏ qua)
RUN_TRAIN = False    # True = train đủ như cấu hình (1 epoch)
DRIVE_DIR = Path("/content/drive/MyDrive/vietnote_colab")
ROOT = Path("/content/vietnote")   # giải nén ra đĩa máy Colab (đọc nhanh hơn Drive)

if not shutil.which("nvidia-smi"):
    raise RuntimeError("Runtime chưa có GPU: Runtime > Change runtime type > GPU, rồi chạy lại từ đầu.")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
import torch
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA của torch", torch.version.cuda)
if not torch.cuda.is_available():
    raise RuntimeError("torch không thấy CUDA.")
""")

md(r"""
## Drive và giải nén
Kiểm đủ shard theo `bundle_index.json` (đúng dung lượng), giải nén vào `/content/vietnote` (bỏ qua nếu đã giải nén đúng bản index này), bung icefall ghim commit `9c966762` rồi dựng lại các symlink của recipe vào icefall đó.
""")

code(r"""
from google.colab import drive
drive.mount("/content/drive")
idx_path = DRIVE_DIR / "bundle_index.json"
if not idx_path.is_file():
    raise FileNotFoundError(f"Thiếu {idx_path}: upload nguyên thư mục vietnote_colab vào MyDrive.")
index = json.loads(idx_path.read_text(encoding="utf-8"))
missing = [n for n in sorted(index["shards"]) if not (DRIVE_DIR / n).is_file()]
wrong = [n for n, i in index["shards"].items() if (DRIVE_DIR / n).is_file() and (DRIVE_DIR / n).stat().st_size != i["size"]]
if missing or wrong:
    raise RuntimeError(f"Shard thiếu {missing} hoặc sai dung lượng {wrong}: chờ Drive upload xong rồi chạy lại.")
marker = ROOT / ".unpacked_index.json"
if not (marker.is_file() and marker.read_text(encoding="utf-8") == idx_path.read_text(encoding="utf-8")):
    subprocess.run([sys.executable, str(DRIVE_DIR / "unpack_ft_bundle.py"), "--bundle", str(DRIVE_DIR), "--dest", str(ROOT)], check=True)
    ice_tar = ROOT / "models/vietnote78/upstream/icefall/9c966762e058bd7ba79d9da71e42fc06b64b703e.tar.gz"
    subprocess.run(["tar", "-xzf", str(ice_tar), "-C", str(ice_tar.parent)], check=True)
    shutil.copyfile(idx_path, marker)
meta = json.loads((ROOT / "colab_meta.json").read_text(encoding="utf-8"))
ice = ROOT / meta["icefall_dir"]
for name, rel in meta["recipe_symlinks"].items():  # recipe dùng file của icefall ghim commit qua symlink
    link = ROOT / meta["recipe_dir"] / name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(ice / rel)
print("Gói tạo lúc", meta["created"], "| symlink recipe:", len(meta["recipe_symlinks"]))
print("Cấu hình có trong gói:", *meta["configs"], sep="\n  ")
if EXPERIMENT not in meta["configs"]:
    raise ValueError(f"{EXPERIMENT} không có trong gói (hỗn hợp chưa đóng gói).")
""")

md(r"""
## Cài k2 và các gói train
Ưu tiên giữ torch của Colab và chọn wheel k2 khớp **chính xác** torch / CUDA / tag Python (danh sách chính thức https://k2-fsa.github.io/k2/cuda.html).
Colab hay nâng torch lên một bản vá mà k2 chưa dựng (vd torch 2.14.1 trong khi k2 mới có 2.14.0). Khi đó ô này **cài lại bản torch gần nhất có wheel k2, cùng CUDA, cùng nhánh 2.x** (vd `2.14.0+cu130`) từ download.pytorch.org, rồi cài k2 khớp bản đó.
Việc train chạy ở tiến trình con nên không cần khởi động lại runtime. pip có thể cảnh báo torchvision / torchaudio của Colab lệch phiên bản: train không dùng hai gói này, bỏ qua được.
Máy local train bằng torch 2.15.0+cu132, k2 1.24.4.dev20261112, lhotse 1.33.0.
""")

code(r"""
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlsplit
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename
from pip._vendor.packaging.version import Version
import importlib.metadata

K2_INDEX = "https://k2-fsa.github.io/k2/cuda.html"
torch_installed = str(torch.__version__)
tv = Version(Version(torch_installed).base_version)
cuda_version = torch.version.cuda

class WheelLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(v for k, v in attrs if k == "href" and v)

with urllib.request.urlopen(K2_INDEX, timeout=60) as r:
    page = r.read().decode("utf-8")
links = WheelLinks()
links.feed(page)
tags = {t: i for i, t in enumerate(sys_tags())}
wheels = []   # (torch, cuda, bản k2, ưu tiên tag Python, url, tên file), chỉ wheel cài được trên máy này
for href in links.links:
    url = urljoin(K2_INDEX, href)
    fn = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    if not fn.endswith(".whl"):
        continue
    try:
        name, version, _, wtags = parse_wheel_filename(fn)
    except ValueError:
        continue
    m = re.fullmatch(r"cuda([0-9.]+)\.torch([0-9.]+)", version.local or "")
    ok = set(tags).intersection(wtags)
    if name == "k2" and m and ok:
        wheels.append((Version(m.group(2)), m.group(1), version, -min(tags[t] for t in ok), url, fn))

torch_reinstalled = False
exact = [w for w in wheels if w[1] == cuda_version and w[0] == tv]
if exact:
    pick = max(exact, key=lambda w: (w[2], w[3]))
else:
    older = [w for w in wheels if w[1] == cuda_version and w[0] <= tv]
    pool = [w for w in older if w[0].release[:2] == tv.release[:2]] or older
    if not pool:
        raise RuntimeError(f"Không có wheel k2 nào cho CUDA {cuda_version} với torch <= {tv}; gửi lỗi này cho người dựng gói.")
    target = max(w[0] for w in pool)
    pick = max((w for w in pool if w[0] == target), key=lambda w: (w[2], w[3]))
    local = "cu" + cuda_version.replace(".", "")
    print(f"Không có wheel k2 cho torch {tv} + CUDA {cuda_version}; cài lại torch=={target}+{local} (cùng CUDA) ...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"torch=={target}+{local}",
                    "--index-url", f"https://download.pytorch.org/whl/{local}",
                    "--extra-index-url", "https://pypi.org/simple"], check=True)
    torch_installed = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], check=True,
                                     capture_output=True, text=True).stdout.strip()
    torch_reinstalled = True
k2_url, k2_file = pick[4], pick[5]
print("torch:", torch_installed, "| k2:", k2_file)

constraints = Path("/content/torch-constraints.txt")
pins = [f"torch=={torch_installed}"]
if not torch_reinstalled:   # đã đổi torch thì torchvision / torchaudio của Colab không còn khớp; train không dùng chúng
    for pkg in ("torchaudio", "torchvision"):
        try:
            pins.append(f"{pkg}=={importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            pass
constraints.write_text("\n".join(pins) + "\n", encoding="utf-8")

def pip_install(*a):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), *a], check=True)

pip_install(k2_url)
pip_install("lhotse==1.33.0", "kaldialign", "kaldifst", "kaldi-decoder", "num2words", "sentencepiece", "pypinyin==0.50.0",
            "typeguard", "dill", "lilcom", "soundfile", "audioread", "tensorboard", "pyyaml")
pypath = ":".join(str(ROOT / p) for p in ("data/work/vietnote/recipe",
                                           "models/vietnote78/upstream/icefall/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e",
                                           "src", "models/vietnote78/upstream/src"))
check = ("import torch, k2, lhotse, sentencepiece, icefall, finetune; "
         "assert torch.cuda.is_available(); "
         "print('torch', torch.__version__, '| k2', getattr(k2, '__dev_version__', '?'), '| lhotse', lhotse.__version__)")
subprocess.run([sys.executable, "-c", check], check=True, env=dict(os.environ, PYTHONPATH=pypath))
""")

md(r"""
## Chạy thử rồi train
`vietnote_colab_train.py` dựng manifest (đổi đường dẫn audio sang `/content/vietnote`), train ở `/content/runs/...`, rồi chép trọng số gọn và báo cáo về Drive.
Chạy thử ghi ra `/content/smoke` (không lên Drive).
""")

code(r"""
cfg_stem = Path(EXPERIMENT).stem.replace("vietnote_", "")
run_name = RUN_NAME or f"{cfg_stem}{'' if SEED is None else f'_s{SEED}'}_colab"

def run_train(out, *extra):
    cmd = [sys.executable, str(ROOT / "scripts/colab/vietnote_colab_train.py"), "--root", str(ROOT), "--config", EXPERIMENT,
           "--out", str(out), *extra]
    if SEED is not None:
        cmd += ["--seed", str(SEED)]
    subprocess.run(cmd, check=True)

if SMOKE_STEPS:
    run_train(Path("/content/smoke") / run_name, "--max-steps", str(SMOKE_STEPS), "--work", "/content/smoke_work")
    rep = json.loads((Path("/content/smoke") / run_name / "training_report.json").read_text(encoding="utf-8"))
    print("Chạy thử OK, bước cuối:", rep["log_stats"]["last_step"])
""")

code(r"""
if RUN_TRAIN:
    out = DRIVE_DIR / "runs" / run_name
    run_train(out)
    rep = json.loads((out / "training_report.json").read_text(encoding="utf-8"))
    print(json.dumps({k: rep[k] for k in ("wall_seconds", "peak_reserved_mb", "actual_exposure", "colab_env")},
                     ensure_ascii=False, indent=1))
    print("Trọng số:", sorted(p.name for p in (out / "weights").glob("*.pt")))
else:
    print("RUN_TRAIN = False: chưa train thật.")
""")

md(r"""
## Mang kết quả về máy
Chép `MyDrive/vietnote_colab/runs/<RUN_NAME>/` về `data/work/vietnote/runs/<RUN_NAME>/` rồi chạy ở máy:
```
python scripts/dataset/run_vietnote_cs_ft.py wise --ft data/work/vietnote/runs/<RUN_NAME>/weights/epoch-1_avg.pt --alphas 0.5 0.65 0.8 --out data/work/vietnote/runs/<RUN_NAME>/wise
python scripts/experiments/screen_pro_candidates.py --cand <RUN_NAME>_a065=data/work/vietnote/runs/<RUN_NAME>/wise/alpha_0.65/epoch-1.pt --out data/work/vietnote/pro/screen/<RUN_NAME> ...
```
""")

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
(Path(__file__).resolve().parent / "vietnote_ft_colab.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("cells", len(cells))
