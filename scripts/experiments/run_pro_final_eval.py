#!/usr/bin/env python3
"""Chấm cuối TODO_pro (lịch 06/12): MỘT lần trên 4 bộ E0 sạch (ViMD test, Bud500, Speech-MASSIVE vi dev + test,
PhoAudiobook), cộng các bộ "đã nhìn" G0 / C1 / C0 / HF (chỉ để đối chiếu, ghi nhãn "đã nhìn" trong báo cáo).

Mọi bước chạy lại được và bỏ qua phần đã có. Giải mã (decode, Whisper) KHÔNG phải là "mở" bộ sạch; chỉ bước score
mới đọc nhãn, và chỉ chạy score cho e0_fresh MỘT lần, sau khi đã chốt model và cấu hình hybrid.

  python scripts/experiments/run_pro_final_eval.py prepare
  python scripts/experiments/run_pro_final_eval.py decode --system ve03a=data/work/vietnote/runs/ve03a_wise065/confirm/export/offline
  python scripts/experiments/run_pro_final_eval.py decode --system ve03a_int8=<export>/offline --quantize int8
  python scripts/experiments/run_pro_final_eval.py suspects --system ve03a      # -> manifest câu nghi cho Whisper (WSL)
  # C1, C0: Whisper trên mọi câu, ghi ở data/work/vietnote/pro/final/whisper/_all/{c1,c0}.jsonl (dùng chung mọi khung)
  # E0 / G0: bash scripts/experiments/run_pro_final_whisper_suspects.sh ve03a e0_fresh g0   (WSL, GPU)
  python scripts/experiments/run_pro_final_eval.py bandwidth --system ve03a     # băng tần cho cổng băng hẹp
  python scripts/experiments/run_pro_final_eval.py fuse --system ve03a          # hybrid v2, cấu hình deliverable
  python scripts/experiments/run_pro_final_eval.py router --system ve03a --gip gip15   # router R2 (configs/research/pro/router.yaml)
  python scripts/experiments/run_pro_final_eval.py score \
      --systems base,ve03a,ve03a_int8,ve03a+hyb,ve03a+router_gip15,gip15,base+hyb,ve03a+hyb_all --baseline base,ve03a+hyb --sets e0_fresh

Tên hệ "<backbone>+hyb" là đầu ra hybrid v2 của khung <backbone>. Ra data/work/vietnote/pro/final/.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from gipbench.core.manifest import read_jsonl, rebase_row
from gipbench.core.paths import REPO
from gipbench.infer.hybrid import fuse_conf_splice, load_hybrid_cfg, whisper_trigger
from gipbench.infer.router import r2_use_gipformer

FINAL = REPO / "data/work/vietnote/pro/final"
PY = str(REPO / ".venv/gipbench-win/Scripts/python.exe")
E0 = REPO / "data/releases/bench/external-v1.1/manifest.jsonl"
E0_FRESH = {"vimd", "bud500", "speech_massive_vi", "speech_massive_test_vi", "phoaudiobook"}
E0_HF = {"fleurs_vi", "gigaspeech2_vi", "vietmed"}
# tên -> (benchmark id cho catalog / profile, manifest, --by, có phải bộ sạch, chạy Whisper trên mọi câu)
SETS = {
    "e0_fresh": ("external_v1_1", FINAL / "manifests/e0_fresh.jsonl", "dataset,region", True, False),
    "g0": ("general_v1", REPO / "data/releases/bench/general-v1.0/manifest.jsonl", "dataset", False, False),
    "c1": ("cs_ggroup_v1", REPO / "data/releases/bench/cs-ggroup-v1.0/manifest.jsonl", "dataset", False, True),
    "c0": ("code_switch_v1_1", REPO / "data/releases/bench/code-switch-v1.1/manifest.jsonl", "train_video_overlap",
           False, True),
    "hf": ("external_v1_1", FINAL / "manifests/hf.jsonl", "dataset", False, False),
}
HYB_CFG_KEY = "deliverable_2026_12_01"
# lexicon thuật ngữ đã gặp / chưa gặp: hỗn hợp train của A0 (ve03a_wise065), như mọi lượt chấm dev
FT_MANIFEST = str(REPO / "data/work/vietnote/corpus/mixtures/conventional_real_cs_local/train.jsonl")


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=REPO, check=True)


def write_subset(dst: Path, keep):
    rows = [r for r in read_jsonl(str(E0)) if r.get("dataset") in keep]
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = [rebase_row(r, dst.parent) for r in rows]
    dst.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    print(f"{dst}: {len(out)} câu, {sum(float(x.get('duration') or 0) for x in out) / 3600:.2f} giờ")


def cmd_prepare(_):
    write_subset(FINAL / "manifests/e0_fresh.jsonl", E0_FRESH)
    write_subset(FINAL / "manifests/hf.jsonl", E0_HF)


def pick_sets(args):
    return [s for s in (args.sets.split(",") if args.sets else SETS)]


def cmd_decode(args):
    name, model_dir = args.system.split("=", 1)
    for s in pick_sets(args):
        out = FINAL / "tokens" / name / f"{s}.jsonl"
        cmd = [PY, "scripts/experiments/decode_vietnote_tokens.py", "--model-dir", model_dir, "--manifest", SETS[s][1],
               "--out", out]
        if args.quantize:
            cmd += ["--quantize", args.quantize]
        run(cmd)


def cmd_suspects(args):
    """Manifest câu nghi của khung (để chạy Whisper). --only-missing: bỏ các câu đã có Whisper ở bất kỳ file nào của bộ
    (vd khung thứ hai chỉ cần Whisper cho phần câu nghi riêng của nó)."""
    for s in pick_sets(args):
        man, all_utts = SETS[s][1], SETS[s][4]
        vn = {r["id"]: r for r in read_jsonl(str(FINAL / "tokens" / args.system / f"{s}.jsonl"))}
        have = set(load_whisper(s)) if args.only_missing else set()
        dst = FINAL / "suspects" / args.system / f"{s}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        keep = [
            # bỏ nhãn tham chiếu: manifest câu nghi chỉ để giải mã, không công cụ nào được chấm bộ sạch từ đây
            rebase_row(r, dst.parent, drop_prefixes=("_", "text"))
            for r in read_jsonl(str(man))
            if r["id"] not in have and (all_utts or whisper_trigger(vn[r["id"]].get("hyp")))
        ]
        dst.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in keep), encoding="utf-8")
        note = f" (bỏ {len(have)} câu đã có Whisper)" if args.only_missing else ""
        print(f"{s}: {len(keep)} câu nghi{note}, {sum(float(x.get('duration') or 0) for x in keep) / 3600:.2f} giờ -> {dst}")


def whisper_paths(s):
    """Mọi file Whisper của bộ s: _all (mọi câu, C1 / C0) và whisper/<khung>/ (câu nghi của từng khung). Whisper chỉ phụ
    thuộc audio và cấu hình Whisper (cùng một cấu hình cho mọi lượt), không phụ thuộc khung, nên các khung dùng chung;
    luật câu nghi của từng khung quyết định câu nào được ghép."""
    return sorted((FINAL / "whisper").glob(f"*/{s}.jsonl"))


def load_whisper(s):
    wh = {}
    for whp in whisper_paths(s):
        wh.update({r["id"]: r for r in read_jsonl(str(whp))})
    return wh


def cmd_bandwidth(args):
    """Băng tần hiệu dụng (scripts/diagnostics/audio_bandwidth.py) cho mọi câu có Whisper, để cổng băng hẹp của hybrid
    (bw_min_khz / tau_w_narrow) chạy như khi chọn cấu hình. Ra final/bandwidth/<set>.jsonl, bỏ qua câu đã có."""
    sys.path.insert(0, str(REPO / "scripts/diagnostics"))
    from audio_bandwidth import bandwidth_khz
    from gipbench.infer.adapters.base import load_audio
    for s in pick_sets(args):
        need = set(load_whisper(s))
        dst = FINAL / "bandwidth" / f"{s}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        have = {r["id"] for r in read_jsonl(str(dst))} if dst.is_file() else set()
        rows = [r for r in read_jsonl(str(SETS[s][1])) if r["id"] in need and r["id"] not in have]
        with open(dst, "a", encoding="utf-8") as f:
            for r in rows:
                x, sr = load_audio(r["_audio_path"], target_sr=16000)
                f.write(json.dumps({"id": r["id"], "bandwidth_khz": round(bandwidth_khz(x, sr), 3)}) + "\n")
        bw = [r["bandwidth_khz"] for r in read_jsonl(str(dst))]
        narrow = sum(b < 5.0 for b in bw if b == b)
        print(f"{s}: {len(need)} câu có Whisper, đo thêm {len(rows)}; băng hẹp (< 5 kHz) {narrow} / {len(bw)} -> {dst}")


def hybrid_cfg():
    return load_hybrid_cfg(preset=HYB_CFG_KEY)


def cmd_fuse(args):
    """Hybrid v2, cấu hình deliverable. --trigger suspects (mặc định, đúng bản triển khai): chỉ ghép câu mà
    whisper_trigger bật, kể cả khi có Whisper cho mọi câu (C1, C0) -> tokens/<system>+hyb. --trigger all: ghép mọi câu có
    Whisper -> tokens/<system>+hyb_all, chỉ để báo kèm (trần khi gọi Whisper cho mọi câu; chỉ có nghĩa ở C1, C0)."""
    cfg = hybrid_cfg()
    for s in pick_sets(args):
        vn = read_jsonl(str(FINAL / "tokens" / args.system / f"{s}.jsonl"))
        wh = load_whisper(s)
        bwp = FINAL / "bandwidth" / f"{s}.jsonl"
        bw = {r["id"]: r["bandwidth_khz"] for r in read_jsonl(str(bwp))} if bwp.is_file() else {}
        out, n_sp, n_miss, n_nobw, n_off, vetoes = [], 0, 0, 0, 0, {}
        for v in vn:
            w = wh.get(v["id"])
            trig = whisper_trigger(v.get("hyp"))
            if w is None or (args.trigger == "suspects" and not trig):
                n_miss += int(w is None and trig)
                n_off += int(w is not None)
                out.append({"id": v["id"], "hyp": v.get("hyp") or ""})
                continue
            n_nobw += int(v["id"] not in bw)
            t, log = fuse_conf_splice(v, w, cfg, bw.get(v["id"]))
            n_sp += int(log["splices"] > 0)
            for k, c in log["vetoes"].items():
                vetoes[k] = vetoes.get(k, 0) + c
            out.append({"id": v["id"], "hyp": t, "splices": log["splices"]})
        dst = FINAL / "tokens" / f"{args.system}+{'hyb' if args.trigger == 'suspects' else 'hyb_all'}" / f"{s}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
        print(f"{s} [trigger {args.trigger}]: {len(wh)} câu có Whisper, {n_off} câu có Whisper nhưng không nghi (giữ "
              f"khung), {n_sp} câu có ghép; chặn {vetoes}; {n_miss} câu nghi thiếu Whisper (giữ nguyên khung) -> {dst}")
        if n_miss:
            print(f"  CẢNH BÁO: còn {n_miss} câu nghi chưa có Whisper ({' / '.join(map(str, whisper_paths(s)))})",
                  file=sys.stderr)
        if n_nobw:
            print(f"  CẢNH BÁO: {n_nobw} câu có Whisper nhưng chưa đo băng tần (chạy bước bandwidth), cổng băng hẹp "
                  f"không áp cho các câu này", file=sys.stderr)


def cmd_router(args):
    """Router R2 (chọn 01/12 trên nửa chọn): câu mà khung VietNote HOẶC Gipformer có token en_like (sau basic_tokens,
    vì Gipformer ra chữ in hoa) -> <system>+hyb; còn lại -> Gipformer. Ra tokens/<system>+router_<gip>/<set>.jsonl."""
    for s in pick_sets(args):
        vn = {r["id"]: r for r in read_jsonl(str(FINAL / "tokens" / args.system / f"{s}.jsonl"))}
        hy = {r["id"]: r for r in read_jsonl(str(FINAL / "tokens" / f"{args.system}+hyb" / f"{s}.jsonl"))}
        gp = {r["id"]: r for r in read_jsonl(str(FINAL / "tokens" / args.gip / f"{s}.jsonl"))}
        out, n_gip = [], 0
        for i, v in vn.items():
            use_gip = r2_use_gipformer(v.get("hyp"), gp[i].get("hyp"))
            n_gip += int(use_gip)
            out.append({"id": i, "hyp": gp[i]["hyp"] if use_gip else hy[i]["hyp"], "src": "gip" if use_gip else "vn+hyb"})
        dst = FINAL / "tokens" / f"{args.system}+router_{args.gip}" / f"{s}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
        print(f"{s}: {n_gip} / {len(out)} câu dùng {args.gip} -> {dst}")


def cmd_score(args):
    """Chấm bằng gipbench.bench.slices, một lượt cho mỗi mốc trong --baseline (vd base,ve03a+hyb) -> scores/<set>/vs_<mốc>.
    Hệ nào thiếu hyps cho bộ đó thì bỏ qua và báo (vd ve03a+hyb_all chỉ có ở C1, C0). Bộ sạch chỉ chấm một lần."""
    systems = args.systems.split(",")
    baselines = args.baseline.split(",")
    for s in pick_sets(args):
        bench, man, by, fresh, _ = SETS[s]
        root = FINAL / "scores" / s
        if fresh and root.is_dir() and any(root.rglob("slices.json")) and not args.force:
            raise SystemExit(f"{s} là bộ sạch và đã chấm một lần ({root}); thêm --force nếu thật sự cần chấm lại")
        avail = []
        for n in systems:
            p = Path(args.hyp_dir[n].format(set=s)) if n in args.hyp_dir else FINAL / "tokens" / n / f"{s}.jsonl"
            if p.is_file():
                avail.append((n, p))
            else:
                print(f"{s}: bỏ qua {n} (không có {p})", file=sys.stderr)
        for b in baselines:
            if b not in dict(avail):
                raise SystemExit(f"{s}: mốc {b} không có hyps")
            cmd = [PY, "-m", "gipbench.bench.slices", "--benchmark", bench, "--manifest", man, "--unit-key", "speaker",
                   "--baseline", b, "--out", root / f"vs_{b.replace('+', '_')}"]
            for n, p in avail:
                cmd += ["--system", f"{n}={p}"]
            if by:
                cmd += ["--by", by]
            for fm in args.ft_manifest or [FT_MANIFEST]:
                cmd += ["--ft-manifest", fm]
            run(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "decode", "suspects", "bandwidth", "fuse", "router", "score"])
    ap.add_argument("--gip", default="gip15", help="hệ Gipformer cho router")
    ap.add_argument("--trigger", choices=["suspects", "all"], default="suspects",
                    help="fuse: suspects = chỉ ghép câu nghi (bản triển khai); all = mọi câu có Whisper (báo kèm)")
    ap.add_argument("--system")
    ap.add_argument("--systems")
    ap.add_argument("--baseline")
    ap.add_argument("--quantize")
    ap.add_argument("--sets", help="tập con của: " + ",".join(SETS))
    ap.add_argument("--hyp", action="append", default=[],
                    help="tên=mẫu đường dẫn hyps có sẵn, có {set} (vd data/.../{set}.jsonl cho kết quả bench cũ)")
    ap.add_argument("--ft-manifest", action="append", default=[])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only-missing", action="store_true", help="suspects: bỏ câu đã có Whisper (dùng chung giữa các khung)")
    args = ap.parse_args()
    args.hyp_dir = dict(h.split("=", 1) for h in args.hyp)
    {"prepare": cmd_prepare, "decode": cmd_decode, "suspects": cmd_suspects, "bandwidth": cmd_bandwidth,
     "fuse": cmd_fuse, "router": cmd_router, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
