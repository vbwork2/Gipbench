#!/usr/bin/env python3
"""Router R2 trên một nửa dev (configs/research/pro/router.yaml): dựng hyps hybrid v2 (cấu hình deliverable của
hybrid_conf_splice.yaml, có thể kèm biến thể tau_w_en), hyps R2 (gipbench.infer.router), rồi chấm bằng
gipbench.bench.slices (strict_v1, catalog train-v1, cụm speaker_cluster, 1000 vòng, seed 0) với mốc ve03a_hyb.

  python scripts/experiments/router_dev_eval.py --manifest data/work/vietnote/pro/dev/dev_v2_vi_report.jsonl \
      --vn data/work/vietnote/pro/tokens/ve03a/dev_v2_vi.jsonl \
      --gip data/work/vietnote/pro/tokens/gip15/dev_v2_vi_report.jsonl \
      --wh data/work/vietnote/pro/whisper/dev_v2_vi_words.jsonl \
      --base data/work/vietnote/pro/tokens/base/dev_v2_vi.jsonl --alt-tau-w-en null \
      --out data/work/vietnote/pro/hybrid_v2/router/dev_v2_vi_report

Nửa báo cáo chỉ đọc MỘT lần (luật L1); script từ chối ghi đè thư mục đã có slices.json trừ khi có --force.
Như lượt chọn, không truyền băng tần (dev ViMD là băng rộng). Mặc định --trigger suspects: chỉ ghép câu nghi
(gipbench.infer.hybrid.whisper_trigger), đúng như bản triển khai và chấm cuối; thêm dòng ve03a_hyb_all (ghép mọi câu)
chỉ để báo kèm.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pro_final_eval import PY, hybrid_cfg  # noqa: E402

from gipbench.core.manifest import read_jsonl  # noqa: E402
from gipbench.core.paths import REPO  # noqa: E402
from gipbench.infer.hybrid import fuse_conf_splice, whisper_trigger  # noqa: E402
from gipbench.infer.router import r2_use_gipformer  # noqa: E402

FT_MANIFEST = "data/work/vietnote/corpus/mixtures/conventional_real_cs_local/train.jsonl"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--vn", required=True, help="tokens VietNote ve03a (có token info)")
    ap.add_argument("--gip", required=True, help="tokens Gipformer 1.5 INT8")
    ap.add_argument("--wh", required=True, help="Whisper có word timestamps")
    ap.add_argument("--base", help="tokens VietNote Base (để báo cổng token Latin <= Base + 0,5)")
    ap.add_argument("--alt-tau-w-en", action="append", default=[], help="biến thể tau_w_en thêm (null = tắt)")
    ap.add_argument("--trigger", choices=["suspects", "all"], default="suspects",
                    help="suspects (bản triển khai): chỉ ghép câu mà whisper_trigger bật; all: ghép mọi câu (cách quét cũ)")
    ap.add_argument("--by", default="region")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "slices.json").is_file() and not args.force:
        raise SystemExit(f"{out} đã chấm (nửa báo cáo chỉ đọc một lần); thêm --force nếu thật sự cần")
    out.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in read_jsonl(args.manifest)]
    vn = {r["id"]: r for r in read_jsonl(args.vn)}
    gp = {r["id"]: r for r in read_jsonl(args.gip)}
    wh = {r["id"]: r for r in read_jsonl(args.wh)}
    miss = {k: sum(i not in m for i in ids) for k, m in (("vn", vn), ("gip", gp), ("wh", wh))}
    if any(miss.values()):
        raise SystemExit(f"thiếu hyps: {miss}")

    def write(name, hyps):
        p = out / f"{name}.jsonl"
        p.write_text("".join(json.dumps({"id": i, "hyp": hyps[i]}, ensure_ascii=False) + "\n" for i in ids),
                     encoding="utf-8")
        return p

    cfg = hybrid_cfg()
    variants = [("ve03a_hyb", cfg.get("tau_w_en"), args.trigger)]
    for a in args.alt_tau_w_en:
        t = None if a.lower() in ("null", "none") else float(a)
        variants.append((f"ve03a_hyb_{'null' if t is None else a}", t, args.trigger))
    if args.trigger == "suspects":  # báo kèm: cùng cấu hình nhưng ghép mọi câu (Whisper cho mọi câu)
        variants.append(("ve03a_hyb_all", cfg.get("tau_w_en"), "all"))
    trig = {i: whisper_trigger(vn[i].get("hyp")) for i in ids}
    hyb, info = {}, {"cfg": {k: v for k, v in cfg.items()}, "trigger": args.trigger,
                     "whisper_triggered": sum(trig.values()), "variants": {}}
    for name, tau, mode in variants:
        c = dict(cfg)
        c["tau_w_en"] = tau
        h = {i: (fuse_conf_splice(vn[i], wh[i], c)[0] if mode == "all" or trig[i] else vn[i]["hyp"]) for i in ids}
        hyb[name] = h
        info["variants"][name] = {"tau_w_en": tau, "trigger": mode,
                                  "spliced_utts": sum(h[i] != vn[i]["hyp"] for i in ids),
                                  "differs_from_ve03a_hyb": sum(h[i] != hyb["ve03a_hyb"][i] for i in ids)}
    use_gip = {i: r2_use_gipformer(vn[i].get("hyp"), gp[i].get("hyp")) for i in ids}
    r2 = {i: (gp[i]["hyp"] if use_gip[i] else hyb["ve03a_hyb"][i]) for i in ids}
    info["r2_to_gipformer"] = sum(use_gip.values())
    info["n"] = len(ids)

    systems = [("ve03a_hyb", write("ve03a_hyb", hyb["ve03a_hyb"])), ("ve03a", args.vn)]
    if args.base:
        systems.append(("base", args.base))
    systems += [("R2", write("R2", r2)), ("gip15", args.gip)]
    for name, _, _ in variants[1:]:
        systems.append((name, write(name, hyb[name])))
    (out / "router_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "cfg"}, ensure_ascii=False))

    cmd = [PY, "-m", "gipbench.bench.slices", "--manifest", args.manifest, "--profile", "gipbench_strict_v1",
           "--catalog", str(REPO / "data/releases/catalog/train-v1/catalog.tsv"), "--unit-key", "speaker_cluster",
           "--iters", "1000", "--seed", "0", "--baseline", "ve03a_hyb", "--ft-manifest", FT_MANIFEST, "--out", str(out)]
    for name, p in systems:
        cmd += ["--system", f"{name}={p}"]
    if args.by:
        cmd += ["--by", args.by]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


if __name__ == "__main__":
    main()
