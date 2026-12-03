#!/usr/bin/env python3
"""Trộn trọng số model gốc và model fine-tune (WiSE-FT / layer-wise WiSE / task arithmetic).

  python -m gipbench.model.select.interpolate_ckpt --base models/gip15/init_ft.pt --ft exp/e3_ft/epoch-8.pt \
      --alphas 0.3 0.5 0.7 --out-dir exp/e3_ft_wise
  python -m gipbench.model.select.interpolate_ckpt --base models/vietnote78/init.pt --ft exp/ve03/epoch-1.pt \
      --alpha-map "encoder.=0.65,decoder.=0.4,joiner.=0.4" --alphas 0.65 --out-dir exp/wise_layer
  python -m gipbench.model.select.interpolate_ckpt --base models/vietnote78/init.pt \
      --task-vector cs:exp/ve06/epoch-1.pt:0.65 --task-vector region:exp/ve08/epoch-1.pt:0.5 \
      --out-dir exp/task_arith

alpha = 0 là model gốc, 1 là model FT. Mỗi alpha ghi một checkpoint epoch-<N>.pt riêng trong thư mục con
alpha_<a>/ để export-onnx.py dùng được ngay (--epoch N --avg 1 --use-averaged-model 0).
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch


def state(path, keys=("model_avg", "model")) -> Dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in keys:  # mặc định ưu tiên bản trung bình nếu có
        if isinstance(ck, dict) and key in ck and isinstance(ck[key], dict):
            return {k[7:] if k.startswith("module.") else k: v for k, v in ck[key].items()}
    return ck


def parse_alpha_map(spec: str) -> List[Tuple[str, float]]:
    """Parse ``prefix=alpha,...`` sorted by descending prefix length (longest match wins)."""
    items: List[Tuple[str, float]] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --alpha-map entry '{part}'; expected prefix=float")
        prefix, val = part.split("=", 1)
        prefix = prefix.strip()
        if not prefix:
            raise ValueError(f"Empty prefix in --alpha-map entry '{part}'")
        items.append((prefix, float(val.strip())))
    items.sort(key=lambda kv: len(kv[0]), reverse=True)
    return items


def resolve_alpha(key: str, alpha_map: Optional[Sequence[Tuple[str, float]]], default_alpha: float) -> float:
    """Resolve alpha for parameter ``key`` using longest matching prefix, else ``default_alpha``."""
    if alpha_map:
        for prefix, val in alpha_map:
            if key.startswith(prefix):
                return val
    return default_alpha


def _check_shapes(base_sd: Dict, other_sd: Dict, label: str = "ft") -> None:
    bad = [k for k in other_sd if k in base_sd and hasattr(other_sd[k], "shape") and base_sd[k].shape != other_sd[k].shape]
    if bad:
        raise ValueError(f"Khác kích thước ở {len(bad)} tensor cho {label} (vd {bad[0]}): hai model khác vocab/kiến trúc.")


def blend_wise(
    base_sd: Dict,
    ft_sd: Dict,
    alpha: float = 0.5,
    alpha_map: Optional[Sequence[Tuple[str, float]]] = None,
) -> Dict:
    """Blend ``base_sd`` and ``ft_sd`` per tensor using scalar ``alpha`` or prefix ``alpha_map``."""
    _check_shapes(base_sd, ft_sd, "ft")
    out = {}
    for k, v in ft_sd.items():
        if k in base_sd and torch.is_tensor(v) and v.is_floating_point():
            a = resolve_alpha(k, alpha_map, alpha)
            out[k] = (1.0 - a) * base_sd[k].to(v.dtype) + a * v
        else:
            out[k] = v
    return out


def apply_task_vectors(base_sd: Dict, vectors: Sequence[Tuple[str, Dict, float]]) -> Dict:
    """Compute ``theta_0 + sum(w_i * (theta_i - theta_0))`` over floating-point tensors."""
    if not vectors:
        raise ValueError("apply_task_vectors requires at least one (name, state_dict, weight)")
    for name, sd, _ in vectors:
        _check_shapes(base_sd, sd, name)
    out = {}
    for k, base_val in base_sd.items():
        if torch.is_tensor(base_val) and base_val.is_floating_point():
            acc = base_val.clone()
            for _, sd, weight in vectors:
                if k in sd:
                    acc = acc + float(weight) * (sd[k].to(base_val.dtype) - base_val)
            out[k] = acc
        else:
            out[k] = base_val
    return out


def _parse_task_vector_arg(spec: str) -> Tuple[str, str, float]:
    """Parse ``name:path:weight`` (supports Windows drive letters like ``C:\\...``)."""
    name, sep, rest = spec.partition(":")
    if not sep or ":" not in rest:
        raise SystemExit(f"Invalid --task-vector '{spec}'; expected name:path:weight")
    path_str, weight_str = rest.rsplit(":", 1)
    return name.strip(), path_str.strip(), float(weight_str.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", help="checkpoint FT cho WiSE-FT / --alpha-map")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--alpha-map", help="trộn theo tầng: vd 'encoder.=0.65,decoder.=0.4,joiner.=0.4'")
    ap.add_argument("--task-vector", action="append", default=[],
                    help="cộng task vector dạng name:path:weight (lặp được cho nhiều nhánh)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epoch", type=int, default=1, help="số epoch dùng trong tên file xuất")
    ap.add_argument("--ft-key", choices=["auto", "model", "model_avg"], default="auto",
                    help="khoá state dict của checkpoint FT (auto: model_avg nếu có, không thì model). Dùng model để "
                         "khớp với export-onnx --use-averaged-model 0")
    args = ap.parse_args()

    if not args.ft and not args.task_vector:
        raise SystemExit("Cần truyền --ft hoặc ít nhất một --task-vector")

    b = state(args.base)
    keys = ("model_avg", "model") if args.ft_key == "auto" else (args.ft_key,)

    if args.ft:
        f = state(args.ft, keys)
        miss = [k for k in f if k not in b]
        try:
            _check_shapes(b, f, "ft")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

        if args.alpha_map:
            amap = parse_alpha_map(args.alpha_map)
            default_a = args.alphas[0]
            out = blend_wise(b, f, alpha=default_a, alpha_map=amap)
            d = Path(args.out_dir) / "alpha_map"
            d.mkdir(parents=True, exist_ok=True)
            torch.save({"model": out}, d / f"epoch-{args.epoch}.pt")
            (d / "alpha_map.json").write_text(
                json.dumps({"default_alpha": default_a, "alpha_map": amap}, indent=2) + "\n", encoding="utf-8"
            )
            print(f"alpha_map (default={default_a:g}): {len(out)} tensor -> {d}/epoch-{args.epoch}.pt")
        else:
            for a in args.alphas:
                out = blend_wise(b, f, alpha=a)
                d = Path(args.out_dir) / f"alpha_{a:g}"
                d.mkdir(parents=True, exist_ok=True)
                torch.save({"model": out}, d / f"epoch-{args.epoch}.pt")
                print(f"alpha={a:g}: {len(out)} tensor -> {d}/epoch-{args.epoch}.pt")
        if miss:
            print(f"Lưu ý: {len(miss)} tensor chỉ có ở model FT, giữ nguyên.")

    if args.task_vector:
        parsed = [_parse_task_vector_arg(spec) for spec in args.task_vector]
        vectors = [(name, state(path, keys), weight) for name, path, weight in parsed]
        try:
            out = apply_task_vectors(b, vectors)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        d = Path(args.out_dir) / "task_arith"
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"model": out}, d / f"epoch-{args.epoch}.pt")
        recipe = {
            "base": args.base,
            "vectors": [{"name": n, "path": p, "weight": w} for n, p, w in parsed],
        }
        (d / "recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"task_arith ({len(vectors)} vectors): {len(out)} tensor -> {d}/epoch-{args.epoch}.pt")


if __name__ == "__main__":
    main()
