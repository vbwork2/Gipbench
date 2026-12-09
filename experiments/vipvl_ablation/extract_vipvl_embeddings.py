"""Method 2 (M2): Offline ViP-VL Embedding Extraction Script.

Loads `khanhld/vip-vl-base-vie` strictly offline in eval() + torch.no_grad() mode,
computes 80-dim log-Mel fbank normalized with `global_cmvn`, applies Statistics Pooling
(temporal mean + std -> 1024 dim) over upper layers 9-12, and saves deterministic
embeddings to outputs/vipvl_ablation/embeddings/{split}.parquet.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vipvl_ablation.vipvl_encoder import load_vipvl_encoder
from models.backbone_loader import load_audio_16k
from probing.data_utils import load_experiment_config, load_split


def extract_split_embeddings(
    encoder,
    rows: List[Dict[str, Any]],
    out_parquet: Path,
    out_npz: Optional[Path] = None,
) -> Path:
    records: List[Dict[str, Any]] = []
    emb_list: List[np.ndarray] = []
    utt_ids: List[str] = []

    for r in rows:
        wav = load_audio_16k(REPO_ROOT / r["audio"])
        emb = encoder.extract_utterance_embedding(wav)  # (1024,)
        emb_list.append(emb)
        utt_ids.append(str(r["id"]))
        records.append(
            {
                "utterance_id": str(r["id"]),
                "stratum": str(r.get("stratum", "")),
                "region": str(r.get("region", "unk")),
                "speaker": str(r.get("speaker", "")),
                "speaker_cluster": str(r.get("speaker_cluster", r.get("speaker", ""))),
                "duration": float(r.get("duration", 0.0)),
            }
        )

    emb_mat = np.stack(emb_list, axis=0).astype(np.float32) if emb_list else np.zeros((0, 1024), dtype=np.float32)
    meta_df = pd.DataFrame(records)
    emb_cols = [f"emb_{i}" for i in range(emb_mat.shape[1])]
    emb_df = pd.DataFrame(emb_mat, columns=emb_cols)
    full_df = pd.concat([meta_df, emb_df], axis=1)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(out_parquet, index=False)

    if out_npz is not None:
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(out_npz),
            utterance_id=np.array(utt_ids),
            embeddings=emb_mat,
        )
    return out_parquet


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--repo-id", type=str, default="khanhld/vip-vl-base-vie")
    parser.add_argument("--local-dir", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "probing", "test"])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/vipvl_ablation/embeddings")
    parser.add_argument("--save-npz", action="store_true", default=False)
    parser.add_argument("--max-utts", type=int, default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=[9, 10, 11, 12])
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config)
    splits_dir = REPO_ROOT / cfg["splits"]["output_dir"]
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    encoder = load_vipvl_encoder(
        repo_id=args.repo_id,
        local_dir=args.local_dir,
        device=dev,
        upper_layers=tuple(int(x) for x in args.layers),
    )

    summary: Dict[str, Any] = {"repo_id": args.repo_id, "layers": list(args.layers), "splits": {}}
    for sp_name in args.splits:
        sp_path = splits_dir / f"{sp_name}.jsonl"
        rows = load_split(sp_path)
        if args.max_utts is not None:
            vi_r = [r for r in rows if r.get("stratum") == "S_VI_ACCENT"][: max(1, args.max_utts // 2)]
            other_r = [r for r in rows if r.get("stratum") != "S_VI_ACCENT"][: max(1, args.max_utts - len(vi_r))]
            rows = vi_r + other_r
        out_pq = args.out_dir / f"{sp_name}.parquet"
        out_npz = (args.out_dir / f"{sp_name}.npz") if args.save_npz else None
        extract_split_embeddings(encoder, rows, out_pq, out_npz=out_npz)
        summary["splits"][sp_name] = {"num_utts": len(rows), "parquet": str(out_pq)}
        print(f"[ViP-VL] Extracted {len(rows)} embeddings for {sp_name} -> {out_pq}")

    (args.out_dir / "extraction_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
