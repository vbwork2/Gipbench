"""WSL CUDA batched offline greedy decoder for VietNote checkpoints."""

import argparse
import json
import sys
from pathlib import Path

import sentencepiece as spm
import soundfile as sf
import torch
from lhotse import Fbank, FbankConfig
from torch.nn.utils.rnn import pad_sequence

from beam_search import greedy_search_batch
from finetune import get_model, get_params, get_parser


def _load_audio_16k(path: str):
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if getattr(wav, "ndim", 1) > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        import math
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype("float32")
    return wav


def _build_offline_model(bpe_model: str):
    sp = spm.SentencePieceProcessor(model_file=bpe_model)
    flags = [
        "--num-encoder-layers", "2,2,3,4,3,2",
        "--encoder-dim", "192,256,384,512,384,256",
        "--feedforward-dim", "512,768,1024,1536,1024,768",
        "--decoder-dim", "512",
        "--joiner-dim", "512",
        "--causal", "1",
        "--context-size", "2",
        "--use-transducer", "1",
        "--use-ctc", "0",
        "--chunk-size", "-1",
        "--left-context-frames", "-1",
    ]
    params = get_params()
    params.update(vars(get_parser().parse_args(flags)))
    params.update(vocab_size=sp.get_piece_size(), blank_id=sp.piece_to_id("<blk>"), batch_idx_train=1, max_duration=8)
    model = get_model(params)
    return model, sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--bpe-model", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--batch-seconds", type=float, default=48.0)
    ap.add_argument("--ckpt", action="append", required=True, help="label=/path/to/ckpt.pt")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]

    extractor = Fbank(FbankConfig(num_mel_bins=80))
    feats = {}
    for r in rows:
        wav = _load_audio_16k(r["audio_wsl"])
        feats[r["audio_wsl"]] = torch.as_tensor(extractor.extract(wav, 16000))

    # Group sorted utterances into <= batch_seconds padded batches
    ordered = sorted(rows, key=lambda r: len(feats[r["audio_wsl"]]))
    batches, cur = [], []
    for r in ordered:
        n_fr = len(feats[r["audio_wsl"]])
        if cur and (len(cur) + 1) * (n_fr / 100.0) > args.batch_seconds:
            batches.append(cur)
            cur = []
        cur.append(r)
    if cur:
        batches.append(cur)

    torch.set_num_threads(2)
    model, sp = _build_offline_model(args.bpe_model)
    model = model.cuda().eval()

    for spec in args.ckpt:
        lbl, ckpt_path = spec.split("=", 1)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        hyps = {}
        with torch.inference_mode():
            for b in batches:
                tens = [feats[r["audio_wsl"]] for r in b]
                x = pad_sequence(tens, batch_first=True).cuda()
                lens = torch.tensor([len(t) for t in tens], device="cuda")
                enc, enc_lens = model.forward_encoder(x, lens)
                for r, toks in zip(b, greedy_search_batch(model, enc, enc_lens), strict=True):
                    hyps[r["audio_wsl"]] = sp.decode(toks)
        out_f = args.out_dir / f"{lbl}.jsonl"
        with out_f.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"audio_wsl": r["audio_wsl"], "hyp": hyps[r["audio_wsl"]]}, ensure_ascii=False) + "\n")
        print(f"[DECODE] {lbl}: decoded {len(rows)} utterances -> {out_f}", flush=True)


if __name__ == "__main__":
    main()
