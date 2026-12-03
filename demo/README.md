# VietNote comparison demo

The page has two parts.

- **Code-switch samples.** Ten Vietnamese-English clips from C1 (G-Group, CC BY-NC 4.0) and the unseen-video slice of C0 (ViMedCSS, CC BY 4.0), with transcripts precomputed by nine systems in the benchmark runs. `tools/curate_cs_samples.py` picks the clips with a fixed rule and writes `web/samples/` plus a shortlist, `tools/cs_candidates.tsv`. Run it from the repository root with `py -3.11 demo/tools/curate_cs_samples.py`. It reads only C1 and C0, never the dev or E0 sets.
- **Live comparison.** The rest of this README describes it.

This static demo runs Sherpa-ONNX 2.0.1 in browser workers. Audio stays on the device. The VietNote models decode 100 ms frames as the file is replayed. GipFormer 1.5 uses its offline export on the same completed segments. Segment boundaries favor low-energy points in the audio.

Hybrid Align & Splice combines ve03a's streaming output with multilingual Whisper Tiny INT8 at each segment boundary. The browser adaptation uses lexical alignment and English-span replacement. The benchmark hybrids used Whisper Large-v3 with offline exports. The browser hybrid downloads Whisper Tiny only when selected.

## Build

Run from this directory with Node.js 22 or newer and `tar` on PATH.

```powershell
node build.mjs
py -m http.server 8080 --bind 127.0.0.1 --directory .vercel/output/static
```

The build uses the local INT8 streaming exports of `ve03a_wise065` and `ve02_ep1_avg_wise065`. Set `VIETNOTE_VE03A_STREAMING_DIR` or `VIETNOTE_VE02_STREAMING_DIR` to override their paths. The browser hybrid uses ve03a as its base. The two public baselines load from their pinned Hugging Face revisions. `node build.mjs --local-models` creates a separate offline test bundle under `.runtime/local/static` using the same baseline models from the repository's local model directory.

## Deploy

Link this directory to a Vercel project, then deploy the generated Build Output API directory.

```powershell
npx.cmd vercel link
npx.cmd vercel deploy --prebuilt --prod
```

## Credits

- Based on [VietNote ASR](https://github.com/kaisye/vietnote-asr). The ve02 and ve03a models are based on the Apache-2.0 VietNote checkpoint.
- [GipFormer 1.5](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) by G-Group AI Lab, MIT.
- Audio sample from [Google FLEURS](https://huggingface.co/datasets/google/fleurs), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo uses the MP3 distributed by VietNote ASR.
- Code-switch clips from the [G-Group AI Lab test sets](https://huggingface.co/g-group-ai-lab), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), and [ViMedCSS](https://huggingface.co/datasets/tensorxt/ViMedCSS), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx), Apache-2.0.
- [Whisper](https://github.com/openai/whisper), MIT, with the [Sherpa-ONNX Tiny export](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny).
