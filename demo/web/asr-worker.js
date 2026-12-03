importScripts("runtime/sherpa-onnx-wasm-web.js", "runtime/sherpa-onnx-asr.js");

const rate = 16000;
const frameSize = rate / 10;
const tailPadding = new Float32Array(10560);
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
// GipFormer's vocabulary is upper case only; show it like the other models.
const resultText = (recognizer, stream) => {
  const text = recognizer.getResult(stream).text.trim();
  return self.lowercase ? text.toLowerCase() : text;
};

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      self.recognizer = await loadRecognizer(data.model, data.wasm);
      self.mode = data.model.mode;
      self.lowercase = Boolean(data.model.lowercase);
      postMessage({ type: "ready" });
    } else if (data.type === "run") {
      await transcribe(data.samples, data.parts);
      postMessage({ type: "done" });
    }
  } catch (error) {
    console.error(error);
    postMessage({ type: "error", message: error.message || String(error) });
  }
};

async function loadRecognizer(model, wasmBinary) {
  const runtime = await SherpaOnnx({ wasmBinary });
  const files = Object.entries(model.files);
  const paths = {};
  for (const [index, [part, url]] of files.entries()) {
    const loading = { type: "loading", file: index + 1, total: files.length };
    postMessage(loading);
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Không tải được trọng số (${response.status})`);
    }
    const path = `/${url.split("/").at(-1)}`;
    runtime.FS.writeFile(path, await readModel(response, loading), { canOwn: true });
    paths[part] = path;
  }

  const whisper = model.mode === "whisper";
  const modelConfig = {
    tokens: paths.tokens,
    provider: "cpu",
    numThreads: 1,
  };
  if (whisper) {
    modelConfig.whisper = { encoder: paths.encoder, decoder: paths.decoder, language: "vi", task: "transcribe" };
  } else {
    modelConfig.transducer = { encoder: paths.encoder, decoder: paths.decoder, joiner: paths.joiner };
  }
  const config = {
    modelConfig,
    featConfig: { sampleRate: rate, featureDim: 80 },
    decodingMethod: whisper ? "greedy_search" : "modified_beam_search",
    maxActivePaths: 4,
  };
  const recognizer = model.mode === "online"
    ? createOnlineRecognizer(runtime, config)
    : new OfflineRecognizer(config, runtime);
  if (!recognizer.handle) throw new Error("Không khởi tạo được model");

  // The recognizer owns its model data after construction.
  for (const path of Object.values(paths)) runtime.FS.unlink(path);
  return recognizer;
}

async function readModel(response, loading) {
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const totalBytes = Number(response.headers.get("content-length"));
  let received = 0;
  let reported = -1;
  const tracked = response.body.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      received += chunk.length;
      const loaded = totalBytes ? Math.min(100, Math.floor(received / totalBytes * 100)) : Math.floor(received / 1_000_000);
      if (loaded !== reported) {
        reported = loaded;
        postMessage({ ...loading, progress: `${loaded}${totalBytes ? "%" : " MB"}` });
      }
      controller.enqueue(chunk);
    },
  }));
  return new Uint8Array(await new Response(tracked).arrayBuffer());
}

async function transcribe(samples, parts) {
  const started = performance.now();
  const recognizer = self.recognizer;
  try {
    for (const [index, { from, to }] of parts.entries()) {
      const stream = recognizer.createStream();
      let previous = "";
      try {
        postMessage({ type: "active", index });
        if (self.mode === "online") {
          for (let offset = from; offset < to; offset += frameSize) {
            const end = Math.min(offset + frameSize, to);
            await delay(Math.max(0, started + (end / rate) * 1000 - performance.now()));
            stream.acceptWaveform(rate, samples.subarray(offset, end));
            while (recognizer.isReady(stream)) recognizer.decode(stream);
            const text = resultText(recognizer, stream);
            if (text && text !== previous) {
              postMessage({ type: "partial", index, text });
              previous = text;
            }
            postMessage({ type: "progress", samples: end });
          }
          // The streaming encoder needs right context to emit the last tokens.
          stream.acceptWaveform(rate, tailPadding);
          stream.inputFinished();
          while (recognizer.isReady(stream)) recognizer.decode(stream);
        } else {
          await delay(Math.max(0, started + (to / rate) * 1000 - performance.now()));
          stream.acceptWaveform(rate, samples.subarray(from, to));
          recognizer.decode(stream);
          postMessage({ type: "progress", samples: to });
        }
        postMessage({ type: "final", index, text: resultText(recognizer, stream) });
      } finally {
        stream.free();
      }
    }
  } finally {
    recognizer.free();
  }
}
