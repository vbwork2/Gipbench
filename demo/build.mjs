import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { access, copyFile, cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const demo = fileURLToPath(new URL(".", import.meta.url));
const repo = join(demo, "..");
const local = process.argv.includes("--local-models");
const output = local ? join(demo, ".runtime", "local") : join(demo, ".vercel", "output");
const site = join(output, "static");
const assets = join(demo, ".runtime");
const runtime = join(site, "runtime");

async function download(url, target, sha256) {
  let bytes = await readFile(target).catch((error) => {
    if (error.code !== "ENOENT") throw error;
  });
  if (!bytes) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Download failed (${response.status}): ${url}`);
    bytes = Buffer.from(await response.arrayBuffer());
  }
  if (createHash("sha256").update(bytes).digest("hex") !== sha256) {
    throw new Error(`Incorrect SHA-256: ${target}`);
  }
  await writeFile(target, bytes);
}

// Start from an empty site so files removed from web/ (e.g. swapped samples) are not deployed again.
await rm(site, { recursive: true, force: true });
await mkdir(runtime, { recursive: true });
await mkdir(assets, { recursive: true });
await cp(join(demo, "web"), site, { recursive: true });

const archive = join(assets, "sherpa_onnx_web-2.0.1.tar.gz");
const wrapper = join(assets, "sherpa-onnx-asr.js");
await download("https://pub.dev/api/archives/sherpa_onnx_web-2.0.1.tar.gz", archive,
  "38dce9890b22227c4a18c35cd09205435efcad6bd3ef788f9065673385a967dc");
await download("https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v2.0.1/wasm/asr/sherpa-onnx-asr.js", wrapper,
  "fff0b2059f4e203d8d3c9fc4af997d146e724236c081b9f5af1e5df05c5a421b");
const archiveFiles = ["LICENSE", "assets/sherpa-onnx-wasm-web.js", "assets/sherpa-onnx-wasm-web.wasm"];
const extracted = await Promise.all(archiveFiles.map((file) => access(join(assets, file)).then(() => true, () => false)));
if (!extracted.every(Boolean)) execFileSync("tar", ["-xf", archive, "-C", assets, ...archiveFiles]);
await copyFile(wrapper, join(runtime, basename(wrapper)));
await copyFile(join(assets, "LICENSE"), join(runtime, "LICENSE"));
await copyFile(join(assets, "assets", "sherpa-onnx-wasm-web.js"), join(runtime, "sherpa-onnx-wasm-web.js"));
const wasm = await readFile(join(assets, "assets", "sherpa-onnx-wasm-web.wasm"));
await writeFile(join(runtime, "sherpa-onnx.wasm.gz"), gzipSync(wasm, { level: 9 }));

const names = {
  encoder: "encoder.int8.onnx",
  decoder: "decoder.int8.onnx",
  joiner: "joiner.int8.onnx",
  tokens: "tokens.txt",
};

const baseUrl = "https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming/resolve/69eec0a86fef25639996813d3e10fbe656659650";
const gipUrl = "https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt/resolve/dd9227dcd8705c13f33bdbe59728d546ab94480f";
const whisperUrl = "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny/resolve/65176e2";
const whisperSource = process.env.VIETNOTE_DEMO_WHISPER_DIR;
const localFiles = (folder) => Object.fromEntries(Object.entries(names).map(([key, name]) => [key, `weights/${folder}/${name}`]));
const publicFiles = (url, prefix = "") => Object.fromEntries(Object.entries(names).map(
  ([key, name]) => [key, `${url}/${key === "tokens" ? "" : prefix}${name}`],
));
const models = {
  base: { label: "VietNote gốc", mode: "online", files: local ? localFiles("base") : publicFiles(baseUrl, "streaming/int8/") },
  ve03a: { label: "VietNote ve03a", mode: "online", files: localFiles("ve03a") },
  ve02: { label: "VietNote ve02", mode: "online", files: localFiles("ve02") },
  gip15: {
    label: "GipFormer 1.5",
    mode: "offline",
    lowercase: true,
    files: local ? localFiles("gip15") : publicFiles(gipUrl),
  },
  hybrid: { label: "Hybrid · ve03a + Whisper Tiny", mode: "hybrid", base: "ve03a" },
  whisper: {
    label: "Whisper Tiny",
    mode: "whisper",
    files: {
      encoder: `${whisperUrl}/tiny-encoder.int8.onnx`,
      decoder: `${whisperUrl}/tiny-decoder.int8.onnx`,
      tokens: `${whisperUrl}/tiny-tokens.txt`,
    },
  },
};

const streamingExport = (run) => join(repo, "data", "work", "vietnote", "runs", run, "confirm", "export", "streaming");
const modelSources = {
  ve03a: process.env.VIETNOTE_VE03A_STREAMING_DIR || streamingExport("ve03a_wise065"),
  ve02: process.env.VIETNOTE_VE02_STREAMING_DIR || streamingExport("ve02_ep1_avg_wise065"),
};
if (local) {
  modelSources.base = join(repo, "models", "vietnote78", "streaming", "int8");
  modelSources.gip15 = join(repo, "models", "gip15");
}
for (const [id, dir] of Object.entries(modelSources)) {
  for (const [key, target] of Object.entries(models[id].files)) {
    const source = id === "base" && key === "tokens"
      ? join(repo, "models", "vietnote78", names[key])
      : join(dir, names[key]);
    await mkdir(join(site, "weights", id), { recursive: true });
    await copyFile(source, join(site, target));
  }
}
if (local && whisperSource) {
  const target = join(site, "weights", "whisper");
  await mkdir(target, { recursive: true });
  for (const [key, url] of Object.entries(models.whisper.files)) {
    const file = basename(url);
    await copyFile(join(whisperSource, file), join(target, file));
    models.whisper.files[key] = `weights/whisper/${file}`;
  }
}
await writeFile(join(site, "models.json"), JSON.stringify(models, null, 2));
const config = {
  version: 3,
  routes: [
    { src: "/runtime/sherpa-onnx[.]wasm[.]gz", headers: { "Content-Type": "application/octet-stream" }, continue: true },
    { src: "/weights/(ve02|ve03a)/(.*)", headers: { "Cache-Control": "public, max-age=86400" }, continue: true },
    { handle: "filesystem" },
  ],
};
await writeFile(join(output, "config.json"), JSON.stringify(config, null, 2));
console.log(`Demo ready at ${site}`);
