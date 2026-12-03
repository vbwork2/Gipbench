import { decodeAudio, maxBytes, rate, segmentAudio } from "./audio.js";
import { alignSplice } from "./fusion.js";
import { setupShowcase } from "./samples.js";

const $ = (id) => document.getElementById(id);
const fileInput = $("file");
const sampleButton = $("sample");
const player = $("player");
const startButton = $("start");
const stopButton = $("stop");
const choices = [...$("models").querySelectorAll("input")];
const status = $("status");
const comparison = $("comparison");
const progress = $("progress");
const modelConfig = fetch("models.json").then(readJson).catch((error) => ({ error }));
let source;
let pendingSource = 0;
let readingSource = false;
let currentRun;
let playbackUrl;
let wasm;

function readJson(response) {
  if (!response.ok) throw new Error(`Không tải được cấu hình model (${response.status}).`);
  return response.json();
}

function time(samples, precise = false) {
  const tenths = Math.floor(samples / (rate / 10));
  const seconds = Math.floor(tenths / 10);
  const label = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  return precise ? `${label}.${tenths % 10}` : label;
}

function show(message, isError = false) {
  status.textContent = message;
  status.classList.toggle("status-error", isError);
}

function refreshControls() {
  const active = Boolean(currentRun);
  fileInput.disabled = active;
  sampleButton.disabled = active;
  for (const choice of choices) choice.disabled = active;
  startButton.disabled = active || readingSource || !source || !choices.some((choice) => choice.checked);
  stopButton.hidden = !active;
}

function clearResults() {
  comparison.replaceChildren();
  comparison.hidden = true;
  $("timeline").hidden = true;
  $("empty").hidden = false;
}

async function useAudio(getBlob, name, reference) {
  const job = ++pendingSource;
  readingSource = true;
  source = undefined;
  player.pause();
  player.removeAttribute("src");
  player.hidden = true;
  if (playbackUrl) URL.revokeObjectURL(playbackUrl);
  playbackUrl = undefined;
  clearResults();
  $("file-info").textContent = name;
  show("Đang đọc audio…");
  refreshControls();
  try {
    const blob = await getBlob();
    const samples = await decodeAudio(blob);
    if (job !== pendingSource) return;
    source = { samples, parts: segmentAudio(samples), reference };
    playbackUrl = URL.createObjectURL(blob);
    player.src = playbackUrl;
    player.hidden = false;
    $("file-info").textContent = `${name} · ${(samples.length / rate).toFixed(1)} giây`;
    show("Audio đã sẵn sàng. Lần đầu cần tải trọng số của các model đã chọn.");
  } catch (error) {
    if (job === pendingSource) show(error.message, true);
  } finally {
    if (job === pendingSource) {
      readingSource = false;
      refreshControls();
    }
  }
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  fileInput.value = "";
  void useAudio(async () => {
    if (file.size > maxBytes) throw new Error("Tệp vượt giới hạn 50 MB.");
    return file;
  }, file.name);
});

sampleButton.addEventListener("click", () => {
  fileInput.value = "";
  void useAudio(async () => {
    const response = await fetch("sample.mp3");
    if (!response.ok) throw new Error("Không tải được audio mẫu.");
    return response.blob();
  }, "FLEURS · Địa danh nước ngoài",
  "Năm 2002, thành phố Goma bị san bằng bởi núi lửa Nyiragongo. Thảm họa núi lửa phun trào này đã chôn vùi phần lớn thành phố này, đặc biệt là khu vực trung tâm thành phố.");
});

for (const choice of choices) choice.addEventListener("change", refreshControls);

void setupShowcase({
  onRunLive(sample, reference) {
    $("live-title").scrollIntoView({ behavior: "smooth", block: "start" });
    if (currentRun || readingSource) {
      show("Đang phiên âm. Bấm Dừng rồi chọn lại câu mẫu.");
      return;
    }
    fileInput.value = "";
    void useAudio(async () => {
      const response = await fetch(sample.audio);
      if (!response.ok) throw new Error("Không tải được audio của câu mẫu.");
      return response.blob();
    }, `${sample.dataset} · ${sample.upstream_id ?? sample.id}`, reference);
  },
});

startButton.addEventListener("click", async () => {
  const run = { workers: [] };
  currentRun = run;
  refreshControls();
  show("Đang tải bộ giải mã…");
  try {
    const models = await modelConfig;
    if (models.error) throw models.error;
    if (currentRun !== run) return;
    const selected = choices.filter((choice) => choice.checked).map((choice) => choice.value);
    buildTable(run, models, selected, source.parts, source.reference);
    const binary = await loadWasm();
    if (currentRun !== run) return;
    show("Đang tải trọng số model. Lần đầu tải có thể mất vài phút.");
    for (const item of run.workers) {
      item.worker = new Worker(new URL("./asr-worker.js", import.meta.url));
      item.worker.onmessage = ({ data }) => {
        if (currentRun === run) handleWorker(run, item, data);
      };
      item.worker.onerror = (event) => {
        if (currentRun === run) handleWorker(run, item, {
          type: "error", message: event.message || "Không khởi động được bộ giải mã.",
        });
      };
      item.worker.postMessage({ type: "load", model: item.model, wasm: binary });
    }
  } catch (error) {
    if (currentRun === run) finish(run, error.message, true);
  }
});

function loadWasm() {
  wasm ??= fetch("runtime/sherpa-onnx.wasm.gz").then(async (response) => {
    if (!response.ok || !response.body) throw new Error("Không tải được bộ giải mã.");
    return new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }).catch((error) => {
    wasm = undefined;
    throw error;
  });
  return wasm;
}

stopButton.addEventListener("click", () => {
  const run = currentRun;
  if (!run) return;
  const columns = [...run.workers.filter((entry) => !entry.closed), run.hybrid].filter(Boolean);
  for (const item of columns) {
    item.label.textContent = "Đã dừng";
    for (const cell of item.cells.filter((entry) => entry.dataset.state === "pending")) {
      cell.textContent = "Đã dừng";
    }
  }
  finish(run, "Đã dừng phiên âm.");
});

function buildTable(run, models, selected, parts, reference) {
  const table = document.createElement("table");
  const header = table.createTHead().insertRow();
  heading(header, "Thời gian", "col");
  const hybrid = selected.includes("hybrid");
  const hybridBase = models.hybrid?.base ?? "ve02";
  const ids = new Set(hybrid ? [...selected, hybridBase, "whisper"] : selected);
  const entries = new Map();
  for (const id of ids) {
    const model = models[id];
    const label = document.createElement("span");
    label.className = "hint";
    label.textContent = "Đang chờ tải";
    if (selected.includes(id)) heading(header, model.label, "col").append(label);
    const item = { model, cells: [], finals: [], label, processed: 0, started: false, closed: false };
    entries.set(id, item);
    if (id !== "hybrid") run.workers.push(item);
  }
  if (hybrid) {
    run.hybrid = entries.get("hybrid");
    run.hybrid.base = entries.get(hybridBase);
    run.hybrid.donor = entries.get("whisper");
  }
  const body = table.createTBody();
  for (const part of parts) {
    const row = body.insertRow();
    const title = heading(row, "", "row");
    const seek = document.createElement("button");
    seek.type = "button";
    seek.className = "seek";
    seek.textContent = `${time(part.from, true)} – ${time(part.to, true)}`;
    seek.addEventListener("click", () => {
      player.currentTime = part.from / rate;
      void player.play().catch(() => {});
    });
    title.append(seek);
    for (const id of selected) {
      const item = entries.get(id);
      const cell = row.insertCell();
      cell.className = "part";
      cell.dataset.state = "pending";
      cell.textContent = "Đang chờ";
      item.cells.push(cell);
    }
  }
  comparison.replaceChildren(table);
  if (reference) {
    const caption = table.createCaption();
    caption.textContent = `Transcript tham chiếu · ${reference}`;
  }
  progress.max = source.samples.length;
  progress.value = 0;
  $("elapsed").textContent = `0:00 / ${time(source.samples.length)}`;
  $("timeline").hidden = false;
  $("empty").hidden = true;
  comparison.hidden = false;
}

function heading(row, label, scope) {
  const cell = document.createElement("th");
  cell.scope = scope;
  cell.textContent = label;
  row.append(cell);
  return cell;
}

function handleWorker(run, item, data) {
  if (item.closed) return;
  const cell = item.cells[data.index];
  switch (data.type) {
    case "loading":
      item.label.textContent = `Đang tải tệp ${data.file}/${data.total}${data.progress ? ` · ${data.progress}` : ""}`;
      break;
    case "ready":
      item.label.textContent = item.model.mode === "online" ? "Streaming" : "Theo đoạn";
      show("Đang phiên âm. Mỗi model bắt đầu khi đã tải đủ trọng số.");
      const copy = source.samples.slice();
      item.worker.postMessage({ type: "run", samples: copy, parts: source.parts }, [copy.buffer]);
      break;
    case "active":
      if (cell) cell.textContent = item.model.mode === "online" ? "Đang nghe…" : "Chờ hết đoạn…";
      break;
    case "partial":
      if (cell) {
        cell.dataset.state = "partial";
        cell.textContent = data.text;
      }
      break;
    case "final":
      item.finals[data.index] = data.text;
      if (cell) showFinal(cell, data.text);
      break;
    case "progress":
      item.processed = data.samples;
      updateProgress(run);
      break;
    case "done":
      closeWorker(item);
      item.label.textContent = "Hoàn tất";
      updateProgress(run);
      break;
    case "error":
      closeWorker(item);
      item.error = true;
      item.errorMessage = data.message;
      item.label.textContent = "Lỗi";
      for (const pending of item.cells.filter((entry) => ["pending", "partial"].includes(entry.dataset.state))) {
        pending.dataset.state = "error";
        pending.textContent = data.message;
      }
      updateProgress(run);
      break;
  }
  updateHybrid(run.hybrid, item, data);
  if (run.workers.every((entry) => entry.closed)) {
    const errors = run.workers.filter((entry) => entry.error).length;
    finish(run, errors ? "Có bộ giải mã gặp lỗi. Xem chi tiết trong bảng transcript." : "Đã phiên âm xong. Bấm mốc thời gian để nghe lại.", Boolean(errors));
  }
}

function showFinal(cell, text) {
  cell.dataset.state = text ? "final" : "silent";
  cell.textContent = text || "Không có lời nói";
}

function updateHybrid(hybrid, item, data) {
  if (!hybrid || (item !== hybrid.base && item !== hybrid.donor)) return;
  if (hybrid.base.error || hybrid.donor.error) {
    const failed = hybrid.base.error ? hybrid.base : hybrid.donor;
    hybrid.label.textContent = "Lỗi";
    for (const cell of hybrid.cells.filter((entry) => ["pending", "partial"].includes(entry.dataset.state))) {
      cell.dataset.state = "error";
      cell.textContent = `${failed.model.label} · ${failed.errorMessage}`;
    }
    return;
  }
  if (data.type === "loading") {
    if (item === hybrid.donor || hybrid.donor.started) {
      hybrid.label.textContent = `${item.model.label} · ${item.label.textContent}`;
    }
  } else if (data.type === "ready") {
    item.started = true;
  } else if (data.type === "active") {
    if (hybrid.donor.started && hybrid.base.started) hybrid.label.textContent = "Đang ghép theo đoạn";
    const cell = hybrid.cells[data.index];
    if (cell.dataset.state === "pending") cell.textContent = "Đang nghe…";
  } else if (data.type === "partial" && item === hybrid.base) {
    const cell = hybrid.cells[data.index];
    cell.dataset.state = "partial";
    cell.textContent = data.text;
  } else if (data.type === "final") {
    const { index } = data;
    const base = hybrid.base.finals[index];
    const donor = hybrid.donor.finals[index];
    if (base !== undefined && donor !== undefined) {
      showFinal(hybrid.cells[index], alignSplice(base, donor));
    } else if (base !== undefined) {
      const cell = hybrid.cells[index];
      cell.dataset.state = "partial";
      cell.textContent = base || "Đang chờ Whisper Tiny…";
    }
  } else if (data.type === "done" && hybrid.base.closed && hybrid.donor.closed) {
    hybrid.label.textContent = "Hoàn tất";
  }
}

function updateProgress(run) {
  const running = run.workers.filter((item) => !item.error);
  if (running.length) progress.value = Math.min(...running.map((item) => item.processed));
  $("elapsed").textContent = `${time(progress.value)} / ${time(source.samples.length)}`;
}

function closeWorker(item) {
  item.worker?.terminate();
  item.closed = true;
}

function finish(run, message, error = false) {
  for (const item of run.workers) closeWorker(item);
  currentRun = undefined;
  show(message, error);
  refreshControls();
}
