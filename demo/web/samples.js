// Curated code-switch clips with transcripts precomputed by the benchmark runs.
const domains = {
  edu: "Giáo dục",
  finance: "Tài chính",
  tech: "Công nghệ",
  pubadmin: "Hành chính",
  medical: "Y khoa",
};
const boundary = "[^\\p{L}\\p{N}]";

const $ = (id) => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function seconds(value) {
  return `${value.toFixed(1).replace(".", ",")} giây`;
}

function plainReference(tagged) {
  return tagged.replace(/<\/?en>/g, "");
}

// Render the reference with its <en> spans highlighted.
function reference(tagged) {
  const line = element("p", "reference-text");
  let last = 0;
  for (const match of tagged.matchAll(/<en>(.*?)<\/en>/g)) {
    line.append(tagged.slice(last, match.index), element("mark", "term", match[1]));
    last = match.index + match[0].length;
  }
  line.append(tagged.slice(last));
  return line;
}

function escapeRegex(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

// Highlight the terms a system got right, matching whole words case-insensitively.
function transcript(text, terms) {
  const line = element("p", "hyp-text");
  const patterns = [...new Set(terms.map((term) => term.toLowerCase()))]
    .map((term) => term.split(/[^\p{L}\p{N}]+/u).filter(Boolean).map(escapeRegex).join(`${boundary}+`))
    .filter(Boolean)
    .sort((a, b) => b.length - a.length);
  if (!patterns.length) {
    line.textContent = text;
    return line;
  }
  const regex = new RegExp(`(?<![\\p{L}\\p{N}])(?:${patterns.join("|")})(?![\\p{L}\\p{N}])`, "giu");
  let last = 0;
  for (const match of text.matchAll(regex)) {
    line.append(text.slice(last, match.index), element("mark", "term hit", match[0]));
    last = match.index + match[0].length;
  }
  line.append(text.slice(last));
  return line;
}

function score(hits) {
  const correct = hits.filter(Boolean).length;
  const pill = element("span", "score", `${correct}/${hits.length}`);
  pill.dataset.level = correct === hits.length ? "all" : correct ? "some" : "none";
  pill.title = `${correct} trên ${hits.length} lượt thuật ngữ tiếng Anh đúng`;
  return pill;
}

export async function setupShowcase({ onRunLive }) {
  const list = $("sample-list");
  const view = $("sample-view");
  const picker = $("system-picker");
  let data;
  try {
    const response = await fetch("samples/samples.json");
    if (!response.ok) throw new Error(String(response.status));
    data = await response.json();
  } catch {
    view.replaceChildren(element("p", "hint status-error", "Không tải được câu mẫu."));
    return;
  }
  const shown = new Set(data.systems.filter((system) => system.default).map((system) => system.id));
  let current = 0;

  for (const system of data.systems) {
    const label = element("label", "chip");
    const input = element("input");
    input.type = "checkbox";
    input.checked = shown.has(system.id);
    input.addEventListener("change", () => {
      if (input.checked) shown.add(system.id);
      else shown.delete(system.id);
      render();
    });
    label.title = system.detail;
    label.append(input, element("span", "", system.label));
    picker.append(label);
  }

  data.samples.forEach((sample, index) => {
    const item = element("li");
    const button = element("button", "sample-card");
    button.type = "button";
    button.setAttribute("aria-pressed", String(index === current));
    const meta = element("span", "sample-meta");
    meta.append(element("span", "tag", domains[sample.domain] ?? sample.domain), element("span", "", seconds(sample.duration)));
    button.append(meta, element("span", "sample-terms", [...new Set(sample.terms)].join(" · ")));
    button.addEventListener("click", () => {
      current = index;
      for (const [position, other] of [...list.querySelectorAll(".sample-card")].entries()) {
        other.setAttribute("aria-pressed", String(position === current));
      }
      render(true);
    });
    item.append(button);
    list.append(item);
  });

  function render(focus = false) {
    const sample = data.samples[current];
    const head = element("div", "sample-head");
    const title = element("div");
    title.append(
      element("p", "eyebrow", `${domains[sample.domain] ?? sample.domain} · ${sample.dataset}`),
      element("h3", "", `Câu ${current + 1} / ${data.samples.length} · ${seconds(sample.duration)}`),
    );
    const live = element("button", "button secondary", "Chạy trực tiếp câu này");
    live.type = "button";
    live.addEventListener("click", () => onRunLive(sample, plainReference(sample.reference_tagged)));
    head.append(title, live);

    const player = element("audio");
    player.controls = true;
    player.preload = "metadata";
    player.src = sample.audio;

    const ref = element("div", "reference");
    ref.append(element("span", "row-label", "Nhãn tham chiếu"), reference(sample.reference_tagged));

    const rows = element("ol", "system-rows");
    rows.setAttribute("aria-label", "Transcript của từng hệ");
    let divided = false;
    for (const system of data.systems.filter((entry) => shown.has(entry.id))) {
      const result = sample.results[system.id];
      if (system.kind === "hybrid" && !divided) {
        divided = true;
        if (rows.children.length) rows.append(element("li", "group-divider", "Hybrid · cần Whisper large-v3 trên GPU"));
      }
      const row = element("li", "system-row");
      const name = element("div", "system-name");
      name.append(element("strong", "", system.label), element("small", "", system.detail));
      const body = element("div", "system-body");
      const hitTerms = sample.terms.filter((_, position) => result.hits[position]);
      body.append(transcript(result.text, hitTerms));
      const missed = sample.terms.filter((_, position) => !result.hits[position]);
      if (missed.length) {
        const misses = element("p", "misses");
        misses.append(element("span", "", "Trượt:"));
        for (const term of missed) misses.append(element("s", "miss", term));
        body.append(misses);
      }
      if (system.id === "router" && result.route) {
        body.append(element("p", "route", result.route === "gip"
          ? "Router chọn nhánh GipFormer"
          : "Router chọn nhánh ve03a + Whisper (cùng kết quả hybrid v2)"));
      }
      row.append(name, body, score(result.hits));
      rows.append(row);
    }
    if (!rows.children.length) rows.append(element("li", "hint", "Chọn ít nhất một hệ để so sánh."));

    view.replaceChildren(head, player, ref, rows);
    if (focus) view.focus({ preventScroll: true });
  }

  render();
}
