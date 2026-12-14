"use strict";

/* Cliente deliberadamente burro: envia a imagem, recebe identificadores e escores,
   renderiza na ordem recebida. Não recebe vetores de características e não reordena
   nada — a ordem é o resultado do ranking do servidor, e reordenar aqui esconderia
   um erro de ranking do servidor. */

const form = document.getElementById("form");
const file = document.getElementById("file");
const slot = document.getElementById("slot");
const slotHint = document.getElementById("slotHint");
const preview = document.getElementById("preview");
const kInput = document.getElementById("k");
const go = document.getElementById("go");
const note = document.getElementById("note");
const grid = document.getElementById("grid");
const empty = document.getElementById("empty");
const state = document.getElementById("state");
const timing = document.getElementById("timing");
const resultsTitle = document.getElementById("resultsTitle");

const APPROACH_LABEL = { traditional: "tradicional", deep: "profunda" };
const METRIC_LABEL = { cosine: "cosseno", l2: "distância L2" };

let currentPreviewUrl = null;

function currentApproach() {
  return form.querySelector('input[name="approach"]:checked').value;
}

function currentMetric() {
  const checked = form.querySelector('input[name="metric"]:checked');
  return checked ? checked.value : "cosine";
}

function say(message, kind) {
  note.textContent = message || "";
  if (kind) {
    note.dataset.kind = kind;
  } else {
    delete note.dataset.kind;
  }
}

/* --- estado da coleção ---------------------------------------------------- */

async function loadStats() {
  try {
    const response = await fetch("/stats");
    if (!response.ok) throw new Error(String(response.status));
    const data = await response.json();
    const parts = [`${data.n_images} imagens`, `FAISS ${data.faiss_version}`];
    for (const [name, info] of Object.entries(data.approaches || {})) {
      const flag = info.stale ? " obsoleto" : "";
      parts.push(`${APPROACH_LABEL[name] || name} ${info.dim}d ${info.index_type}${flag}`);
    }
    state.textContent = parts.join("   ");
  } catch {
    state.textContent = "estado da coleção indisponível";
  }
}

/* --- seleção da imagem ---------------------------------------------------- */

function showSelection(selected) {
  if (!selected) return;
  if (currentPreviewUrl) {
    URL.revokeObjectURL(currentPreviewUrl);
  }
  currentPreviewUrl = URL.createObjectURL(selected);
  preview.src = currentPreviewUrl;
  preview.hidden = false;
  slotHint.textContent = selected.name;
  say("");
}

file.addEventListener("change", () => showSelection(file.files[0]));

for (const name of ["dragenter", "dragover"]) {
  slot.addEventListener(name, (event) => {
    event.preventDefault();
    slot.classList.add("dragging");
  });
}

for (const name of ["dragleave", "drop"]) {
  slot.addEventListener(name, () => slot.classList.remove("dragging"));
}

slot.addEventListener("drop", (event) => {
  event.preventDefault();
  const dropped = event.dataTransfer.files[0];
  if (dropped) {
    file.files = event.dataTransfer.files;
    showSelection(dropped);
  }
});

for (const radio of form.querySelectorAll('input[name="approach"]')) {
  radio.addEventListener("change", () => {
    document.body.dataset.approach = currentApproach();
  });
}

/* --- consulta ------------------------------------------------------------- */

function plate(result, approach) {
  const item = document.createElement("li");
  item.className = "plate";

  const top = document.createElement("div");
  top.className = "plate-top";
  const rank = document.createElement("span");
  rank.className = "plate-rank";
  rank.textContent = String(result.rank);
  const label = document.createElement("span");
  label.textContent = result.label || "";
  top.append(rank, label);

  // Na abordagem tradicional, a imagem leva à máscara que gerou os descritores:
  // é a evidência de que a segmentação alimenta a representação (RN04).
  const link = document.createElement("a");
  link.href = approach === "traditional"
    ? `/images/${result.id}/segmentation`
    : `/images/${result.id}`;
  link.target = "_blank";
  link.rel = "noopener";
  link.title = approach === "traditional"
    ? "Abrir a máscara de segmentação"
    : "Abrir a imagem original";

  const img = document.createElement("img");
  img.src = result.thumb_url;
  img.alt = result.filename;
  img.loading = "lazy";
  link.append(img);

  const name = document.createElement("p");
  name.className = "plate-name";
  name.textContent = result.filename;
  name.title = result.filename;

  const numericScore = typeof result.score === "number" && Number.isFinite(result.score)
    ? result.score
    : 0;

  const meter = document.createElement("div");
  meter.className = "meter";
  const track = document.createElement("div");
  track.className = "meter-track";
  const fill = document.createElement("div");
  fill.className = "meter-fill";
  fill.style.width = `${Math.max(0, Math.min(1, numericScore)) * 100}%`;
  track.append(fill);
  const value = document.createElement("span");
  value.className = "meter-value";
  value.textContent = numericScore.toFixed(3);
  if (typeof result.distance === "number" && Number.isFinite(result.distance)) {
    meter.title = `score=${numericScore.toFixed(4)} | distância=${result.distance.toFixed(4)}`;
  }
  meter.append(track, value);

  item.append(top, link, name, meter);
  return item;
}

function render(data) {
  grid.replaceChildren();
  const results = Array.isArray(data.results) ? data.results : [];
  const approach = data.approach;
  const metricLabel = METRIC_LABEL[data.metric] || data.metric || "cosseno";
  for (const result of results) {
    grid.append(plate(result, approach));
  }
  resultsTitle.textContent = `Ranking — abordagem ${APPROACH_LABEL[approach] || approach} · ${metricLabel}`;
  const elapsed = typeof data.elapsed_ms === "number" && Number.isFinite(data.elapsed_ms)
    ? `${data.elapsed_ms.toFixed(1)} ms`
    : "";
  timing.textContent = `${results.length} de ${data.k} pedidos   ${elapsed}`.trim();
  empty.hidden = results.length > 0;
  empty.textContent = results.length
    ? ""
    : "Nenhuma imagem recuperada. A coleção pode estar vazia: indexe imagens antes de consultar.";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const selected = file.files[0];
  if (!selected) {
    say("Escolha uma imagem para consultar.", "error");
    return;
  }

  const body = new FormData();
  body.append("image", selected);
  body.append("approach", currentApproach());
  body.append("metric", currentMetric());
  body.append("k", kInput.value);

  go.disabled = true;
  say("Buscando…");
  try {
    const response = await fetch("/search", { method: "POST", body });
    const rawText = await response.text();
    let data = null;
    try {
      data = rawText ? JSON.parse(rawText) : null;
    } catch {
      data = null;
    }

    if (!response.ok) {
      const detail = data && data.detail
        ? data.detail
        : `A consulta falhou (HTTP ${response.status}).`;
      say(detail, "error");
      return;
    }
    if (!data) {
      say("Resposta vazia ou inválida do servidor.", "error");
      return;
    }
    render(data);
    say("");
    loadStats();
  } catch (error) {
    say(`Não foi possível falar com o servidor: ${error.message}`, "error");
  } finally {
    go.disabled = false;
  }
});

loadStats();