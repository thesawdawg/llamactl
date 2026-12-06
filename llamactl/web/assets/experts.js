// LMT1 is a little-endian header followed by a rectangular array of u64 counts.
const headerBytes = 12;
const maxCells = 1_000_000;

export function summarizeTrace(buffer, layerLimit) {
  const view = new DataView(buffer);
  if (view.byteLength < headerBytes || view.getUint32(0, true) !== 0x31544d4c) {
    throw new Error("Expected an LMT1 trace.");
  }
  const layers = view.getUint32(4, true);
  const experts = view.getUint32(8, true);
  if (!layers || !experts || layers > layerLimit || layers * experts > maxCells) {
    throw new Error("Trace dimensions do not fit the selected model or format limits.");
  }
  if (view.byteLength !== headerBytes + layers * experts * 8) {
    throw new Error("File size does not match the trace dimensions.");
  }
  const rows = [];
  let offset = headerBytes;
  for (let layer = 0; layer < layers; layer++) {
    let selections = 0n;
    let observed = 0;
    for (let expert = 0; expert < experts; expert++, offset += 8) {
      const count = view.getBigUint64(offset, true);
      selections += count;
      if (count > 0n) observed++;
    }
    rows.push([`${layer}`, `${selections}`, `${observed}/${experts}`]);
  }
  if (!rows.some(([, selections]) => selections !== "0")) throw new Error("No expert selections recorded.");
  return rows;
}

export function initExpertUsage() {
  const panel = document.getElementById("expert-usage");
  const input = document.getElementById("expert-file");
  const status = document.getElementById("expert-status");
  const table = document.getElementById("expert-table");
  const body = table.tBodies[0];
  let model = null;
  let layers = 0;
  let revision = 0;

  function clear() {
    table.hidden = true;
    body.replaceChildren();
  }

  input.addEventListener("change", async () => {
    const current = ++revision;
    clear();
    const file = input.files[0];
    status.textContent = file ? "Reading trace…" : "No trace open.";
    if (!file || !layers) return;
    try {
      if (file.size > headerBytes + maxCells * 8) throw new Error("Trace file exceeds the size limit.");
      const buffer = await file.arrayBuffer();
      if (current !== revision) return;
      const rows = summarizeTrace(buffer, layers);
      const fragment = document.createDocumentFragment();
      for (const values of rows) {
        const row = document.createElement("tr");
        values.forEach((value, index) => {
          const cell = row.insertCell();
          cell.textContent = value;
          if (index) cell.className = "num";
        });
        fragment.append(row);
      }
      body.append(fragment);
      table.hidden = false;
      status.textContent = `Opened ${file.name} · ${rows.length} layer rows.`;
    } catch (error) {
      if (current === revision) status.textContent = `Could not open trace: ${error.message}`;
    }
  });

  return (nextModel, nextLayers) => {
    if (nextModel === model && nextLayers === layers) return;
    revision++;
    model = nextModel;
    layers = nextLayers;
    input.value = "";
    status.textContent = "No trace open.";
    clear();
    panel.open = false;
    panel.hidden = !layers;
  };
}
