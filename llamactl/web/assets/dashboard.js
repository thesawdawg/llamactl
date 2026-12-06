"use strict";

const byId = (id) => document.getElementById(id);
const el = (tag, text) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
};
const setText = (id, text) => {
  const node = byId(id);
  if (node.textContent !== text) node.textContent = text;
};
const clock = new Intl.DateTimeFormat(undefined, { timeStyle: "short" });
const time = (seconds) => clock.format(seconds * 1000);
const number = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const format = (value) => number.format(value);
const gib = (bytes) => bytes / 2 ** 30;
const memoryHistory = new Map();
const svgNS = "http://www.w3.org/2000/svg";
const copyButton = byId("copy-endpoint");
let endpoint = null;
let hasSnapshot = false;

function freshness(id, sample, maxAge) {
  if (!sample || sample.at === null) {
    setText(id, "Unavailable");
    return false;
  }
  const stale = sample.state === "stale" || Date.now() / 1000 - sample.at > maxAge;
  setText(id, `${stale ? "Stale · last reported" : "Updated"} ${time(sample.at)}`);
  return !stale;
}

function list(id, rows, empty) {
  const container = byId(id);
  if (!rows?.length) {
    container.replaceChildren(el("p", empty));
    return;
  }
  const items = el("ul");
  for (const row of rows) items.append(el("li", row));
  container.replaceChildren(items);
}

function renderServing(sample) {
  const current = freshness("serving-freshness", sample, 35);
  const data = sample?.data;
  setText("gateway-state", data?.gateway ?? "Unavailable");
  const nextEndpoint = current ? data?.urls[0] ?? null : null;
  if (nextEndpoint !== endpoint) setText("copy-result", "");
  endpoint = nextEndpoint;
  setText("endpoint", data?.urls[0] ?? "No running endpoint");
  copyButton.setAttribute("aria-disabled", String(!endpoint));
  const row = (item) => `${item.name} · ${item.state}`;
  list("model-list", data?.models?.filter((model) => model.state !== "unloaded").map(row),
    data?.models ? "No active gateway models" : "Model status unavailable");
  list("session-list", data?.sessions.map(row), data ? "No sessions" : "Session status unavailable");
}

copyButton.addEventListener("click", async () => {
  if (!endpoint) return;
  try {
    await navigator.clipboard.writeText(endpoint);
    setText("copy-result", "Endpoint copied");
  } catch {
    setText("copy-result", "Clipboard unavailable. Select and copy the endpoint above.");
  }
});

function chart(label, points, summary) {
  const figure = el("figure");
  figure.append(el("h3", label));
  const values = points.map((point) => point.value).filter(Number.isFinite);
  if (values.length) {
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 240 58");
    svg.setAttribute("aria-hidden", "true");
    const max = Math.max(1, ...values);
    const first = points[0].at;
    const duration = Math.max(1, points.at(-1).at - first);
    let path = "";
    let penDown = false;
    for (const { at, value } of points) {
      if (value === null) {
        penDown = false;
        continue;
      }
      const x = 4 + 232 * (at - first) / duration;
      const y = 54 - 50 * value / max;
      path += `${penDown ? "L" : "M"}${x} ${y} `;
      penDown = true;
      const dot = document.createElementNS(svgNS, "circle");
      dot.setAttribute("cx", String(x));
      dot.setAttribute("cy", String(y));
      dot.setAttribute("r", "2");
      svg.append(dot);
    }
    const line = document.createElementNS(svgNS, "path");
    line.setAttribute("d", path);
    svg.prepend(line);
    figure.append(svg);
  }
  figure.append(el("figcaption", summary));
  return figure;
}

function renderMemory(sample) {
  const current = freshness("hardware-freshness", sample, 65);
  const data = sample?.data;
  const rows = data ? data.devices.map((device) => ({ ...device, id: `gpu:${device.id}` })) : [];
  if (data?.ram) rows.unshift({ ...data.ram, id: "ram", name: "System RAM" });
  const active = new Set(rows.map((row) => row.id));
  for (const id of memoryHistory.keys()) if (!active.has(id)) memoryHistory.delete(id);
  const cards = rows.map(({id, name, total, free}) => {
    const series = memoryHistory.get(id) ?? [];
    if (current && series.at(-1)?.at !== sample.at) {
      series.push({ at: sample.at, value: gib(total - free) });
      if (series.length > 24) series.shift();
      memoryHistory.set(id, series);
    }
    return chart(`${name} · used GiB`, series,
      `${format(gib(total - free))} of ${format(gib(total))} GiB used; ${format(gib(free))} GiB free`);
  });
  byId("memory-charts").replaceChildren(...(cards.length ? cards : [el("p", "Memory data unavailable")]));
}

function renderTraffic(sample) {
  freshness("traffic-freshness", sample, 55);
  const data = sample?.data;
  const series = [["requests", "Requests", "requests"], ["errors", "HTTP errors", "errors"],
    ["tokens", "Reported tokens", "tokens"], ["tps", "Generation speed", "tok/s"]];
  const cards = data?.buckets.length ? series.map(([field, title, unit]) => {
    const points = data.buckets.map((bucket) => ({at: bucket.at, value: bucket[field]}));
    const latest = points.at(-1).value;
    return chart(title, points, latest === null ? "No timing samples in the current bucket"
      : `${format(latest)} ${unit} since ${time(points.at(-1).at)} · 5-minute buckets`);
  }) : [el("p", "Gateway request metrics unavailable")];
  byId("traffic-charts").replaceChildren(...cards);
  list("request-list", data?.recent.map(({at, status, ms}) => `${time(at)} · HTTP ${status} · ${ms} ms`),
    data ? "No recent requests" : "Request log unavailable");
}

async function poll() {
  try {
    const response = await fetch("/api/overview", { signal: AbortSignal.timeout(60000) });
    if (!response.ok) throw new Error("Dashboard unavailable");
    const data = await response.json();
    renderServing(data.serving);
    renderMemory(data.hardware);
    renderTraffic(data.traffic);
    hasSnapshot = true;
    setText("connection", "Connected to local dashboard");
  } catch {
    endpoint = null;
    copyButton.setAttribute("aria-disabled", "true");
    for (const id of ["serving-freshness", "hardware-freshness", "traffic-freshness"]) {
      setText(id, hasSnapshot ? "Stale · refresh failed" : "Unavailable");
    }
    if (!hasSnapshot) {
      renderServing(null);
      renderMemory(null);
      renderTraffic(null);
    }
    setText("connection", hasSnapshot ? "Refresh failed · showing last result" : "Dashboard unavailable · retrying");
  } finally {
    // Schedule after completion so a slow server never creates overlapping polls.
    setTimeout(poll, 4000);
  }
}

poll();
