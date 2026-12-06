// Shared helpers for every llamactl web page: DOM building, formatting, API calls,
// toasts, confirmations, charts and the sidebar's live status.

export const $ = (id) => document.getElementById(id);

/** Build an element: h("p", {class: "muted", text: "Hi"}, child, "text"). */
export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key === "style") for (const [prop, v] of Object.entries(value)) node.style.setProperty(prop, v);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

/** Replace text only when it changed, so screen readers are not re-notified. */
export function setText(target, text) {
  const node = typeof target === "string" ? $(target) : target;
  if (node && node.textContent !== text) node.textContent = text;
}

/** Replace children, keeping focus where it was if the focused node survives. */
export function replace(target, ...children) {
  const node = typeof target === "string" ? $(target) : target;
  node.replaceChildren(...children.flat().filter(Boolean));
}

// ---------- Formatting ----------
const numberFmt = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const intFmt = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const compactFmt = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 });
const timeFmt = new Intl.DateTimeFormat(undefined, { timeStyle: "short" });
const timeSecFmt = new Intl.DateTimeFormat(undefined, { timeStyle: "medium" });
const dateFmt = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });

export const fmt = {
  num: (v) => (v === null || v === undefined ? "—" : numberFmt.format(v)),
  int: (v) => (v === null || v === undefined ? "—" : intFmt.format(v)),
  compact: (v) => (v === null || v === undefined ? "—" : compactFmt.format(v)),
  gib: (bytes) => numberFmt.format(bytes / 2 ** 30),
  bytes(bytes) {
    if (bytes === null || bytes === undefined) return "—";
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let value = bytes;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit++; }
    return `${numberFmt.format(value)} ${units[unit]}`;
  },
  pct: (part, whole) => (whole ? `${Math.round((100 * part) / whole)}%` : "—"),
  time: (seconds) => timeFmt.format(seconds * 1000),
  timeSec: (seconds) => timeSecFmt.format(seconds * 1000),
  date: (seconds) => dateFmt.format(seconds * 1000),
  ago(seconds) {
    const delta = Math.max(0, Date.now() / 1000 - seconds);
    if (delta < 10) return "just now";
    if (delta < 60) return `${Math.round(delta)}s ago`;
    if (delta < 3600) return `${Math.round(delta / 60)}m ago`;
    if (delta < 86400) return `${Math.round(delta / 3600)}h ago`;
    return `${Math.round(delta / 86400)}d ago`;
  },
  ms: (v) => (v === null || v === undefined ? "—" : v >= 1000 ? `${numberFmt.format(v / 1000)} s` : `${intFmt.format(v)} ms`),
};

// ---------- State → tone ----------
const tones = {
  ok: ["ready", "running", "loaded", "found", "current", "gpu", "done", "accepted", "ok", "set"],
  warn: ["loading", "sleeping", "stale", "cancelling", "starting", "gpu+cpu", "running-job", "pending", "update"],
  danger: ["failed", "error", "down", "no", "unsupported", "blocked"],
  info: ["cpu", "ready-job", "kept"],
};

/** Map a core state word to a badge tone; unknown words stay muted. */
export function toneOf(state) {
  const key = String(state ?? "").toLowerCase().split(" ")[0];
  for (const [tone, words] of Object.entries(tones)) if (words.includes(key)) return tone;
  return "muted";
}

export function badge(text, tone = toneOf(text), title) {
  return h("span", { class: "badge", dataset: { tone }, title }, text);
}

export function pill(text, tone = toneOf(text), pulse = false) {
  return h("span", { class: `pill${pulse ? " pulse" : ""}`, dataset: { tone } }, h("span", { class: "dot" }), text);
}

// ---------- API ----------
export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export async function getJSON(path, { timeout = 60000, signal } = {}) {
  const signals = [AbortSignal.timeout(timeout)];
  if (signal) signals.push(signal);
  let response;
  try {
    response = await fetch(path, { signal: AbortSignal.any(signals) });
  } catch (error) {
    if (error.name === "AbortError" && signal?.aborted) throw error;
    throw new ApiError("Could not reach llamactl. Is `llamactl web` still running?", 0);
  }
  let data = {};
  try { data = await response.json(); } catch { /* empty or non-JSON body */ }
  if (!response.ok) throw new ApiError(data.error || `Request failed (${response.status}).`, response.status);
  return data;
}

/** POST JSON with this browser session's request token (fetched fresh each time). */
export async function postJSON(path, body, { timeout = 30000 } = {}) {
  const { token } = await getJSON("/api/session", { timeout: 5000 });
  let response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Llamactl-Token": token },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeout),
    });
  } catch {
    throw new ApiError("Action outcome unknown. Check the current state before retrying.", 0);
  }
  let data = {};
  try { data = await response.json(); } catch { /* ignore */ }
  if (!response.ok) throw new ApiError(data.error || `Request failed (${response.status}).`, response.status);
  return data;
}

/** Run `task` now and again `interval` ms after each completion; pause while hidden. */
export function poll(task, interval) {
  let timer = null;
  let stopped = false;
  const run = async () => {
    timer = null;
    if (stopped) return;
    if (document.hidden) return;
    try { await task(); } finally {
      if (!stopped && !document.hidden) timer = setTimeout(run, interval);
    }
  };
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && timer === null && !stopped) run();
  });
  run();
  return {
    now() { if (timer) clearTimeout(timer); run(); },
    stop() { stopped = true; if (timer) clearTimeout(timer); },
  };
}

// ---------- Toasts ----------
let toastRegion = null;
export function toast(message, tone = "info", timeout = 5000) {
  if (!toastRegion) {
    toastRegion = h("div", { class: "toasts", role: "status", "aria-live": "polite" });
    document.body.append(toastRegion);
  }
  const node = h("div", { class: "toast", dataset: { tone } }, h("span", { class: "dot" }), h("p", { text: message }));
  toastRegion.append(node);
  setTimeout(() => node.remove(), timeout);
}

// ---------- Confirmation dialog ----------
/** Ask before an action; resolves true only on the confirm button. Focus returns to the opener. */
export function confirmAction({ title, body, target, confirm = "Confirm", cancel = "Cancel", danger = true }) {
  const opener = document.activeElement;
  return new Promise((resolve) => {
    const dialog = h("dialog", { "aria-labelledby": "confirm-title" },
      h("form", { method: "dialog" },
        h("h2", { id: "confirm-title", text: title }),
        ...(Array.isArray(body) ? body : [body]).filter(Boolean).map((text) => h("p", { text })),
        target ? h("code", { class: "target", text: target }) : null,
        h("div", { class: "dialog-actions" },
          h("button", { value: "cancel", autofocus: true, text: cancel }),
          h("button", { value: "confirm", class: danger ? "btn-danger" : "btn-primary", text: confirm }))));
    dialog.addEventListener("close", () => {
      dialog.remove();
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus();
      resolve(dialog.returnValue === "confirm");
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}

// ---------- Copy ----------
export async function copyText(text, label = "Copied") {
  try {
    await navigator.clipboard.writeText(text);
    toast(`${label}: ${text}`, "ok", 3000);
    return true;
  } catch {
    toast("Clipboard unavailable. Select the text and copy it manually.", "warn");
    return false;
  }
}

export const icons = {
  copy: "M8 8h11v13H8zM5 16H4V3h11v1",
  refresh: "M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7",
  play: "M7 4v16l13-8z",
  stop: "M6 6h12v12H6z",
  download: "M12 3v12m-5-5 5 5 5-5M4 21h16",
  x: "M6 6l12 12M18 6 6 18",
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zm9 16-4-4",
  external: "M14 4h6v6m0-6-9 9M18 14v6H4V6h6",
};

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", icons[name]);
  svg.append(path);
  return svg;
}

/** A button with an icon and text. */
export function button(text, { icon: name, variant = "", size = "", onclick, label, disabled } = {}) {
  return h("button", { type: "button", class: [variant && `btn-${variant}`, size && `btn-${size}`].filter(Boolean).join(" ") || null,
    onclick, "aria-label": label, disabled }, name ? icon(name) : null, text);
}

// ---------- Meters & charts ----------
export function meter(label, used, total, { detail, tone } = {}) {
  const ratio = total > 0 ? Math.min(1, Math.max(0, used / total)) : 0;
  const level = tone ?? (ratio > 0.9 ? "danger" : ratio > 0.75 ? "warn" : "ok");
  return h("div", { class: "meter", dataset: { tone: level }, role: "group", "aria-label": label },
    h("div", { class: "meter-head" }, h("strong", { text: label }), h("span", { class: "num", text: detail ?? fmt.pct(used, total) })),
    h("div", { class: "meter-track" }, h("div", { class: "meter-fill", style: { "--value": `${(ratio * 100).toFixed(1)}%` } })));
}

const SVG = "http://www.w3.org/2000/svg";
const svgEl = (tag, attrs) => {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  return node;
};
let gradientId = 0;

/** Line + area chart for [{at, value}] where value may be null (gap). */
export function sparkline(points, { width = 240, height = 64 } = {}) {
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  const values = points.map((p) => p.value).filter(Number.isFinite);
  if (!values.length) return svg;
  const id = `spark-${++gradientId}`;
  const defs = svgEl("defs", {});
  const gradient = svgEl("linearGradient", { id, x1: 0, x2: 0, y1: 0, y2: 1 });
  gradient.append(svgEl("stop", { offset: "0%", "stop-color": "currentColor", "stop-opacity": 0.28 }),
    svgEl("stop", { offset: "100%", "stop-color": "currentColor", "stop-opacity": 0 }));
  defs.append(gradient);
  svg.append(defs);
  const max = Math.max(1e-9, ...values);
  const first = points[0].at;
  const span = Math.max(1, points.at(-1).at - first);
  const pad = 3;
  const xy = (p) => [pad + ((width - 2 * pad) * (p.at - first)) / span, height - pad - ((height - 2 * pad) * p.value) / max];
  const segments = [];
  let current = [];
  for (const p of points) {
    if (!Number.isFinite(p.value)) { if (current.length) segments.push(current); current = []; continue; }
    current.push(xy(p));
  }
  if (current.length) segments.push(current);
  svg.append(svgEl("line", { class: "grid-line", x1: 0, x2: width, y1: height - pad, y2: height - pad }));
  for (const seg of segments) {
    const line = seg.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
    if (seg.length > 1) {
      const area = `${line} L${seg.at(-1)[0].toFixed(1)} ${height - pad} L${seg[0][0].toFixed(1)} ${height - pad} Z`;
      svg.append(svgEl("path", { d: area, fill: `url(#${id})`, class: "area-fill" }));
    }
    svg.append(svgEl("path", { d: line, class: "line" }));
    if (seg.length === 1) svg.append(svgEl("circle", { cx: seg[0][0], cy: seg[0][1], r: 2.5, fill: "currentColor" }));
  }
  return svg;
}

/** Vertical bars for [{value, alt?, err?}] scaled to the largest value. */
export function bars(rows, { width = 600, height = 140, key = "value", overlay } = {}) {
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  const max = Math.max(1, ...rows.map((r) => r[key] ?? 0));
  const slot = width / Math.max(1, rows.length);
  const barWidth = Math.max(2, Math.min(36, slot * 0.66));
  for (const y of [0.25, 0.5, 0.75]) svg.append(svgEl("line", { class: "grid-line", x1: 0, x2: width, y1: height * y, y2: height * y }));
  rows.forEach((row, i) => {
    const value = row[key] ?? 0;
    const barHeight = (height - 4) * (value / max);
    const x = i * slot + (slot - barWidth) / 2;
    svg.append(svgEl("rect", { class: "bar", x, y: height - barHeight, width: barWidth, height: Math.max(value ? 1.5 : 0, barHeight), rx: 2 }));
    if (overlay && row[overlay]) {
      const errHeight = (height - 4) * (row[overlay] / max);
      svg.append(svgEl("rect", { class: "bar err", x, y: height - errHeight, width: barWidth, height: Math.max(1.5, errHeight), rx: 2 }));
    }
  });
  return svg;
}

/** A labelled chart card body: heading, current value, svg, caption. */
export function chartBlock(title, value, svg, caption, tone = "") {
  return h("figure", { class: `chart ${tone}`.trim() },
    h("div", { class: "chart-head" }, h("h3", { text: title }), h("span", { class: "chart-value", text: value })),
    svg, h("figcaption", { text: caption }));
}

export function empty(title, detail, ...actions) {
  return h("div", { class: "empty" }, h("strong", { text: title }), detail ? h("p", { text: detail }) : null,
    actions.length ? h("div", { class: "row" }, ...actions) : null);
}

export function notice(text, tone = "info") {
  return h("div", { class: "notice", dataset: { tone }, role: tone === "danger" ? "alert" : null }, h("p", { text }));
}

// ---------- Shared overview feed + sidebar status ----------
const overviewListeners = new Set();
let overviewPoller = null;
let lastOverview = null;

/** Subscribe to /api/overview snapshots (null on failure). One poller serves the page. */
export function onOverview(listener) {
  overviewListeners.add(listener);
  if (lastOverview !== undefined && lastOverview !== null) listener(lastOverview);
  return () => overviewListeners.delete(listener);
}

export function refreshOverview() { overviewPoller?.now(); }

function startOverview(interval) {
  overviewPoller = poll(async () => {
    try {
      lastOverview = await getJSON("/api/overview", { timeout: 60000 });
    } catch {
      lastOverview = null;
    }
    for (const listener of overviewListeners) listener(lastOverview);
  }, interval);
}

function renderSidebar(snapshot) {
  const gateway = $("shell-gateway");
  const memory = $("shell-memory");
  if (!gateway) return;
  const serving = snapshot?.serving?.data;
  const state = serving?.gateway ?? (snapshot ? "Unknown" : "Offline");
  const tone = !snapshot ? "danger" : state === "Ready" ? "ok" : state === "Offline" ? "muted" : toneOf(state);
  gateway.dataset.tone = tone;
  gateway.classList.toggle("pulse", tone === "ok");
  const label = !snapshot ? "Web server unreachable" : `Gateway · ${state}`;
  setText(gateway.lastElementChild, label);
  const loaded = serving?.models?.filter((m) => m.state === "loaded").length;
  gateway.title = loaded !== undefined ? `${loaded} model(s) loaded` : "";
  const hw = snapshot?.hardware?.data;
  if (!memory) return;
  const rows = [];
  if (hw?.ram) rows.push(meter("RAM", hw.ram.total - hw.ram.free, hw.ram.total,
    { detail: `${fmt.gib(hw.ram.total - hw.ram.free)}/${fmt.gib(hw.ram.total)}G` }));
  for (const device of hw?.devices ?? []) {
    rows.push(meter(device.name, device.total - device.free, device.total,
      { detail: `${fmt.gib(device.total - device.free)}/${fmt.gib(device.total)}G`, tone: "violet" }));
  }
  memory.replaceChildren(...rows.slice(0, 3));
}

/** Start the sidebar feed; pages that show the overview poll faster. */
export function initShell({ overviewInterval = 10000 } = {}) {
  onOverview(renderSidebar);
  startOverview(overviewInterval);
}
