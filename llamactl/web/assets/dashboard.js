// Overview: renders /api/overview snapshots from the shared feed in common.js.
import {
  $, badge, chartBlock, copyText, empty, fmt, getJSON, h, initShell, meter, onOverview, replace, setText,
  sparkline, toneOf,
} from "/assets/common.js";

const memoryHistory = new Map();
const copyButton = $("copy-endpoint");
let endpoint = null;
let hasSnapshot = false;

/** Label a sample's freshness; returns true only for a current sample. */
function freshness(id, sample, maxAge) {
  if (!sample || sample.at === null) {
    setText(id, "Unavailable");
    return false;
  }
  const stale = sample.state === "stale" || Date.now() / 1000 - sample.at > maxAge;
  setText(id, `${stale ? "Stale · last reported" : "Updated"} ${fmt.time(sample.at)}`);
  return !stale;
}

function renderServing(sample) {
  const current = freshness("serving-freshness", sample, 35);
  const data = sample?.data;
  const state = data?.gateway ?? "Unavailable";
  const pillNode = $("gateway-state");
  const tone = state === "Ready" ? "ok" : state === "Offline" ? "muted" : toneOf(state);
  pillNode.dataset.tone = tone;
  pillNode.classList.toggle("pulse", tone === "ok");
  setText(pillNode.lastElementChild, state === "Ready" ? "Gateway is running" : state === "Offline"
    ? "Gateway is offline" : `Gateway · ${state}`);

  const models = data?.models ?? null;
  const loaded = models?.filter((m) => m.state === "loaded") ?? [];
  const active = models?.filter((m) => m.state !== "unloaded") ?? [];
  const sessions = data?.sessions ?? [];
  setText("gateway-summary", !data ? "Serving status unavailable."
    : models === null ? `${state === "Offline" ? "Start the gateway in Serving to load models." : "Model list unavailable."}${
      sessions.length ? ` ${sessions.length} standalone session(s).` : ""}`
    : `${loaded.length} loaded of ${models.length} listed · ${sessions.length} standalone session(s)`);
  setText("kpi-models", models === null ? "—" : String(loaded.length));
  setText("kpi-models-sub", models === null ? "gateway offline" : `of ${models.length} listed`);

  const nextEndpoint = current ? data?.urls[0] ?? null : null;
  endpoint = nextEndpoint;
  setText("endpoint", data?.urls[0] ?? "No running endpoint");
  copyButton.setAttribute("aria-disabled", String(!endpoint));

  replace("model-list", !data ? empty("Status unavailable", "Retrying…")
    : models === null ? (state === "Offline" ? empty("Gateway offline", "Start it from Serving to load models.",
      h("a", { class: "btn btn-sm btn-primary", href: "/serving", text: "Open Serving" }))
      : empty("Model list unavailable", "The gateway is not reporting models right now."))
    : !active.length ? empty("Nothing loaded", "Load a model from Serving.", h("a", { class: "btn btn-sm", href: "/serving", text: "Open Serving" }))
    : h("ul", { class: "list" }, active.map((m) => h("li", { class: "list-item" },
      h("div", {}, h("p", { class: "cell-title", text: m.name })), badge(m.state)))));
  replace("session-list", sessions.length
    ? h("ul", { class: "list" }, sessions.map((s) => h("li", { class: "list-item" },
      h("div", {}, h("p", { class: "cell-title", text: s.name })), badge(s.state))))
    : h("p", { class: "small muted", text: data ? "No standalone sessions." : "" }));
}

copyButton.addEventListener("click", () => { if (endpoint) copyText(endpoint, "Endpoint copied"); });

function renderMemory(sample) {
  const current = freshness("hardware-freshness", sample, 65);
  const data = sample?.data;
  const rows = data ? data.devices.map((d) => ({ ...d, id: `gpu:${d.id}`, tone: "violet" })) : [];
  if (data?.ram) rows.unshift({ ...data.ram, id: "ram", name: "System RAM" });
  const activeIds = new Set(rows.map((row) => row.id));
  for (const id of memoryHistory.keys()) if (!activeIds.has(id)) memoryHistory.delete(id);
  const blocks = rows.map(({ id, name, total, free, tone }) => {
    const series = memoryHistory.get(id) ?? [];
    if (current && series.at(-1)?.at !== sample.at) {
      series.push({ at: sample.at, value: (total - free) / 2 ** 30 });
      if (series.length > 30) series.shift();
      memoryHistory.set(id, series);
    }
    const used = total - free;
    return h("div", { class: "stack" },
      meter(name, used, total, { detail: `${fmt.gib(used)} / ${fmt.gib(total)} GiB · ${fmt.gib(free)} free`, tone }),
      series.length > 1 ? h("figure", { class: `chart ${tone ?? ""}`.trim() }, sparkline(series, { height: 40 }),
        h("figcaption", { text: `Used GiB since ${fmt.time(series[0].at)}` })) : null);
  });
  replace("memory-charts", blocks.length ? blocks : [empty("Memory data unavailable", "Hardware probing has not reported yet.")]);
}

function renderTraffic(sample) {
  freshness("traffic-freshness", sample, 55);
  const data = sample?.data;
  const series = [["requests", "Requests", "", ""], ["errors", "HTTP errors", "", "danger"],
    ["tokens", "Reported tokens", "", "violet"], ["tps", "Generation speed", " tok/s", "info"]];
  const charts = data?.buckets.length ? series.map(([field, title, unit, tone]) => {
    const points = data.buckets.map((bucket) => ({ at: bucket.at, value: bucket[field] }));
    const latest = points.at(-1).value;
    if (field === "tps") {
      return chartBlock(title, latest === null ? "—" : `${fmt.num(latest)}${unit}`, sparkline(points),
        latest === null ? "No timing samples in the latest bucket" : `Average since ${fmt.time(points.at(-1).at)}`, tone);
    }
    const total = points.reduce((sum, p) => sum + (p.value ?? 0), 0);
    return chartBlock(title, fmt.compact(total), sparkline(points), `30 min total · ${fmt.compact(latest)} since ${fmt.time(points.at(-1).at)}`, tone);
  }) : [empty("Gateway metrics unavailable", "Enable metrics in Settings to record gateway traffic.")];
  replace("traffic-charts", charts);
  const buckets = data?.buckets ?? [];
  const sum = (field) => buckets.reduce((acc, b) => acc + (b[field] ?? 0), 0);
  setText("kpi-requests", data ? fmt.compact(sum("requests")) : "—");
  setText("kpi-errors", data ? `HTTP errors ${fmt.int(sum("errors"))}` : "HTTP errors —");
  setText("kpi-tokens", data ? fmt.compact(sum("tokens")) : "—");
  const tps = [...buckets].reverse().find((b) => b.tps !== null)?.tps;
  setText("kpi-tps", tps === undefined ? "—" : fmt.num(tps));
  const recent = data?.recent ?? [];
  replace("request-list", !data ? empty("Request log unavailable")
    : !recent.length ? empty("No recent requests", "Requests through the gateway appear here.")
    : h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Time" }), h("th", { scope: "col", text: "Status" }),
        h("th", { scope: "col", class: "num", text: "Duration" }))),
      h("tbody", {}, recent.map(({ at, status, ms }) => h("tr", {},
        h("td", { class: "mono", text: fmt.timeSec(at) }),
        h("td", {}, badge(`HTTP ${status}`, status >= 500 ? "danger" : status >= 400 ? "warn" : "ok")),
        h("td", { class: "num", text: fmt.ms(ms) })))))));
}

onOverview((snapshot) => {
  if (snapshot) {
    renderServing(snapshot.serving);
    renderMemory(snapshot.hardware);
    renderTraffic(snapshot.traffic);
    hasSnapshot = true;
    setText("connection", "Live · refreshes every 4 s");
    return;
  }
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
});

// Mark setup done once settings are saved; purely informational.
getJSON("/api/settings", { timeout: 10000 }).then((settings) => {
  if (settings.onboarded) $("step-setup").dataset.done = "true";
}).catch(() => {});

initShell({ overviewInterval: 4000 });
