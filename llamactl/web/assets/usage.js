// Usage: recorded gateway metrics grouped like `llamactl stats`, with daily charts.
import { $, bars, empty, fmt, getJSON, h, initShell, notice, replace, setText } from "/assets/common.js";

const state = { by: "model", days: 7 };
let generation = 0;

function stat(label, value, sub, tone = "") {
  return h("div", { class: `stat ${tone}`.trim() }, h("p", { class: "stat-label", text: label }),
    h("p", { class: "stat-value", text: value }), sub ? h("p", { class: "stat-sub", text: sub }) : null);
}

function dailyChart(rows, key, overlay, caption, tone) {
  if (!rows.length) return empty("No traffic in this period");
  const svg = bars(rows, { key, overlay });
  const first = rows[0].key;
  const last = rows.at(-1).key;
  return h("figure", { class: `chart tall ${tone}`.trim() }, svg,
    h("div", { class: "chart-axis" }, h("span", { text: first }), rows.length > 1 ? h("span", { text: last }) : null),
    h("figcaption", { text: caption }));
}

function render(data) {
  replace("usage-notice", !data.recording ? notice("Metrics recording is off, so new gateway requests are not counted. Turn it on in Settings.", "warn") : null);
  if (!data.available || !data.totals) {
    setText("usage-status", "");
    replace("usage-kpis");
    replace("chart-requests", empty("No metrics recorded yet", "Requests through the gateway are recorded here."));
    replace("chart-tokens");
    replace("groups", empty("No usage to break down"));
    return;
  }
  const t = data.totals;
  setText("usage-status", `${data.days ? `Last ${data.days === 1 ? "24 hours" : `${data.days} days`}` : "All recorded history"} · ${fmt.int(t.requests)} requests`);
  replace("usage-kpis",
    stat("Requests", fmt.compact(t.requests), `${fmt.int(t.errors)} HTTP errors · ${fmt.pct(t.errors, t.requests)}`, "accent"),
    stat("Total tokens", fmt.compact(t.total_tokens), `${fmt.compact(t.prompt_tokens)} prompt · ${fmt.compact(t.completion_tokens)} completion`, "violet"),
    stat("Cached prompt", fmt.compact(t.cached_tokens), `${fmt.pct(t.cached_tokens, t.prompt_tokens)} of prompt tokens`),
    stat("Avg latency", fmt.ms(t.avg_ms), "per request"),
    stat("Generation", t.gen_tps === null ? "—" : `${fmt.num(t.gen_tps)}`, "avg tok/s over timed requests"),
    stat("Users", fmt.int(t.users), "distinct callers"));
  const requests = data.daily.reduce((sum, d) => sum + d.requests, 0);
  replace("chart-requests", dailyChart(data.daily, "requests", "errors", `${fmt.int(requests)} requests across ${data.daily.length} day(s)`, ""));
  replace("chart-tokens", dailyChart(data.daily, "total_tokens", null, `${fmt.compact(t.total_tokens)} tokens reported`, "violet"));
  const top = Math.max(1, ...data.groups.map((g) => g.total_tokens));
  const columns = [["Requests", "requests", fmt.int], ["Errors", "errors", fmt.int], ["Prompt", "prompt_tokens", fmt.compact],
    ["Completion", "completion_tokens", fmt.compact], ["Cached", "cached_tokens", fmt.compact], ["Total", "total_tokens", fmt.compact],
    ["Avg latency", "avg_ms", fmt.ms], ["tok/s", "gen_tps", fmt.num]];
  replace("groups", data.groups.length ? h("table", {},
    h("thead", {}, h("tr", {}, h("th", { scope: "col", text: state.by }), columns.map(([label]) => h("th", { scope: "col", class: "num", text: label })),
      h("th", { scope: "col", text: "Share of tokens" }))),
    h("tbody", {}, data.groups.map((g) => h("tr", {},
      h("td", { class: "cell-title", text: g.key }),
      columns.map(([, key, format]) => h("td", { class: "num", text: format(g[key]) })),
      h("td", {}, h("div", { class: "meter", dataset: { tone: "violet" } },
        h("div", { class: "meter-track" }, h("div", { class: "meter-fill", style: { "--value": `${(100 * g.total_tokens / top).toFixed(1)}%` } }))))))))
    : empty("No usage to break down"));
}

async function load() {
  const current = ++generation;
  setText("usage-status", "Loading usage…");
  try {
    const data = await getJSON(`/api/usage?${new URLSearchParams({ by: state.by, days: String(state.days) })}`);
    if (current === generation) render(data);
  } catch (error) {
    if (current === generation) setText("usage-status", `Usage unavailable: ${error.message}`);
  }
}

function segmented(id, key, parse) {
  $(id).addEventListener("click", (event) => {
    const target = event.target.closest("button");
    if (!target) return;
    for (const node of $(id).querySelectorAll("button")) node.setAttribute("aria-pressed", String(node === target));
    state[key] = parse(target.dataset[key]);
    load();
  });
}

segmented("period", "days", Number);
segmented("group-by", "by", String);
load();
initShell();
