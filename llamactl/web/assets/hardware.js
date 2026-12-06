// Hardware: the `llamactl hw` report with memory meters and calibration factors.
import { $, badge, empty, fmt, getJSON, h, initShell, meter, notice, replace, setText } from "/assets/common.js";

function stat(label, value, sub, tone = "") {
  return h("div", { class: `stat ${tone}`.trim() }, h("p", { class: "stat-label", text: label }),
    h("p", { class: "stat-value", text: value }), sub ? h("p", { class: "stat-sub", text: sub }) : null);
}

function kv(pairs) {
  return pairs.filter(([, value]) => value !== null && value !== undefined && value !== "")
    .flatMap(([key, value]) => [h("dt", { text: key }), h("dd", {}, value)]);
}

function deviceCard(title, total, free, extra, tone) {
  const used = total - free;
  return h("div", { class: "card inset stack" },
    h("div", { class: "row-between" }, h("h3", { class: "cell-title", text: title }), extra),
    meter("Used", used, total, { detail: `${fmt.gib(used)} / ${fmt.gib(total)} GiB`, tone }),
    h("p", { class: "small muted", text: `${fmt.bytes(free)} free` }));
}

function render(data) {
  setText("hw-status", `Detected ${fmt.timeSec(data.at)}`);
  const devices = data.devices ?? [];
  const vram = devices.reduce((sum, d) => sum + d.total, 0);
  const notices = [];
  if (!data.llama_cpp.found) notices.push(notice("llama-server was not found in the configured folder. Set it in Settings.", "warn"));
  if (data.device_probe && data.device_probe.status !== "ok") {
    notices.push(notice(`Device probe: ${data.device_probe.status}${data.device_probe.detail ? ` — ${data.device_probe.detail}` : ""}`, "warn"));
  }
  if (data.wsl?.advice?.worth) notices.push(notice(`WSL: ${data.wsl.advice.text}`, "info"));
  replace("hw-notices", notices);
  replace("hw-kpis",
    stat("System RAM", `${fmt.gib(data.ram.total)} GiB`, `${fmt.gib(data.ram.free)} GiB free`, "accent"),
    stat("GPU memory", devices.length ? `${fmt.gib(vram)} GiB` : "—", devices.length ? `${devices.length} device(s)` : "CPU only", "violet"),
    stat("CPU threads", String(data.cpu.threads), `${data.cpu.cores} cores`),
    stat("Memory model", data.unified ? "Unified" : "Discrete", data.unified ? "GPU shares system RAM" : "Separate VRAM"));
  replace("hw-devices", deviceCard("System RAM", data.ram.total, data.ram.free, null, undefined),
    ...devices.map((d) => deviceCard(d.name, d.total, d.free, h("span", { class: "row" }, badge(d.id, "violet"),
      d.reserved ? badge(`${fmt.bytes(d.reserved)} reserved`, "warn") : null), "violet")));
  replace("hw-build", ...kv([
    ["Binary", badge(data.llama_cpp.found ? "found" : "missing", data.llama_cpp.found ? "ok" : "danger")],
    ["Build", data.llama_cpp.build || "unknown"],
    ["Backends", devices.length ? [...new Set(devices.map((d) => d.backend))].join(", ") : "CPU"],
    ["WSL", data.wsl ? `${data.wsl.mode} · Windows RAM ${data.wsl.windows_ram ? `${fmt.gib(data.wsl.windows_ram)} GiB` : "unknown"}` : null],
  ]));
  replace("hw-cpu", ...kv([
    ["Model", data.cpu.name || "unknown"], ["Cores", String(data.cpu.cores)], ["Threads", String(data.cpu.threads)],
    ["Android", data.android ? `${data.android.available_cpus} available CPUs${data.android.performance_cpus ? ` · ${data.android.performance_cpus} performance` : ""}` : null],
  ]));
  const calibration = Object.entries(data.calibration ?? {});
  replace("hw-calibration", calibration.length ? h("table", {},
    h("thead", {}, h("tr", {}, ["Backend", "Factor", "Trials", "Models", "Scope", "Notes"].map((text, i) =>
      h("th", { scope: "col", class: i && i < 4 ? "num" : null, text })))),
    h("tbody", {}, calibration.map(([name, c]) => h("tr", {},
      h("td", { class: "cell-title", text: name }), h("td", { class: "num", text: `×${c.factor}` }),
      h("td", { class: "num", text: fmt.int(c.trials) }), h("td", { class: "num", text: fmt.int(c.models) }),
      h("td", {}, badge(c.scope || "—", c.legacy ? "warn" : "muted")), h("td", { class: "small muted", text: c.description })))))
    : empty("No calibration yet", "Tune a model to measure how this machine compares with the planner's estimates.",
      h("a", { class: "btn btn-sm", href: "/models", text: "Open Library" })));
}

async function load(force = false) {
  setText("hw-status", force ? "Detecting again…" : "Detecting hardware…");
  $("hw-refresh").disabled = true;
  try {
    render(await getJSON(`/api/hardware${force ? "?refresh=1" : ""}`, { timeout: 120000 }));
  } catch (error) {
    setText("hw-status", `Hardware unavailable: ${error.message}`);
  } finally {
    $("hw-refresh").disabled = false;
  }
}

$("hw-refresh").addEventListener("click", () => load(true));
load();
initShell();
