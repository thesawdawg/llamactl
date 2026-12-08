// Serving: gateway lifecycle, per-model load/unload, standalone sessions and diagnostics.
import {
  $, badge, button, confirmAction, copyText, empty, fmt, getJSON, h, initShell, poll, postJSON, refreshOverview,
  replace, setText, toast, toneOf,
} from "/assets/common.js";

const standalonePicker = $("standalone-picker");
let snapshot = null;
let busy = false;
let requestNumber = 0;
let optionsKey = "";

function stateTone(state) {
  return state === "Ready" ? "ok" : state === "Offline" ? "muted" : toneOf(state);
}

function controls() {
  const unavailable = busy || !snapshot;
  $("start-gateway").disabled = unavailable || snapshot?.running;
  $("stop-gateway").disabled = unavailable || !snapshot?.running;
  $("refresh-models").disabled = unavailable || !snapshot?.running;
  standalonePicker.disabled = standalonePicker.options.length <= 1;
  $("start-standalone").disabled = unavailable || !standaloneChoice();
  for (const node of document.querySelectorAll("[data-row-action]")) node.disabled = unavailable;
}

function standaloneChoice() {
  return snapshot?.standalone.find(({ model, preset }) => JSON.stringify([model, preset]) === standalonePicker.value);
}

function renderGateway(state) {
  const pillNode = $("gateway-state");
  const tone = stateTone(state.gateway);
  pillNode.dataset.tone = tone;
  pillNode.classList.toggle("pulse", tone === "ok");
  setText(pillNode.lastElementChild, state.running ? `Gateway · ${state.gateway}` : "Gateway is offline");
  const loaded = state.models?.filter((m) => m.state === "loaded").length ?? 0;
  setText("gateway-sub", state.running
    ? `${loaded} model(s) loaded${state.models ? ` of ${state.models.length}` : ""}. Point OpenAI-compatible clients at an endpoint below.`
    : "Start the gateway to serve your saved presets behind one endpoint.");
  const key = JSON.stringify(state.urls);
  if ($("endpoints").dataset.key !== key) {
    $("endpoints").dataset.key = key;
    replace("endpoints", state.urls.length ? state.urls.map((url) => h("li", { class: "endpoint" },
      h("code", { text: url }), button("Copy", { size: "sm", icon: "copy", label: `Copy ${url}`, onclick: () => copyText(url, "Endpoint copied") })))
      : [h("li", { class: "small muted", text: "No running endpoint." })]);
  }
}

function renderModels(state) {
  const filter = $("model-filter").value.trim().toLowerCase();
  setText("models-status", state.models === null ? "Model status is unavailable while the gateway is offline or unreachable."
    : `${state.models.length} model definition(s) listed by the gateway.`);
  if (state.models === null) {
    replace("model-table", empty("Gateway offline", "Start the gateway to list and load models."));
    return;
  }
  const rows = state.models.filter(({ name }) => name.toLowerCase().includes(filter));
  if (!rows.length) {
    replace("model-table", empty(state.models.length ? "No matching models" : "No models listed",
      state.models.length ? "" : "Save a preset in Library, then apply saved model definitions."));
    return;
  }
  replace("model-table", h("table", {},
    h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Model" }), h("th", { scope: "col", text: "State" }),
      h("th", { scope: "col", class: "num", text: "Actions" }))),
    h("tbody", {}, rows.map((model) => {
      const canLoad = ["unloaded", "failed"].includes(model.state);
      const canUnload = ["loaded", "loading", "sleeping"].includes(model.state);
      const action = canLoad
        ? button("Load", { size: "sm", variant: "primary", icon: "play", label: `Load ${model.name}`, onclick: () => perform({ action: "load", model: model.name }) })
        : canUnload ? button("Unload…", { size: "sm", variant: "danger", label: `Unload ${model.name}`, onclick: () => unload(model) }) : null;
      if (action) action.dataset.rowAction = "true";
      return h("tr", {},
        h("td", {}, h("span", { class: "cell-title", text: model.name })),
        h("td", {}, h("span", { class: "row" }, badge(model.state),
          model.pending ? badge("saved changes pending next load", "warn") : null)),
        h("td", { class: "actions" }, action));
    }))));
}

function renderSessions(state) {
  const key = JSON.stringify(state.standalone);
  if (optionsKey !== key) {
    optionsKey = key;
    const previous = standalonePicker.value;
    standalonePicker.replaceChildren(new Option("Choose a preset", ""), ...state.standalone.map(({ model, preset }) =>
      new Option(`${model} · ${preset}`, JSON.stringify([model, preset]))));
    if ([...standalonePicker.options].some((o) => o.value === previous)) standalonePicker.value = previous;
  }
  replace("sessions", state.sessions.length ? h("ul", { class: "list" }, state.sessions.map((session) => {
    const stop = session.target ? button("Stop…", { size: "sm", variant: "danger", label: `Stop ${session.name}`, onclick: () => stopSession(session) }) : null;
    if (stop) stop.dataset.rowAction = "true";
    return h("li", { class: "list-item" },
      h("div", {}, h("p", { class: "cell-title", text: session.name }),
        h("p", { class: "cell-sub", text: session.endpoint ?? "No endpoint" })),
      h("div", { class: "row" }, badge(session.state), session.target ? null : badge("attached", "muted"),
        session.endpoint ? button("", { size: "sm", icon: "copy", label: `Copy ${session.endpoint}`, onclick: () => copyText(session.endpoint, "Endpoint copied") }) : null,
        stop));
  })) : empty("No standalone sessions", "Start one from a saved preset above, or use the gateway."));
}

function render(state) {
  snapshot = state;
  renderGateway(state);
  renderModels(state);
  renderSessions(state);
  controls();
  setText("serving-status", `Updated ${fmt.timeSec(Date.now() / 1000)}`);
}

async function refresh() {
  const next = ++requestNumber;
  try {
    const data = await getJSON("/api/serving");
    if (next === requestNumber) render(data);
  } catch (error) {
    if (next === requestNumber) {
      snapshot = null;
      controls();
      setText("serving-status", `Refresh failed — showing the last state. ${error.message}`);
    }
  }
}

async function refreshDiagnostics() {
  try {
    const data = await getJSON("/api/serving/diagnostics", { timeout: 10000 });
    setText("diagnostics-status", data.state === "stale" ? "Stale · showing last reported requests"
      : data.recent === null ? "Request metrics unavailable. Enable metrics in Settings."
      : data.recent.length ? `Last ${data.recent.length} recorded request(s)` : "No recent recorded requests");
    replace("diagnostics-list", data.recent?.length ? h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Time" }), h("th", { scope: "col", text: "Status" }),
        h("th", { scope: "col", class: "num", text: "Duration" }))),
      h("tbody", {}, data.recent.map(({ at, status, ms }) => h("tr", {},
        h("td", { class: "mono", text: fmt.timeSec(at) }),
        h("td", {}, badge(`HTTP ${status}`, status >= 500 ? "danger" : status >= 400 ? "warn" : "ok")),
        h("td", { class: "num", text: fmt.ms(ms) })))))) : null);
  } catch {
    setText("diagnostics-status", "Diagnostics refresh failed. Displayed requests may be stale.");
  }
}

poll(async () => { if (!busy) await Promise.all([refresh(), refreshDiagnostics()]); }, 4000);

async function perform(body) {
  if (busy) return;
  busy = true;
  requestNumber += 1;
  controls();
  setText("serving-status", "Waiting for the local serving operation…");
  try {
    const { message } = await postJSON("/api/serving", body, { timeout: 120000 });
    toast(message, "ok");
  } catch (error) {
    toast(error.message, "danger", 8000);
  } finally {
    await refresh();
    busy = false;
    controls();
    refreshOverview();
  }
}

async function unload(model) {
  if (await confirmAction({ title: "Unload model?", body: "Clients using this model will be interrupted.",
    target: model.name, confirm: "Unload" })) {
    perform({ action: "unload", model: model.name, confirm: model.name });
  }
}

async function stopSession(session) {
  if (await confirmAction({ title: "Stop standalone session?", body: "Connected clients will be interrupted.",
    target: `${session.name}${session.endpoint ? ` · ${session.endpoint}` : ""}`, confirm: "Stop session" })) {
    perform({ action: "stop-standalone", target: session.target, confirm: session.target });
  }
}

standalonePicker.addEventListener("change", controls);
$("model-filter").addEventListener("input", () => { if (snapshot) renderModels(snapshot); controls(); });
$("refresh-models").addEventListener("click", () => perform({ action: "refresh-models" }));
$("start-standalone").addEventListener("click", () => {
  const target = standaloneChoice();
  if (target) perform({ action: "start-standalone", ...target });
});
$("start-gateway").addEventListener("click", () => perform({ action: "start" }));
$("stop-gateway").addEventListener("click", async () => {
  if (await confirmAction({ title: "Stop the gateway?", body: "All gateway models unload and connected clients are interrupted.",
    target: snapshot?.urls[0] ?? "gateway", confirm: "Stop gateway" })) {
    perform({ action: "stop", confirm: "gateway" });
  }
});

initShell();
