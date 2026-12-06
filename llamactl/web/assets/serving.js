const node = (id) => document.getElementById(id);
const text = (id, message) => {
  if (node(id).textContent !== message) node(id).textContent = message;
};
const picker = node("model-picker");
const standalonePicker = node("standalone-picker");
const sessionPicker = node("session-picker");
const optionKeys = new Map();
let snapshot = null;
let busy = false;
let requestNumber = 0;
let confirmation = null;

async function json(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Serving request failed.");
  return data;
}

function setList(id, rows) {
  const current = node(id);
  if (current.children.length === rows.length && rows.every((row, i) => current.children[i].textContent === row)) return;
  const items = rows.map((row) => {
    const item = document.createElement("li");
    item.textContent = row;
    return item;
  });
  current.replaceChildren(...items);
}

function selected() {
  return snapshot?.models?.find(({name}) => name === picker.value);
}

function controls() {
  const model = selected();
  const unavailable = busy || !snapshot || Boolean(confirmation);
  setDisabled("start-gateway", unavailable || snapshot?.running);
  setDisabled("stop-gateway", unavailable || !snapshot?.running);
  setDisabled("copy-endpoint", !snapshot?.urls?.length);
  // Keep the picker focusable through transient polling failures if it has options.
  for (const select of [picker, standalonePicker, sessionPicker]) select.disabled = select.options.length <= 1;
  setDisabled("refresh-models", unavailable || !snapshot?.running);
  setDisabled("start-standalone", unavailable || !standaloneChoice());
  setDisabled("stop-standalone", unavailable || !managedSession());
  setDisabled("load-model", unavailable || !["unloaded", "failed"].includes(model?.state));
  setDisabled("unload-model", unavailable || !["loaded", "loading", "sleeping"].includes(model?.state));
  text("model-status", model ? `${model.state}${model.pending ? " · Saved changes pending next load" : ""}` : "");
}

function setDisabled(id, value) {
  node(id).disabled = Boolean(value);
}

function standaloneChoice() {
  return snapshot?.standalone.find(({model, preset}) => JSON.stringify([model, preset]) === standalonePicker.value);
}

function managedSession() {
  return snapshot?.sessions.find(({target}) => target && target === sessionPicker.value);
}

function syncOptions(select, prompt, rows) {
  const key = JSON.stringify(rows);
  if (optionKeys.get(select) === key) return;
  optionKeys.set(select, key);
  const previous = select.value;
  select.replaceChildren(new Option(prompt, ""), ...rows.map(([value, label]) => new Option(label, value)));
  if (rows.some(([value]) => value === previous)) select.value = previous;
}

function render(state) {
  snapshot = state;
  text("gateway-state", state.gateway);
  setList("endpoints", state.urls.length ? state.urls : ["No running endpoint"]);
  setList("sessions", state.sessions.length ? state.sessions.map(({name, state, endpoint}) =>
    `${name} · ${state}${endpoint ? ` · ${endpoint}` : ""}`) : ["No sessions"]);
  text("models-status", state.models === null ? "Model status unavailable while gateway is offline or unreachable."
    : state.models.length ? `${state.models.length} gateway model(s)` : "No models listed by the gateway.");
  syncOptions(picker, "Choose a model", (state.models ?? []).map(({name}) => [name, name]));
  syncOptions(standalonePicker, "Choose a preset", state.standalone.map(({model, preset}) =>
    [JSON.stringify([model, preset]), `${model} / ${preset}`]));
  syncOptions(sessionPicker, "Choose a session", state.sessions.filter(({target}) => target)
    .map(({target, name, endpoint}) => [target, endpoint ? `${name} · ${endpoint}` : name]));
  controls();
  text("serving-status", "Status updated from local services.");
}

async function refresh() {
  const next = ++requestNumber;
  try {
    const data = await json("/api/serving", {signal: AbortSignal.timeout(60000)});
    if (next === requestNumber) render(data);
  } catch {
    if (next === requestNumber) {
      snapshot = null;
      controls();
      text("serving-status", "Refresh failed. Displayed service information may be stale.");
    }
  }
}

async function refreshDiagnostics() {
  try {
    const data = await json("/api/serving/diagnostics", {signal: AbortSignal.timeout(10000)});
    text("diagnostics-status", data.state === "stale" ? "Stale · showing last reported requests"
      : data.recent === null ? "Request metrics unavailable"
      : data.recent.length ? "Recent recorded requests" : "No recent recorded requests");
    setList("diagnostics-list", (data.recent ?? []).map(({at, status, ms}) =>
      `${new Date(at * 1000).toLocaleTimeString()} · HTTP ${status} · ${ms} ms`));
  } catch {
    text("diagnostics-status", "Diagnostics refresh failed. Displayed requests may be stale.");
  }
}

async function poll() {
  if (!busy) await Promise.all([refresh(), refreshDiagnostics()]);
  setTimeout(poll, 4000);
}

async function perform(body) {
  if (busy) return;
  busy = true;
  requestNumber += 1;
  controls();
  text("action-result", "Waiting for the local serving operation…");
  try {
    const {token} = await json("/api/session", {signal: AbortSignal.timeout(5000)});
    const {message} = await json("/api/serving", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Llamactl-Token": token},
      body: JSON.stringify(body),
    });
    text("action-result", message);
  } catch (error) {
    text("action-result", error instanceof TypeError ? "Action outcome unknown. Check current state before retrying." : error.message);
  } finally {
    await refresh();
    busy = false;
    controls();
  }
}

function ask(body, button, message) {
  confirmation = {body, button};
  text("confirmation-message", message);
  node("confirmation").hidden = false;
  controls();
  node("cancel-action").focus();
}

function dismiss() {
  const previous = confirmation;
  confirmation = null;
  node("confirmation").hidden = true;
  controls();
  if (previous) previous.button.focus();
  return previous?.body;
}

for (const select of [picker, standalonePicker, sessionPicker]) select.addEventListener("change", controls);
node("refresh-models").addEventListener("click", () => perform({action: "refresh-models"}));
node("start-standalone").addEventListener("click", () => {
  const target = standaloneChoice();
  if (target) perform({action: "start-standalone", ...target});
});
node("stop-standalone").addEventListener("click", () => {
  const session = managedSession();
  if (session) ask({action: "stop-standalone", target: session.target, confirm: session.target},
    node("stop-standalone"), `Stop ${session.name}${session.endpoint ? ` at ${session.endpoint}` : ""}? This interrupts connected clients.`);
});
node("start-gateway").addEventListener("click", () => perform({action: "start"}));
node("stop-gateway").addEventListener("click", () => ask({action: "stop", confirm: "gateway"},
  node("stop-gateway"), "Stop the gateway and interrupt its served models and connected clients?"));
node("load-model").addEventListener("click", () => {
  const model = selected();
  if (model) perform({action: "load", model: model.name});
});
node("unload-model").addEventListener("click", () => {
  const model = selected();
  if (model) ask({action: "unload", model: model.name, confirm: model.name}, node("unload-model"),
    `Unload ${model.name}? This can interrupt clients using it.`);
});
node("cancel-action").addEventListener("click", dismiss);
node("confirm-action").addEventListener("click", () => {
  const body = dismiss();
  if (body) perform(body);
});
node("copy-endpoint").addEventListener("click", async () => {
  const endpoint = snapshot?.urls[0];
  if (!endpoint) return;
  try {
    await navigator.clipboard.writeText(endpoint);
    text("action-result", "Endpoint copied.");
  } catch {
    text("action-result", "Clipboard unavailable. Select and copy the endpoint text.");
  }
});
poll();
