import { initTuning } from "/assets/tune.js";

const byId = id => document.getElementById(id);
const llm = byId("stack-llm");
const mode = byId("stack-mode");
const partner = byId("stack-partner");
const estimate = byId("stack-plan");
const refresh = byId("stack-refresh");
const status = byId("stack-status");
const result = byId("stack-result");
const save = byId("stack-save");
const nameInput = byId("stack-name");
const saveStatus = byId("stack-save-status");
const savedList = byId("saved-stacks");
const scopeReview = byId("stack-scope-review");
const scopeStatus = byId("stack-scope-status");
const format = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const gib = bytes => `${format.format(bytes / 2 ** 30)} GiB`;
let busy = false;
let ready = false;
let reviewed = null;
let scopeTarget = null;
let selectedTune = null;
let savedGeneration = 0;
const tuning = initTuning((path, signal, options) => read(path, {...options, signal}), () => loadSaved());
tuning.stackTarget(null);

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

async function read(path, options = {}) {
  const res = await fetch(path, {signal: AbortSignal.timeout(60000), ...options});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Stack request failed.");
  return data;
}

async function write(path, request) {
  const {token} = await read("/api/session");
  return read(path, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Llamactl-Token": token},
    body: JSON.stringify(request),
  });
}

function controls() {
  const exact = mode.value === "pair";
  byId("stack-partner-field").hidden = !exact;
  llm.disabled = mode.disabled = busy || !ready || !llm.options.length;
  partner.disabled = busy || !ready || !exact || !partner.options.length;
  estimate.disabled = busy || !ready || !llm.value || (exact && !partner.value);
  refresh.disabled = busy;
  byId("stack-save-fields").hidden = !reviewed;
  nameInput.disabled = busy;
  save.disabled = busy || !reviewed || !nameInput.value.trim();
  for (const button of savedList.querySelectorAll("button")) button.disabled = busy;
}

function savedRow(item) {
  const row = node("li", `${item.name} · ${item.model ?? "Text model unavailable"}${
    item.partner === "" ? " · text only" : ` + ${item.partner ?? "decision model unavailable"}`}${
    item.active ? " · selected in gateway configuration" : ""}`);
  if (item.active || (item.model !== null && item.partner !== null)) {
    const button = node("button", item.active ? "Clear restriction…" : "Select stack…");
    button.type = "button";
    button.disabled = busy;
    button.setAttribute("aria-label", `${item.active ? "Clear restriction for" : "Select stack"} ${item.name}`);
    button.addEventListener("click", () => {
      if (busy || scopeReview.open) return;
      scopeTarget = item;
      scopeReview.returnValue = "";
      byId("stack-scope-title").textContent = item.active ? `Clear restriction for ${item.name}?` : `Select ${item.name}?`;
      byId("stack-scope-details").textContent = item.active
        ? "The gateway will offer all saved model definitions again. This does not stop the gateway or unload models."
        : `New gateway definitions will be restricted to ${item.model}${item.partner ? ` and ${item.partner}` : ""}. ` +
          "Already-running models may remain available until unloaded. If the gateway is stopped, the selection applies on its next start.";
      byId("stack-scope-confirm").textContent = item.active ? "Clear restriction" : "Select stack";
      scopeReview.showModal();
    });
    row.append(button);
  }
  if (item.model && item.partner !== null) {
    const roles = item.partner ? ["text", "decision"] : ["text"];
    for (const role of roles) {
      const button = node("button", role === "text" ? "Tune text model" : "Tune decision model");
      button.type = "button";
      button.disabled = busy;
      button.setAttribute("aria-label", `Tune ${role} model in ${item.name}`);
      button.addEventListener("click", () => {
        if (busy) return;
        selectedTune = item;
        tuning.stackTarget(item, role);
        byId("stack-tune-heading").focus();
      });
      row.append(button);
    }
  }
  return row;
}

async function loadSaved() {
  const generation = ++savedGeneration;
  const message = byId("saved-stacks-status");
  try {
    const {stacks} = await read("/api/stacks/saved");
    if (generation !== savedGeneration) return;
    if (selectedTune && !stacks.some(item => item.name === selectedTune.name &&
        item.revision === selectedTune.revision && item.model && item.partner !== null)) {
      selectedTune = null;
      tuning.stackTarget(null);
    }
    savedList.replaceChildren(...stacks.map(savedRow));
    message.textContent = stacks.length ? `${stacks.length} saved stack(s).` : "No saved stacks yet.";
  } catch (error) {
    if (generation === savedGeneration) message.textContent = `Could not refresh saved stacks: ${error.message}`;
  }
}

function options(select, aliases) {
  const previous = select.value;
  select.replaceChildren(...aliases.map(alias => {
    const option = node("option", alias);
    option.value = alias;
    return option;
  }));
  if (aliases.includes(previous)) select.value = previous;
}

async function load() {
  if (busy) return;
  busy = true;
  ready = false;
  reviewed = null;
  saveStatus.textContent = "";
  controls();
  const savedRefresh = loadSaved();
  result.replaceChildren();
  status.textContent = "Loading model library…";
  try {
    const {generative, decision} = await read("/api/stacks");
    options(llm, generative);
    options(partner, decision);
    mode.querySelector('[value="pair"]').disabled = !decision.length;
    if (!decision.length && mode.value === "pair") mode.value = "auto";
    ready = true;
    status.textContent = !generative.length ? "No eligible text models found in your library."
      : decision.length ? "Choose a model and estimate its fit."
        : "No System One models found. You can still estimate a text-only stack.";
  } catch (error) {
    status.textContent = `${error.message} Use Refresh library to retry.`;
  } finally {
    await savedRefresh;
    busy = false;
    controls();
  }
}

function choiceBlock(choice, title) {
  const block = node("div");
  const members = node("ul");
  for (const m of choice.members) {
    members.append(node("li", `${m.alias} · ${m.intent} · ${m.fit} · ${format.format(m.context)} context per slot · ${gib(m.memory_bytes)}`));
  }
  block.append(node("h3", title), node("p", `${gib(choice.combined_bytes)} combined estimated memory`), members);
  return block;
}

estimate.addEventListener("click", async () => {
  if (estimate.disabled) return;
  const params = new URLSearchParams({model: llm.value, mode: mode.value});
  if (mode.value === "pair") params.set("partner", partner.value);
  busy = true;
  reviewed = null;
  saveStatus.textContent = "";
  controls();
  result.replaceChildren();
  status.textContent = "Estimating memory for this selection…";
  try {
    const {choice, alternatives, notes, review} = await read(`/api/stacks/plan?${params}`);
    if (choice && review) reviewed = {...Object.fromEntries(params), review};
    status.textContent = choice ? "Estimate ready." : "No viable stack found.";
    for (const note of notes) result.append(node("p", note));
    if (choice) result.append(choiceBlock(choice, choice.members.length > 1 ? "Co-resident pair" : "Text model only"));
    if (alternatives.length) {
      const other = node("details");
      other.append(node("summary", "Other viable pairs"));
      for (const [i, alt] of alternatives.entries()) other.append(choiceBlock(alt, `Alternative ${i + 1}`));
      result.append(other);
    }
  } catch (error) {
    status.textContent = `${error.message} Refresh the library or try the estimate again.`;
  } finally {
    busy = false;
    controls();
  }
});

nameInput.addEventListener("input", controls);
save.addEventListener("click", async () => {
  if (save.disabled || !reviewed) return;
  const request = {...reviewed, name: nameInput.value.trim()};
  busy = true;
  controls();
  saveStatus.textContent = "Saving the reviewed stack…";
  try {
    const {message} = await write("/api/stacks/save", request);
    reviewed = null;
    nameInput.value = "";
    saveStatus.textContent = message;
    await loadSaved();
  } catch (error) {
    saveStatus.textContent = error.message;
  } finally {
    busy = false;
    controls();
  }
});

scopeReview.addEventListener("close", async () => {
  const target = scopeTarget;
  scopeTarget = null;
  if (!target || scopeReview.returnValue !== "apply" || busy) return;
  busy = true;
  controls();
  scopeStatus.textContent = "Updating gateway model scope…";
  try {
    const {message} = await write("/api/serving", {
      action: target.active ? "deactivate-stack" : "activate-stack",
      stack: target.name, confirm: target.name, revision: target.revision,
    });
    scopeStatus.textContent = message;
  } catch (error) {
    scopeStatus.textContent = error.message;
  } finally {
    await loadSaved();
    busy = false;
    controls();
    refresh.focus();
  }
});

for (const select of [llm, mode, partner]) {
  select.addEventListener("change", () => {
    reviewed = null;
    saveStatus.textContent = "";
    controls();
    result.replaceChildren();
    status.textContent = "Selection changed. Estimate fit to see the result.";
  });
}
refresh.addEventListener("click", load);
load();
