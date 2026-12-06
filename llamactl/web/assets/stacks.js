// Stacks: co-residency estimates, reviewed saves, gateway scope and member tuning.
import { $, badge, empty, fmt, getJSON, h, initShell, notice, postJSON, replace, toast, toneOf } from "/assets/common.js";
import { initTuning } from "/assets/tune.js";

const llm = $("stack-llm");
const mode = $("stack-mode");
const partner = $("stack-partner");
const estimate = $("stack-plan");
const refresh = $("stack-refresh");
const status = $("stack-status");
const save = $("stack-save");
const nameInput = $("stack-name");
const saveStatus = $("stack-save-status");
const savedList = $("saved-stacks");
const scopeReview = $("stack-scope-review");
const scopeStatus = $("stack-scope-status");
let busy = false;
let ready = false;
let reviewed = null;
let scopeTarget = null;
let selectedTune = null;
let savedGeneration = 0;

const tuning = initTuning((path, signal, options = {}) => (options.method === "POST"
  ? postJSON(path, JSON.parse(options.body)) : getJSON(path, { signal })), () => loadSaved());
tuning.stackTarget(null);

function controls() {
  const exact = mode.value === "pair";
  $("stack-partner-field").hidden = !exact;
  llm.disabled = mode.disabled = busy || !ready || !llm.options.length;
  partner.disabled = busy || !ready || !exact || !partner.options.length;
  estimate.disabled = busy || !ready || !llm.value || (exact && !partner.value);
  refresh.disabled = busy;
  $("stack-save-fields").hidden = !reviewed;
  nameInput.disabled = busy;
  save.disabled = busy || !reviewed || !nameInput.value.trim();
  for (const node of savedList.querySelectorAll("button")) node.disabled = busy;
}

function openScope(item) {
  if (busy || scopeReview.open) return;
  scopeTarget = item;
  scopeReview.returnValue = "";
  $("stack-scope-title").textContent = item.active ? `Clear restriction for ${item.name}?` : `Select ${item.name}?`;
  $("stack-scope-details").textContent = item.active
    ? "The gateway will offer all saved model definitions again. This does not stop the gateway or unload models."
    : `New gateway definitions will be restricted to ${item.model}${item.partner ? ` and ${item.partner}` : ""}. ` +
      "Already-running models may remain available until unloaded. If the gateway is stopped, the selection applies on its next start.";
  $("stack-scope-confirm").textContent = item.active ? "Clear restriction" : "Select stack";
  scopeReview.showModal();
}

function savedRow(item) {
  const actions = [];
  if (item.active || (item.model !== null && item.partner !== null)) {
    actions.push(h("button", { type: "button", class: `btn-sm ${item.active ? "btn-danger" : "btn-primary"}`, disabled: busy,
      "aria-label": `${item.active ? "Clear restriction for" : "Select stack"} ${item.name}`,
      text: item.active ? "Clear restriction…" : "Select…", onclick: () => openScope(item) }));
  }
  if (item.model && item.partner !== null) {
    for (const role of item.partner ? ["text", "decision"] : ["text"]) {
      actions.push(h("button", { type: "button", class: "btn-sm", disabled: busy, "aria-label": `Tune ${role} model in ${item.name}`,
        text: role === "text" ? "Tune text" : "Tune decision", onclick: () => {
          if (busy) return;
          selectedTune = item;
          tuning.stackTarget(item, role);
          $("stack-tune-heading").focus();
        } }));
    }
  }
  return h("li", { class: "list-item" },
    h("div", {}, h("p", { class: "row" }, h("span", { class: "cell-title", text: item.name }),
      item.active ? badge("selected in gateway", "ok") : null),
    h("p", { class: "cell-sub", text: `${item.model ?? "Text model unavailable"}${
      item.partner === "" ? " · text only" : ` + ${item.partner ?? "decision model unavailable"}`}` })),
    h("div", { class: "row" }, actions));
}

async function loadSaved() {
  const generation = ++savedGeneration;
  try {
    const { stacks } = await getJSON("/api/stacks/saved");
    if (generation !== savedGeneration) return;
    if (selectedTune && !stacks.some((item) => item.name === selectedTune.name &&
        item.revision === selectedTune.revision && item.model && item.partner !== null)) {
      selectedTune = null;
      tuning.stackTarget(null);
    }
    replace(savedList, stacks.length ? stacks.map(savedRow) : [h("li", {}, empty("No saved stacks yet", "Estimate a fit above and save it."))]);
    $("saved-stacks-status").textContent = stacks.length ? `${stacks.length} saved` : "";
  } catch (error) {
    if (generation === savedGeneration) $("saved-stacks-status").textContent = `Could not refresh: ${error.message}`;
  }
}

function options(select, aliases) {
  const previous = select.value;
  select.replaceChildren(...aliases.map((alias) => new Option(alias, alias)));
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
  replace("stack-result");
  status.textContent = "Loading model library…";
  try {
    const { generative, decision } = await getJSON("/api/stacks");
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
  return h("div", { class: "card inset" },
    h("div", { class: "row-between mb" }, h("h3", { text: title }),
      badge(`${fmt.bytes(choice.combined_bytes)} combined`, "violet")),
    h("div", { class: "table-wrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["Model", "Purpose", "Fit", "Context / slot", "Memory"].map((text, i) =>
        h("th", { scope: "col", class: i > 2 ? "num" : null, text })))),
      h("tbody", {}, choice.members.map((m) => h("tr", {},
        h("td", { class: "cell-title", text: m.alias }), h("td", { text: m.intent }),
        h("td", {}, badge(m.fit, toneOf(m.fit))), h("td", { class: "num", text: fmt.int(m.context) }),
        h("td", { class: "num", text: fmt.bytes(m.memory_bytes) })))))));
}

estimate.addEventListener("click", async () => {
  if (estimate.disabled) return;
  const params = new URLSearchParams({ model: llm.value, mode: mode.value });
  if (mode.value === "pair") params.set("partner", partner.value);
  busy = true;
  reviewed = null;
  saveStatus.textContent = "";
  controls();
  replace("stack-result", h("div", { class: "skeleton tall" }));
  status.textContent = "Estimating memory for this selection…";
  try {
    const { choice, alternatives, notes, review } = await getJSON(`/api/stacks/plan?${params}`);
    if (choice && review) reviewed = { ...Object.fromEntries(params), review };
    status.textContent = choice ? "Estimate ready." : "No viable stack found.";
    replace("stack-result", ...notes.map((note) => notice(note, choice ? "info" : "warn")),
      choice ? choiceBlock(choice, choice.members.length > 1 ? "Co-resident pair" : "Text model only") : null,
      alternatives.length ? h("details", {}, h("summary", { text: `Other viable pairs (${alternatives.length})` }),
        h("div", { class: "details-body" }, alternatives.map((alt, i) => choiceBlock(alt, `Alternative ${i + 1}`)))) : null);
  } catch (error) {
    replace("stack-result");
    status.textContent = `${error.message} Refresh the library or try the estimate again.`;
  } finally {
    busy = false;
    controls();
  }
});

nameInput.addEventListener("input", controls);
save.addEventListener("click", async () => {
  if (save.disabled || !reviewed) return;
  const request = { ...reviewed, name: nameInput.value.trim() };
  busy = true;
  controls();
  saveStatus.textContent = "Saving the reviewed stack…";
  try {
    const { message } = await postJSON("/api/stacks/save", request);
    reviewed = null;
    nameInput.value = "";
    saveStatus.textContent = message;
    toast(message, "ok");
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
    const { message } = await postJSON("/api/serving", {
      action: target.active ? "deactivate-stack" : "activate-stack",
      stack: target.name, confirm: target.name, revision: target.revision,
    });
    scopeStatus.textContent = message;
    toast(message, "ok");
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
    replace("stack-result");
    status.textContent = "Selection changed. Estimate fit to see the result.";
  });
}
refresh.addEventListener("click", load);
load();
initShell();
