import { initTuning } from "/assets/tune.js";
import { initExpertUsage } from "/assets/experts.js";

const byId = (id) => document.getElementById(id);
const make = (tag, text) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
};
const setText = (id, text) => { byId(id).textContent = text; };
const format = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const gib = (bytes) => `${format.format(bytes / 2 ** 30)} GiB`;
let models = [];
let selected = null;
let pending = null;
let saving = false;
const presetLabels = {
  ctx_size: "Total context", parallel: "Slots", threads: "CPU threads", gpu_layers: "GPU layers",
};

async function readJson(path, signal = AbortSignal.timeout(60000), options = {}) {
  const response = await fetch(path, { ...options, signal });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

const expertTarget = initExpertUsage();
const tuning = initTuning(readJson, (model) => {
  if (selected === model) selectModel(model, byId("intent").value || undefined, true);
});

function renderCatalog() {
  const query = byId("search").value.trim().toLowerCase();
  const matches = models.filter(({ alias, file }) => `${alias} ${file}`.toLowerCase().includes(query));
  setText("catalog-status", matches.length ? `${matches.length} model(s)`
    : models.length ? "No matching models." : "No GGUFs found in configured model folders.");
  const rows = matches.map(({ alias, file }) => {
    const row = make("li");
    const button = make("button", alias);
    button.type = "button";
    if (alias === selected) button.setAttribute("aria-current", "true");
    button.addEventListener("click", () => {
      byId("catalog").querySelector("[aria-current]")?.removeAttribute("aria-current");
      button.setAttribute("aria-current", "true");
      selectModel(alias);
    });
    row.append(button, make("small", file));
    return row;
  });
  byId("catalog").replaceChildren(...rows);
}

function renderPlan(detail, changePurpose, refreshPresets) {
  const { plan } = detail;
  setText("model-name", detail.name);
  setText("model-info", `${detail.file} · ${detail.architecture} · ${gib(detail.bytes)}${
    detail.training_context ? ` · ${format.format(detail.training_context)} trained context` : ""}`);
  const picker = byId("intent");
  if (!changePurpose) {
    picker.replaceChildren(...detail.intents.map(({key, label}) => {
      const option = make("option", label);
      option.value = key;
      return option;
    }));
  }
  picker.value = plan.intent;
  const settings = make("ul");
  for (const [key, reason] of Object.entries(plan.reasons)) settings.append(make("li", `${key}: ${reason}`));
  const warnings = make("ul");
  for (const warning of plan.warnings) warnings.append(make("li", warning));
  const summary = make("p", `${plan.fit} · ${format.format(plan.ctx_per_slot)} context per slot · ${gib(plan.memory_bytes)} estimated memory`);
  byId("plan-result").replaceChildren(make("h3", "Estimated plan"), summary,
    ...(settings.childNodes.length ? [settings] : []), ...(warnings.childNodes.length ? [warnings] : []));
  if (!changePurpose || refreshPresets) renderPresets(detail.alias, detail.active, detail.presets);
  tuning.target(detail.alias, plan.intent);
  expertTarget(detail.alias, detail.moe_layers);
  byId("model-detail").hidden = false;
  setText("plan-status", "Plan ready. Engine compatibility is not checked in this preview.");
}

function renderPresets(alias, active, rows) {
  const cards = rows.map((preset) => {
    const {name, source, settings} = preset;
    const form = make("form");
    const group = make("fieldset");
    group.append(make("legend", `${name}${active === name ? " (active)" : ""} · ${source}`));
    for (const [key, initial] of Object.entries(settings)) {
      const label = make("label", presetLabels[key]);
      const input = make("input");
      input.name = key;
      input.value = initial;
      input.maxLength = 64;
      label.append(input);
      group.append(label);
    }
    const save = make("button", "Save edits");
    save.value = "edit";
    const activate = make("button", "Activate saved preset");
    activate.value = "activate";
    activate.disabled = active === name;
    group.append(save, activate);
    form.append(group);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const action = event.submitter?.value ?? "edit";
      const fields = {};
      if (action === "edit") {
        for (const [key, value] of new FormData(form)) {
          if (value !== settings[key]) fields[key] = value;
        }
        if (!Object.keys(fields).length) {
          setText("preset-status", "No changes to save.");
          return;
        }
      }
      updatePreset(alias, active, preset, action, fields);
    });
    return form;
  });
  byId("presets").replaceChildren(...(cards.length ? cards : [make("p", "No saved presets")]));
}

async function updatePreset(alias, active, preset, action, fields) {
  if (saving) return;
  saving = true;
  setText("preset-status", "Saving preset…");
  try {
    const {token} = await readJson("/api/session");
    const {presets} = await readJson("/api/models/preset", AbortSignal.timeout(15000), {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Llamactl-Token": token},
      body: JSON.stringify({model: alias, preset: preset.name, revision: preset.revision, action, fields}),
    });
    if (selected === alias) {
      renderPresets(alias, action === "activate" ? preset.name : active, presets);
      setText("preset-status", action === "activate"
        ? "Preset activated for the next load." : "Preset saved for the next load.");
    }
  } catch (error) {
    if (selected === alias) setText("preset-status", error instanceof TypeError
      ? "Preset service unavailable. Reload to check saved settings." : error.message);
  } finally {
    saving = false;
  }
}

async function selectModel(alias, intent, refreshPresets = false) {
  pending?.abort();
  const request = new AbortController();
  pending = request;
  selected = alias;
  tuning.target(null, null);
  if (!intent) {
    byId("model-detail").hidden = true;
    setText("preset-status", "");
  }
  byId("plan-result").replaceChildren();
  setText("plan-status", "Calculating plan…");
  try {
    const query = new URLSearchParams({ model: alias });
    if (intent) query.set("intent", intent);
    const detail = await readJson(`/api/models/plan?${query}`,
      AbortSignal.any([request.signal, AbortSignal.timeout(60000)]));
    if (pending === request) renderPlan(detail, Boolean(intent), refreshPresets);
  } catch (error) {
    if (pending === request) setText("plan-status", error instanceof TypeError
      ? "Model workspace unavailable." : error.message);
  }
}

byId("intent").addEventListener("change", (event) => {
  if (selected) selectModel(selected, event.target.value);
});

readJson("/api/models").then((data) => {
  models = data.models;
  byId("search").addEventListener("input", renderCatalog);
  renderCatalog();
}).catch(() => setText("catalog-status", "Model library unavailable. Reload to retry."));
