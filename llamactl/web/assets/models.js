// Model library: catalog, plan per purpose, presets, expert traces and guided tuning.
import { $, ApiError, badge, empty, fmt, getJSON, h, initShell, notice, postJSON, replace, setText, toast, toneOf }
  from "/assets/common.js";
import { initTuning } from "/assets/tune.js";
import { initExpertUsage } from "/assets/experts.js";
import { initGoals } from "/assets/goals.js";

let catalog = [];          // fast alias/file list
const rich = new Map();    // alias -> library row (size, fits, presets) once loaded
let selected = null;
let pending = null;
let saving = false;
let fieldSpecs = [];

const expertTarget = initExpertUsage();
const goalsEditor = initGoals();
const tuning = initTuning((path, signal, options) => request(path, signal, options), (model) => {
  if (selected === model) selectModel(model, $("intent").value || undefined, true);
  loadLibrary();
});

/** Adapter for tune.js: GET with a signal, or POST with the session token. */
async function request(path, signal, options = {}) {
  if (options.method === "POST") return postJSON(path, JSON.parse(options.body));
  return getJSON(path, { signal });
}

function fitBadge(fit) {
  return fit ? badge(fit.verdict_label, toneOf(fit.verdict), `${fit.label}: ${fit.verdict_label}`) : null;
}

function renderCatalog() {
  const query = $("search").value.trim().toLowerCase();
  const matches = catalog.filter(({ alias, file }) => `${alias} ${file}`.toLowerCase().includes(query));
  setText("catalog-count", catalog.length ? `${catalog.length} model(s)` : "");
  setText("catalog-status", !catalog.length ? "" : matches.length ? "" : "No matching models.");
  if (!catalog.length) {
    replace("catalog", h("li", {}, empty("No GGUFs found", "Add model folders in Settings, or download one in Discover.",
      h("a", { class: "btn btn-sm", href: "/settings", text: "Settings" }),
      h("a", { class: "btn btn-sm btn-primary", href: "/discover", text: "Discover" }))));
    return;
  }
  replace("catalog", matches.map(({ alias, file }) => {
    const row = rich.get(alias);
    const active = row?.presets.find((p) => p.active);
    const meta = row ? [fmt.bytes(row.size), row.quant, row.params].filter(Boolean) : [file];
    return h("li", {}, h("button", {
      type: "button", "aria-current": alias === selected ? "true" : null,
      onclick: (event) => {
        $("catalog").querySelector("[aria-current]")?.removeAttribute("aria-current");
        event.currentTarget.setAttribute("aria-current", "true");
        selectModel(alias);
      },
    },
    h("span", { class: "title", text: alias }),
    h("span", { class: "sub" }, meta.map((text) => h("span", { text }))),
    row ? h("span", { class: "chips" },
      fitBadge(row.fits[0]),
      row.support ? badge(row.support.label, "danger", row.support.reason) : null,
      row.moe ? badge("MoE", "violet") : null,
      row.presets.length ? badge(active ? `● ${active.name}` : `${row.presets.length} preset(s)`, active ? "ok" : "muted") : null,
      row.error ? badge("unreadable", "danger") : null) : null));
  }));
}

function renderFitTable(alias) {
  const row = rich.get(alias);
  $("fit-table-wrap").hidden = !row?.fits.length;
  if (!row?.fits.length) return;
  replace("fit-table", h("table", {},
    h("thead", {}, h("tr", {}, ["Purpose", "Fit", "Context / slot", "Memory"].map((text, i) =>
      h("th", { scope: "col", class: i > 1 ? "num" : null, text })))),
    h("tbody", {}, row.fits.map((fit) => h("tr", {},
      h("td", { class: "cell-title", text: fit.label }), h("td", {}, fitBadge(fit)),
      h("td", { class: "num", text: fmt.int(fit.ctx_per_slot) }), h("td", { class: "num", text: fmt.bytes(fit.needs) }))))));
}

function renderPlan(detail, changePurpose, refreshPresets) {
  const { plan } = detail;
  fieldSpecs = detail.fields ?? [];
  setText("model-name", detail.alias);
  setText("model-info", [detail.file, detail.architecture, fmt.bytes(detail.bytes),
    detail.training_context ? `${fmt.int(detail.training_context)} trained context` : ""].filter(Boolean).join(" · "));
  const row = rich.get(detail.alias);
  replace("model-badges", detail.moe_layers ? badge("MoE", "violet") : null, row?.quant ? badge(row.quant, "info") : null,
    row?.params ? badge(row.params, "muted") : null, row?.support ? badge(row.support.label, "danger", row.support.reason) : null);
  const picker = $("intent");
  if (!changePurpose) {
    picker.replaceChildren(...detail.intents.map(({ key, label }) => new Option(label, key)));
  }
  picker.value = plan.intent;
  const reasons = Object.entries(plan.reasons);
  replace("plan-result",
    h("div", { class: "plan-stats" },
      h("div", { class: "stat" }, h("p", { class: "stat-label", text: "Fit" }), h("p", { class: "stat-value" }, badge(plan.fit, toneOf(plan.fit)))),
      h("div", { class: "stat" }, h("p", { class: "stat-label", text: "Context / slot" }), h("p", { class: "stat-value", text: fmt.int(plan.ctx_per_slot) })),
      h("div", { class: "stat" }, h("p", { class: "stat-label", text: "Est. memory" }), h("p", { class: "stat-value", text: fmt.bytes(plan.memory_bytes) }))),
    reasons.length ? h("dl", { class: "kv" }, reasons.flatMap(([key, reason]) => [h("dt", { text: key }), h("dd", { text: reason })])) : null,
    ...plan.warnings.map((warning) => notice(warning, "warn")),
    h("p", { class: "small faint", text: "Estimated plan; engine compatibility is confirmed at load or by tuning." }));
  renderFitTable(detail.alias);
  if (!changePurpose || refreshPresets) renderPresets(detail.alias, detail.active, detail.presets);
  goalsEditor.load(detail.goals, detail.context_ceiling, detail.training_context);
  tuning.target(detail.alias, plan.intent, goalsEditor);
  expertTarget(detail.alias, detail.moe_layers);
  $("model-detail").hidden = false;
  $("presets-card").hidden = false;
  setText("plan-status", "");
}

function fieldInput(spec, value) {
  const id = `field-${spec.key}`;
  let input;
  if (spec.kind === "choice" || spec.kind === "bool") {
    const choices = spec.kind === "bool" ? ["true", "false"] : spec.choices;
    input = h("select", { id, name: spec.key }, choices.map((choice) => new Option(choice || "(model default)", choice)));
    if (!choices.includes(value)) input.append(new Option(value, value));
    input.value = value;
  } else {
    input = h("input", { id, name: spec.key, value, maxlength: 64, autocomplete: "off",
      inputmode: spec.kind === "int" ? "numeric" : spec.kind === "float" ? "decimal" : null });
  }
  const field = h("div", { class: "field" }, h("label", { for: id, text: spec.label }), input,
    spec.hint ? h("span", { class: "field-hint", text: spec.hint }) : null);
  input.addEventListener("input", () => field.classList.toggle("changed", input.value !== value));
  input.addEventListener("change", () => field.classList.toggle("changed", input.value !== value));
  return field;
}

function presetForm(alias, active, preset) {
  const groups = new Map();
  for (const spec of fieldSpecs) {
    if (!(spec.key in preset.settings)) continue;
    if (!groups.has(spec.group)) groups.set(spec.group, []);
    groups.get(spec.group).push(fieldInput(spec, preset.settings[spec.key]));
  }
  const form = h("form", { hidden: true },
    ...[...groups].map(([group, fields]) => h("div", { class: "form-section" },
      h("h4", { text: group }), h("div", { class: "form-grid" }, fields))),
    h("div", { class: "row mt" }, h("button", { class: "btn-primary", value: "edit", text: "Save edits" }),
      h("button", { type: "reset", class: "btn-ghost", text: "Reset" })));
  form.addEventListener("reset", () => setTimeout(() => form.querySelectorAll(".changed").forEach((n) => n.classList.remove("changed"))));
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const fields = {};
    for (const [key, value] of new FormData(form)) if (value !== preset.settings[key]) fields[key] = value;
    if (!Object.keys(fields).length) {
      setText("preset-status", "No changes to save.");
      return;
    }
    updatePreset(alias, active, preset, "edit", fields);
  });
  return form;
}

function renderPresets(alias, active, rows) {
  const measured = new Map((rich.get(alias)?.presets ?? []).map((p) => [p.name, p]));
  const cards = rows.map((preset) => {
    const info = measured.get(preset.name);
    const isActive = active === preset.name;
    const form = presetForm(alias, active, preset);
    const toggle = h("button", { type: "button", class: "btn-sm", "aria-expanded": "false", text: "Edit settings" });
    toggle.addEventListener("click", () => {
      form.hidden = !form.hidden;
      toggle.setAttribute("aria-expanded", String(!form.hidden));
      toggle.textContent = form.hidden ? "Edit settings" : "Close editor";
    });
    const s = preset.settings;
    return h("article", { class: "preset-card", dataset: { active: String(isActive) } },
      h("div", { class: "row-between" },
        h("div", { class: "row" }, h("h3", { class: "cell-title", text: preset.name }),
          isActive ? badge("active", "ok") : null, badge(preset.source, preset.source === "tuned" ? "violet" : "muted"),
          info?.stale ? badge("stale", "warn", "Tuned on another build or model file; re-tune to refresh.") : null,
          info?.gen_tps ? badge(`${fmt.num(info.gen_tps)} tok/s`, "info") : null),
        h("div", { class: "row" }, toggle,
          h("button", { type: "button", class: "btn-sm", disabled: isActive, text: isActive ? "Active" : "Activate",
            onclick: () => updatePreset(alias, active, preset, "activate", {}) }))),
      h("p", { class: "small muted mt-sm", text: `${fmt.int(Number(s.ctx_size))} ctx · ${s.parallel} slot(s) · ${s.gpu_layers} GPU layers · ${
        s.threads === "0" ? "auto" : s.threads} threads · KV ${s.cache_type_k}/${s.cache_type_v}` }),
      form);
  });
  replace("presets", cards.length ? cards : [empty("No saved presets", "Accept a tuning result or save a stack to create one.")]);
}

async function updatePreset(alias, active, preset, action, fields) {
  if (saving) return;
  saving = true;
  setText("preset-status", "Saving preset…");
  try {
    const { presets } = await postJSON("/api/models/preset",
      { model: alias, preset: preset.name, revision: preset.revision, action, fields });
    if (selected === alias) {
      renderPresets(alias, action === "activate" ? preset.name : active, presets);
      const message = action === "activate" ? `${preset.name} is active for the next load.` : `Saved ${preset.name} for the next load.`;
      setText("preset-status", message);
      toast(message, "ok");
    }
    loadLibrary();
  } catch (error) {
    if (selected === alias) setText("preset-status", error.message);
  } finally {
    saving = false;
  }
}

async function selectModel(alias, intent, refreshPresets = false) {
  pending?.abort();
  const controller = new AbortController();
  pending = controller;
  selected = alias;
  history.replaceState(null, "", `#${new URLSearchParams({ model: alias })}`);
  tuning.target(null, null);
  goalsEditor.load(null, 0, 0);
  if (!intent) {
    $("model-detail").hidden = true;
    $("presets-card").hidden = true;
    setText("preset-status", "");
  }
  setText("plan-status", "Calculating plan…");
  try {
    const query = new URLSearchParams({ model: alias });
    if (intent) query.set("intent", intent);
    const detail = await getJSON(`/api/models/plan?${query}`, { signal: controller.signal });
    if (pending === controller) renderPlan(detail, Boolean(intent), refreshPresets);
  } catch (error) {
    if (pending === controller && error.name !== "AbortError") setText("plan-status", error.message);
  }
}

$("intent").addEventListener("change", (event) => { if (selected) selectModel(selected, event.target.value); });
$("search").addEventListener("input", renderCatalog);

async function loadLibrary() {
  try {
    const { models } = await getJSON("/api/library", { timeout: 120000 });
    rich.clear();
    for (const row of models) rich.set(row.alias, row);
    renderCatalog();
    if (selected) renderFitTable(selected);
  } catch (error) {
    if (error instanceof ApiError) setText("catalog-status", `Fit summaries unavailable: ${error.message}`);
  }
}

async function loadCatalog() {
  setText("catalog-status", "Loading models…");
  try {
    ({ models: catalog } = await getJSON("/api/models"));
    renderCatalog();
    const wanted = new URLSearchParams(location.hash.slice(1)).get("model");
    if (wanted && catalog.some((m) => m.alias === wanted) && selected !== wanted) selectModel(wanted);
    if (catalog.length) {
      setText("catalog-status", "Estimating fit…");
      await loadLibrary();
      if ($("catalog-status").textContent === "Estimating fit…") setText("catalog-status", "");
    }
  } catch (error) {
    setText("catalog-status", `Model library unavailable: ${error.message}`);
  }
}

$("refresh-library").addEventListener("click", loadCatalog);
loadCatalog();
initShell();
