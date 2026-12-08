// Tuning goals editor for Library → Guided tuning: speed floors, context ceiling and stretch tiers.
import { $, button, fmt, h, replace, setText } from "/assets/common.js";

const MAX_TIERS = 3;
const FLOORS = [
  ["min_gen_tps", "Output ≥", "Generation tok/s"],
  ["min_effective_tps", "Effective ≥", "Output tok/s over the whole request"],
  ["min_prompt_tps", "Input ≥", "Prompt processing tok/s"],
];

/** Read "262144", "256k" or "0.5k" as a whole token count; NaN when malformed. */
function parseContext(text) {
  const match = /^\s*(\d+(?:\.\d+)?)\s*(k?)\s*$/i.exec(text);
  if (!match) return NaN;
  const value = Number(match[1]) * (match[2] ? 1024 : 1);
  return Number.isInteger(value) ? value : NaN;
}

function contextText(tokens) {
  return tokens % 1024 === 0 ? `${tokens / 1024}k` : fmt.int(tokens);
}

/** Read a non-negative number field; "" gives `blank`. Throws a readable error. */
function number(input, label, blank) {
  const text = input.value.trim();
  if (text === "") return blank;
  const value = Number(text);
  if (!Number.isFinite(value) || value < 0) throw new Error(`${label} must be a number of 0 or more.`);
  return value;
}

function floorText(value) {
  return value === null ? null : value === 0 ? "off" : `≥ ${fmt.num(value)}`;
}

export function tierText(tier) {
  const parts = FLOORS.map(([key, label]) => [label.replace(" ≥", "").toLowerCase(), floorText(tier[key])])
    .filter(([, text]) => text).map(([name, text]) => `${name} ${text}`);
  return `${contextText(tier.min_context)} → ${parts.join(", ") || "normal floors"}`;
}

/** Wire the editor in #tune-goals; returns `{ load, read, summary }` for tune.js. */
export function initGoals() {
  const rows = $("stretch-rows");
  const add = $("add-tier");
  let saved = null;
  let ceiling = 0;
  let trained = 0;

  function tierRow(tier = {}) {
    const index = rows.children.length + 1;
    const cell = (key, hint) => h("td", {}, h("input", {
      class: "num", name: key, inputmode: "decimal", autocomplete: "off", placeholder: "normal",
      "aria-label": `Tier ${index}: ${hint}`, value: tier[key] ?? "",
    }));
    const row = h("tr", {},
      h("td", {}, h("input", { name: "min_context", inputmode: "numeric", autocomplete: "off",
        placeholder: "256k", "aria-label": `Tier ${index}: context per request`,
        value: tier.min_context ? contextText(tier.min_context) : "" })),
      ...FLOORS.map(([key, , hint]) => cell(key, hint)),
      h("td", { class: "actions" }, button("Remove", {
        variant: "ghost", size: "sm", label: `Remove tier ${index}`,
        onclick: () => { row.remove(); changed(); },
      })));
    row.addEventListener("input", changed);
    return row;
  }

  function changed() {
    add.disabled = rows.children.length >= MAX_TIERS;
    $("stretch-empty").hidden = rows.children.length > 0;
    try {
      setText("goals-summary", summary());
      $("goals-error").hidden = true;
    } catch (error) {
      setText("goals-summary", "");
      $("goals-error").textContent = error.message;
      $("goals-error").hidden = false;
    }
  }

  function fill(goals) {
    $("goal-max-context").value = goals.max_context ? String(goals.max_context) : "";
    $("goal-gen").value = goals.min_gen_tps || "";
    $("goal-effective").value = goals.min_effective_tps || "";
    $("goal-prompt").value = goals.min_prompt_tps || "";
    $("goal-latency").value = goals.max_latency_ms || "";
    $("goal-benchmark").value = goals.benchmark;
    replace(rows, []);
    for (const tier of goals.stretch ?? []) rows.append(tierRow(tier));
    changed();
  }

  /** The goals as typed; throws an Error with a readable message. */
  function read() {
    const typed = $("goal-max-context").value.trim();
    const maxContext = typed ? parseContext(typed) : 0;
    if (!Number.isInteger(maxContext)) throw new Error("Maximum context must be a whole number of tokens (e.g. 131072 or 128k).");
    const goals = {
      max_context: maxContext,
      min_gen_tps: number($("goal-gen"), "Output floor", 0),
      min_effective_tps: number($("goal-effective"), "Effective floor", 0),
      min_prompt_tps: number($("goal-prompt"), "Input floor", 0),
      max_latency_ms: number($("goal-latency"), "Latency limit", 0),
      benchmark: $("goal-benchmark").value,
      stretch: [],
    };
    const seen = new Set();
    for (const [i, row] of [...rows.children].entries()) {
      const field = (name) => row.querySelector(`[name="${name}"]`);
      const context = parseContext(field("min_context").value);
      if (!Number.isInteger(context) || context <= 0) throw new Error(`Tier ${i + 1}: enter a context such as 262144 or 256k.`);
      if (trained && context > trained) throw new Error(`Tier ${i + 1}: ${fmt.int(context)} is above the model's trained context (${fmt.int(trained)}).`);
      if (seen.has(context)) throw new Error(`Tier ${i + 1}: two tiers share ${fmt.int(context)} tokens.`);
      seen.add(context);
      const tier = { min_context: context };
      for (const [key, label] of FLOORS) tier[key] = number(field(key), `Tier ${i + 1} ${label.replace(" ≥", "")}`, null);
      goals.stretch.push(tier);
    }
    goals.stretch.sort((a, b) => b.min_context - a.min_context);
    return goals;
  }

  /** One line describing the typed goals (throws like `read`). */
  function summary() {
    const goals = read();
    const floors = FLOORS.map(([key, label]) => goals[key] ? `${label} ${fmt.num(goals[key])} tok/s` : null).filter(Boolean);
    if (goals.max_latency_ms) floors.push(`latency ≤ ${fmt.int(goals.max_latency_ms)} ms`);
    const context = goals.max_context ? `context ≤ ${fmt.int(goals.max_context)}` : `context ≤ ${fmt.int(ceiling)} (purpose)`;
    const tiers = goals.stretch.length ? ` · stretch: ${goals.stretch.map(tierText).join("; ")}` : "";
    return `${floors.join(", ") || "no speed floors"} · ${context} · ${goals.benchmark} suite${tiers}`;
  }

  add.addEventListener("click", () => {
    if (rows.children.length >= MAX_TIERS) return;
    const row = tierRow();
    rows.append(row);
    changed();
    row.querySelector("input").focus();
  });
  for (const id of ["goal-max-context", "goal-gen", "goal-effective", "goal-prompt", "goal-latency", "goal-benchmark"]) {
    $(id).addEventListener("input", changed);
  }
  $("reset-goals").addEventListener("click", () => { if (saved) fill(saved); });

  return {
    /** Show the saved (or default) goals of the selected model and purpose. */
    load(goals, purposeCeiling, trainedContext) {
      saved = goals;
      ceiling = purposeCeiling;
      trained = trainedContext;
      setText("goals-ceiling", `Blank uses the purpose ceiling (${fmt.int(ceiling)}); the model was trained on ${fmt.int(trained)}.`);
      $("tune-goals").hidden = !goals;
      if (goals) fill(goals);
    },
    read,
    summary,
  };
}
