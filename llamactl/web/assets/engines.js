// Engines: read-only view of `llamactl engines`.
import { $, badge, empty, fmt, getJSON, h, initShell, notice, replace, setText } from "/assets/common.js";

const stateTone = { found: "ok", missing: "warn", disabled: "muted", "not supported yet": "muted" };

function card(engine) {
  const facts = [["Version", engine.version], ["Source", engine.source], ["Tier", engine.tier], ["Location", engine.location]]
    .filter(([, value]) => value);
  return h("section", { class: `card${engine.state === "found" ? "" : " inset"}`, "aria-label": engine.label },
    h("div", { class: "row-between mb" },
      h("div", {}, h("h2", { text: engine.label }), h("p", { class: "cell-sub", text: engine.name })),
      badge(engine.state, stateTone[engine.state] ?? "muted")),
    facts.length ? h("dl", { class: "kv" }, facts.flatMap(([key, value]) => [h("dt", { text: key }), h("dd", { class: "mono", text: value })])) : null,
    engine.caps.length ? h("div", { class: "chips mt" }, engine.caps.map((cap) => badge(cap, "info"))) : null,
    h("div", { class: "chips mt" }, badge(engine.enabled ? "enabled" : "disabled", engine.enabled ? "ok" : "muted"),
      badge(`API key ${engine.key}`, engine.key === "set" ? "violet" : "muted")),
    engine.problems.length ? h("div", { class: "stack mt" }, engine.problems.map((p) => notice(p, "warn"))) : null);
}

async function load(force = false) {
  setText("engines-status", "Detecting engines…");
  $("engines-refresh").disabled = true;
  try {
    const data = await getJSON(`/api/engines${force ? "?refresh=1" : ""}`, { timeout: 120000 });
    replace("engines", data.engines.length ? data.engines.map(card) : [empty("No engines detected")]);
    const found = data.engines.filter((e) => e.state === "found").length;
    setText("engines-status", `${found} of ${data.engines.length} found · ${fmt.timeSec(data.at)}`);
  } catch (error) {
    setText("engines-status", `Engines unavailable: ${error.message}`);
  } finally {
    $("engines-refresh").disabled = false;
  }
}

$("engines-refresh").addEventListener("click", () => load(true));
load();
initShell();
