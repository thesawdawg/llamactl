// Settings and first-run setup over the saved config (no credentials, no bind addresses).
import { $, getJSON, initShell, postJSON, setText, toast } from "/assets/common.js";

const fields = $("settings-fields");
let saved = null;

function draft() {
  return {
    bin_dir: $("bin-dir").value,
    model_dirs: $("model-dirs").value.split("\n").map((value) => value.trim()).filter(Boolean),
    default_intent: $("default-intent").value,
    gateway_port: $("gateway-port").value,
    gateway_metrics: $("gateway-metrics").checked,
  };
}

function savedDraft(data) {
  return { bin_dir: data.bin_dir, model_dirs: data.model_dirs, default_intent: data.default_intent,
    gateway_port: String(data.gateway_port), gateway_metrics: data.gateway_metrics };
}

function dirty() {
  return saved && JSON.stringify(draft()) !== JSON.stringify(savedDraft(saved));
}

function show(data) {
  saved = data;
  setText("settings-title", data.onboarded ? "Settings" : "First-run setup");
  $("first-run").hidden = data.onboarded;
  $("bin-dir").value = data.bin_dir;
  $("model-dirs").value = data.model_dirs.join("\n");
  $("default-intent").replaceChildren(...data.intents.map(({ key, label }) => new Option(label, key)));
  $("default-intent").value = data.default_intent;
  $("gateway-port").value = data.gateway_port;
  $("gateway-metrics").checked = data.gateway_metrics;
  update();
}

function update() {
  const changed = dirty();
  $("reset-settings").hidden = !changed;
  if (saved) setText("settings-status", changed ? "Unsaved changes." : saved.onboarded ? "All changes saved." : "Not set up yet.");
}

$("settings-form").addEventListener("input", update);
$("settings-form").addEventListener("change", update);
$("reset-settings").addEventListener("click", () => saved && show(saved));
window.addEventListener("beforeunload", (event) => { if (dirty()) event.preventDefault(); });

$("settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!saved || fields.disabled) return;
  fields.disabled = true;
  setText("settings-status", "Saving…");
  try {
    show(await postJSON("/api/settings", { revision: saved.revision, fields: draft() }));
    toast("Settings saved. Running services were not restarted.", "ok");
  } catch (error) {
    setText("settings-status", error.message);
    toast(error.message, "danger", 8000);
  } finally {
    fields.disabled = false;
    $("save-settings").focus();
  }
});

getJSON("/api/settings", { timeout: 10000 }).then((data) => {
  show(data);
  fields.disabled = false;
}).catch((error) => setText("settings-status", `Settings unavailable: ${error.message}`));

initShell();
