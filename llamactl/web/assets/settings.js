const node = (id) => document.getElementById(id);
const status = node("settings-status");
const fields = node("settings-fields");
let revision = null;

async function json(path, options = {}) {
  const response = await fetch(path, {signal: AbortSignal.timeout(10000), ...options});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Settings request failed.");
  return data;
}

function show(data) {
  revision = data.revision;
  node("settings-title").textContent = data.onboarded ? "Settings" : "First-run setup";
  node("bin-dir").value = data.bin_dir;
  node("model-dirs").value = data.model_dirs.join("\n");
  node("default-intent").replaceChildren(...data.intents.map(({key, label}) => new Option(label, key)));
  node("default-intent").value = data.default_intent;
  node("gateway-port").value = data.gateway_port;
  node("gateway-metrics").checked = data.gateway_metrics;
}

node("settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!revision || fields.disabled) return;
  const draft = {
    bin_dir: node("bin-dir").value,
    model_dirs: node("model-dirs").value.split("\n").map((value) => value.trim()).filter(Boolean),
    default_intent: node("default-intent").value,
    gateway_port: node("gateway-port").value,
    gateway_metrics: node("gateway-metrics").checked,
  };
  fields.disabled = true;
  status.textContent = "Saving…";
  try {
    const {token} = await json("/api/session");
    show(await json("/api/settings", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Llamactl-Token": token},
      body: JSON.stringify({revision, fields: draft}),
    }));
    status.textContent = "Saved. Running services were not restarted.";
  } catch (error) {
    status.textContent = error instanceof TypeError ? "Settings unavailable. Check before retrying." : error.message;
  } finally {
    fields.disabled = false;
    node("save-settings").focus();
  }
});

json("/api/settings").then((data) => {
  show(data);
  fields.disabled = false;
  status.textContent = data.onboarded ? "Showing saved settings." : "Choose the local binary, model folders, and default purpose.";
}).catch(() => { status.textContent = "Settings unavailable. Reload to retry."; });
