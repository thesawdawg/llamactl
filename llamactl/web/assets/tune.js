const byId = (id) => document.getElementById(id);
const make = (tag, text) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
};

function comparison(title, data) {
  const card = make("section");
  card.append(make("h3", title));
  if (!data) {
    card.append(make("p", "No completed comparison."));
    return card;
  }
  card.append(make("p", `${data.context} total context · ${data.slots} slots · ${data.gpu_layers} GPU layers · ${data.threads} CPU threads`));
  if (!data.workloads.length) card.append(make("p", "No workload measurements."));
  const workloads = make("ul");
  for (const sample of data.workloads) {
    const detail = [`${sample.tokens} occupied tokens`];
    if (sample.latency_ms !== null) detail.push(`${sample.latency_ms} ms`);
    if (sample.input_tps !== null) detail.push(`${sample.input_tps} input tok/s`);
    if (sample.output_tps !== null) detail.push(`${sample.output_tps} output tok/s`);
    workloads.append(make("li", `${sample.label}: ${detail.join(" · ")}`));
  }
  if (workloads.childNodes.length) card.append(workloads);
  return card;
}

export function initTuning(readJson, accepted) {
  const route = "/api/models/tune";
  const start = byId("start-tune");
  const cancel = byId("cancel-tune");
  const accept = byId("accept-tune");
  const keep = byId("keep-tune");
  const status = byId("tune-status");
  const requestError = byId("tune-error");
  const review = byId("tune-review");
  let reviewed = null;
  let selection = null;
  let job = null;
  let busy = false;
  let generation = 0;
  let lastComparison = "";

  function controls() {
    start.disabled = busy || !selection || ["running", "cancelling", "ready"].includes(job?.state);
    cancel.hidden = !["running", "cancelling"].includes(job?.state);
    cancel.disabled = busy || job?.state === "cancelling";
    accept.hidden = keep.hidden = job?.state !== "ready";
    accept.disabled = keep.disabled = busy;
  }

  function render(next) {
    job = next;
    controls();
    const trial = job?.progress;
    const message = job ? `${job.model} / ${job.intent}: ${job.message}${trial && ["running", "cancelling"].includes(job.state)
      ? ` Trial ${trial.trial} of up to ${trial.limit}.` : ""}` : "No tuning job.";
    if (status.textContent !== message) status.textContent = message;
    const key = job?.baseline || job?.candidate ? job.id : "";
    if (key !== lastComparison) {
      lastComparison = key;
      byId("tune-comparison").replaceChildren(...(key ? [
        comparison("Starting profile · baseline", job.baseline), comparison("Tuned candidate", job.candidate),
      ] : []));
    }
  }

  async function poll() {
    const attempt = generation;
    if (!busy) {
      try {
        const {job: next} = await readJson(route, AbortSignal.timeout(5000));
        if (attempt === generation && !busy) render(next);
      } catch {
        if (attempt === generation && !busy) status.textContent = "Tuning status unavailable. Retrying…";
      }
    }
    setTimeout(poll, 2000);
  }

  async function post(body) {
    if (busy) return;
    busy = true;
    requestError.hidden = true;
    generation += 1;
    controls();
    try {
      const {token} = await readJson("/api/session", AbortSignal.timeout(5000));
      const {job: next} = await readJson(route, AbortSignal.timeout(15000), {
        method: "POST",
        headers: {"Content-Type": "application/json", "X-Llamactl-Token": token},
        body: JSON.stringify(body),
      });
      render(next);
      if (next.state === "accepted") accepted(next.model);
    } catch (error) {
      requestError.textContent = error instanceof TypeError ? "Tuning request failed. Check the job status before retrying." : error.message;
      requestError.hidden = false;
    } finally {
      busy = false;
      controls();
    }
  }

  start.addEventListener("click", () => {
    if (!selection || start.disabled || review.open) return;
    reviewed = selection;
    byId("tune-review-target").textContent = reviewed.label;
    review.returnValue = "";
    review.showModal();
  });
  review.addEventListener("close", () => {
    const target = reviewed;
    reviewed = null;
    if (review.returnValue === "start" && target && !start.disabled && target === selection) {
      post(target.request);
    }
  });
  for (const [button, action] of [[cancel, "cancel"], [accept, "accept"], [keep, "keep"]]) {
    button.addEventListener("click", () => { if (job) post({action, id: job.id}); });
  }
  function select(request, label) {
    selection = request ? {request, label} : null;
    byId("tune-target").textContent = label;
    controls();
  }

  poll();
  return {
    target(model, intent) {
      select(model && intent ? {action: "start", model, intent} : null,
        model && intent ? `Model: ${model} · Purpose: ${intent}` : "Choose a model and purpose to tune.");
    },
    stackTarget(item, member) {
      if (!item) {
        select(null, "Choose a member from Saved stacks.");
        return;
      }
      const model = member === "text" ? item.model : item.partner;
      select({action: "start-stack", stack: item.name, member, revision: item.revision},
        `Stack: ${item.name} · ${member === "text" ? "Text" : "Decision"} model: ${model}`);
    },
  };
}
