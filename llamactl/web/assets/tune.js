// Guided tuning panel shared by Library and Stacks: one local benchmark job at a time.
import { $, badge, fmt, h, replace, setText, toast } from "/assets/common.js";
import { tierText } from "/assets/goals.js";

const ACTIVE = ["running", "cancelling"];

function delta(candidate, baseline) {
  if (candidate === null || baseline === null || !baseline) return null;
  const change = (candidate - baseline) / baseline;
  return h("span", { class: change >= 0 ? "delta-up small" : "delta-down small",
    text: ` ${change >= 0 ? "+" : ""}${Math.round(change * 100)}%` });
}

function stretchNote(job) {
  const perSlot = job.candidate ? job.candidate.context / Math.max(1, job.candidate.slots) : 0;
  return perSlot && perSlot < job.stretch.min_context
    ? `The tier's own context did not pass; this is the largest context below it that met ${tierText(job.stretch)}.`
    : `Met the stretch tier ${tierText(job.stretch)}.`;
}

function comparison(title, data, other, tone, note) {
  const card = h("section", { class: "card inset" }, h("div", { class: "row-between mb" }, h("h3", { text: title }), badge(title.split(" ")[0], tone)),
    note ? h("p", { class: "small muted mb", text: note }) : null);
  if (!data) {
    card.append(h("p", { class: "small muted", text: "No completed comparison." }));
    return card;
  }
  card.append(h("dl", { class: "kv" },
    h("dt", { text: "Total context" }), h("dd", { class: "num", text: fmt.int(data.context) }),
    h("dt", { text: "Slots" }), h("dd", { class: "num", text: String(data.slots) }),
    h("dt", { text: "GPU layers" }), h("dd", { class: "num", text: data.gpu_layers }),
    h("dt", { text: "CPU threads" }), h("dd", { class: "num", text: data.threads ? String(data.threads) : "auto" }),
    h("dt", { text: "Output tok/s" }), h("dd", { class: "num", text: fmt.num(data.output_tps) }),
    h("dt", { text: "Effective tok/s" }), h("dd", { class: "num", text: fmt.num(data.effective_tps) })));
  if (!data.workloads.length) {
    card.append(h("p", { class: "small muted mt", text: "No workload measurements." }));
    return card;
  }
  const baseline = new Map((other?.workloads ?? []).map((w) => [w.label, w]));
  card.append(h("div", { class: "table-wrap mt" }, h("table", {},
    h("thead", {}, h("tr", {}, ["Workload", "Latency", "In tok/s", "Out tok/s"].map((text, i) =>
      h("th", { scope: "col", class: i ? "num" : null, text })))),
    h("tbody", {}, data.workloads.map((w) => {
      const base = tone === "ok" ? baseline.get(w.label) : null;
      return h("tr", {},
        h("td", {}, h("span", { class: "cell-title", text: w.label }), h("span", { class: "cell-sub", text: ` ${fmt.int(w.tokens)} tok` })),
        h("td", { class: "num", text: fmt.ms(w.latency_ms) }),
        h("td", { class: "num" }, fmt.num(w.input_tps), base ? delta(w.input_tps, base.input_tps) : null),
        h("td", { class: "num" }, fmt.num(w.output_tps), base ? delta(w.output_tps, base.output_tps) : null));
    })))));
  return card;
}

/**
 * Wire the tuning panel. `readJson(path, signal, options)` performs requests; `accepted(model)`
 * runs after a candidate is saved.
 */
export function initTuning(readJson, accepted) {
  const route = "/api/models/tune";
  const start = $("start-tune");
  const cancel = $("cancel-tune");
  const accept = $("accept-tune");
  const keep = $("keep-tune");
  const status = $("tune-status");
  const requestError = $("tune-error");
  const review = $("tune-review");
  const progress = $("tune-progress");
  let reviewed = null;
  let reviewedRequest = null;   // the start request as reviewed, edited goals included
  let selection = null;
  let job = null;
  let busy = false;
  let generation = 0;
  let lastComparison = "";

  function controls() {
    start.disabled = busy || !selection || ["running", "cancelling", "ready"].includes(job?.state);
    cancel.hidden = !ACTIVE.includes(job?.state);
    cancel.disabled = busy || job?.state === "cancelling";
    accept.hidden = keep.hidden = job?.state !== "ready";
    accept.disabled = keep.disabled = busy;
  }

  function render(next) {
    job = next;
    controls();
    const trial = job?.progress;
    const running = ACTIVE.includes(job?.state);
    const message = job ? `${job.model} · ${job.intent} — ${job.message}${trial && running
      ? ` Trial ${trial.trial} of up to ${trial.limit}${trial.phase ? ` (${trial.phase})` : ""}.` : ""}` : "No tuning job.";
    setText(status, message);
    if (progress) {
      progress.hidden = !running;
      progress.classList.toggle("indeterminate", running && !trial);
      if (trial) progress.firstElementChild.style.setProperty("--value", `${Math.min(100, (100 * trial.trial) / Math.max(1, trial.limit))}%`);
    }
    const key = job?.baseline || job?.candidate ? `${job.id}:${job.state}` : "";
    if (key !== lastComparison) {
      lastComparison = key;
      replace("tune-comparison", key ? [
        comparison("Baseline · starting profile", job.baseline, null, "muted"),
        job.stretch
          ? comparison("Candidate · stretch tier", job.candidate, job.baseline, "ok", stretchNote(job))
          : comparison("Candidate · tuned", job.candidate, job.baseline, "ok"),
        job.stretch ? comparison("Fallback · normal floors", job.fallback, job.baseline, "info",
          job.fallback ? "Largest context that met the normal floors. Accepting saves the stretch candidate."
            : "Nothing met the normal floors.") : null,
      ] : []);
    }
  }

  async function poll() {
    const attempt = generation;
    if (!busy && !document.hidden) {
      try {
        const { job: next } = await readJson(route, AbortSignal.timeout(5000));
        if (attempt === generation && !busy) render(next);
      } catch {
        if (attempt === generation && !busy) setText(status, "Tuning status unavailable. Retrying…");
      }
    }
    setTimeout(poll, ACTIVE.includes(job?.state) ? 1500 : 4000);
  }

  async function post(body) {
    if (busy) return;
    busy = true;
    requestError.hidden = true;
    generation += 1;
    controls();
    try {
      const { job: next } = await readJson(route, AbortSignal.timeout(15000), {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      render(next);
      if (next.state === "accepted") {
        toast(`Saved the tuned preset for ${next.model}. It applies on the next load.`, "ok");
        accepted(next.model);
      }
    } catch (error) {
      requestError.textContent = error.message || "Tuning request failed. Check the job status before retrying.";
      requestError.hidden = false;
    } finally {
      busy = false;
      controls();
    }
  }

  start.addEventListener("click", () => {
    if (!selection || start.disabled || review.open) return;
    reviewed = selection;
    reviewedRequest = selection.request;
    const goalsLine = $("tune-review-goals");
    if (selection.goals) {
      try {
        reviewedRequest = { ...selection.request, goals: selection.goals.read() };
        goalsLine.textContent = `Goals: ${selection.goals.summary()}`;
      } catch (error) {
        requestError.textContent = error.message;
        requestError.hidden = false;
        $("tune-goals").open = true;
        return;
      }
    }
    if (goalsLine) goalsLine.hidden = !selection.goals;
    requestError.hidden = true;
    $("tune-review-target").textContent = reviewed.label;
    review.returnValue = "";
    review.showModal();
  });
  review.addEventListener("close", () => {
    const target = reviewed;
    reviewed = null;
    if (review.returnValue === "start" && target && !start.disabled && target === selection) post(reviewedRequest);
    else start.focus();
  });
  for (const [node, action] of [[cancel, "cancel"], [accept, "accept"], [keep, "keep"]]) {
    node.addEventListener("click", () => { if (job) post({ action, id: job.id }); });
  }
  function select(request, label, goals = null) {
    selection = request ? { request, label, goals } : null;
    $("tune-target").textContent = label;
    controls();
  }

  poll();
  return {
    /** Tune one model's preset; `goals` is the goals editor (`initGoals`), if the page has one. */
    target(model, intent, goals = null) {
      select(model && intent ? { action: "start", model, intent } : null,
        model && intent ? `Model: ${model} · Purpose: ${intent}` : "Choose a model and purpose to tune.", goals);
    },
    stackTarget(item, member) {
      if (!item) {
        select(null, "Choose a member from Saved stacks.");
        return;
      }
      const model = member === "text" ? item.model : item.partner;
      select({ action: "start-stack", stack: item.name, member, revision: item.revision },
        `Stack: ${item.name} · ${member === "text" ? "Text" : "Decision"} model: ${model}`);
    },
  };
}
