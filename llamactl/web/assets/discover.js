// Discover: Hugging Face GGUF search, weights-only fit hints and one managed download.
import {
  $, badge, button, confirmAction, empty, fmt, getJSON, h, initShell, notice, postJSON, replace, setText, toast, toneOf,
} from "/assets/common.js";

let status = null;
let repos = [];
let selectedRepo = null;
let generation = 0;
let pollTimer = null;
let lastJobState = null;

function renderMeta() {
  replace("discover-meta",
    badge(status.token ? "HF token set" : "No HF token · public models only", status.token ? "ok" : "muted",
      status.token ? "Read from HF_TOKEN or the saved token file." : "Set HF_TOKEN or a token in the TUI's Discover view for gated models."),
    badge(status.folder ? `Saves to ${status.folder}/` : "No model folder", status.folder ? "info" : "warn"));
}

function renderRepos() {
  setText("repos-count", repos.length ? `${repos.length} result(s)` : "");
  replace("repos", repos.map((repo) => h("li", {}, h("button", {
    type: "button", "aria-current": repo.id === selectedRepo?.id ? "true" : null,
    onclick: (event) => {
      $("repos").querySelector("[aria-current]")?.removeAttribute("aria-current");
      event.currentTarget.setAttribute("aria-current", "true");
      openRepo(repo);
    },
  },
  h("span", { class: "title", text: repo.id }),
  h("span", { class: "sub" }, [repo.params, repo.architecture, repo.context ? `${fmt.compact(repo.context)} ctx` : "",
    `↓ ${fmt.compact(repo.downloads)}`, `♥ ${fmt.compact(repo.likes)}`, repo.updated].filter(Boolean).map((text) => h("span", { text }))),
  repo.gated || repo.blocked ? h("span", { class: "chips" }, repo.gated ? badge("gated", "warn") : null,
    repo.blocked ? badge("unsupported arch", "danger", repo.blocked) : null) : null))));
}

async function listRepos(path, label) {
  const current = ++generation;
  setText("repos-status", `${label}…`);
  replace("repos");
  try {
    const data = await getJSON(path, { timeout: 30000 });
    if (current !== generation) return;
    repos = data.repos;
    setText("repos-status", repos.length ? "" : "No GGUF repositories found.");
    renderRepos();
  } catch (error) {
    if (current === generation) setText("repos-status", error.message);
  }
}

async function openRepo(repo) {
  selectedRepo = repo;
  setText("files-repo", repo.id);
  replace("files-legend", repo.blocked ? notice(`This llama.cpp build may not run it: ${repo.blocked}`, "danger") : null);
  replace("files", h("div", { class: "skeleton tall" }));
  try {
    const data = await getJSON(`/api/discover/files?${new URLSearchParams({ repo: repo.id })}`, { timeout: 30000 });
    if (selectedRepo !== repo) return;
    replace("files-legend", repo.blocked ? notice(`This llama.cpp build may not run it: ${repo.blocked}`, "danger") : null,
      h("p", { class: "small muted legend-text", text: data.legend }));
    renderFiles(repo, data.files);
  } catch (error) {
    if (selectedRepo === repo) replace("files", empty("Could not list files", error.message));
  }
}

function renderFiles(repo, files) {
  if (!files.length) {
    replace("files", empty("No GGUF files in this repository"));
    return;
  }
  replace("files", h("table", {},
    h("thead", {}, h("tr", {}, ["File", "Quant", "Size", "Fit", ""].map((text, i) =>
      h("th", { scope: "col", class: i === 2 ? "num" : null, text })))),
    h("tbody", {}, files.map((file) => {
      const download = button("Download", { size: "sm", variant: file.best ? "primary" : "", icon: "download",
        label: `Download ${file.path}`, onclick: () => startDownload(repo, file) });
      download.dataset.download = "true";
      return h("tr", {},
        h("td", {}, h("span", { class: "cell-title", text: `${file.best ? "★ " : ""}${file.path}` }),
          file.parts > 1 ? h("span", { class: "cell-sub", text: ` ${file.parts} parts` }) : null),
        h("td", {}, file.quant ? badge(file.quant, "info") : null),
        h("td", { class: "num", text: fmt.bytes(file.size) }),
        h("td", {}, badge(file.label, toneOf(file.verdict))),
        h("td", { class: "actions" }, download));
    }))));
  syncDownloadButtons();
}

async function startDownload(repo, file) {
  if (!status?.folder) {
    toast("Add a model folder in Settings before downloading.", "warn");
    return;
  }
  const body = [`${fmt.bytes(file.size)} will be saved to your first model folder (${status.folder}/).`,
    file.verdict === "NO" ? "The weights alone do not fit this machine's memory." : "",
    repo.blocked ? `Architecture warning: ${repo.blocked}` : "",
    repo.gated ? "This repo is gated: accept its terms on Hugging Face and set a token first." : ""];
  if (!await confirmAction({ title: "Download this model?", body: body.filter(Boolean), target: `${repo.id} / ${file.path}`,
    confirm: "Download", danger: Boolean(repo.blocked) || file.verdict === "NO" })) return;
  try {
    const { job } = await postJSON("/api/discover/download", { action: "start", repo: repo.id, path: file.path });
    renderJob(job);
    schedule();
  } catch (error) {
    toast(error.message, "danger", 8000);
  }
}

function syncDownloadButtons() {
  const running = ["running", "cancelling"].includes(status?.job?.state);
  for (const node of document.querySelectorAll("[data-download]")) node.disabled = running;
}

function renderJob(job) {
  if (status) status.job = job;
  $("download-card").hidden = !job;
  syncDownloadButtons();
  if (!job) return;
  const running = ["running", "cancelling"].includes(job.state);
  setText("download-file", `${job.repo} / ${job.file}`);
  const progress = $("download-progress");
  progress.hidden = job.state === "failed";
  progress.classList.toggle("indeterminate", running && !job.total);
  progress.firstElementChild.style.setProperty("--value", job.total ? `${(100 * job.done / job.total).toFixed(1)}%`
    : job.state === "done" ? "100%" : "0%");
  setText("download-status", `${job.message}${job.total ? ` ${fmt.bytes(job.done)} of ${fmt.bytes(job.total)} (${fmt.pct(job.done, job.total)})` : ""}`);
  replace("download-actions", badge(job.state, toneOf(job.state === "running" ? "loading" : job.state)),
    job.state === "running" ? button("Cancel", { size: "sm", variant: "danger", icon: "x", onclick: cancelDownload }) : null,
    job.state === "done" ? h("a", { class: "btn btn-sm btn-primary", href: "/models", text: "Open Library" }) : null);
  if (lastJobState && lastJobState !== job.state && ["done", "failed", "cancelled"].includes(job.state)) {
    toast(job.message, job.state === "done" ? "ok" : job.state === "failed" ? "danger" : "info", 8000);
  }
  lastJobState = job.state;
}

async function cancelDownload() {
  const job = status?.job;
  if (!job) return;
  try {
    renderJob((await postJSON("/api/discover/download", { action: "cancel", id: job.id })).job);
  } catch (error) {
    toast(error.message, "danger");
  }
}

function schedule() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(refreshStatus, 1000);
}

async function refreshStatus() {
  try {
    status = await getJSON("/api/discover", { timeout: 10000 });
    renderMeta();
    renderJob(status.job);
    if (["running", "cancelling"].includes(status.job?.state)) schedule();
  } catch {
    schedule();
  }
}

$("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = $("query").value.trim();
  if (!query) return;
  for (const node of $("feeds").querySelectorAll("button")) node.setAttribute("aria-pressed", "false");
  listRepos(`/api/discover/search?${new URLSearchParams({ q: query })}`, "Searching");
});
$("feeds").addEventListener("click", (event) => {
  const target = event.target.closest("button");
  if (!target) return;
  for (const node of $("feeds").querySelectorAll("button")) node.setAttribute("aria-pressed", String(node === target));
  listRepos(`/api/discover/feed?${new URLSearchParams({ name: target.dataset.feed })}`, `Loading ${target.textContent.toLowerCase()} models`);
});

refreshStatus();
initShell();
