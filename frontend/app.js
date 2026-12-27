"use strict";

const $ = (id) => document.getElementById(id);
const setText = (id, value) => { $(id).textContent = value; };
const count = (n) => Number.isFinite(n) ? n.toLocaleString("en-US") : "—";
const pct = (n, digits = 1) => Number.isFinite(n) ? (n * 100).toFixed(digits) + "%" : "—";
const fixed = (n, digits = 4) => Number.isFinite(n) ? n.toFixed(digits) : "—";
const clampPercent = (n) => Math.max(0, Math.min(100, n * 100));
const width = (id, n) => { $(id).style.width = clampPercent(n) + "%"; };
const state = { model: null, ready: false, busy: false, connecting: false, partition: "holdout", revision: 0 };
const titles = { scenario: "Scenario lab", evaluation: "Evaluation", audit: "Subgroup audit", model: "Model details" };
const form = $("scenario-form");
const example = {
  education_of_employee: "Master's", has_job_experience: "N", requires_job_training: "Y",
  no_of_employees: 250, yr_of_estab: 1998, region_of_employment: "Northeast",
  prevailing_wage: 28.5, unit_of_wage: "Hour", full_time_position: "Y"
};
const labels = {
  no_of_employees: "Number of employees", yr_of_estab: "Year established", prevailing_wage: "Prevailing wage",
  education_of_employee: "Education level", has_job_experience: "Prior job experience",
  requires_job_training: "Job training required", region_of_employment: "Region of employment",
  unit_of_wage: "Wage unit", full_time_position: "Employment type"
};

function element(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  try {
    const response = await fetch(path, { ...options, signal: controller.signal, cache: "no-store" });
    const data = await response.json();
    if (!response.ok) {
      let message = data.reason || data.detail || ("Request failed (" + response.status + ").");
      if (Array.isArray(message)) {
        message = message.map((item) => {
          const name = (item.loc || []).at(-1);
          return (labels[name] || name || "Input") + ": " + item.msg;
        }).join("; ");
      }
      throw new Error(typeof message === "string" ? message : "Request failed.");
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("The request timed out. Try again.");
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

function switchView() {
  const requested = location.hash.replace(/^#/, "");
  const active = Object.hasOwn(titles, requested) ? requested : "scenario";
  document.querySelectorAll(".view").forEach((view) => { view.hidden = view.id !== "view-" + active; });
  document.querySelectorAll("[data-view]").forEach((link) => {
    if (link.dataset.view === active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  document.title = titles[active] + " · EasyVisa Lab";
}
window.addEventListener("hashchange", () => {
  if (location.hash === "#main") return;
  switchView();
  window.scrollTo({ top: 0 });
});
switchView();

function syncRunButton() {
  $("run-scenario").disabled = !state.ready || state.busy || state.connecting;
  setText("run-label", state.busy ? "Running scenario…" : "Run scenario");
  $("run-scenario").setAttribute("aria-busy", String(state.busy));
}

function serviceStatus(status) {
  const ready = status === "ready";
  const offline = status === "offline";
  $("top-dot").classList.toggle("ready", ready);
  $("top-dot").classList.toggle("offline", offline);
  setText("top-status", ready ? "Model ready" : offline ? "Model unavailable" : "Connecting");
}

async function connect() {
  if (state.connecting) return;
  state.connecting = true;
  state.ready = false;
  syncRunButton();
  $("refresh-model").disabled = true;
  $("retry-model").disabled = true;
  $("connection-error").hidden = true;
  serviceStatus("connecting");
  try {
    const health = await api("/health");
    if (health.status !== "ok") throw new Error("The service is not healthy.");
    const ready = await api("/ready");
    if (ready.status !== "ready") throw new Error(ready.reason || "The model is not ready.");
    const model = await api("/api/model");
    if (ready.model_version !== model.version) throw new Error("Model version mismatch. Refresh and try again.");
    if (state.model && state.model.version !== model.version) invalidateResult("Model changed", "Run the scenario again.");
    state.model = model;
    renderModel();
    renderPartition();
    state.ready = true;
    serviceStatus("ready");
  } catch (error) {
    state.ready = false;
    state.model = null;
    renderModel();
    renderPartition();
    invalidateResult("Model unavailable", "Refresh model status.");
    serviceStatus("offline");
    setText("connection-message", error.message || "Could not reach the model API.");
    $("connection-error").hidden = false;
  } finally {
    state.connecting = false;
    $("refresh-model").disabled = false;
    $("retry-model").disabled = false;
    syncRunButton();
  }
}
$("refresh-model").addEventListener("click", connect);
$("retry-model").addEventListener("click", connect);

function renderModel() {
  const m = state.model;
  const h = m?.holdout;
  setText("summary-accuracy", pct(h?.metrics?.accuracy, 2));
  setText("summary-f1", pct(h?.metrics?.macro_f1, 2));
  setText("summary-auc", fixed(h?.metrics?.roc_auc));
  setText("summary-count", count(h?.n));
  setText("model-name", m?.model_name || "Model");
  setText("model-calibration", m ? m.calibration + " calibration" : "Awaiting metadata");
  setText("model-experiment", m?.experiment_id || "—");
  setText("model-threshold", fixed(m?.threshold, 2));
  setText("model-train", count(m?.trained_rows));
  setText("model-val", count(m?.validation?.n));
  setText("model-test", count(m?.holdout?.n));
  setText("model-version", m?.version || "—");
  setText("model-sha", m?.model_sha256 || "—");
  setText("dataset-sha", m?.dataset_sha256 || "—");
  document.querySelectorAll(".copy-button").forEach((button) => { button.disabled = !m; });
  $("runtime-versions").replaceChildren();
  const runtimeNames = { python: "Python", scikit_learn: "scikit-learn", numpy: "NumPy", pandas: "pandas", joblib: "joblib" };
  for (const [key, value] of Object.entries(m?.runtime_versions || {})) {
    const row = element("div");
    row.append(element("dt", "", runtimeNames[key] || key), element("dd", "", value));
    $("runtime-versions").append(row);
  }
  $("feature-list").replaceChildren(...(m?.feature_names || []).map((feature) => element("li", "", labels[feature] || feature)));
  const config = m?.training_config;
  const configRows = config ? [
    ["Random seed", config.seed], ["Trees per forest", config.model.n_estimators],
    ["Maximum depth", config.model.max_depth], ["Minimum leaf samples", config.model.min_samples_leaf],
    ["Class weighting", config.model.class_weight], ["Calibration folds", config.calibration.folds]
  ] : [];
  $("training-config").replaceChildren(...configRows.map(([name, value]) => {
    const row = element("div");
    row.append(element("dt", "", name), element("dd", "", String(value)));
    return row;
  }));
}

function setPartition(partition) {
  if (!["validation", "holdout"].includes(partition)) return;
  state.partition = partition;
  document.querySelectorAll("[data-partition]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.partition === partition));
  });
  renderPartition();
}
document.querySelectorAll("[data-partition]").forEach((button) => {
  button.addEventListener("click", () => setPartition(button.dataset.partition));
});

const metrics = [
  ["accuracy", "Accuracy", true],
  ["macro_f1", "Macro F1", true],
  ["balanced_accuracy", "Balanced accuracy", true],
  ["roc_auc", "ROC-AUC", false],
  ["pr_auc", "Average precision (Denied)", false],
  ["brier", "Brier score", false]
];

function ratio(numerator, denominator) {
  return denominator ? numerator / denominator : null;
}

function renderClassMetrics(matrix) {
  const rows = $("class-rows");
  rows.replaceChildren();
  if (!matrix) {
    const row = element("tr");
    const cell = element("td", "", "—");
    cell.colSpan = 5;
    row.append(cell); rows.append(row);
    setText("baseline-accuracy", "—");
    setText("baseline-f1", "—");
    return;
  }
  const [[tn, fp], [fn, tp]] = matrix;
  for (const [label, correct, missed, extra] of [["Certified", tn, fp, fn], ["Denied", tp, fn, fp]]) {
    const row = element("tr");
    const heading = element("th", "", label);
    heading.setAttribute("scope", "row");
    row.append(heading, ...[
      pct(ratio(correct, correct + extra), 2),
      pct(ratio(correct, correct + missed), 2),
      pct(ratio(2 * correct, 2 * correct + missed + extra), 2),
      count(correct + missed)
    ].map((value) => element("td", "", value)));
    rows.append(row);
  }
  const certified = tn + fp, total = certified + fn + tp;
  setText("baseline-accuracy", pct(ratio(certified, total), 2));
  setText("baseline-f1", pct(ratio(certified, total + certified), 2));
}

function renderPartition() {
  const partition = state.model?.[state.partition];
  const cards = metrics.map(([key, label, percentage]) => {
    const card = element("article", "evaluation-metric");
    const value = partition?.metrics?.[key];
    card.append(element("span", "", label), element("strong", "", percentage ? pct(value, 2) : fixed(value)));
    return card;
  });
  $("evaluation-metrics").replaceChildren(...cards);
  setText("matrix-count", partition ? count(partition.n) + " records" : "—");
  const matrix = partition?.confusion_matrix;
  for (let row = 0; row < 2; row++) {
    for (let column = 0; column < 2; column++) {
      const node = $("matrix-" + row + column);
      node.textContent = count(matrix?.[row]?.[column]);
      node.classList.toggle("incorrect", row !== column);
      // Color marks correct vs. incorrect rather than approval vs. denial.
      const proportion = matrix ? matrix[row][column] / Math.max(1, ...matrix.flat()) : 0;
      node.style.background = row === column ? "rgba(77,158,137," + (.10 + .28 * proportion) + ")" : "rgba(200,144,84," + (.12 + .29 * proportion) + ")";
    }
  }
  renderClassMetrics(matrix);
  setText("audit-support", partition ? "Minimum class support: " + partition.minimum_class_support_for_audit + " records." : "");
  $("audit-rows").replaceChildren();
  if (!partition?.subgroup_audit?.length) {
    const row = element("tr");
    const cell = element("td", "empty-table", "No subgroup results available");
    cell.colSpan = 7; row.append(cell); $("audit-rows").append(row);
  } else {
    for (const group of partition.subgroup_audit) {
      const row = element("tr");
      row.append(element("td", "", group.continent), element("td", "numeric", count(group.n)),
        element("td", "numeric", count(group.certified_n)), element("td", "numeric", count(group.denied_n)));
      for (const [key, color] of [["denied_recall", "certified"], ["false_denied_rate", "denied"]]) {
        const cell = element("td");
        const container = element("div", "rate-cell");
        const track = element("div", "track");
        const fill = element("span", color);
        fill.style.width = clampPercent(group[key] ?? 0) + "%";
        track.append(fill);
        track.setAttribute("aria-hidden", "true");
        container.append(element("span", "", pct(group[key])), track);
        cell.append(container); row.append(cell);
      }
      row.append(element("td", "numeric", pct(group.macro_f1, 2)));
      $("audit-rows").append(row);
    }
  }
}

function invalidateResult(title = "Inputs changed", description = "Run the scenario again.") {
  state.revision += 1;
  $("result-content").hidden = true;
  $("result-empty").hidden = false;
  $("result-empty").querySelector("h3").textContent = title;
  $("result-empty").querySelector("p").textContent = description;
  $("form-error").hidden = true;
}

form.addEventListener("input", () => invalidateResult());
form.addEventListener("reset", () => invalidateResult("No result", "Run a hypothetical scenario."));
$("load-example").addEventListener("click", () => {
  for (const [name, value] of Object.entries(example)) form.elements[name].value = value;
  invalidateResult("Example loaded", "Run the hourly scenario.");
});

function renderResult(result) {
  const denied = result.probabilities.denied;
  const certified = result.probabilities.certified;
  const threshold = result.classification_threshold;
  setText("result-label", result.predicted_historical_label);
  setText("prob-certified", pct(certified, 2));
  setText("prob-denied", pct(denied, 2));
  width("prob-certified-bar", certified); width("prob-denied-bar", denied);
  $("prob-stack").setAttribute("aria-label", "Certified " + pct(certified, 2) + ", Denied " + pct(denied, 2));
  setText("threshold-text", "Threshold " + pct(threshold, 0));
  $("threshold-track").querySelector(".threshold-zone").style.left = clampPercent(threshold) + "%";
  $("threshold-marker").style.left = clampPercent(threshold) + "%";
  $("score-marker").style.left = clampPercent(denied) + "%";
  $("threshold-track").setAttribute("aria-label", "Denied score " + pct(denied, 2) + " and threshold " + pct(threshold, 0));
  setText("result-latency", fixed(result.inference_ms, 1) + " ms");
  setText("result-version", result.model_version.slice(0, 12) + "…");
  $("result-version").title = result.model_version;
  $("result-empty").hidden = true;
  $("result-content").hidden = false;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.busy || !state.ready || !form.reportValidity()) return;
  state.busy = true;
  syncRunButton();
  $("form-error").hidden = true;
  const revision = state.revision;
  const data = Object.fromEntries(new FormData(form));
  for (const name of ["no_of_employees", "yr_of_estab", "prevailing_wage"]) data[name] = Number(data[name]);
  $("result-content").hidden = true;
  $("result-empty").hidden = false;
  $("result-empty").querySelector("h3").textContent = "Running scenario";
  $("result-empty").querySelector("p").textContent = "Computing probabilities.";
  try {
    const result = await api("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data)
    });
    if (revision !== state.revision) return;
    if (result.model_version !== state.model?.version) throw new Error("Model version changed. Refresh model status before retrying.");
    renderResult(result);
  } catch (error) {
    if (revision !== state.revision) return;
    $("result-empty").querySelector("h3").textContent = "Scenario could not run";
    $("result-empty").querySelector("p").textContent = "Check the inputs or refresh the model status, then try again.";
    setText("form-error", error.message);
    $("form-error").hidden = false;
  } finally {
    state.busy = false;
    syncRunButton();
  }
});

document.querySelectorAll(".copy-button").forEach((button) => {
  button.addEventListener("click", async () => {
    const value = $(button.dataset.copy).textContent;
    try {
      await navigator.clipboard.writeText(value);
      setText("copy-status", "Copied to clipboard.");
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents($(button.dataset.copy));
      selection.removeAllRanges(); selection.addRange(range);
      setText("copy-status", "Text selected. Copy using Ctrl+C or Command+C.");
    }
  });
});
renderModel();
renderPartition();
connect();
