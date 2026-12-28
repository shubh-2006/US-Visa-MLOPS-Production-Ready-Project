"use strict";

const $ = (id) => document.getElementById(id);
const setText = (id, value) => { $(id).textContent = value; };
const count = (n) => Number.isFinite(n) ? n.toLocaleString("en-US") : "—";
const pct = (n, digits = 1) => Number.isFinite(n) ? (n * 100).toFixed(digits) + "%" : "—";
const fixed = (n, digits = 4) => Number.isFinite(n) ? n.toFixed(digits) : "—";
const clampPercent = (n) => Math.max(0, Math.min(100, n * 100));
const width = (id, n) => { $(id).style.width = clampPercent(n) + "%"; };
const state = { model: null, ready: false, busy: false, connecting: false, partition: "holdout", revision: 0, research: null, researchError: "Waiting for research data.", study: "nested" };
const titles = { scenario: "Scenario lab", experiments: "Experiments", diagnostics: "Model diagnostics", evaluation: "Evaluation", audit: "Subgroup audit", model: "Model details" };
const form = $("scenario-form");
// Synthetic profiles. No record was copied from the dataset or ranked by predicted output.
const referenceScenario = {
  education_of_employee: "Bachelor's", has_job_experience: "Y", requires_job_training: "N",
  no_of_employees: 2000, yr_of_estab: 2000, region_of_employment: "South",
  prevailing_wage: 65000, unit_of_wage: "Year", full_time_position: "Y"
};
const scenarioPresets = {
  annual_reference: referenceScenario,
  annual_masters: {...referenceScenario, education_of_employee: "Master's", prevailing_wage: 82000,
    region_of_employment: "Northeast", no_of_employees: 650},
  annual_doctorate: {...referenceScenario, education_of_employee: "Doctorate", prevailing_wage: 90000,
    region_of_employment: "West", no_of_employees: 400, yr_of_estab: 1980},
  annual_no_experience: {...referenceScenario, has_job_experience: "N", requires_job_training: "Y",
    prevailing_wage: 48000, no_of_employees: 300, region_of_employment: "Midwest"},
  hourly_training: {...referenceScenario, education_of_employee: "High School", has_job_experience: "N",
    requires_job_training: "Y", prevailing_wage: 24, unit_of_wage: "Hour", no_of_employees: 250,
    yr_of_estab: 1998, region_of_employment: "Northeast"},
  hourly_part_time: {...referenceScenario, education_of_employee: "High School", prevailing_wage: 20,
    unit_of_wage: "Hour", full_time_position: "N", no_of_employees: 75, yr_of_estab: 2008},
  weekly_training: {...referenceScenario, education_of_employee: "Bachelor's", has_job_experience: "N",
    requires_job_training: "Y", prevailing_wage: 1000, unit_of_wage: "Week",
    no_of_employees: 180, region_of_employment: "West"},
  monthly_small: {...referenceScenario, prevailing_wage: 4500, unit_of_wage: "Month",
    no_of_employees: 35, yr_of_estab: 2010, region_of_employment: "Midwest"}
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
  state.research = null;
  state.researchError = "Loading research data…";
  renderResearch();
  renderPartition();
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
    try {
      const research = await api("/api/research");
      if (research.model_version !== model.version || research.model_sha256 !== model.model_sha256
          || research.dataset_sha256 !== model.dataset_sha256) throw new Error("Research identity mismatch.");
      state.research = research;
      state.researchError = "";
    } catch (_error) {
      state.researchError = "No verified research snapshot for this model.";
    }
    renderResearch();
    renderPartition();
  } catch (error) {
    state.ready = false;
    state.model = null;
    state.research = null;
    state.researchError = "Research requires the pinned benchmark model.";
    renderResearch();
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
  document.querySelectorAll(".copy-button").forEach((button) => {
    button.disabled = !m || (button.dataset.copy.startsWith("research-") && !state.research);
  });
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

function renderClassMetrics(matrix, evidence = null) {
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
    if (label === "Denied") {
      const ci = evidence?.confidence_intervals?.metrics?.denied_recall;
      if (ci) row.children[2].append(element("span", "metric-interval", pct(ci.lower, 2) + "–" + pct(ci.upper, 2)));
    }
    rows.append(row);
  }
  const certified = tn + fp, total = certified + fn + tp;
  setText("baseline-accuracy", pct(ratio(certified, total), 2));
  setText("baseline-f1", pct(ratio(certified, total + certified), 2));
}

function renderPartition() {
  const partition = state.model?.[state.partition];
  const evidence = state.research?.diagnostics?.[state.partition];
  const cards = metrics.map(([key, label, percentage]) => {
    const card = element("article", "evaluation-metric");
    const value = partition?.metrics?.[key];
    card.append(element("span", "", label), element("strong", "", percentage ? pct(value, 2) : fixed(value)));
    const ci = evidence?.confidence_intervals?.metrics?.[key === "pr_auc" ? "average_precision" : key];
    if (ci) {
      const format = percentage ? (n) => pct(n, 2) : fixed;
      card.append(element("span", "metric-interval", format(ci.lower) + "–" + format(ci.upper) + " (95% CI)"));
    }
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
  renderClassMetrics(matrix, evidence);
  setText("audit-support", partition ? "Minimum class support: " + partition.minimum_class_support_for_audit + " records." : "");
  $("audit-interval-note").hidden = !evidence;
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
        const interval = evidence?.subgroup_uncertainty?.find((item) => item.continent === group.continent)?.[key];
        if (interval) container.append(element("span", "metric-interval", pct(interval.lower) + "–" + pct(interval.upper)));
        cell.append(container); row.append(cell);
      }
      row.append(element("td", "numeric", pct(group.macro_f1, 2)));
      $("audit-rows").append(row);
    }
  }
  renderEvidence(evidence);
}

function invalidateResult(title = "Inputs changed", description = "Run the scenario again.") {
  state.revision += 1;
  $("result-content").hidden = true;
  $("result-empty").hidden = false;
  $("result-empty").querySelector("h3").textContent = title;
  $("result-empty").querySelector("p").textContent = description;
  $("form-error").hidden = true;
}

function loadScenarioPreset(key) {
  if (!Object.hasOwn(scenarioPresets, key)) return;
  for (const [name, value] of Object.entries(scenarioPresets[key])) form.elements[name].value = String(value);
  $("scenario-preset").value = key;
  invalidateResult("Example loaded", "Run the scenario to inspect the model output.");
}

form.addEventListener("input", () => {
  $("scenario-preset").value = "custom";
  invalidateResult();
});
form.addEventListener("reset", () => {
  // Native form reset restores the reference values; the picker sits outside the form.
  $("scenario-preset").value = "annual_reference";
  invalidateResult("No result", "Run a hypothetical scenario.");
});
$("scenario-preset").addEventListener("change", () => loadScenarioPreset($("scenario-preset").value));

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
const recipeNames = {
  majority: "Always-Certified", logistic: "Logistic regression", logistic_balanced: "Logistic · balanced",
  logistic_balanced_log: "Balanced logistic · log features", logistic_balanced_rank: "Balanced logistic · wage rank",
  rf: "Random Forest", rf_balanced: "Random Forest · balanced", rf_balanced_rank: "Balanced RF · wage rank",
  rf_sigmoid_reference: "Frozen RF recipe", hist_gradient_boosting: "Histogram gradient boosting",
  xgboost: "XGBoost", catboost_native: "CatBoost · native categorical",
  catboost: "Tuned CatBoost", frozen_reference: "Frozen RF recipe", logistic_baseline: "Logistic baseline",
  rf_regularized: "Regularized RF", rf_shallow: "Shallow RF", rf_baseline: "RF baseline",
  rf_deeper: "Deeper RF", rf_weighted: "Weighted RF", cat_regularized: "Regularized CatBoost",
  cat_shallow: "Shallow CatBoost", cat_deeper: "Deeper CatBoost", cat_baseline: "CatBoost baseline", cat_weighted: "Weighted CatBoost"
};
const displayName = (key) => recipeNames[key] || key.replaceAll("_", " ");
const researchMetrics = ["average_precision", "macro_f1", "roc_auc", "denied_recall", "brier"];
const signed = (n, digits = 4) => Number.isFinite(n) ? (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(digits) : "—";

function tableRow(values, reference = false) {
  const tr = element("tr", reference ? "reference" : "");
  const heading = element("th", "", values[0]);
  heading.setAttribute("scope", "row");
  tr.append(heading, ...values.slice(1).map((v) => element("td", "", String(v))));
  return tr;
}

function setDetailHeaders(names) {
  const row = element("tr");
  for (const name of names) {
    const th = element("th", "", name);
    th.setAttribute("scope", "col"); row.append(th);
  }
  $("study-detail-head").replaceChildren(row);
}

function renderExperiments() {
  const r = state.research;
  $("experiments-status").hidden = !!r;
  $("experiments-content").hidden = !r;
  setText("experiments-status", state.researchError);
  if (!r) { setText("experiment-protocol", ""); return; }
  const nested = state.study === "nested";
  const study = nested ? r.nested : r.comparison;
  const data = nested
    ? Object.entries(study.summary).map(([name, summary]) => ({name, summary}))
    : study.models.map((m) => ({name: m.recipe.name, summary: m.summary}));
  setText("experiment-protocol", nested
    ? study.outer_folds + " outer × " + study.inner_folds + " inner folds · training partition only"
    : study.seeds.length + " seeds × " + study.folds + " folds · " + count(study.training_rows) + " training records");
  setText("comparison-title", nested ? "Nested procedure comparison" : "Repeated cross-validation");
  const rows = data.sort((a,b) => b.summary.average_precision.mean - a.summary.average_precision.mean).map((m) => {
    const name = nested && m.name === "rf" ? "Tuned Random Forest" : nested && m.name === "logistic" ? "Logistic regression" : displayName(m.name);
    const row = tableRow([name], ["frozen_reference", "rf_sigmoid_reference"].includes(m.name));
    for (const key of researchMetrics) {
      const metric = m.summary[key];
      const td = element("td", "", fixed(metric.mean));
      td.append(element("span", "metric-sd", "± " + fixed(metric.std)));
      row.append(td);
    }
    return row;
  });
  $("comparison-rows").replaceChildren(...rows);
  if (nested) {
    setText("study-details-title", "Fold-level selection");
    const delta = study.paired_deltas_vs_reference.rf;
    setText("study-decision", "Tuned RF vs frozen recipe: AP " + signed(delta.average_precision.mean) +
      ", macro F1 " + signed(delta.macro_f1.mean) + ". Frozen recipe retained; no promotion. Reference uses all outer-fit rows; tuned procedures reserve calibration and selection subsets.");
    setDetailHeaders(["Procedure", "Outer fold", "Selected recipe", "Calibration", "Threshold", "Outer AP"]);
    $("study-detail-rows").replaceChildren(...Object.entries(study.families).flatMap(([family, folds]) =>
      folds.map((f, i) => tableRow([family === "rf" ? "Random Forest" : family === "catboost" ? "CatBoost" : "Logistic regression",
        i+1, displayName(f.selected_candidate), f.selected_calibration, fixed(f.selected_threshold, 3), fixed(f.outer_metrics.average_precision)]))));
  } else {
    setText("study-details-title", "Paired ablations");
    setText("study-decision", "AP is the threshold-independent selection metric. The nested study evaluates tuning, calibration and threshold selection separately from this exploratory comparison.");
    setDetailHeaders(["Base recipe", "Variant", "Mean AP change", "Fold SD"]);
    $("study-detail-rows").replaceChildren(...study.ablation_contrasts.map((a) =>
      tableRow([displayName(a.base), displayName(a.variant), signed(a.average_precision_delta.mean), fixed(a.average_precision_delta.std)])));
  }
}

const SVG_NS = "http://www.w3.org/2000/svg";
const chartColors = { teal: "#176e65", amber: "#bc8046", reference: "#859693", grid: "#e0e8e3" };
function svgNode(tag, attributes = {}, content) {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, String(value)));
  if (content !== undefined) node.textContent = content;
  return node;
}

function drawChart(id, {label, xLabel, yLabel, lines, points = [], vertical}) {
  const host = $(id);
  const W = 440, H = 285, left = 58, top = 15, right = 16, bottom = 49;
  const plotW = W-left-right, plotH = H-top-bottom;
  const x = (n) => left + n*plotW, y = (n) => top + (1-n)*plotH;
  const svg = svgNode("svg", {viewBox: "0 0 "+W+" "+H, role: "img", "aria-label": label});
  svg.append(svgNode("title", {}, label));
  for (const tick of [0,.25,.5,.75,1]) {
    svg.append(svgNode("line",{x1:x(0),x2:x(1),y1:y(tick),y2:y(tick),stroke:chartColors.grid}),
      svgNode("line",{x1:x(tick),x2:x(tick),y1:y(0),y2:y(1),stroke:chartColors.grid}),
      svgNode("text",{x:x(tick),y:y(0)+18,"text-anchor":"middle"},tick.toFixed(2)),
      svgNode("text",{x:left-8,y:y(tick)+4,"text-anchor":"end"},tick.toFixed(2)));
  }
  svg.append(svgNode("line",{x1:x(0),x2:x(1),y1:y(0),y2:y(0),stroke:"#9aada6"}),
    svgNode("line",{x1:x(0),x2:x(0),y1:y(0),y2:y(1),stroke:"#9aada6"}),
    svgNode("text",{x:left+plotW/2,y:H-5,"text-anchor":"middle"},xLabel),
    svgNode("text",{x:14,y:top+plotH/2,"text-anchor":"middle",transform:"rotate(-90 14 "+(top+plotH/2)+")"},yLabel));
  for (const line of lines) {
    if (!line.data.length) continue;
    svg.append(svgNode("polyline", {points: line.data.map(p=>x(p.x)+","+y(p.y)).join(" "),
      fill:"none",stroke:line.color||chartColors.teal,"stroke-width":line.dashed?1.5:2.5,
      "stroke-dasharray":line.dashed?"6 4":"none","stroke-linejoin":"round","stroke-linecap":"round"}));
  }
  if (Number.isFinite(vertical)) svg.append(svgNode("line", {x1:x(vertical),x2:x(vertical),y1:y(0),y2:y(1),stroke:chartColors.reference,"stroke-width":2,"stroke-dasharray":"5 4"}));
  for (const p of points) {
    if (p.lower !== undefined) {
      svg.append(svgNode("line",{x1:x(p.x),x2:x(p.x),y1:y(p.lower),y2:y(p.upper),stroke:chartColors.teal,"stroke-width":1.5}),
        ...[p.lower,p.upper].map(n=>svgNode("line",{x1:x(p.x)-4,x2:x(p.x)+4,y1:y(n),y2:y(n),stroke:chartColors.teal})));
    }
    const dot=svgNode("circle",{cx:x(p.x),cy:y(p.y),r:4.5,fill:chartColors.teal,stroke:"white","stroke-width":1});
    dot.append(svgNode("title",{},p.title || fixed(p.x,3)+", "+fixed(p.y,3))); svg.append(dot);
  }
  host.replaceChildren(svg);
}
const diagonal = {data:[{x:0,y:0},{x:1,y:1}],color:chartColors.reference,dashed:true};

function renderEvidence(evidence) {
  $("evaluation-curves").hidden = !evidence;
  $("evaluation-ci-note").hidden = !evidence;
  $("evaluation-research-status").hidden = !!evidence || !state.model;
  setText("evaluation-research-status", state.researchError);
  if (!evidence) {
    for (const id of ["roc-chart","pr-chart","calibration-chart"]) $(id).replaceChildren();
    return;
  }
  const d = evidence.discrimination, c = evidence.calibration;
  setText("roc-value", "AUC "+fixed(d.roc_auc));
  setText("pr-value", "AP "+fixed(d.average_precision));
  setText("pr-prevalence", pct(d.denied_prevalence));
  setText("ece-value", "ECE "+pct(c.ece,2));
  setText("brier-baseline", "Brier "+fixed(evidence.metrics.brier)+" · constant training-prevalence baseline "+fixed(evidence.constant_prevalence_brier));
  drawChart("roc-chart",{label:"Receiver operating characteristic curve",xLabel:"False positive rate",yLabel:"True positive rate",lines:[diagonal,{data:d.roc}]});
  drawChart("pr-chart",{label:"Denied precision–recall curve",xLabel:"Recall",yLabel:"Precision",lines:[
    {data:[{x:0,y:d.denied_prevalence},{x:1,y:d.denied_prevalence}],color:chartColors.reference,dashed:true},{data:d.precision_recall}]});
  const points = c.bins.filter(b=>b.n>0).map(b=>({x:b.mean_score,y:b.observed_denied.estimate,lower:b.observed_denied.lower,upper:b.observed_denied.upper,
    title:"n="+count(b.n)+"; mean "+pct(b.mean_score)+"; observed "+pct(b.observed_denied.estimate)+"; 95% CI "+pct(b.observed_denied.lower)+"–"+pct(b.observed_denied.upper)}));
  drawChart("calibration-chart",{label:"Reliability diagram with 95% Wilson intervals",xLabel:"Mean denied score",yLabel:"Observed denied rate",lines:[diagonal,{data:points}],points});
}

function renderImportance() {
  const d = state.research?.diagnostics?.permutation_importance;
  if (!d) { $("importance-rows").replaceChildren(); return; }
  const key = $("importance-metric").value || "average_precision_drop";
  const rows = [...d.features].sort((a,b)=>b.deltas[key].mean-a.deltas[key].mean);
  const upper = Math.max(.0001,...rows.map(r=>r.deltas[key].mean));
  const lower = Math.min(0,...rows.map(r=>r.deltas[key].mean));
  const pos = (v)=>(v-lower)/(upper-lower)*100;
  $("importance-rows").replaceChildren(...rows.map(r=>{
    const name = r.feature === "wage_amount_within_unit" ? "Wage amount (within unit)" :
      r.feature === "wage_amount_and_unit" ? "Wage amount + unit" : labels[r.feature] || r.feature;
    const value = r.deltas[key], row=element("div","importance-row");
    const track=element("div","importance-track"), fill=element("span","importance-fill"+(value.mean<0?" negative":""));
    track.style.setProperty("--zero",pos(0)+"%"); track.setAttribute("aria-hidden","true");
    fill.style.left = Math.min(pos(value.mean),pos(0))+"%";
    fill.style.width = Math.abs(pos(value.mean)-pos(0))+"%"; track.append(fill);
    row.append(element("span","",name),track,element("span","importance-value",signed(value.mean)+" ± "+fixed(value.std)));
    return row;
  }));
}

function renderResearch() {
  const r = state.research;
  renderExperiments();
  $("diagnostics-status").hidden=!!r;
  $("diagnostics-content").hidden=!r;
  setText("diagnostics-status",state.researchError);
  $("research-source-block").hidden = !r;
  for (const name of ["comparison", "nested", "diagnostics"]) {
    setText("research-" + name + "-sha", r?.sources?.[name]?.sha256 || "—");
  }
  document.querySelectorAll("#research-sources .copy-button").forEach(button => { button.disabled = !r; });
  if (!r) return;
  const d=r.diagnostics, t=d.threshold_diagnostics;
  setText("importance-repeats",d.permutation_importance.repeats+" repetitions per feature");
  renderImportance();
  setText("locked-threshold","Frozen "+fixed(t.locked_threshold,2));
  drawChart("threshold-chart",{label:"Validation threshold sensitivity, frozen threshold "+t.locked_threshold,xLabel:"Denied probability threshold",yLabel:"Score",vertical:t.locked_threshold,
    lines:[{data:t.points.map(p=>({x:p.threshold,y:p.macro_f1}))},{data:t.points.map(p=>({x:p.threshold,y:p.denied_recall})),color:chartColors.amber}]});
  $("stress-rows").replaceChildren(...d.distribution_stress.scenarios.map(s=>tableRow([
    s.description,pct(s.weighted_denied_prevalence),count(Math.round(s.effective_sample_size)),fixed(s.metrics.average_precision),fixed(s.metrics.macro_f1),fixed(s.metrics.brier)
  ],s.scenario==="observed_validation")));

}
document.querySelectorAll("[data-study]").forEach(button=>button.addEventListener("click",()=>{
  state.study=button.dataset.study;
  document.querySelectorAll("[data-study]").forEach(b=>b.setAttribute("aria-pressed",String(b===button)));
  renderExperiments();
}));
$("importance-metric").addEventListener("change",renderImportance);
renderModel();
renderPartition();
connect();
