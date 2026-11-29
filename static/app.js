"use strict";

let OVERVIEW = null;
let CURRENT_TRUTH = "Custom input";

const fmtInt = (n) => Number(n).toLocaleString();
const fmtPct = (n) => `${(Number(n) * 100).toFixed(2)}%`;
const fmtMoney = (n) => `$${Number(n).toFixed(2)}`;

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 3500);
}

function formatBytes(bytes) {
  if (!bytes) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function renderOverview(data) {
  OVERVIEW = data;
  const ds = data.dataset;
  const split = data.split;
  const ws = data.workspace;

  const title = (ws.readme || "# fraud-transaction-detection").replace(/^#\s*/, "");
  document.getElementById("project-title").textContent = title;
  document.getElementById("model-status-pill").textContent = ws.rf_model_exists
    ? "fraud_detection_model.pkl Ready"
    : "Model Ready";

  if (ws.dataset_url) {
    document.getElementById("kaggle-link").href = ws.dataset_url;
  }

  document.getElementById("kpi-rows").textContent = fmtInt(ds.rows);
  document.getElementById("kpi-cols").textContent = `${ds.columns} columns · Time, V1–V28, Amount, Class`;

  document.getElementById("kpi-fraud").textContent = fmtInt(ds.fraud_count);
  document.getElementById("kpi-fraud-pct").textContent = `${ds.fraud_percentage.toFixed(3)}% of all transactions`;

  document.getElementById("kpi-legit").textContent = fmtInt(ds.legit_count);
  document.getElementById("kpi-nulls").textContent = `${ds.missing_values} missing values`;

  document.getElementById("kpi-amount").textContent =
    `${fmtMoney(ds.amount_stats.fraud_mean)} vs ${fmtMoney(ds.amount_stats.legit_mean)}`;
  document.getElementById("kpi-span").textContent =
    `Time span: ${ds.time_span_hours.toFixed(1)} hrs · Max: ${fmtMoney(ds.amount_stats.overall_max)}`;

  document.getElementById("pipe-split-text").textContent =
    `80/20 stratified split: ${fmtInt(split.train_rows)} train / ${fmtInt(split.test_rows)} test rows.`;
  document.getElementById("pipe-smote-text").textContent =
    `Training fraud oversampled from ${fmtInt(split.train_fraud_before_smote)} to ${fmtInt(split.train_fraud_after_smote)}.`;

  renderImbalanceBars(split);
  renderModelsTable(data.models);
  renderMetricChart(data.models);
  renderDiagnostics("rf");
  setupPredictorInputs(data.samples);
  renderWorkspace(ws);
}

function renderImbalanceBars(split) {
  const beforeTotal = split.train_legit + split.train_fraud_before_smote;
  const beforeLegitPct = (split.train_legit / beforeTotal) * 100;
  const beforeFraudPct = (split.train_fraud_before_smote / beforeTotal) * 100;

  document.getElementById("imbalance-bars").innerHTML = `
    <div class="bar-row">
      <span>Before SMOTE (${fmtInt(beforeTotal)})</span>
      <div class="bar-track">
        <div class="bar-legit" style="width:${beforeLegitPct.toFixed(2)}%"></div>
        <div class="bar-fraud" style="width:${Math.max(beforeFraudPct, 0.8).toFixed(2)}%"></div>
      </div>
      <span>${fmtInt(split.train_legit)} / ${fmtInt(split.train_fraud_before_smote)}</span>
    </div>
    <div class="bar-row">
      <span>After SMOTE (${fmtInt(split.train_legit + split.train_fraud_after_smote)})</span>
      <div class="bar-track">
        <div class="bar-legit" style="width:50%"></div>
        <div class="bar-fraud" style="width:50%"></div>
      </div>
      <span>${fmtInt(split.train_legit)} / ${fmtInt(split.train_fraud_after_smote)}</span>
    </div>
  `;
}

function renderModelsTable(models) {
  const tbody = document.querySelector("#models-table tbody");
  tbody.innerHTML = models
    .map((m) => {
      const cls = m.key === "rf" ? "highlight-row" : "";
      const tag = m.key === "rf" ? ' <span class="badge badge-legit">Exported</span>' : "";
      return `
        <tr class="${cls}">
          <td><strong>${escapeHtml(m.name)}</strong>${tag}</td>
          <td>${fmtPct(m.accuracy)}</td>
          <td>${fmtPct(m.precision)}</td>
          <td>${fmtPct(m.recall)}</td>
          <td><strong>${fmtPct(m.f1)}</strong></td>
          <td>${m.roc_auc.toFixed(4)}</td>
          <td>${m.pr_auc.toFixed(4)}</td>
        </tr>
      `;
    })
    .join("");
}

function renderMetricChart(models) {
  const metrics = [
    { key: "precision", label: "Precision", color: "#38bdf8" },
    { key: "recall", label: "Recall", color: "#34d399" },
    { key: "f1", label: "F1", color: "#a78bfa" },
    { key: "roc_auc", label: "ROC-AUC", color: "#f59e0b" },
  ];

  const W = 520;
  const H = 250;
  const padL = 42;
  const padB = 38;
  const padT = 26;
  const plotW = W - padL - 20;
  const plotH = H - padT - padB;
  const groupW = plotW / models.length;
  const barW = 24;

  let gridSvg = "";
  for (let i = 0; i <= 4; i++) {
    const val = i * 0.25;
    const y = padT + plotH * (1 - val);
    gridSvg += `<line x1="${padL}" y1="${y}" x2="${W - 16}" y2="${y}" stroke="rgba(148,163,184,0.16)" />`;
    gridSvg += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="10">${Math.round(val * 100)}%</text>`;
  }

  let barsSvg = "";
  models.forEach((m, gi) => {
    const gx = padL + gi * groupW + (groupW - metrics.length * (barW + 4)) / 2;
    metrics.forEach((met, mi) => {
      const val = m[met.key];
      const bh = val * plotH;
      const x = gx + mi * (barW + 4);
      const y = padT + plotH - bh;
      barsSvg += `<rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="4" fill="${met.color}">
        <title>${escapeHtml(m.name)} ${met.label}: ${(val * 100).toFixed(2)}%</title>
      </rect>`;
    });
    const labelX = padL + gi * groupW + groupW / 2;
    barsSvg += `<text x="${labelX}" y="${H - 12}" text-anchor="middle" fill="#cbd5e1" font-size="11">${escapeHtml(m.name)}</text>`;
  });

  const legendSvg = metrics
    .map((met, idx) => {
      const lx = padL + idx * 112;
      return `<rect x="${lx}" y="6" width="10" height="10" rx="2" fill="${met.color}" />
              <text x="${lx + 14}" y="15" fill="#cbd5e1" font-size="10">${met.label}</text>`;
    })
    .join("");

  document.getElementById("metric-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">${legendSvg}${gridSvg}${barsSvg}</svg>
  `;
}

function renderDiagnostics(modelKey) {
  if (!OVERVIEW) return;
  const model = OVERVIEW.models.find((m) => m.key === modelKey) || OVERVIEW.models[0];
  const cm = model.confusion_matrix;

  document.getElementById("cm-grid").innerHTML = `
    <div class="cm-cell good"><span>Actual Legit · Predicted Legit (TN)</span><strong>${fmtInt(cm.tn)}</strong></div>
    <div class="cm-cell warn"><span>Actual Legit · Predicted Fraud (FP)</span><strong>${fmtInt(cm.fp)}</strong></div>
    <div class="cm-cell warn"><span>Actual Fraud · Predicted Legit (FN)</span><strong>${fmtInt(cm.fn)}</strong></div>
    <div class="cm-cell good"><span>Actual Fraud · Predicted Fraud (TP)</span><strong>${fmtInt(cm.tp)}</strong></div>
  `;

  const fi = OVERVIEW.feature_importances[modelKey] || [];
  const fiWrap = document.getElementById("fi-wrap");
  if (!fi.length) {
    fiWrap.innerHTML = `<p class="muted">Feature importance bar chart is shown for tree ensembles (Random Forest &amp; XGBoost).</p>`;
    return;
  }

  const maxImp = Math.max(...fi.map((f) => f.importance), 0.0001);
  fiWrap.innerHTML =
    `<h4 style="margin:0 0 8px;font-size:0.86rem;color:#94a3b8;">Top 10 Features (${escapeHtml(model.name)})</h4>` +
    fi
      .map((item) => {
        const pct = (item.importance / maxImp) * 100;
        return `
          <div class="fi-row">
            <code>${escapeHtml(item.feature)}</code>
            <div class="fi-track"><div class="fi-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span>${(item.importance * 100).toFixed(1)}%</span>
          </div>
        `;
      })
      .join("");
}

function setupPredictorInputs(samples) {
  const pcaGrid = document.getElementById("pca-grid");
  if (!pcaGrid.children.length) {
    let html = "";
    for (let i = 1; i <= 28; i++) {
      html += `
        <div>
          <label for="feat-V${i}">V${i}</label>
          <input id="feat-V${i}" name="V${i}" type="number" step="any" value="0" required />
        </div>
      `;
    }
    pcaGrid.innerHTML = html;
  }

  const select = document.getElementById("sample-select");
  select.innerHTML = samples
    .map(
      (s, idx) =>
        `<option value="${idx}">#${s.id} · ${s.label} · Amount $${s.features.Amount.toFixed(2)}</option>`
    )
    .join("");

  if (samples.length) {
    applySample(samples[0]);
  }
}

function applySample(sample) {
  CURRENT_TRUTH = `${sample.label} (Class ${sample.true_class})`;
  for (const [key, val] of Object.entries(sample.features)) {
    const input = document.getElementById(`feat-${key}`);
    if (input) input.value = val;
  }
  runPrediction();
}

function zeroFeatures() {
  CURRENT_TRUTH = "Custom input";
  document.getElementById("feat-Time").value = 0;
  document.getElementById("feat-Amount").value = 25;
  for (let i = 1; i <= 28; i++) {
    document.getElementById(`feat-V${i}`).value = 0;
  }
}

function collectFeatures() {
  const features = {
    Time: Number(document.getElementById("feat-Time").value),
    Amount: Number(document.getElementById("feat-Amount").value),
  };
  for (let i = 1; i <= 28; i++) {
    features[`V${i}`] = Number(document.getElementById(`feat-V${i}`).value);
  }
  return features;
}

async function runPrediction() {
  const model = document.getElementById("predict-model").value;
  const features = collectFeatures();

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, features }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Prediction failed");
    return;
  }

  const prob = data.probability;
  const arcLen = 283;
  const offset = arcLen * (1 - prob);
  const gauge = document.getElementById("gauge-fill");
  gauge.style.strokeDashoffset = offset.toFixed(1);
  gauge.style.stroke = data.prediction === 1 ? "#f43f5e" : prob >= 0.25 ? "#f59e0b" : "#10b981";

  document.getElementById("result-prob").textContent = `${(prob * 100).toFixed(2)}%`;

  const verdict = document.getElementById("result-verdict");
  verdict.textContent = data.label;
  verdict.className = `verdict-badge ${data.prediction === 1 ? "badge-fraud" : "badge-legit"}`;

  document.getElementById("result-risk").textContent = `Risk: ${data.risk_level}`;
  document.getElementById("result-model").textContent = data.model_name;
  document.getElementById("result-class").textContent = `${data.prediction} (${data.label})`;
  document.getElementById("result-truth").textContent = CURRENT_TRUTH;
}

let SHOW_OUTPUTS = true;
let ALL_COLLAPSED = false;

function renderNotebookCells() {
  if (!OVERVIEW) return;
  const query = (document.getElementById("nb-search").value || "").trim().toLowerCase();
  const cells = OVERVIEW.workspace.notebook_cells.filter((c) => {
    if (!query) return true;
    const title = (c.title || `Cell ${c.index}`).toLowerCase();
    return (
      title.includes(query) ||
      (c.source || "").toLowerCase().includes(query) ||
      (c.output_text || "").toLowerCase().includes(query)
    );
  });

  document.getElementById("cell-count").textContent = cells.length;
  const container = document.getElementById("notebook-list");

  if (!cells.length) {
    container.innerHTML = `<p class="muted">No notebook cells match "${escapeHtml(query)}".</p>`;
    return;
  }

  container.innerHTML = cells
    .map((c) => {
      const execLabel = c.type === "markdown"
        ? "MD"
        : `In [${c.execution_count ?? c.index}]`;

      const bodyContent = c.colab_url
        ? `<div class="nb-colab-box">
             <span class="muted">Original Google Colab badge cell</span>
             <a class="btn btn-outline btn-sm" href="${escapeHtml(c.colab_url)}" target="_blank" rel="noopener noreferrer">Open in Google Colab ↗</a>
           </div>`
        : `<pre>${escapeHtml(c.source)}</pre>`;

      const hasOutputs = Boolean(c.output_text || (c.output_images && c.output_images.length));
      let outputHtml = "";
      if (SHOW_OUTPUTS && hasOutputs) {
        const imgs = (c.output_images || [])
          .map((src) => `<img src="${src}" alt="Notebook cell ${c.index} output plot" />`)
          .join("");
        const txt = c.output_text ? `<pre>${escapeHtml(c.output_text)}</pre>` : "";
        outputHtml = `
          <div class="nb-output">
            <span class="nb-output-label">Saved Output</span>
            ${txt}${imgs}
          </div>
        `;
      }

      return `
        <div class="nb-cell ${ALL_COLLAPSED ? "collapsed" : ""}" data-cell-index="${c.index}">
          <div class="nb-cell-head">
            <div class="nb-cell-left">
              <span class="nb-exec">${escapeHtml(execLabel)}</span>
              <span class="nb-title">${escapeHtml(c.title || `Cell ${c.index}`)}</span>
            </div>
            <div class="nb-cell-right">
              <span class="nb-type">${escapeHtml(c.type)}</span>
              <button class="btn btn-secondary btn-sm nb-copy-btn" type="button" data-copy-index="${c.index}">Copy</button>
            </div>
          </div>
          <div class="nb-body">
            ${bodyContent}
            ${outputHtml}
          </div>
        </div>
      `;
    })
    .join("");
}

function renderWorkspace(ws) {
  const filesTbody = document.querySelector("#files-table tbody");
  filesTbody.innerHTML = ws.files
    .map(
      (f) => `
      <tr>
        <td><code>${escapeHtml(f.name)}</code></td>
        <td>${f.is_dir ? "Directory" : "File"}</td>
        <td>${f.is_dir ? "—" : formatBytes(f.size_bytes)}</td>
      </tr>
    `
    )
    .join("");

  document.getElementById("readme-text").textContent = ws.readme || "—";
  document.getElementById("datasets-text").textContent = ws.dataset_url || "—";
  renderNotebookCells();
}

function downloadSampleCsv() {
  if (!OVERVIEW || !OVERVIEW.samples.length) return;
  const cols = OVERVIEW.feature_columns;
  const header = cols.join(",");
  const rows = OVERVIEW.samples.map((s) => cols.map((c) => s.features[c]).join(","));
  const csv = [header, ...rows].join("\n");

  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "sample_transactions.csv";
  a.click();
  URL.revokeObjectURL(url);
}

async function handleBatchSubmit(ev) {
  ev.preventDefault();
  const fileInput = document.getElementById("batch-file");
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  formData.append("model", document.getElementById("batch-model").value);

  const res = await fetch("/api/predict-batch", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Batch scan failed");
    return;
  }

  const summary = document.getElementById("batch-summary");
  summary.classList.remove("hidden");
  summary.innerHTML = `
    <span><strong>Rows Scanned:</strong> ${fmtInt(data.total_rows)}</span>
    <span><strong>Flagged Fraud:</strong> <span class="badge badge-fraud">${fmtInt(data.flagged_count)}</span></span>
    <span><strong>Legitimate:</strong> <span class="badge badge-legit">${fmtInt(data.legit_count)}</span></span>
  `;

  const wrap = document.getElementById("batch-table-wrap");
  wrap.classList.remove("hidden");
  const tbody = document.querySelector("#batch-table tbody");
  tbody.innerHTML = data.top_rows
    .map(
      (r) => `
      <tr>
        <td>#${r.row}</td>
        <td>${r.time.toFixed(0)}s</td>
        <td>$${r.amount.toFixed(2)}</td>
        <td><span class="badge ${r.prediction === 1 ? "badge-fraud" : "badge-legit"}">${r.label}</span></td>
        <td>${(r.probability * 100).toFixed(2)}%</td>
        <td>${escapeHtml(r.risk_level)}</td>
      </tr>
    `
    )
    .join("");
}

async function handleRetrain() {
  const btn = document.getElementById("retrain-btn");
  btn.disabled = true;
  btn.textContent = "Training...";
  showToast("Retraining LR, Random Forest, and XGBoost on creditcard.csv...");
  try {
    const res = await fetch("/api/retrain", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Retrain failed");
    await init();
    showToast("Models retrained and saved to fraud_detection_model.pkl");
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Retrain Models";
  }
}

async function init() {
  const res = await fetch("/api/overview");
  const data = await res.json();
  renderOverview(data);
}

document.addEventListener("DOMContentLoaded", () => {
  init().catch((err) => showToast(`Failed to load dashboard: ${err.message}`));

  document.getElementById("diag-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".tab-btn");
    if (!btn) return;
    document.querySelectorAll("#diag-tabs .tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderDiagnostics(btn.dataset.model);
  });

  document.getElementById("sample-select").addEventListener("change", (e) => {
    if (!OVERVIEW) return;
    applySample(OVERVIEW.samples[Number(e.target.value)]);
  });

  document.getElementById("load-legit-btn").addEventListener("click", () => {
    if (!OVERVIEW) return;
    const legits = OVERVIEW.samples.filter((s) => s.true_class === 0);
    if (legits.length) applySample(legits[Math.floor(Math.random() * legits.length)]);
  });

  document.getElementById("load-fraud-btn").addEventListener("click", () => {
    if (!OVERVIEW) return;
    const frauds = OVERVIEW.samples.filter((s) => s.true_class === 1);
    if (frauds.length) applySample(frauds[Math.floor(Math.random() * frauds.length)]);
  });

  document.getElementById("reset-zero-btn").addEventListener("click", zeroFeatures);
  document.getElementById("predict-model").addEventListener("change", runPrediction);
  document.getElementById("predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    CURRENT_TRUTH = "Custom input";
    runPrediction();
  });

  document.getElementById("batch-form").addEventListener("submit", handleBatchSubmit);
  document.getElementById("download-sample-csv").addEventListener("click", downloadSampleCsv);
  document.getElementById("retrain-btn").addEventListener("click", handleRetrain);

  document.getElementById("nb-search").addEventListener("input", renderNotebookCells);

  document.getElementById("nb-toggle-outputs").addEventListener("click", (e) => {
    SHOW_OUTPUTS = !SHOW_OUTPUTS;
    e.target.textContent = SHOW_OUTPUTS ? "Hide Outputs" : "Show Outputs";
    renderNotebookCells();
  });

  document.getElementById("nb-toggle-all").addEventListener("click", (e) => {
    ALL_COLLAPSED = !ALL_COLLAPSED;
    e.target.textContent = ALL_COLLAPSED ? "Expand All" : "Collapse All";
    renderNotebookCells();
  });

  document.getElementById("notebook-list").addEventListener("click", async (e) => {
    const copyBtn = e.target.closest(".nb-copy-btn");
    if (copyBtn && OVERVIEW) {
      e.stopPropagation();
      const idx = Number(copyBtn.dataset.copyIndex);
      const cell = OVERVIEW.workspace.notebook_cells.find((c) => c.index === idx);
      if (cell && navigator.clipboard) {
        await navigator.clipboard.writeText(cell.source);
        showToast(`Copied Cell ${idx} code`);
      }
      return;
    }

    const head = e.target.closest(".nb-cell-head");
    if (head) {
      head.closest(".nb-cell").classList.toggle("collapsed");
    }
  });
});
