/**
 * MetaForge AutoML Studio — 4-Stage Pipeline & Interactive Visualizations
 */
(() => {
  const state = {
    theme: "dark",
    dataset: null,
    recData: null,
    benchResult: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(s) {
    return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function setStage(stageId) {
    document.querySelectorAll(".stage-pill").forEach((b) => b.classList.toggle("active", b.dataset.stage === stageId));
    document.querySelectorAll(".stage-view").forEach((v) => v.classList.toggle("active", v.id === `stage-${stageId}`));
    if (stageId === "benchmark" && state.benchResult) drawParetoChart();
    if (stageId === "explain" && state.benchResult) {
      drawImportanceChart();
      drawDiagnosticChart();
    }
  }

  function setGuideVisible(show) {
    $("guide-banner").classList.toggle("hidden", !show);
    $("btn-guide").classList.toggle("active", show);
    try { localStorage.setItem("mf_guide_visible", show ? "1" : "0"); } catch {}
  }

  function renderDatasetPassport(data) {
    state.dataset = data;
    const p = data.profile;
    $("kpi-name").textContent = data.dataset_name;
    $("kpi-shape").textContent = `${p.rows} × ${p.columns}`;
    $("kpi-quality").textContent = `${data.quality_score} / 100`;
    $("kpi-dropped").textContent = String((p.id_columns?.length || 0) + (p.constant_columns?.length || 0));

    const mf = p.meta_features || {};
    $("meta-chips").innerHTML = [
      `Numeric Ratio: ${mf.numeric_ratio}`,
      `Mean Skew: ${mf.mean_abs_skew}`,
      `Outliers: ${(mf.mean_outlier_ratio * 100).toFixed(1)}%`,
      `Duplicates: ${p.duplicate_rows}`,
      `IDs Dropped: ${(p.id_columns || []).join(", ") || "None"}`,
    ].map((t) => `<span class="meta-chip">${escapeHtml(t)}</span>`).join("");

    $("schema-body").innerHTML = (p.column_stats || []).map((c) => `
      <tr>
        <td class="mono">${escapeHtml(c.name)}</td>
        <td><span class="lime-badge">${escapeHtml(c.role)}</span></td>
        <td class="mono muted">${escapeHtml(c.dtype)}</td>
        <td class="mono">${c.unique}</td>
        <td class="mono">${c.missing}</td>
      </tr>
    `).join("");

    // Render preview table
    const rows = data.preview || [];
    if (rows.length) {
      const cols = Object.keys(rows[0]);
      const head = `<tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr>`;
      const body = rows.map((r) => `<tr>${cols.map((c) => `<td class="mono">${escapeHtml(r[c])}</td>`).join("")}</tr>`).join("");
      $("preview-table-wrap").innerHTML = `<table class="data-grid"><thead>${head}</thead><tbody>${body}</tbody></table>`;
    }

    // Populate target selector
    const sel = $("target-select");
    sel.innerHTML = `<option value="None">None (Unsupervised Clustering)</option>` +
      p.column_names.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
    sel.value = data.suggested_target || "None";
    refreshRecommendations();
  }

  async function loadSample(sampleId) {
    document.querySelectorAll(".sample-btn").forEach((b) => {
      const isSel = b.dataset.sample === sampleId;
      b.classList.toggle("btn-lime", isSel);
      b.classList.toggle("btn-outline", !isSel);
    });
    const res = await fetch("/api/dataset/load_sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: sampleId }),
    });
    if (res.ok) renderDatasetPassport(await res.json());
  }

  async function uploadCSV(file) {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/dataset/upload", { method: "POST", body: form });
    const d = await res.json();
    if (!res.ok) return alert(d.detail || "Upload failed");
    renderDatasetPassport(d);
  }

  async function refreshRecommendations() {
    if (!state.dataset) return;
    const wa = parseFloat($("w-accuracy").value);
    const ws = parseFloat($("w-speed").value);
    const wi = parseFloat($("w-interp").value);
    $("val-wa").textContent = wa.toFixed(2);
    $("val-ws").textContent = ws.toFixed(2);
    $("val-wi").textContent = wi.toFixed(2);

    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_column: $("target-select").value,
        weight_accuracy: wa,
        weight_speed: ws,
        weight_interpretability: wi,
      }),
    });
    if (!res.ok) return;
    const d = await res.json();
    state.recData = d;
    $("task-badge").textContent = String(d.task_type).toUpperCase();

    const diag = d.diagnostics || {};
    const leak = (diag.leakage_suspects || []).length ? `Leakage suspects: ${diag.leakage_suspects.join(", ")}` : "No target leakage flagged.";
    const imb = diag.imbalance_ratio > 1 ? ` • Class imbalance ratio: ${diag.imbalance_ratio}x` : "";
    $("diag-box").textContent = `${leak}${imb}`;

    $("rec-cards").innerHTML = (d.recommendations || []).map((r, i) => `
      <div class="rec-card ${i === 0 ? "top" : ""}">
        <div class="card-head">
          <strong>${escapeHtml(r.model)}</strong>
          <span class="lime-badge">${r.meta_score}</span>
        </div>
        <div class="mono muted">Acc Prior ${r.accuracy_prior}% • Speed ${r.speed_score}% • Interp ${r.interpretability_score}%</div>
        <div style="font-size:0.78rem; color:var(--muted); line-height:1.4;">${escapeHtml(r.reason)}</div>
      </div>
    `).join("");
  }

  async function runBenchmark() {
    if (!state.dataset) return alert("Load a dataset first.");
    const btn = $("btn-run-benchmark");
    const btn2 = $("btn-rerun-bench");
    btn.disabled = true;
    btn2.disabled = true;
    setStage("benchmark");
    $("bench-status").textContent = "Streaming cross-validated model benchmark...";
    $("bench-bar").style.width = "4%";
    $("bench-body").innerHTML = "";

    const payload = {
      target_column: $("target-select").value,
      weight_accuracy: parseFloat($("w-accuracy").value),
      weight_speed: parseFloat($("w-speed").value),
      weight_interpretability: parseFloat($("w-interp").value),
      cv_folds: 3,
    };

    try {
      const res = await fetch("/api/benchmark/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const p of parts) {
          if (!p.startsWith("data: ")) continue;
          const ev = JSON.parse(p.slice(6));
          if (ev.type === "model_done") {
            const pct = Math.round((ev.index / ev.total) * 100);
            $("bench-bar").style.width = `${pct}%`;
            $("bench-status").textContent = `Evaluated ${ev.index}/${ev.total}: ${ev.entry.model}`;
          } else if (ev.type === "completed") {
            state.benchResult = ev.result;
            $("bench-status").textContent = `Champion: ${ev.result.best_model} (${ev.result.metric_name}: ${ev.result.metric_value})`;
            renderLeaderboard();
            drawParetoChart();
            populateExplainAndPredict();
          } else if (ev.type === "error") {
            alert(ev.detail);
          }
        }
      }
    } finally {
      btn.disabled = false;
      btn2.disabled = false;
    }
  }

  function renderLeaderboard() {
    const res = state.benchResult;
    if (!res || !res.leaderboard?.length) return;
    const rows = res.leaderboard;
    const task = res.task_type;

    if (task === "clustering") {
      $("bench-head").innerHTML = `<tr><th>Model</th><th>Silhouette</th><th>Clusters</th><th>Latency (ms)</th><th>Pareto</th></tr>`;
      $("bench-body").innerHTML = rows.map((r, i) => `
        <tr>
          <td><strong>${i === 0 ? "★ " : ""}${escapeHtml(r.model)}</strong></td>
          <td class="mono">${r.silhouette}</td>
          <td class="mono">${r.clusters}</td>
          <td class="mono">${r.latency_ms}</td>
          <td class="mono lime-text">${r.pareto_score}</td>
        </tr>
      `).join("");
    } else if (task === "classification") {
      $("bench-head").innerHTML = `<tr><th>Model</th><th>CV F1</th><th>Accuracy</th><th>ROC-AUC</th><th>Latency (ms)</th><th>Pareto</th></tr>`;
      $("bench-body").innerHTML = rows.map((r, i) => `
        <tr>
          <td><strong>${i === 0 ? "★ " : ""}${escapeHtml(r.model)}</strong></td>
          <td class="mono">${r.cv_score} ± ${r.cv_std}</td>
          <td class="mono">${r.accuracy}</td>
          <td class="mono">${r.roc_auc ?? "—"}</td>
          <td class="mono">${r.latency_ms}</td>
          <td class="mono lime-text">${r.pareto_score}</td>
        </tr>
      `).join("");
    } else {
      $("bench-head").innerHTML = `<tr><th>Model</th><th>Holdout MAE</th><th>RMSE</th><th>R²</th><th>Latency (ms)</th><th>Pareto</th></tr>`;
      $("bench-body").innerHTML = rows.map((r, i) => `
        <tr>
          <td><strong>${i === 0 ? "★ " : ""}${escapeHtml(r.model)}</strong></td>
          <td class="mono">${r.mae}</td>
          <td class="mono">${r.rmse}</td>
          <td class="mono">${r.r2_score}</td>
          <td class="mono">${r.latency_ms}</td>
          <td class="mono lime-text">${r.pareto_score}</td>
        </tr>
      `).join("");
    }
  }

  function chartPalette() {
    const cs = getComputedStyle(document.documentElement);
    return {
      ink: cs.getPropertyValue("--ink").trim() || "#f4f7f2",
      muted: cs.getPropertyValue("--muted").trim() || "#8f9aa8",
      lime: cs.getPropertyValue("--lime").trim() || "#a3e635",
      cyan: cs.getPropertyValue("--cyan").trim() || "#22d3ee",
      coral: cs.getPropertyValue("--coral").trim() || "#fb7185",
    };
  }

  function drawParetoChart() {
    const canvas = $("pareto-canvas");
    if (!canvas || !state.benchResult?.leaderboard?.length) return;
    const { ctx, w, h } = window.MetaForgeFX.sizeHiDPI(canvas, 250);
    ctx.clearRect(0, 0, w, h);
    const pal = chartPalette();

    const rows = state.benchResult.leaderboard;
    const pad = { top: 20, right: 24, bottom: 32, left: 48 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const lats = rows.map((r) => r.latency_ms);
    const scores = rows.map((r) => r.pareto_score);
    const minX = Math.min(...lats) * 0.85, maxX = Math.max(...lats, minX + 10) * 1.1;
    const minY = Math.max(0, Math.min(...scores) - 8), maxY = Math.min(105, Math.max(...scores) + 6);

    ctx.strokeStyle = "rgba(143, 154, 168, 0.2)";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.fillStyle = pal.muted;
    ctx.textAlign = "right";
    for (let g = 0; g <= 3; g++) {
      const yVal = minY + ((maxY - minY) * g) / 3;
      const py = pad.top + ph - (g / 3) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + pw, py);
      ctx.stroke();
      ctx.fillText(yVal.toFixed(0), pad.left - 6, py + 3);
    }

    rows.forEach((r, idx) => {
      const x = pad.left + ((r.latency_ms - minX) / Math.max(1e-6, maxX - minX)) * pw;
      const y = pad.top + ph - ((r.pareto_score - minY) / Math.max(1e-6, maxY - minY)) * ph;
      ctx.fillStyle = idx === 0 ? pal.lime : pal.cyan;
      ctx.beginPath();
      ctx.arc(x, y, idx === 0 ? 8 : 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = pal.ink;
      ctx.textAlign = x > w * 0.72 ? "right" : "left";
      ctx.fillText(r.model.split(" ")[0], x + (x > w * 0.72 ? -10 : 10), y + 4);
    });
  }

  function drawImportanceChart() {
    const canvas = $("importance-canvas");
    const items = state.benchResult?.feature_importance || [];
    const { ctx, w, h } = window.MetaForgeFX.sizeHiDPI(canvas, 240);
    ctx.clearRect(0, 0, w, h);
    const pal = chartPalette();

    if (!items.length) {
      ctx.fillStyle = pal.muted;
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText("Permutation importance available for supervised tasks.", w / 2, h / 2);
      return;
    }

    const maxV = Math.max(1e-5, ...items.map((x) => Math.abs(x.importance)));
    const rowH = Math.min(28, (h - 24) / items.length);
    ctx.font = "11px 'JetBrains Mono', monospace";

    items.forEach((item, i) => {
      const y = 14 + i * rowH;
      const barW = (Math.abs(item.importance) / maxV) * (w - 190);
      ctx.fillStyle = pal.ink;
      ctx.textAlign = "left";
      ctx.fillText(item.feature.slice(0, 18), 8, y + 14);
      ctx.fillStyle = i === 0 ? pal.lime : pal.cyan;
      ctx.fillRect(140, y + 4, Math.max(3, barW), rowH - 9);
      ctx.fillStyle = pal.muted;
      ctx.fillText(item.importance.toFixed(4), 146 + Math.max(3, barW), y + 14);
    });
  }

  function drawDiagnosticChart() {
    const canvas = $("diagnostic-canvas");
    const res = state.benchResult;
    const { ctx, w, h } = window.MetaForgeFX.sizeHiDPI(canvas, 240);
    ctx.clearRect(0, 0, w, h);
    const pal = chartPalette();

    if (res?.confusion_matrix) {
      $("secondary-viz-title").textContent = "HOLDOUT CONFUSION MATRIX";
      const { labels, matrix } = res.confusion_matrix;
      const n = labels.length;
      const cell = Math.min(68, (h - 50) / Math.max(1, n));
      const ox = (w - cell * n) / 2, oy = 26;
      const maxC = Math.max(1, ...matrix.flat());
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      matrix.forEach((row, r) => row.forEach((val, c) => {
        const alpha = 0.15 + (val / maxC) * 0.65;
        ctx.fillStyle = r === c ? `rgba(163, 230, 53, ${alpha})` : `rgba(251, 113, 133, ${alpha})`;
        ctx.fillRect(ox + c * cell, oy + r * cell, cell - 3, cell - 3);
        ctx.fillStyle = pal.ink;
        ctx.fillText(String(val), ox + c * cell + cell / 2, oy + r * cell + cell / 2);
      }));
      return;
    }

    if (res?.pca_points?.length) {
      $("secondary-viz-title").textContent = "2D PCA CLUSTER PROJECTION";
      const pts = res.pca_points;
      const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
      const minX = Math.min(...xs), maxX = Math.max(...xs, minX + 1);
      const minY = Math.min(...ys), maxY = Math.max(...ys, minY + 1);
      const cols = [pal.lime, pal.cyan, pal.coral, "#f59e0b"];
      pts.forEach((p) => {
        const x = 30 + ((p.x - minX) / (maxX - minX)) * (w - 60);
        const y = h - 25 - ((p.y - minY) / (maxY - minY)) * (h - 50);
        ctx.fillStyle = cols[p.cluster % cols.length];
        ctx.beginPath();
        ctx.arc(x, y, 4.2, 0, Math.PI * 2);
        ctx.fill();
      });
      return;
    }

    if (res?.regression_points?.length) {
      $("secondary-viz-title").textContent = "ACTUAL vs PREDICTED SCATTER";
      const pts = res.regression_points;
      const vals = pts.flatMap((p) => [p.actual, p.pred]);
      const lo = Math.min(...vals), hi = Math.max(...vals, lo + 1);
      ctx.strokeStyle = pal.muted;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(40, h - 24);
      ctx.lineTo(w - 40, 20);
      ctx.stroke();
      ctx.setLineDash([]);
      pts.forEach((p) => {
        const x = 40 + ((p.actual - lo) / (hi - lo)) * (w - 80);
        const y = h - 24 - ((p.pred - lo) / (hi - lo)) * (h - 44);
        ctx.fillStyle = pal.lime;
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }

  function populateExplainAndPredict() {
    const res = state.benchResult;
    if (!res) return;
    $("pred-winner-badge").textContent = res.best_model;
    $("explain-box").innerHTML = escapeHtml(res.explanation_md || "").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/\n/g, "<br>");

    const schema = res.input_schema || [];
    $("predict-form").innerHTML = schema.map((f) => `
      <div>
        <label class="micro-label">${escapeHtml(f.name)}</label>
        <input class="ctrl-input mono pred-field" data-col="${escapeHtml(f.name)}" data-kind="${f.kind}" type="${f.kind === "numeric" ? "number" : "text"}" step="any" value="${escapeHtml(f.default)}" />
      </div>
    `).join("");

    drawImportanceChart();
    drawDiagnosticChart();
  }

  async function predictLive() {
    const features = {};
    document.querySelectorAll(".pred-field").forEach((inp) => {
      features[inp.dataset.col] = inp.dataset.kind === "numeric" ? parseFloat(inp.value) : inp.value;
    });
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features }),
    });
    const d = await res.json();
    if (!res.ok) return ($("pred-output").textContent = d.detail || "Prediction error");
    const probTxt = d.probabilities ? " | Probs: " + JSON.stringify(d.probabilities) : "";
    $("pred-output").textContent = `Prediction: ${d.prediction}${probTxt}`;
  }

  function bindEvents() {
    document.querySelectorAll(".stage-pill").forEach((b) => b.addEventListener("click", () => setStage(b.dataset.stage)));
    document.querySelectorAll(".guide-step[data-jump]").forEach((s) => s.addEventListener("click", () => setStage(s.dataset.jump)));
    $("btn-to-recommend").addEventListener("click", () => setStage("recommend"));
    $("btn-to-explain").addEventListener("click", () => setStage("explain"));

    document.querySelectorAll(".sample-btn").forEach((b) => b.addEventListener("click", () => loadSample(b.dataset.sample)));
    $("csv-upload-input").addEventListener("change", (e) => uploadCSV(e.target.files[0]));

    $("target-select").addEventListener("change", refreshRecommendations);
    ["w-accuracy", "w-speed", "w-interp"].forEach((id) => $(id).addEventListener("input", refreshRecommendations));

    $("btn-run-benchmark").addEventListener("click", runBenchmark);
    $("btn-rerun-bench").addEventListener("click", runBenchmark);
    $("btn-predict").addEventListener("click", predictLive);

    $("btn-hide-guide").addEventListener("click", () => setGuideVisible(false));
    $("btn-guide").addEventListener("click", () => setGuideVisible($("guide-banner").classList.contains("hidden")));
    try {
      if (localStorage.getItem("mf_guide_visible") === "0") setGuideVisible(false);
    } catch {}

    $("btn-theme").addEventListener("click", () => {
      const next = state.theme === "dark" ? "light" : "dark";
      window.MetaForgeFX.triggerDiagonalReveal(() => {
        state.theme = next;
        document.documentElement.setAttribute("data-theme", next);
        $("btn-theme").textContent = next === "dark" ? "☀️ Light" : "🌙 Dark";
        if (state.benchResult) {
          drawParetoChart();
          drawImportanceChart();
          drawDiagnosticChart();
        }
      });
    });

    $("btn-fx").addEventListener("click", (e) => {
      const next = !window.MetaForgeFX.isEnabled();
      window.MetaForgeFX.setEnabled(next);
      e.currentTarget.classList.toggle("active", next);
    });

    window.addEventListener("resize", () => {
      if (state.benchResult) {
        drawParetoChart();
        drawImportanceChart();
        drawDiagnosticChart();
      }
    });
  }

  window.MetaForgeFX.init();
  bindEvents();
  loadSample("motor_health");
})();
