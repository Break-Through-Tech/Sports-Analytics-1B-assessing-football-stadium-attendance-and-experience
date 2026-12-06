// Plain JavaScript: loads /api/summary once, calls /api/predict when the button is clicked.

const $ = (id) => document.getElementById(id);
const pct = (x) => (x * 100).toFixed(1) + "%";
const CLASSES = ["low", "medium", "high"];

function options(select, items, selected) {
  select.innerHTML = items.map((t) => `<option ${t === selected ? "selected" : ""}>${t}</option>`).join("");
}

function renderSummary(s) {
  $("model-name").textContent = s.model;
  $("train-info").textContent = `${s.train_seasons} (${s.n_train} games)`;

  // KPI tiles
  const m = s.metrics;
  const kpis = [
    ["Macro F1", m.f1_macro.toFixed(3)],
    ["Accuracy", pct(m.accuracy)],
    ["Balanced accuracy", pct(m.balanced_accuracy)],
    ["Precision (macro)", m.precision_macro.toFixed(3)],
    ["Recall (macro)", m.recall_macro.toFixed(3)],
    ["ROC AUC (OvR)", m.roc_auc_ovr.toFixed(3)],
  ];
  $("kpis").innerHTML = kpis.map(([l, v]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

  // Confusion matrix
  const cm = s.confusion_matrix;
  const max = Math.max(...cm.flat());
  let html = `<div class="h"></div>` + CLASSES.map((c) => `<div class="h">pred ${c}</div>`).join("");
  cm.forEach((row, i) => {
    const total = row.reduce((a, b) => a + b, 0);
    html += `<div class="h rh">${CLASSES[i]}</div>`;
    row.forEach((v, j) => {
      const a = 0.08 + 0.8 * (v / max);
      const color = i === j ? `rgba(43,182,115,${a})` : `rgba(224,82,82,${a})`;
      html += `<div class="cell" style="background:${color}; color:${a > 0.5 ? "white" : "#1b2333"}" title="${pct(v / total)} of actual ${CLASSES[i]}">${v}</div>`;
    });
  });
  $("cm").innerHTML = html;

  // Per class table
  $("perclass").innerHTML =
    `<tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Games</th></tr>` +
    CLASSES.map((c) => {
      const r = s.per_class[c];
      return `<tr><td><span class="mini ${c}">${c}</span></td><td>${r.precision.toFixed(3)}</td><td>${r.recall.toFixed(3)}</td><td>${r.f1.toFixed(3)}</td><td>${r.support}</td></tr>`;
    }).join("");
  $("cutoffs").textContent = `Classes are thirds of turnout (attendance / capacity) in the training data: low ≤ ~${s.turnout_cutoffs[0]}%, high ≥ ~${s.turnout_cutoffs[1]}%. Grouped-CV macro F1 of the final model: ${s.cv_f1_macro.toFixed(3)}.`;

  // SHAP bars
  const top = s.shap[0].value;
  $("shap").innerHTML = s.shap.map((f) =>
    `<div class="bar"><span class="lbl" title="${f.feature}">${f.feature}</span>
     <div class="track"><div class="fill" style="width:${(100 * f.value) / top}%"></div></div>
     <span class="num">${f.value.toFixed(3)}</span></div>`).join("");

  // Model comparison
  const names = { dummy: "Majority baseline", logistic_regression: "Logistic regression", svm_rbf: "SVM (RBF)",
    random_forest: "Random forest", xgboost: "XGBoost", soft_voting: "Soft voting", stacking: "Stacking" };
  $("comparison").innerHTML =
    `<tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>ROC AUC</th></tr>` +
    s.model_comparison.map((r) =>
      `<tr class="${r.model === "xgboost" ? "final" : ""}"><td>${names[r.model] || r.model}${r.model === "xgboost" ? " ★ final" : ""}</td>
       <td>${pct(r.accuracy)}</td><td>${r.f1_macro.toFixed(3)}</td><td>${r.roc_auc_ovr.toFixed(3)}</td></tr>`).join("");

  // Example predictions
  $("examples").innerHTML =
    `<tr><th>Date</th><th>Game</th><th>Actual turnout</th><th>Actual</th><th>Predicted</th><th>Low / Medium / High</th></tr>` +
    s.examples.map((e) =>
      `<tr><td>${e.date}</td><td>${e.home} vs ${e.away}</td><td>${e.turnout}%</td>
       <td><span class="mini ${e.actual}">${e.actual}</span></td>
       <td><span class="mini ${e.predicted}">${e.predicted}</span> ${e.actual === e.predicted ? "✓" : "✗"}</td>
       <td>${CLASSES.map((c) => pct(e.probabilities[c])).join(" / ")}</td></tr>`).join("");

  // Dropdowns
  options($("home"), s.home_teams, "Alabama");
  options($("away"), s.all_teams, "Auburn");
  options($("week"), Array.from({ length: 15 }, (_, i) => String(i + 1)), "6");
}

async function predict() {
  const params = new URLSearchParams({
    home: $("home").value,
    away: $("away").value,
    week: $("week").value,
    day: $("day").value,
    kickoff: $("kickoff").value,
    home_ranked: $("home_ranked").checked ? 1 : 0,
    away_ranked: $("away_ranked").checked ? 1 : 0,
    rivalry: $("rivalry").checked ? 1 : 0,
  });
  const res = await fetch("/api/predict?" + params);
  const r = await res.json();
  if (r.error) { alert(r.error); return; }

  $("result").classList.remove("hidden");
  $("verdict").textContent = r.predicted;
  $("verdict").className = "pill bg-" + r.predicted;

  $("probs").innerHTML = CLASSES.map((c) =>
    `<div class="prob ${c} ${c === r.predicted ? "best" : ""}">
       <div class="name">${c}</div>
       <div class="pct">${pct(r.probabilities[c])}</div>
       <div class="track"><div class="fill bg-${c}" style="width:${r.probabilities[c] * 100}%"></div></div>
     </div>`).join("");

  const i = r.inputs;
  $("inputs").textContent =
    `Features used: ${r.home} (${i.home_conference}) vs ${r.away} (${i.away_conference}) · ` +
    `stadium capacity ${i.capacity.toLocaleString()} · home avg turnout so far ${i.home_prior_turnout}% · ` +
    `home Elo ${i.home_elo ?? "n/a"}, Elo diff ${i.elo_diff ?? "n/a"} · travel ${i.travel_km !== null ? i.travel_km + " km" : "n/a"}`;
}

$("go").addEventListener("click", predict);
fetch("/api/summary").then((r) => r.json()).then(renderSummary)
  .catch(() => alert("Could not reach the server. Start it with: bttenv\\Scripts\\python dashboard\\server.py"));
