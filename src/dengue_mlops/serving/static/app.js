const METER_CELL_COUNT = 50;
const GLYPH_RAMP = " .:-=+*#%@";
const API_BASE =
  window.location.hostname === "indengue.bccdev.id" ? "https://indengue-api.bccdev.id" : "";

function apiUrl(path) {
  return `${API_BASE}${path}`;
}

const state = {
  provinces: [],
  provinceMap: new Map(),
  activeView: "single",
  inputMode: "groundtruth",
  inspectorTab: "response",
  lastRequest: null,
  lastResponse: null,
  lastDisplayedCases: 0,
  riskTone: "low",
  batchItems: [],
  motionEnabled: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  pulseAt: 0,
};

const els = {
  motionToggle: document.getElementById("motion-toggle"),
  motionLabel: document.getElementById("motion-toggle-label"),
  modelStatus: document.getElementById("model-status-readout"),
  modelStatusText: document.getElementById("model-status-text"),
  globalError: document.getElementById("global-error"),
  globalErrorText: document.getElementById("global-error-text"),
  globalErrorDismiss: document.getElementById("global-error-dismiss"),
  tabs: [...document.querySelectorAll(".tray-key[data-view]")],
  modeTabs: [...document.querySelectorAll(".tray-key[data-mode]")],
  panels: {
    single: document.getElementById("panel-single"),
    batch: document.getElementById("panel-batch"),
    feedback: document.getElementById("panel-feedback"),
  },
  form: document.getElementById("predict-form"),
  provinceSelect: document.getElementById("input-province"),
  baselineNote: document.getElementById("baseline-source-note"),
  gtContext: document.getElementById("groundtruth-context"),
  gtSourceBadge: document.getElementById("gt-source-badge"),
  gtPeriod: document.getElementById("gt-period"),
  gtPop: document.getElementById("gt-pop"),
  gtCases: document.getElementById("gt-cases"),
  gtIncidence: document.getElementById("gt-incidence"),
  gtClimate: document.getElementById("gt-climate"),
  gtActionsHint: document.getElementById("gt-actions-hint"),
  simControls: document.getElementById("simulation-controls"),
  simPresets: document.getElementById("sim-presets"),
  yearInput: document.getElementById("input-year"),
  weekInput: document.getElementById("input-week"),
  lag1Input: document.getElementById("input-lag-1"),
  lag2Input: document.getElementById("input-lag-2"),
  lag3Input: document.getElementById("input-lag-3"),
  lag4Input: document.getElementById("input-lag-4"),
  tempInput: document.getElementById("input-temp"),
  humidityInput: document.getElementById("input-humidity"),
  rainInput: document.getElementById("input-rain"),
  windInput: document.getElementById("input-wind"),
  submitBtn: document.getElementById("submit-predict"),
  submitLabel: document.getElementById("submit-predict-label"),
  presetBaseline: document.getElementById("preset-baseline"),
  presetSurge: document.getElementById("preset-surge"),
  presetMonsoon: document.getElementById("preset-monsoon"),
  readoutPeriod: document.getElementById("readout-period"),
  readoutProvince: document.getElementById("readout-province"),
  readoutRisk: document.getElementById("readout-risk"),
  readoutRiskText: document.getElementById("readout-risk-text"),
  readoutCases: document.getElementById("readout-cases"),
  specimenStage: document.getElementById("specimen-stage"),
  sparkLine: document.getElementById("spark-line"),
  sparkArea: document.getElementById("spark-area"),
  sparkDots: document.getElementById("spark-dots"),
  sparkDelta: document.getElementById("spark-delta"),
  meterCells: document.getElementById("meter-cells"),
  meterMaxLabel: document.getElementById("meter-max-label"),
  statIncidence: document.getElementById("stat-incidence"),
  statLatency: document.getElementById("stat-latency"),
  statVersion: document.getElementById("stat-version"),
  inspTabs: [...document.querySelectorAll(".inspector-tab[data-insp]")],
  inspCode: document.getElementById("inspector-code"),
  inspEndpoint: document.getElementById("inspector-endpoint"),
  inspStatus: document.getElementById("inspector-status"),
  copyInsp: document.getElementById("copy-inspector"),
  copyInspLabel: document.getElementById("copy-inspector-label"),
  runBatchBtn: document.getElementById("run-batch"),
  runBatchLabel: document.getElementById("run-batch-label"),
  runBatchEmpty: document.getElementById("run-batch-empty"),
  runBatchRetry: document.getElementById("run-batch-retry"),
  batchSearch: document.getElementById("batch-search"),
  batchSort: document.getElementById("batch-sort"),
  batchSummary: document.getElementById("batch-summary"),
  batchLoading: document.getElementById("batch-loading"),
  batchEmpty: document.getElementById("batch-empty"),
  batchError: document.getElementById("batch-error"),
  batchErrorMsg: document.getElementById("batch-error-msg"),
  batchTableWrap: document.getElementById("batch-table-wrap"),
  batchTbody: document.getElementById("batch-tbody"),
  fbForm: document.getElementById("feedback-form"),
  fbProvince: document.getElementById("fb-province"),
  fbYear: document.getElementById("fb-year"),
  fbWeek: document.getElementById("fb-week"),
  fbPredicted: document.getElementById("fb-predicted"),
  fbActual: document.getElementById("fb-actual"),
  fbStatusMsg: document.getElementById("fb-status-msg"),
  fbSubmit: document.getElementById("submit-feedback"),
  fbSubmitLabel: document.getElementById("submit-feedback-label"),
  refreshPerf: document.getElementById("refresh-perf"),
  perfSamples: document.getElementById("perf-samples"),
  perfMae: document.getElementById("perf-mae"),
  perfRmse: document.getElementById("perf-rmse"),
  perfDegradation: document.getElementById("perf-degradation"),
  perfAlert: document.getElementById("perf-alert"),
  perfR2: document.getElementById("perf-r2"),
  driftActionBadge: document.getElementById("drift-action-badge"),
  driftIngestMeta: document.getElementById("drift-ingest-meta"),
  driftMaxPsi: document.getElementById("drift-max-psi"),
  driftPredPsi: document.getElementById("drift-pred-psi"),
  driftFeatureRatio: document.getElementById("drift-feature-ratio"),
  driftGateSummary: document.getElementById("drift-gate-summary"),
  driftBars: document.getElementById("drift-bars"),
  driftBarsWrap: document.getElementById("drift-bars-wrap"),
  opsSummary: document.getElementById("ops-summary"),
  asciiCanvas: document.getElementById("ascii-field"),
};

function showGlobalError(message) {
  els.globalErrorText.textContent = message;
  els.globalError.hidden = false;
}

function hideGlobalError() {
  els.globalError.hidden = true;
}

function classifyRisk(cases, population = 0) {
  if (population > 0) {
    const incidence = (cases / population) * 100000;
    if (incidence < 2.0) return { label: "Low risk", tone: "low" };
    if (incidence < 5.0) return { label: "Watch level", tone: "watch" };
    return { label: "Alert level", tone: "alert" };
  }
  if (cases < 25) return { label: "Low risk", tone: "low" };
  if (cases <= 75) return { label: "Watch level", tone: "watch" };
  return { label: "Alert level", tone: "alert" };
}

function initMeterCells() {
  const frag = document.createDocumentFragment();
  for (let i = 0; i < METER_CELL_COUNT; i += 1) {
    const cell = document.createElement("div");
    cell.className = "meter-cell";
    frag.appendChild(cell);
  }
  els.meterCells.replaceChildren(frag);
}

function renderMeter(cases, population = 0) {
  const cells = [...els.meterCells.children];
  const maxScale = Math.max(500, Math.ceil((Math.max(cases, 1) * 1.3) / 250) * 250);
  if (els.meterMaxLabel) {
    els.meterMaxLabel.textContent = `${new Intl.NumberFormat("en-US").format(maxScale)}+`;
  }
  const ratio = Math.min(1, Math.max(0, cases / maxScale));
  const activeCount = Math.max(cases > 0 ? 1 : 0, Math.round(ratio * METER_CELL_COUNT));
  const risk = classifyRisk(cases, population);
  const activeClass =
    risk.tone === "alert"
      ? "meter-cell--alert"
      : risk.tone === "watch"
        ? "meter-cell--watch"
        : "meter-cell--active";

  cells.forEach((cell, idx) => {
    const update = () => {
      cell.classList.remove("meter-cell--active", "meter-cell--watch", "meter-cell--alert");
      if (idx < activeCount) {
        cell.classList.add(activeClass);
      }
    };
    if (!state.motionEnabled) {
      update();
    } else {
      window.setTimeout(update, idx * 6);
    }
  });
}

function renderSparkline(payload, predicted) {
  if (!els.sparkLine || !els.sparkArea || !els.sparkDots) return;
  const values = [
    Number(payload.cases_lag_4),
    Number(payload.cases_lag_3),
    Number(payload.cases_lag_2),
    Number(payload.cases_lag_1),
    Number(predicted),
  ];
  const w = 360;
  const topPad = 12;
  const bottomY = 68;
  const minVal = Math.min(...values) * 0.85;
  const maxVal = Math.max(...values, minVal + 1) * 1.05;
  const span = Math.max(1, maxVal - minVal);

  const coords = values.map((val, idx) => {
    const x = 14 + (idx * (w - 28)) / (values.length - 1);
    const norm = (val - minVal) / span;
    const y = bottomY - norm * (bottomY - topPad);
    return { x: Number(x.toFixed(1)), y: Number(y.toFixed(1)), val };
  });

  const pointsAttr = coords.map((p) => `${p.x},${p.y}`).join(" ");
  els.sparkLine.setAttribute("points", pointsAttr);
  els.sparkLine.classList.toggle("spark-line--alert", state.riskTone === "alert");

  const areaAttr = `${coords[0].x},${bottomY} ${pointsAttr} ${coords[coords.length - 1].x},${bottomY}`;
  els.sparkArea.setAttribute("points", areaAttr);

  const dotsFrag = document.createDocumentFragment();
  coords.forEach((p, idx) => {
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", String(p.x));
    circle.setAttribute("cy", String(p.y));
    const isLast = idx === coords.length - 1;
    circle.setAttribute("r", isLast ? "4.5" : "3");
    circle.setAttribute(
      "class",
      isLast
        ? state.riskTone === "alert"
          ? "spark-dot--alert"
          : "spark-dot--forecast"
        : "spark-dot",
    );
    dotsFrag.appendChild(circle);
  });
  els.sparkDots.replaceChildren(dotsFrag);

  if (els.sparkDelta) {
    const prev = values[3];
    if (prev > 0) {
      const pct = ((predicted - prev) / prev) * 100;
      const sign = pct >= 0 ? "+" : "";
      els.sparkDelta.textContent = `${sign}${pct.toFixed(1)}% vs W-1`;
    } else {
      els.sparkDelta.textContent = `${predicted.toFixed(1)} cases`;
    }
  }
}

function animateNumberTick(element, fromVal, toVal) {
  const fmt = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });

  if (!state.motionEnabled) {
    element.textContent = fmt.format(toVal);
    return;
  }

  const duration = 450;
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - (1 - t) ** 3;
    const current = fromVal + (toVal - fromVal) * eased;
    element.textContent = fmt.format(current);
    if (t < 1) {
      requestAnimationFrame(step);
    } else {
      element.textContent = fmt.format(toVal);
    }
  };
  requestAnimationFrame(step);
}

function buildPredictionPayload() {
  const provName = els.provinceSelect.value;
  const base = state.provinceMap.get(provName) || {};
  if (state.inputMode === "groundtruth" && base && base.province) {
    return {
      province: base.province,
      year: Number(base.year),
      week: Number(base.week),
      cases_lag_1: Number(base.cases_lag_1),
      cases_lag_2: Number(base.cases_lag_2),
      cases_lag_3: Number(base.cases_lag_3),
      cases_lag_4: Number(base.cases_lag_4),
      cases_roll_mean_4w: Number(base.cases_roll_mean_4w),
      cases_roll_std_4w: Number(base.cases_roll_std_4w),
      incidence_lag_1: Number(base.incidence_lag_1),
      incidence_lag_2: Number(base.incidence_lag_2),
      temp_mean_lag_1: Number(base.temp_mean_lag_1),
      temp_mean_lag_2: Number(base.temp_mean_lag_2),
      temp_roll_mean_4w: Number(base.temp_roll_mean_4w),
      humidity_mean_lag_1: Number(base.humidity_mean_lag_1),
      humidity_mean_lag_2: Number(base.humidity_mean_lag_2),
      humidity_roll_mean_4w: Number(base.humidity_roll_mean_4w),
      rainfall_sum_lag_1: Number(base.rainfall_sum_lag_1),
      rainfall_sum_lag_2: Number(base.rainfall_sum_lag_2),
      rainfall_roll_sum_4w: Number(base.rainfall_roll_sum_4w),
      wind_speed_lag_1: Number(base.wind_speed_lag_1),
      sin_week: Number(base.sin_week),
      cos_week: Number(base.cos_week),
      population: Number(base.population),
    };
  }

  const population = Number(base.population || 50340000);
  const year = Number(els.yearInput.value);
  const week = Number(els.weekInput.value);
  const lag1 = Number(els.lag1Input.value);
  const lag2 = Number(els.lag2Input.value);
  const lag3 = Number(els.lag3Input.value);
  const lag4 = Number(els.lag4Input.value);
  const temp1 = Number(els.tempInput.value);
  const hum1 = Number(els.humidityInput.value);
  const rain1 = Number(els.rainInput.value);
  const wind1 = Number(els.windInput.value);

  const lags = [lag1, lag2, lag3, lag4];
  const rollMean = lags.reduce((a, b) => a + b, 0) / 4;
  const rollStd = Math.sqrt(lags.reduce((a, b) => a + (b - rollMean) ** 2, 0) / 4);
  const angle = (2 * Math.PI * week) / 52;

  return {
    province: provName,
    year,
    week,
    cases_lag_1: lag1,
    cases_lag_2: lag2,
    cases_lag_3: lag3,
    cases_lag_4: lag4,
    cases_roll_mean_4w: Number(rollMean.toFixed(2)),
    cases_roll_std_4w: Number(rollStd.toFixed(2)),
    incidence_lag_1: Number(((lag1 / population) * 100000).toFixed(4)),
    incidence_lag_2: Number(((lag2 / population) * 100000).toFixed(4)),
    temp_mean_lag_1: temp1,
    temp_mean_lag_2: Number(base.temp_mean_lag_2 ?? temp1),
    temp_roll_mean_4w: Number((((base.temp_roll_mean_4w ?? temp1) + temp1) / 2).toFixed(2)),
    humidity_mean_lag_1: hum1,
    humidity_mean_lag_2: Number(base.humidity_mean_lag_2 ?? hum1),
    humidity_roll_mean_4w: Number((((base.humidity_roll_mean_4w ?? hum1) + hum1) / 2).toFixed(2)),
    rainfall_sum_lag_1: rain1,
    rainfall_sum_lag_2: Number(base.rainfall_sum_lag_2 ?? rain1),
    rainfall_roll_sum_4w: Number(((base.rainfall_roll_sum_4w ?? rain1 * 4) - (base.rainfall_sum_lag_1 ?? rain1) + rain1).toFixed(2)),
    wind_speed_lag_1: wind1,
    sin_week: Number(Math.sin(angle).toFixed(4)),
    cos_week: Number(Math.cos(angle).toFixed(4)),
    population,
  };
}

function renderGroundtruthContext(base) {
  if (!base || !els.gtPeriod) return;
  const fmtInt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
  els.gtPeriod.textContent = `${base.year}-W${String(base.week).padStart(2, "0")}`;
  els.gtPop.textContent = `${(Number(base.population) / 1_000_000).toFixed(2)}M`;
  els.gtCases.textContent = `${fmtInt.format(base.cases_lag_4)} -> ${fmtInt.format(base.cases_lag_3)} -> ${fmtInt.format(base.cases_lag_2)} -> ${fmtInt.format(base.cases_lag_1)}`;
  els.gtIncidence.textContent = `${Number(base.cases_roll_mean_4w).toFixed(1)} avg/wk · ${Number(base.incidence_lag_1).toFixed(2)} / 100k`;
  els.gtClimate.textContent = `${Number(base.temp_mean_lag_1).toFixed(1)} C · ${Number(base.humidity_mean_lag_1).toFixed(1)}% RH · ${Number(base.rainfall_sum_lag_1).toFixed(1)} mm · ${Number(base.wind_speed_lag_1).toFixed(2)} m/s`;
  if (els.gtSourceBadge) {
    els.gtSourceBadge.textContent = `SKDR + ERA5 · W${String(base.week).padStart(2, "0")}`;
  }
}

function populateProvinceForm(base) {
  if (!base) return;
  els.yearInput.value = base.year;
  els.weekInput.value = base.week;
  els.lag1Input.value = base.cases_lag_1;
  els.lag2Input.value = base.cases_lag_2;
  els.lag3Input.value = base.cases_lag_3;
  els.lag4Input.value = base.cases_lag_4;
  els.tempInput.value = base.temp_mean_lag_1;
  els.humidityInput.value = base.humidity_mean_lag_1;
  els.rainInput.value = base.rainfall_sum_lag_1;
  els.windInput.value = base.wind_speed_lag_1;
  els.baselineNote.textContent = `Baseline: ${base.year}-W${String(base.week).padStart(2, "0")}`;
  renderGroundtruthContext(base);
  clearAllFieldErrors();
}

function switchInputMode(mode) {
  state.inputMode = mode === "simulation" ? "simulation" : "groundtruth";
  const isSim = state.inputMode === "simulation";
  els.modeTabs.forEach((tab) => {
    tab.setAttribute("aria-selected", String(tab.dataset.mode === state.inputMode));
  });
  if (els.gtContext) els.gtContext.hidden = isSim;
  if (els.simControls) els.simControls.hidden = !isSim;
  if (els.gtActionsHint) els.gtActionsHint.hidden = isSim;
  if (els.simPresets) els.simPresets.hidden = !isSim;

  if (!isSim) {
    populateProvinceForm(state.provinceMap.get(els.provinceSelect.value));
  }
  els.submitLabel.textContent = isSim ? "Run simulation" : "Run forecast";
  runSingleForecast();
}

function clearAllFieldErrors() {
  for (const input of els.form.querySelectorAll("input")) {
    input.removeAttribute("aria-invalid");
    const hint = document.getElementById(input.getAttribute("aria-describedby") || "");
    if (hint) {
      hint.classList.remove("field-hint--error");
      if (hint.dataset.defaultText) {
        hint.textContent = hint.dataset.defaultText;
      }
    }
  }
}

function validateInput(input) {
  const hint = document.getElementById(input.getAttribute("aria-describedby") || "");
  if (hint && !hint.dataset.defaultText) {
    hint.dataset.defaultText = hint.textContent;
  }

  let err = "";
  const val = Number(input.value);
  if (input.value.trim() === "" || Number.isNaN(val)) {
    err = "Enter a valid numeric value.";
  } else if (input.min !== "" && val < Number(input.min)) {
    err = `Must be at least ${input.min}.`;
  } else if (input.max !== "" && val > Number(input.max)) {
    err = `Must be at most ${input.max}.`;
  }

  if (err) {
    input.setAttribute("aria-invalid", "true");
    if (hint) {
      hint.textContent = err;
      hint.classList.add("field-hint--error");
    }
    return false;
  }

  input.removeAttribute("aria-invalid");
  if (hint) {
    hint.classList.remove("field-hint--error");
    if (hint.dataset.defaultText) hint.textContent = hint.dataset.defaultText;
  }
  return true;
}

function renderInspector() {
  const req = state.lastRequest || buildPredictionPayload();
  if (state.inspectorTab === "response") {
    els.inspCode.textContent = state.lastResponse
      ? JSON.stringify(state.lastResponse, null, 2)
      : "// Waiting for response from POST /v1/predict";
  } else if (state.inspectorTab === "request") {
    els.inspCode.textContent = JSON.stringify(req, null, 2);
  } else {
    const url = `${API_BASE || window.location.origin}/v1/predict`;
    els.inspCode.textContent = `curl -X POST ${url} \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(req)}'`;
  }
}

async function runSingleForecast() {
  if (state.inputMode === "simulation") {
    const inputs = [...els.simControls.querySelectorAll("input")];
    const valid = inputs.every((inp) => validateInput(inp));
    if (!valid) return;
  }

  hideGlobalError();
  const payload = buildPredictionPayload();
  state.lastRequest = payload;
  renderInspector();

  els.submitBtn.disabled = true;
  els.submitLabel.textContent = "Scoring...";
  els.inspStatus.textContent = "Running";

  try {
    const t0 = performance.now();
    const res = await fetch(apiUrl("/v1/predict"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const elapsedMs = Math.round(performance.now() - t0);
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    state.lastResponse = data;
    state.pulseAt = performance.now();

    const predicted = Number(data.predicted_cases);
    const risk = classifyRisk(predicted, payload.population);
    state.riskTone = risk.tone;
    const incidence = (predicted / payload.population) * 100000;

    els.readoutProvince.textContent = data.province;
    els.readoutPeriod.textContent = `Year ${data.year} Week ${data.week}`;
    els.readoutRisk.className = `risk-badge risk-badge--${risk.tone}`;
    els.readoutRiskText.textContent = risk.label;
    if (els.specimenStage) {
      els.specimenStage.className = `specimen-stage specimen-stage--${risk.tone}`;
    }

    animateNumberTick(els.readoutCases, state.lastDisplayedCases, predicted);
    state.lastDisplayedCases = predicted;
    renderMeter(predicted, payload.population);
    renderSparkline(payload, predicted);

    els.statIncidence.textContent = `${incidence.toFixed(2)}`;
    els.statLatency.textContent = `${data.inference_time_ms.toFixed(3)} ms`;
    els.statVersion.textContent = `v${data.model_version}`;
    els.inspStatus.textContent = `200 OK (${elapsedMs} ms)`;

    // Sync feedback defaults
    els.fbProvince.value = data.province;
    syncComboboxDisplay("fb-province");
    els.fbYear.value = data.year;
    els.fbWeek.value = data.week;
    els.fbPredicted.value = predicted.toFixed(2);

    renderInspector();
  } catch (err) {
    els.inspStatus.textContent = "Error";
    showGlobalError(`Forecast request failed: ${err.message}`);
  } finally {
    els.submitBtn.disabled = false;
    els.submitLabel.textContent = state.inputMode === "simulation" ? "Run simulation" : "Run forecast";
  }
}

async function runBatchSweep() {
  if (!state.provinces.length) return;
  els.runBatchBtn.disabled = true;
  els.runBatchLabel.textContent = "Scoring 38 provinces...";
  els.batchEmpty.hidden = true;
  els.batchError.hidden = true;
  els.batchTableWrap.hidden = true;
  els.batchLoading.hidden = false;

  try {
    const res = await fetch(apiUrl("/v1/predict/batch"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: state.provinces }),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    state.batchItems = data.predictions.map((pred) => {
      const base = state.provinceMap.get(pred.province) || { cases_lag_1: 0, population: 1 };
      return {
        ...pred,
        cases_lag_1: Number(base.cases_lag_1 || 0),
        population: Number(base.population || 1),
        incidence: (Number(pred.predicted_cases) / Number(base.population || 1)) * 100000,
      };
    });
    els.batchSummary.textContent = `${data.total_processed} provinces in ${data.batch_latency_ms.toFixed(2)} ms`;
    els.batchLoading.hidden = true;
    els.batchTableWrap.hidden = false;
    renderBatchTable();
  } catch (err) {
    els.batchLoading.hidden = true;
    els.batchError.hidden = false;
    els.batchErrorMsg.textContent = `Could not score batch: ${err.message}`;
  } finally {
    els.runBatchBtn.disabled = false;
    els.runBatchLabel.textContent = "Score all 38 provinces";
  }
}

function highlightQuery(text, query) {
  if (!query) return document.createTextNode(text);
  const idx = text.toLowerCase().indexOf(query.toLowerCase());
  if (idx === -1) return document.createTextNode(text);

  const frag = document.createDocumentFragment();
  frag.appendChild(document.createTextNode(text.slice(0, idx)));
  const mark = document.createElement("mark");
  mark.textContent = text.slice(idx, idx + query.length);
  frag.appendChild(mark);
  frag.appendChild(document.createTextNode(text.slice(idx + query.length)));
  return frag;
}

function renderBatchTable() {
  if (!state.batchItems.length) return;
  const query = els.batchSearch.value.trim();
  const sortBy = els.batchSort.value;
  const selectedProv = els.provinceSelect.value;

  const filtered = state.batchItems.filter((row) =>
    row.province.toLowerCase().includes(query.toLowerCase()),
  );

  filtered.sort((a, b) => {
    if (sortBy === "incidence-desc") return b.incidence - a.incidence;
    if (sortBy === "province-asc") return a.province.localeCompare(b.province);
    return b.predicted_cases - a.predicted_cases;
  });

  const maxCases = Math.max(1, ...state.batchItems.map((r) => r.predicted_cases));
  const fmt = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  const frag = document.createDocumentFragment();
  if (filtered.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.textContent = query
      ? `No provinces match "${query}". Clear search to show all 38 provinces.`
      : "No batch results available.";
    tr.appendChild(td);
    frag.appendChild(tr);
    els.batchTbody.replaceChildren(frag);
    return;
  }
  for (const row of filtered) {
    const tr = document.createElement("tr");
    if (row.province === selectedProv) tr.className = "row--focus";

    const tdProv = document.createElement("td");
    tdProv.appendChild(highlightQuery(row.province, query));

    const tdPeriod = document.createElement("td");
    tdPeriod.className = "num";
    tdPeriod.textContent = `${row.year}-W${String(row.week).padStart(2, "0")}`;

    const tdLag = document.createElement("td");
    tdLag.className = "num";
    tdLag.textContent = fmt.format(row.cases_lag_1);

    const tdPred = document.createElement("td");
    tdPred.className = "num";
    tdPred.textContent = fmt.format(row.predicted_cases);

    const tdBar = document.createElement("td");
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    const risk = classifyRisk(row.predicted_cases, row.population);
    fill.className = `bar-fill ${risk.tone === "alert" ? "bar-fill--alert" : ""}`;
    fill.style.transform = `scaleX(${Math.min(1, row.predicted_cases / maxCases).toFixed(3)})`;
    track.appendChild(fill);
    tdBar.appendChild(track);

    const tdInc = document.createElement("td");
    tdInc.className = "num";
    tdInc.textContent = row.incidence.toFixed(2);

    const tdRisk = document.createElement("td");
    tdRisk.className = `risk-badge risk-badge--${risk.tone}`;
    tdRisk.textContent = risk.label;

    tr.append(tdProv, tdPeriod, tdLag, tdPred, tdBar, tdInc, tdRisk);
    frag.appendChild(tr);
  }
  els.batchTbody.replaceChildren(frag);
}

const comboboxControllers = new Map();

function syncComboboxDisplay(selectId) {
  const ctrl = comboboxControllers.get(selectId);
  if (ctrl) ctrl.sync();
}

function setupProvinceComboboxes() {
  const fmtInt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
  document.querySelectorAll(".combobox[data-combobox]").forEach((root) => {
    const selectId = root.dataset.combobox;
    const selectEl = document.getElementById(selectId);
    const trigger = root.querySelector(".combobox-trigger");
    const valueEl = root.querySelector(".combobox-value");
    const metaEl = root.querySelector(".combobox-meta");
    const popover = root.querySelector(".combobox-popover");
    const searchInput = root.querySelector(".combobox-search");
    const listEl = root.querySelector(".combobox-list");
    if (!selectEl || !trigger || !popover || !searchInput || !listEl) return;

    let focusedIdx = -1;
    let filteredProvinces = [];

    const sync = () => {
      const selected = selectEl.value || state.provinces[0]?.province || "";
      const base = state.provinceMap.get(selected);
      if (valueEl) valueEl.textContent = selected || "Select province";
      if (metaEl) {
        metaEl.textContent = base
          ? `W${String(base.week).padStart(2, "0")} · ${fmtInt.format(base.cases_lag_1)}/wk`
          : "38 regions";
      }
      renderOptions();
    };

    const close = ({ focusTrigger = false } = {}) => {
      if (popover.hidden) return;
      popover.hidden = true;
      trigger.setAttribute("aria-expanded", "false");
      focusedIdx = -1;
      if (focusTrigger) trigger.focus();
    };

    const selectProvince = (provinceName) => {
      if (!provinceName) return;
      selectEl.value = provinceName;
      sync();
      close({ focusTrigger: true });
      selectEl.dispatchEvent(new Event("change", { bubbles: true }));
    };

    const renderOptions = () => {
      const q = searchInput.value.trim().toLowerCase();
      filteredProvinces = state.provinces.filter((p) =>
        p.province.toLowerCase().includes(q),
      );
      const frag = document.createDocumentFragment();
      if (!filteredProvinces.length) {
        const empty = document.createElement("li");
        empty.className = "combobox-empty";
        empty.textContent = `No province matching "${searchInput.value.trim()}"`;
        frag.appendChild(empty);
        listEl.replaceChildren(frag);
        focusedIdx = -1;
        return;
      }
      const currentVal = selectEl.value;
      filteredProvinces.forEach((p, idx) => {
        const li = document.createElement("li");
        li.className = "combobox-option";
        if (idx === focusedIdx) li.classList.add("is-focused");
        li.setAttribute("role", "option");
        li.setAttribute("aria-selected", String(p.province === currentVal));
        li.dataset.value = p.province;

        const nameSpan = document.createElement("span");
        nameSpan.className = "combobox-option-name";
        nameSpan.appendChild(highlightQuery(p.province, searchInput.value.trim()));

        const metaSpan = document.createElement("span");
        metaSpan.className = "combobox-option-meta";
        metaSpan.textContent = `${fmtInt.format(p.cases_lag_1)} /wk`;

        li.append(nameSpan, metaSpan);
        li.addEventListener("click", () => selectProvince(p.province));
        frag.appendChild(li);
      });
      listEl.replaceChildren(frag);
    };

    const open = () => {
      comboboxControllers.forEach((other, otherId) => {
        if (otherId !== selectId) other.close();
      });
      popover.hidden = false;
      trigger.setAttribute("aria-expanded", "true");
      searchInput.value = "";
      renderOptions();
      const curIdx = filteredProvinces.findIndex((p) => p.province === selectEl.value);
      focusedIdx = curIdx >= 0 ? curIdx : 0;
      renderOptions();
      const activeOpt = listEl.querySelector('.combobox-option[aria-selected="true"]');
      if (activeOpt) activeOpt.scrollIntoView({ block: "nearest" });
      window.requestAnimationFrame(() => searchInput.focus());
    };

    trigger.addEventListener("click", () => {
      if (popover.hidden) open();
      else close();
    });

    searchInput.addEventListener("input", () => {
      focusedIdx = 0;
      renderOptions();
    });

    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close({ focusTrigger: true });
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        if (!filteredProvinces.length) return;
        focusedIdx = (focusedIdx + 1) % filteredProvinces.length;
        renderOptions();
        listEl.children[focusedIdx]?.scrollIntoView({ block: "nearest" });
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (!filteredProvinces.length) return;
        focusedIdx = (focusedIdx - 1 + filteredProvinces.length) % filteredProvinces.length;
        renderOptions();
        listEl.children[focusedIdx]?.scrollIntoView({ block: "nearest" });
      } else if (e.key === "Enter") {
        e.preventDefault();
        const chosen = filteredProvinces[focusedIdx] || filteredProvinces[0];
        if (chosen) selectProvince(chosen.province);
      }
    });

    document.addEventListener("click", (e) => {
      if (!root.contains(e.target)) close();
    });

    comboboxControllers.set(selectId, { sync, close });
    sync();
  });
}

function renderDriftDashboard(cont) {
  if (!cont || !els.driftActionBadge) return;

  const drift = cont.drift_assessment || {};
  const cov = drift.covariate_drift || {};
  const pred = drift.prediction_drift || {};
  const gate = cont.champion_challenger_gate || {};
  const psiScores = cov.psi_scores || {};

  const action = cont.action || "NOT_RUN_YET";
  const statusLabel = drift.status || action;
  els.driftActionBadge.textContent = `${statusLabel}${cont.action ? ` · ${cont.action}` : ""}`;

  if (els.driftMaxPsi) {
    els.driftMaxPsi.textContent = cov.max_psi != null ? Number(cov.max_psi).toFixed(3) : "--";
  }
  if (els.driftPredPsi) {
    els.driftPredPsi.textContent =
      pred.prediction_psi != null ? Number(pred.prediction_psi).toFixed(3) : "--";
  }
  if (els.driftFeatureRatio) {
    const total = Object.keys(psiScores).length;
    const driftedCount = (cov.drifted_features || []).length;
    els.driftFeatureRatio.textContent = total ? `${driftedCount} / ${total}` : "--";
  }

  if (els.driftGateSummary) {
    if (gate.sla_gate) {
      els.driftGateSummary.textContent = gate.approved
        ? `Challenger promoted (MAE ${Number(gate.challenger_mae).toFixed(2)})`
        : `Incumbent kept (MAE ${Number(gate.challenger_mae).toFixed(2)} vs threshold)`;
    } else if (cont.detail) {
      els.driftGateSummary.textContent = cont.detail;
    }
  }

  if (els.driftIngestMeta) {
    const badges = [];
    const ing = cont.ingestion || {};
    if (ing.skdr) badges.push({ text: `SKDR: ${ing.skdr}`, tone: "ok" });
    if (ing.weather) badges.push({ text: `Weather: ${ing.weather}`, tone: "ok" });
    if (drift.should_retrain != null) {
      badges.push({
        text: drift.should_retrain ? "Drift >= 0.25 (Retrain)" : "PSI < 0.25 (Stable)",
        tone: drift.should_retrain ? "warn" : "ok",
      });
    }
    const frag = document.createDocumentFragment();
    for (const b of badges) {
      const span = document.createElement("span");
      span.className = `drift-badge drift-badge--${b.tone}`;
      span.textContent = b.text;
      frag.appendChild(span);
    }
    els.driftIngestMeta.replaceChildren(frag);
  }

  if (els.driftBars) {
    const entries = Object.entries(psiScores)
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .slice(0, 8);
    if (els.driftBarsWrap) {
      els.driftBarsWrap.hidden = entries.length === 0 && !gate.sla_gate && !cont.detail;
    }
    if (!entries.length) {
      const p = document.createElement("p");
      p.className = "field-hint";
      p.textContent = "No continual drift audit recorded on disk yet.";
      els.driftBars.replaceChildren(p);
      return;
    }
    const maxScore = Math.max(0.5, ...entries.map(([, val]) => Number(val)));
    const frag = document.createDocumentFragment();
    for (const [name, rawScore] of entries) {
      const score = Number(rawScore);
      const row = document.createElement("div");
      row.className = "drift-bar-row";

      const nameEl = document.createElement("span");
      nameEl.className = "drift-bar-name";
      nameEl.textContent = name;
      nameEl.title = name;

      const track = document.createElement("div");
      track.className = "drift-bar-track";
      const fill = document.createElement("div");
      const tier = score >= 0.25 ? "high" : score >= 0.1 ? "mod" : "ok";
      fill.className = `drift-bar-fill drift-bar-fill--${tier}`;
      fill.style.width = `${Math.min(100, (score / maxScore) * 100).toFixed(1)}%`;
      track.appendChild(fill);

      const valEl = document.createElement("span");
      valEl.className = "drift-bar-val";
      valEl.textContent = score.toFixed(2);

      row.append(nameEl, track, valEl);
      frag.appendChild(row);
    }
    els.driftBars.replaceChildren(frag);
  }
}

async function refreshPerformance() {
  try {
    const [perfRes, contRes] = await Promise.all([
      fetch(apiUrl("/v1/monitoring/performance")),
      fetch(apiUrl("/v1/monitoring/continual-status")),
    ]);
    if (perfRes.ok) {
      const perf = await perfRes.json();
      els.perfSamples.textContent = String(perf.sample_count ?? 0);
      els.perfMae.textContent = Number(perf.rolling_mae ?? 0).toFixed(3);
      els.perfRmse.textContent = Number(perf.rolling_rmse ?? 0).toFixed(3);
      els.perfDegradation.textContent = Number(perf.degradation_ratio ?? 0).toFixed(4);
      els.perfAlert.textContent = perf.alert_triggered ? "Alert triggered" : "Normal";
    }
    if (contRes.ok) {
      const cont = await contRes.json();
      renderDriftDashboard(cont);
      if (els.opsSummary) {
        els.opsSummary.textContent = JSON.stringify(cont, null, 2);
      }
    }
  } catch {
    // Non-blocking
  }
}

async function submitFeedback(event) {
  event.preventDefault();
  els.fbSubmit.disabled = true;
  els.fbSubmitLabel.textContent = "Recording...";
  els.fbStatusMsg.textContent = "";

  const payload = {
    province: els.fbProvince.value,
    year: Number(els.fbYear.value),
    week: Number(els.fbWeek.value),
    predicted_cases: Number(els.fbPredicted.value),
    actual_cases: Number(els.fbActual.value),
  };

  try {
    const res = await fetch(apiUrl("/v1/feedback"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    els.fbStatusMsg.textContent = `Recorded sample #${data.performance.sample_count} (MAE ${Number(data.performance.rolling_mae).toFixed(2)})`;
    await refreshPerformance();
  } catch (err) {
    showGlobalError(`Failed to record feedback: ${err.message}`);
  } finally {
    els.fbSubmit.disabled = false;
    els.fbSubmitLabel.textContent = "Record observation";
  }
}

function switchView(viewName) {
  if (!els.panels[viewName]) viewName = "single";
  state.activeView = viewName;
  els.tabs.forEach((tab) => {
    const active = tab.dataset.view === viewName;
    tab.setAttribute("aria-selected", String(active));
  });
  Object.entries(els.panels).forEach(([key, panel]) => {
    panel.hidden = key !== viewName;
  });

  const url = new URL(window.location.href);
  url.searchParams.set("view", viewName);
  window.history.replaceState({}, "", url);

  if (viewName === "feedback") {
    refreshPerformance();
  }
}

function initAsciiField() {
  const canvas = els.asciiCanvas;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const styles = getComputedStyle(document.documentElement);
  const colors = [
    styles.getPropertyValue("--color-glyph-1").trim(),
    styles.getPropertyValue("--color-glyph-2").trim(),
    styles.getPropertyValue("--color-glyph-3").trim(),
    styles.getPropertyValue("--color-glyph-4").trim(),
    styles.getPropertyValue("--color-accent-deep").trim(),
  ];
  const accentColor = styles.getPropertyValue("--color-accent").trim();
  const alertColor = styles.getPropertyValue("--color-error").trim();

  let width = 0;
  let height = 0;
  let cols = 0;
  let rows = 0;
  let pointerX = -999;
  let pointerY = -999;
  let visible = true;
  let timer = null;

  const cellW = 8;
  const cellH = 16;

  // Deterministic DENV virion particles & Aedes mosquito vectors
  const virions = Array.from({ length: 7 }, (_, idx) => ({
    rx: 0.14 + (idx * 0.13) % 0.78,
    ry: 0.18 + ((idx * 37) % 64) / 100,
    radius: 7 + (idx % 3) * 3,
    vx: 0.008 + (idx % 3) * 0.004,
    phase: idx * 1.1,
  }));

  const mosquitoes = Array.from({ length: 5 }, (_, idx) => ({
    x: (idx * 240 + 120) % 1200,
    y: 28 + (idx % 4) * 26,
    vx: 0.55 + (idx % 3) * 0.22,
    vy: 0,
    seed: idx * 1.7,
    scale: 0.78 + (idx % 2) * 0.18,
  }));

  function drawVirion(x, y, r, rot, strokeColor) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(rot);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1.1;
    ctx.globalAlpha = 0.55;

    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(0, 0, r * 0.45, 0, Math.PI * 2);
    ctx.stroke();

    const spikes = 10;
    for (let s = 0; s < spikes; s += 1) {
      const ang = (s * Math.PI * 2) / spikes;
      const x1 = Math.cos(ang) * r;
      const y1 = Math.sin(ang) * r;
      const x2 = Math.cos(ang) * (r + 4);
      const y2 = Math.sin(ang) * (r + 4);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(x2, y2, 1.3, 0, Math.PI * 2);
      ctx.fillStyle = strokeColor;
      ctx.fill();
    }
    ctx.restore();
  }

  function drawMosquito(x, y, heading, wingBeat, scale, strokeColor) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(heading);
    ctx.scale(scale, scale);
    ctx.strokeStyle = strokeColor;
    ctx.fillStyle = strokeColor;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    // Swept-back translucent Aedes wings (teardrop airfoil angled backward)
    const flap = Math.sin(wingBeat);
    const wingSpread = 0.14 * flap;
    [-1, 1].forEach((side) => {
      ctx.save();
      ctx.translate(1.5, side * 1.4);
      ctx.rotate(side * (0.42 + wingSpread));
      ctx.globalAlpha = 0.16;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.bezierCurveTo(-4, side * 3.5, -13, side * 5.2, -16, side * 2.2);
      ctx.bezierCurveTo(-17, side * 0.4, -9, -side * 0.6, 0, 0);
      ctx.fill();

      // Delicate wing vein + margin outline
      ctx.globalAlpha = 0.48;
      ctx.lineWidth = 0.85;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(-1, side * 0.3);
      ctx.quadraticCurveTo(-8, side * 2.4, -14.5, side * 1.6);
      ctx.stroke();
      ctx.restore();
    });

    // Tapered segmented abdomen (pointed tip at rear -x)
    ctx.globalAlpha = 0.62;
    ctx.beginPath();
    ctx.moveTo(-1, -1.7);
    ctx.bezierCurveTo(-6, -2.0, -11.5, -1.2, -15, 0);
    ctx.bezierCurveTo(-11.5, 1.2, -6, 2.0, -1, 1.7);
    ctx.closePath();
    ctx.fill();

    // Thorax (rounded scutum) + head + delicate proboscis & antennae
    ctx.globalAlpha = 0.72;
    ctx.beginPath();
    ctx.ellipse(2.2, 0, 3.2, 2.2, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.beginPath();
    ctx.arc(6.3, 0, 1.5, 0, Math.PI * 2);
    ctx.fill();

    // Slender proboscis
    ctx.lineWidth = 0.95;
    ctx.beginPath();
    ctx.moveTo(7.5, 0);
    ctx.lineTo(13.5, 0);
    ctx.stroke();

    // Pair of delicate curved antennae
    ctx.lineWidth = 0.7;
    ctx.globalAlpha = 0.52;
    ctx.beginPath();
    ctx.moveTo(7.1, -0.7);
    ctx.quadraticCurveTo(9.8, -2.8, 11.8, -3.4);
    ctx.moveTo(7.1, 0.7);
    ctx.quadraticCurveTo(9.8, 2.8, 11.8, 3.4);
    ctx.stroke();

    // Natural curved mosquito legs (fore, mid, and long trailing hind legs)
    ctx.lineWidth = 0.85;
    ctx.globalAlpha = 0.48;
    [-1, 1].forEach((side) => {
      ctx.beginPath();
      // Fore leg arching forward
      ctx.moveTo(4.2, side * 1.4);
      ctx.quadraticCurveTo(7.2, side * 5.0, 9.6, side * 4.4);
      ctx.quadraticCurveTo(11.4, side * 4.0, 12.6, side * 5.8);
      // Mid leg swept outward/back
      ctx.moveTo(2.0, side * 1.8);
      ctx.quadraticCurveTo(2.4, side * 6.8, -1.2, side * 8.4);
      ctx.quadraticCurveTo(-4.0, side * 9.5, -6.2, side * 11.2);
      // Long hind leg trailing gracefully behind abdomen
      ctx.moveTo(-0.4, side * 1.5);
      ctx.quadraticCurveTo(-5.5, side * 5.6, -12.0, side * 6.2);
      ctx.quadraticCurveTo(-16.2, side * 6.6, -19.5, side * 4.6);
      ctx.stroke();
    });

    ctx.restore();
  }

  function resize() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = rect.width;
    height = rect.height;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = `12px "JetBrains Mono", ui-monospace, monospace`;
    ctx.textBaseline = "top";
    cols = Math.ceil(width / cellW);
    rows = Math.ceil(height / cellH);
  }

  function drawFrame(now) {
    ctx.clearRect(0, 0, width, height);
    const t = now * 0.0012;
    const pulseAge = (now - state.pulseAt) * 0.001;
    const pulseX = pulseAge < 1.6 ? pulseAge * width * 0.85 : -999;

    for (let r = 0; r < rows; r += 1) {
      const y = r * cellH;
      for (let c = 0; c < cols; c += 1) {
        const x = c * cellW;
        const nx = c / Math.max(1, cols);
        const ny = r / Math.max(1, rows);

        const wave =
          Math.sin(nx * 6.5 - t * 1.4 + Math.cos(ny * 4.2 + t * 0.6)) * 0.5 +
          Math.cos((nx + ny) * 5.0 - t * 0.9) * 0.3;

        const dx = x - pointerX;
        const dy = y - pointerY;
        const dist = Math.hypot(dx, dy);
        const lens = dist < 130 ? (1 - dist / 130) * 0.85 : 0;

        const pulse = pulseX > 0 ? Math.max(0, 1 - Math.abs(x - pulseX) / 90) * 0.9 : 0;

        const density = Math.max(0, Math.min(1, 0.2 + wave * 0.3 + lens + pulse));
        if (density < 0.16) continue;

        const glyphIdx = Math.min(
          GLYPH_RAMP.length - 1,
          Math.floor(density * (GLYPH_RAMP.length - 1)),
        );
        const char = GLYPH_RAMP[glyphIdx];
        if (char === " ") continue;

        const colorIdx = Math.min(colors.length - 1, Math.floor(density * (colors.length - 0.01)));
        ctx.fillStyle = colors[colorIdx];
        ctx.fillText(char, x, y);
      }
    }

    // Draw drifting DENV virions
    const activeAccent = state.riskTone === "alert" ? alertColor : accentColor;
    const speedScale = state.riskTone === "alert" ? 1.45 : state.riskTone === "watch" ? 1.15 : 0.9;
    virions.forEach((v, idx) => {
      const vx = ((v.rx + t * v.vx * speedScale) % 1.12) * width - width * 0.06;
      const vy = (v.ry + Math.sin(t * 0.9 + v.phase) * 0.06) * height;
      const color = idx % 2 === 0 ? colors[3] : activeAccent;
      drawVirion(vx, vy, v.radius, t * 0.5 + v.phase, color);
    });

    // Draw flying Aedes aegypti mosquito vectors (evade pointer lens)
    mosquitoes.forEach((m) => {
      if (state.motionEnabled) {
        m.x = (m.x + m.vx * speedScale * 1.6) % Math.max(200, width + 40);
        const hoverWave = Math.sin(t * 2.1 + m.seed) * 0.45;
        m.vy = hoverWave;

        const mdx = m.x - pointerX;
        const mdy = m.y - pointerY;
        const mdist = Math.hypot(mdx, mdy);
        if (mdist < 110 && mdist > 1) {
          m.x += (mdx / mdist) * 1.4;
          m.y += (mdy / mdist) * 1.4;
        }
        m.y = Math.max(16, Math.min(height - 16, m.y + m.vy));
      }
      const heading = Math.atan2(m.vy, m.vx * 1.8);
      drawMosquito(m.x, m.y, heading, now * 0.045 + m.seed, m.scale, activeAccent);
    });

    // Radar pulse ring on new forecast
    if (pulseAge >= 0 && pulseAge < 1.3 && state.pulseAt > 0) {
      ctx.save();
      ctx.strokeStyle = activeAccent;
      ctx.lineWidth = 1.5;
      ctx.globalAlpha = Math.max(0, (1 - pulseAge / 1.3) * 0.45);
      ctx.beginPath();
      ctx.arc(width * 0.72, height * 0.5, pulseAge * width * 0.45, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  function startLoop() {
    if (timer || !state.motionEnabled || !visible) return;
    let last = 0;
    const tick = (now) => {
      if (!state.motionEnabled || !visible) {
        timer = null;
        return;
      }
      if (now - last >= 33) {
        last = now;
        drawFrame(now);
      }
      timer = requestAnimationFrame(tick);
    };
    timer = requestAnimationFrame(tick);
  }

  function stopLoop() {
    if (timer) {
      cancelAnimationFrame(timer);
      timer = null;
    }
  }

  resize();
  drawFrame(performance.now());
  startLoop();

  window.addEventListener("resize", () => {
    resize();
    if (!state.motionEnabled) drawFrame(performance.now());
  });

  canvas.parentElement.addEventListener("pointermove", (e) => {
    const rect = canvas.parentElement.getBoundingClientRect();
    pointerX = e.clientX - rect.left;
    pointerY = e.clientY - rect.top;
  });

  canvas.parentElement.addEventListener("pointerleave", () => {
    pointerX = -999;
    pointerY = -999;
  });

  document.addEventListener("visibilitychange", () => {
    visible = !document.hidden;
    if (visible) startLoop();
    else stopLoop();
  });

  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      visible = entries[0]?.isIntersecting ?? true;
      if (visible) startLoop();
      else stopLoop();
    });
    io.observe(canvas.parentElement);
  }

  return { startLoop, stopLoop };
}

async function bootstrap() {
  initMeterCells();

  const urlView = new URLSearchParams(window.location.search).get("view");
  if (urlView && els.panels[urlView]) {
    switchView(urlView);
  }

  const fieldCtrl = initAsciiField();
  if (!state.motionEnabled) {
    document.documentElement.dataset.motion = "reduced";
    els.motionToggle.setAttribute("aria-pressed", "true");
    els.motionLabel.textContent = "Motion off";
  }

  els.motionToggle.addEventListener("click", () => {
    state.motionEnabled = !state.motionEnabled;
    if (state.motionEnabled) {
      delete document.documentElement.dataset.motion;
      els.motionToggle.setAttribute("aria-pressed", "false");
      els.motionLabel.textContent = "Motion on";
      fieldCtrl?.startLoop();
    } else {
      document.documentElement.dataset.motion = "reduced";
      els.motionToggle.setAttribute("aria-pressed", "true");
      els.motionLabel.textContent = "Motion off";
      fieldCtrl?.stopLoop();
    }
  });

  els.globalErrorDismiss.addEventListener("click", hideGlobalError);

  els.tabs.forEach((tab) => {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  });

  els.modeTabs.forEach((tab) => {
    tab.addEventListener("click", () => switchInputMode(tab.dataset.mode));
  });

  els.inspTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      state.inspectorTab = tab.dataset.insp;
      els.inspTabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
      renderInspector();
    });
  });

  els.copyInsp.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(els.inspCode.textContent);
      els.copyInspLabel.textContent = "Copied";
    } catch {
      els.copyInspLabel.textContent = "Unavailable";
    }
    window.setTimeout(() => {
      els.copyInspLabel.textContent = "Copy";
    }, 2500);
  });

  // Field validation on blur after touch
  els.form.querySelectorAll("input").forEach((input) => {
    input.addEventListener("blur", () => {
      input.dataset.touched = "true";
      validateInput(input);
    });
    input.addEventListener("input", () => {
      if (input.dataset.touched === "true") {
        validateInput(input);
      }
    });
  });

  els.provinceSelect.addEventListener("change", () => {
    populateProvinceForm(state.provinceMap.get(els.provinceSelect.value));
    runSingleForecast();
  });

  els.presetBaseline.addEventListener("click", () => {
    populateProvinceForm(state.provinceMap.get(els.provinceSelect.value));
    runSingleForecast();
  });

  els.presetSurge.addEventListener("click", () => {
    els.lag1Input.value = Math.round(Number(els.lag1Input.value) * 1.3);
    els.lag2Input.value = Math.round(Number(els.lag2Input.value) * 1.2);
    runSingleForecast();
  });

  els.presetMonsoon.addEventListener("click", () => {
    els.rainInput.value = (Number(els.rainInput.value) + 85).toFixed(1);
    els.humidityInput.value = Math.min(99, Number(els.humidityInput.value) + 7).toFixed(1);
    runSingleForecast();
  });

  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    runSingleForecast();
  });

  els.runBatchBtn.addEventListener("click", runBatchSweep);
  els.runBatchEmpty.addEventListener("click", runBatchSweep);
  els.runBatchRetry.addEventListener("click", runBatchSweep);

  let searchTimer = null;
  els.batchSearch.addEventListener("input", () => {
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(renderBatchTable, 250);
  });
  els.batchSort.addEventListener("change", renderBatchTable);

  els.fbForm.addEventListener("submit", submitFeedback);
  els.refreshPerf.addEventListener("click", refreshPerformance);

  // Fetch initial metadata + 38 provinces in parallel
  try {
    const [healthRes, infoRes, provRes] = await Promise.all([
      fetch(apiUrl("/health")),
      fetch(apiUrl("/v1/model/info")),
      fetch(apiUrl("/v1/provinces")),
    ]);

    if (healthRes.ok) {
      const h = await healthRes.json();
      els.modelStatus.classList.add(h.model_loaded ? "status-readout--ok" : "status-readout--warn");
      els.modelStatusText.textContent = h.model_loaded
        ? `Model v${h.model_version} ready`
        : "Model unavailable";
    }

    if (infoRes.ok) {
      const info = await infoRes.json();
      els.modelStatusText.textContent = `${info.model_name} v${info.version}`;
      if (info.metrics?.r2 != null) {
        els.perfR2.textContent = Number(info.metrics.r2).toFixed(4);
      }
    }

    if (provRes.ok) {
      const list = await provRes.json();
      state.provinces = list;
      state.provinceMap = new Map(list.map((p) => [p.province, p]));

      const makeOptions = () => {
        const frag = document.createDocumentFragment();
        for (const p of list) {
          const opt = document.createElement("option");
          opt.value = p.province;
          opt.textContent = p.province;
          frag.appendChild(opt);
        }
        return frag;
      };

      els.provinceSelect.replaceChildren(makeOptions());
      els.fbProvince.replaceChildren(makeOptions());

      if (state.provinceMap.has("JAWA BARAT")) {
        els.provinceSelect.value = "JAWA BARAT";
      }
      setupProvinceComboboxes();
      populateProvinceForm(state.provinceMap.get(els.provinceSelect.value));
      syncComboboxDisplay("input-province");
      syncComboboxDisplay("fb-province");
    }
  } catch (err) {
    showGlobalError(`Unable to connect to inference backend: ${err.message}`);
  }

  await runSingleForecast();
  refreshPerformance();
}

bootstrap();
