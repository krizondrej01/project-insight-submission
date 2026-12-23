/* ==========================================================================
   Solvency II Standard Formula — 3D Market Risk Failure Explorer
   Zero-Build ES6 Vanilla JS + Plotly.js WebGL 3D
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // Constants & Visual Palettes
  // ------------------------------------------------------------------------
  const SLICE_META = {
    bbb_structural_bullet: { short: "Flagship BBB Bullet", badge: "20Y MLE" },
    bbb_empirical_bullet: { short: "20Y Empirical MLE", badge: "20Y Emp." },
    bbb_structural_barbell: { short: "BBB Barbell Assets", badge: "Barbell" },
    a_structural_bullet: { short: "A-Rated Credit", badge: "A-Rated" },
    bbb_structural_llp20: { short: "EUR Curve (LLP=20)", badge: "EUR LLP=20" },
    bbb_sii_review_2027: { short: "SII Review 2027", badge: "SII 2027" },
  };

  const METRIC_META = {
    failure_ratio: {
      label: "Failure Ratio (VaR 99.5% / SCR)",
      short: "Failure Ratio",
      unit: "×",
      isRatio: true,
      hasPlaneOne: true,
      planeLevel: 1.0,
      fmt: (v) => (Number.isFinite(v) ? `${v.toFixed(2)}×` : "∞ (SCR=0)"),
    },
    capital_shortfall_pct_bel: {
      label: "Capital Shortfall (% of BEL)",
      short: "Shortfall (% BEL)",
      unit: "%",
      isRatio: false,
      hasPlaneOne: true,
      planeLevel: 0.0,
      fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}% BEL`,
    },
    scr_market: {
      label: "SCR_market (Standard Formula, KCZK)",
      short: "SCR_market",
      unit: " KCZK",
      isRatio: false,
      hasPlaneOne: false,
      planeLevel: null,
      fmt: (v) => `${fmtNum(v, 0)} KCZK`,
    },
    economic_var_995: {
      label: "Economic VaR 99.5% (KCZK)",
      short: "Economic VaR",
      unit: " KCZK",
      isRatio: false,
      hasPlaneOne: false,
      planeLevel: null,
      fmt: (v) => `${fmtNum(v, 0)} KCZK`,
    },
    solvency_ratio_sf: {
      label: "Solvency Ratio (Standard Formula)",
      short: "SR (Std. Formula)",
      unit: "×",
      isRatio: true,
      hasPlaneOne: true,
      planeLevel: 1.0,
      fmt: (v) => (v >= 99.9 ? "∞ (SCR=0)" : `${(v * 100).toFixed(1)}%`),
    },
    solvency_ratio_econ: {
      label: "Solvency Ratio (Economic VaR)",
      short: "SR (Economic)",
      unit: "×",
      isRatio: true,
      hasPlaneOne: true,
      planeLevel: 1.0,
      fmt: (v) => `${(v * 100).toFixed(1)}%`,
    },
  };

  const DRIVER_COLORS = ["#10b981", "#0ea5e9", "#f59e0b", "#f43f5e"];

  const DRIVER_COLORSCALE = [
    [0.0, "#10b981"],
    [0.249, "#10b981"],
    [0.25, "#0ea5e9"],
    [0.499, "#0ea5e9"],
    [0.5, "#f59e0b"],
    [0.749, "#f59e0b"],
    [0.75, "#f43f5e"],
    [1.0, "#f43f5e"],
  ];

  const CAMERA_PRESETS = {
    iso: { eye: { x: 1.55, y: -1.65, z: 0.92 }, center: { x: 0, y: 0, z: -0.08 } },
    top: { eye: { x: 0.01, y: -0.01, z: 2.35 }, center: { x: 0, y: 0, z: 0 } },
    paradox: { eye: { x: 0.15, y: -2.25, z: 0.45 }, center: { x: 0, y: 0, z: -0.05 } },
    corp: { eye: { x: 2.25, y: 0.15, z: 0.45 }, center: { x: 0, y: 0, z: -0.05 } },
  };

  const CRISIS_PORTFOLIOS = [
    { key: "all", label: "All 4 Portfolios" },
    { key: "short_duration_legacy_6Y_50pct", label: "Legacy 6Y (50%)" },
    { key: "immunized_bullet_50pct", label: "Immunized Bullet (50%)" },
    { key: "immunized_barbell_50pct", label: "Immunized Barbell (50%)" },
    { key: "immunized_govt_only_0pct", label: "Immunized Govt (0%)" },
  ];

  // ------------------------------------------------------------------------
  // Application State
  // ------------------------------------------------------------------------
  const state = {
    bundle: null,
    validation: null,
    theme: "dark",
    activeTab: "surface3d",
    sliceId: "bbb_structural_bullet",
    tmrIdx: 8, // 4.0%
    zMetric: "failure_ratio",
    zCap: 3, // 3, 5, or 0 (uncapped)
    colorMode: "failure_ratio", // 'failure_ratio' | 'driver' | 'z_metric'
    overlays: {
      plane: true,
      immunization: true,
      paradox: true,
      contours: true,
    },
    selectedDa: 14, // ~14.83Y (closest grid node to 15.28Y immunization at TMR=4%)
    selectedW: 10,  // 50%
    crisisFilter: "all",
    tmrPlaying: false,
    tmrTimer: null,
    clickBound: {
      surface3d: false,
      contour2d: false,
    },
  };

  // ------------------------------------------------------------------------
  // Helpers
  // ------------------------------------------------------------------------
  function fmtNum(val, decimals = 1) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    if (!Number.isFinite(val)) return "∞";
    return Number(val).toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  function fmtPct(val, decimals = 1) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "—";
    return `${(val * 100).toFixed(decimals)}%`;
  }

  function getAxes() {
    const axes = state.bundle.metadata.axes;
    return {
      da: axes.target_mod_dur_a,
      w: axes.corp_weight,
      wPct: axes.corp_weight.map((x) => Math.round(x * 100)),
      tmr: axes.tmr,
      nDa: axes.target_mod_dur_a.length,
      nW: axes.corp_weight.length,
      nTmr: axes.tmr.length,
    };
  }

  function flatIdx(iDa, iW, iTmr) {
    const [, nW, nTmr] = state.bundle.metadata.shape;
    return (iDa * nW + iW) * nTmr + iTmr;
  }

  function getActiveSlice() {
    return state.bundle.slices[state.sliceId];
  }

  function getFlagshipSlice() {
    return state.bundle.slices[state.bundle.metadata.default_slice];
  }

  function nearestIndex(arr, target) {
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < arr.length; i++) {
      const d = Math.abs(arr[i] - target);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  }

  function trueFailureRatio(metrics, idx) {
    const scr = metrics.scr_market[idx];
    const v = metrics.economic_var_995[idx];
    if (scr <= 1e-6) return Infinity;
    return v / scr;
  }

  function displayMetricValue(metrics, idx, metricKey, capValue) {
    if (metricKey === "failure_ratio") {
      const raw = metrics.failure_ratio[idx];
      if (capValue > 0) return Math.min(raw, capValue);
      return raw;
    }
    if (metricKey === "solvency_ratio_sf" || metricKey === "solvency_ratio_econ") {
      const raw = metrics[metricKey][idx];
      if (capValue > 0) return Math.min(raw, capValue);
      return Math.min(raw, 20.0); // keep finite WebGL scale readable even at w=0%
    }
    return metrics[metricKey][idx];
  }

  function getThemeColors() {
    const isLight = state.theme === "light";
    return {
      paper: isLight ? "#ffffff" : "#152036",
      plot: isLight ? "#ffffff" : "#111a2e",
      sceneBg: isLight ? "#ffffff" : "#0e1628",
      text: isLight ? "#0f172a" : "#e2e8f0",
      muted: isLight ? "#475569" : "#94a3b8",
      grid: isLight ? "rgba(15, 23, 42, 0.12)" : "rgba(148, 163, 184, 0.16)",
      zeroLine: isLight ? "rgba(15, 23, 42, 0.30)" : "rgba(148, 163, 184, 0.35)",
      immLine: isLight ? "#0284c7" : "#22d3ee",
      paradoxLine: isLight ? "#d97706" : "#fbbf24",
      markerBorder: isLight ? "#0f172a" : "#ffffff",
      planeColor: isLight ? "#059669" : "#10b981",
      contourIso: isLight ? "#0f172a" : "#ffffff",
      contourHighlight: isLight ? "#0284c7" : "#38bdf8",
    };
  }

  function buildFailureRatioColorscale(cmin, cmax) {
    const span = Math.max(cmax - cmin, 0.2);
    const t1 = Math.max(0.05, Math.min(0.85, (1.0 - cmin) / span));
    const tLow = Math.max(0.02, t1 * 0.8);
    const tHigh = Math.min(0.95, t1 + (1.0 - t1) * 0.32);
    return [
      [0.0, "#047857"],
      [tLow, "#10b981"],
      [t1, "#f59e0b"],
      [tHigh, "#ef4444"],
      [1.0, "#9f1239"],
    ];
  }

  function buildSolvencyRatioColorscale(cmin, cmax) {
    // Inverted semantics vs Failure Ratio: SR < 1.0 (insolvent) crimson -> SR > 1.0 (solvent) emerald
    const span = Math.max(cmax - cmin, 0.2);
    const t1 = Math.max(0.08, Math.min(0.88, (1.0 - cmin) / span));
    const tLow = Math.max(0.02, t1 * 0.65);
    const tHigh = Math.min(0.96, t1 + (1.0 - t1) * 0.35);
    return [
      [0.0, "#9f1239"],
      [tLow, "#ef4444"],
      [t1, "#f59e0b"],
      [tHigh, "#10b981"],
      [1.0, "#047857"],
    ];
  }

  function buildShortfallColorscale(cmin, cmax) {
    // Diverging around 0.0% BEL: <0% surplus emerald -> 0% amber -> >0% shortfall crimson
    const lo = Math.min(cmin, -1.0);
    const hi = Math.max(cmax, 2.0);
    const span = Math.max(hi - lo, 0.5);
    const t0 = Math.max(0.06, Math.min(0.82, (0.0 - lo) / span));
    const tLow = Math.max(0.02, t0 * 0.6);
    const tHigh = Math.min(0.94, t0 + (1.0 - t0) * 0.42);
    return [
      [0.0, "#047857"],
      [tLow, "#10b981"],
      [t0, "#f59e0b"],
      [tHigh, "#ef4444"],
      [1.0, "#9f1239"],
    ];
  }

  function computeImmunizationCurve(slice, iTmr, zMat) {
    const { da, wPct, nDa, nW } = getAxes();
    const m = slice.metrics;
    const xImm = [];
    const yImm = [];
    const zImm = [];
    const daAt50 = { val: null };

    for (let iw = 0; iw < nW; iw++) {
      let found = false;
      for (let ida = 0; ida < nDa - 1; ida++) {
        const g0 = m.dv01_gap[flatIdx(ida, iw, iTmr)];
        const g1 = m.dv01_gap[flatIdx(ida + 1, iw, iTmr)];
        if ((g0 <= 0 && g1 >= 0) || (g0 >= 0 && g1 <= 0)) {
          const denom = g1 - g0;
          const frac = Math.abs(denom) > 1e-12 ? (0 - g0) / denom : 0.5;
          const daCross = da[ida] + frac * (da[ida + 1] - da[ida]);
          const zCross = zMat ? zMat[iw][ida] + frac * (zMat[iw][ida + 1] - zMat[iw][ida]) : 0;
          xImm.push(daCross);
          yImm.push(wPct[iw]);
          zImm.push(zCross);
          if (iw === 10) daAt50.val = daCross;
          found = true;
          break;
        }
      }
      if (!found) {
        // Fallback: closest node to zero DV01 gap
        let bestIda = 0;
        let bestAbs = Infinity;
        for (let ida = 0; ida < nDa; ida++) {
          const a = Math.abs(m.dv01_gap[flatIdx(ida, iw, iTmr)]);
          if (a < bestAbs) {
            bestAbs = a;
            bestIda = ida;
          }
        }
        xImm.push(da[bestIda]);
        yImm.push(wPct[iw]);
        zImm.push(zMat ? zMat[iw][bestIda] : 0);
        if (iw === 10) daAt50.val = da[bestIda];
      }
    }
    return { x: xImm, y: yImm, z: zImm, daAt50: daAt50.val };
  }

  function computeMinScrCurve(slice, iTmr, zMat) {
    const { da, wPct, nDa, nW } = getAxes();
    const m = slice.metrics;
    const xMin = [];
    const yMin = [];
    const zMin = [];

    for (let iw = 0; iw < nW; iw++) {
      let bestIda = 0;
      let bestVal = Infinity;
      for (let ida = 0; ida < nDa; ida++) {
        const scr = m.scr_market[flatIdx(ida, iw, iTmr)];
        if (scr < bestVal) {
          bestVal = scr;
          bestIda = ida;
        }
      }
      xMin.push(da[bestIda]);
      yMin.push(wPct[iw]);
      zMin.push(zMat ? zMat[iw][bestIda] : 0);
    }
    return { x: xMin, y: yMin, z: zMin };
  }

  function snapToImmunization(targetWIdx = 10) {
    const slice = getActiveSlice();
    const { nDa } = getAxes();
    const m = slice.metrics;
    let bestIda = 0;
    let bestAbs = Infinity;
    for (let ida = 0; ida < nDa; ida++) {
      const a = Math.abs(m.dv01_gap[flatIdx(ida, targetWIdx, state.tmrIdx)]);
      if (a < bestAbs) {
        bestAbs = a;
        bestIda = ida;
      }
    }
    state.selectedDa = bestIda;
    state.selectedW = targetWIdx;
  }

  // ------------------------------------------------------------------------
  // UI Construction (Sidebar, Header, Inspector)
  // ------------------------------------------------------------------------
  function renderSliceCards() {
    const container = document.getElementById("slice-selector");
    container.innerHTML = "";

    for (const sid of state.bundle.metadata.slice_order) {
      const sl = state.bundle.slices[sid];
      const meta = SLICE_META[sid] || { short: sid, badge: sl.config.calibration_mode };
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `slice-card${sid === state.sliceId ? " active" : ""}`;
      btn.dataset.sliceId = sid;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", sid === state.sliceId ? "true" : "false");
      btn.innerHTML = `
        <div class="slice-card-top">
          <span class="slice-name">${meta.short}</span>
          <span class="slice-badge">${meta.badge}</span>
        </div>
        <div class="slice-card-sub">
          <span>Fail ${sl.summary.failure_zone_share_pct.toFixed(1)}%</span>
          <span>Med ${sl.summary.median_failure_ratio.toFixed(2)}×</span>
          <span>Par +${sl.summary.immunization_paradox_penalty_pct.toFixed(1)}%</span>
        </div>
      `;
      btn.addEventListener("click", () => selectSlice(sid));
      container.appendChild(btn);
    }
  }

  function updateHeaderAndControls() {
    const slice = getActiveSlice();
    const { tmr } = getAxes();
    const curTmr = tmr[state.tmrIdx];

    // Header KPIs
    document.getElementById("hdr-fail-share").textContent =
      `${slice.summary.failure_zone_share_pct.toFixed(1)}%`;
    document.getElementById("hdr-med-fr").textContent =
      `${slice.summary.median_failure_ratio.toFixed(2)}×`;
    const par = slice.summary.immunization_paradox_penalty_pct;
    document.getElementById("hdr-paradox").textContent = `+${par.toFixed(2)}%`;

    const irTag = slice.config.ir_regime === "sii_review" ? "SII 2027 Review" : "SII 2015 Current";
    const curveTag = slice.config.llp === 20 ? "EUR LLP=20" : "CZK LLP=15";
    document.getElementById("hdr-regime").textContent =
      `${curveTag} · ${slice.config.corp_rating} ${slice.config.structure} · ${irTag}`;

    // Active slice cards
    document.querySelectorAll(".slice-card").forEach((el) => {
      const active = el.dataset.sliceId === state.sliceId;
      el.classList.toggle("active", active);
      el.setAttribute("aria-checked", active ? "true" : "false");
    });

    // TMR badge & immunization duration readout
    document.getElementById("tmr-value-badge").textContent = `${(curTmr * 100).toFixed(1)}%`;
    const imm = computeImmunizationCurve(slice, state.tmrIdx, null);
    document.getElementById("tmr-imm-readout").innerHTML =
      `D<sub>A</sub>*(TMR) ≈ ${imm.daAt50 !== null ? imm.daAt50.toFixed(2) : "—"} yr`;

    // Z-Cap visibility (only for ratio Z-metrics)
    const isRatio = METRIC_META[state.zMetric].isRatio;
    document.getElementById("z-cap-container").classList.toggle("hidden", !isRatio);

    // Driver legend box
    document.getElementById("driver-legend-box").classList.toggle("hidden", state.colorMode !== "driver");

    // Camera presets visibility
    document.getElementById("camera-presets-group").classList.toggle("hidden", state.activeTab !== "surface3d");

    // Ribbon on Tab 1
    const cal = slice.calibration_diagnostics;
    const rating = slice.config.corp_rating;
    const kSp = cal.k_spread && cal.k_spread[rating] !== undefined ? cal.k_spread[rating].toFixed(3) : "1.000";
    const nuStr = cal.mle_nu !== null && cal.mle_nu !== undefined ? `ν̂=${Number(cal.mle_nu).toFixed(2)} · ` : "";
    const empRho =
      cal.empirical_pc1_spread_corr !== undefined
        ? Number(cal.empirical_pc1_spread_corr).toFixed(3)
        : cal.realized_pc1_spread_corr && cal.realized_pc1_spread_corr.overall !== undefined
        ? Number(cal.realized_pc1_spread_corr.overall).toFixed(3)
        : "—";
    document.getElementById("ribbon-slice-title").textContent = slice.title;
    document.getElementById("ribbon-calib-summary").textContent =
      `${nuStr}ρ̂(PC1,Δs)=${empRho} · k_r=${cal.k_rates.toFixed(3)} · k_sp(${rating})=${kSp} · 10Y DN=${cal.r10y_q005_down_bps.toFixed(1)} bps`;

    // Inspector visibility (Tabs 1 & 2 only)
    const showInspector = state.activeTab === "surface3d" || state.activeTab === "contour";
    document.getElementById("workspace").classList.toggle("inspector-hidden", !showInspector);
  }

  function renderPointInspector() {
    if (state.activeTab !== "surface3d" && state.activeTab !== "contour") return;

    const slice = getActiveSlice();
    const { da, wPct, tmr } = getAxes();
    const m = slice.metrics;
    const idx = flatIdx(state.selectedDa, state.selectedW, state.tmrIdx);

    const daVal = da[state.selectedDa];
    const wVal = wPct[state.selectedW];
    const tmrVal = tmr[state.tmrIdx];

    const scrIr = m.scr_ir[idx];
    const scrSp = m.scr_spread[idx];
    const scrMkt = m.scr_market[idx];
    const econVar = m.economic_var_995[idx];
    const econEs = m.economic_es_995[idx];
    const varPar = m.var_parallel_only[idx];
    const varNp = m.var_with_nonparallel[idx];
    const srSf = m.solvency_ratio_sf[idx];
    const srEcon = m.solvency_ratio_econ[idx];
    const dv01Gap = m.dv01_gap[idx];
    const dGap = m.leverage_adj_dgap[idx];
    const scenIdx = m.dominant_scenario[idx];
    const drvIdx = m.dominant_failure_driver[idx];

    const trueFr = trueFailureRatio(m, idx);
    const isSingularity = scrMkt <= 1e-6;
    const driverLabel = state.bundle.metadata.driver_legend[drvIdx] || "Unknown";
    const scenLabel = state.bundle.metadata.scenario_legend[scenIdx] || "—";

    document.getElementById("insp-coords").innerHTML =
      `D<sub>A</sub> = ${daVal.toFixed(2)} yr · w<sub>corp</sub> = ${wVal}% · TMR = ${(tmrVal * 100).toFixed(1)}%`;

    const banner = document.getElementById("insp-driver-banner");
    banner.className = `driver-banner drv-${drvIdx}`;
    document.getElementById("insp-driver-name").textContent = driverLabel;
    document.getElementById("insp-scenario-chip").textContent = `IR Shock: ${scenLabel}`;
    document.getElementById("insp-singularity-note").classList.toggle("hidden", !isSingularity);

    const frEl = document.getElementById("insp-fr-value");
    if (isSingularity) {
      frEl.textContent = "∞ (SCR = 0)";
      frEl.className = "fr-hero-value fail";
    } else {
      frEl.textContent = `${trueFr.toFixed(2)}×`;
      frEl.className =
        trueFr <= 1.0 ? "fr-hero-value ok" : trueFr < 1.25 ? "fr-hero-value warn" : "fr-hero-value fail";
    }

    document.getElementById("insp-sr-sf").textContent =
      isSingularity || srSf >= 99.9 ? "∞ (SCR = 0)" : `${(srSf * 100).toFixed(1)}%`;
    document.getElementById("insp-sr-econ").textContent = `${(srEcon * 100).toFixed(1)}%`;

    const sfPctBel = m.capital_shortfall_pct_bel ? m.capital_shortfall_pct_bel[idx] : 0.0;
    document.getElementById("insp-scr-ir").textContent = `${fmtNum(scrIr, 1)} KCZK`;
    document.getElementById("insp-scr-spread").textContent = `${fmtNum(scrSp, 1)} KCZK`;
    document.getElementById("insp-scr-mkt").textContent = `${fmtNum(scrMkt, 1)} KCZK`;
    document.getElementById("insp-var").textContent = `${fmtNum(econVar, 1)} KCZK`;
    document.getElementById("insp-shortfall").textContent = `${sfPctBel >= 0 ? "+" : ""}${sfPctBel.toFixed(2)}%`;
    document.getElementById("insp-es").textContent = `${fmtNum(econEs, 1)} KCZK`;
    document.getElementById("insp-dv01").textContent = `${dv01Gap >= 0 ? "+" : ""}${fmtNum(dv01Gap, 1)}`;
    document.getElementById("insp-dgap").textContent =
      `${dGap >= 0 ? "+" : ""}${fmtNum(dGap, 2)}y · ${slice.config.corp_rating} ${slice.config.structure}`;

    // 3-Layer VaR Attribution Mini-Chart
    const theme = getThemeColors();
    const layers = ["3. +Joint Tail<br>(Full VaR)", "2. +PCA Twist<br>& Butterfly", "1. Parallel Only<br>(Indep. Spread)"];
    const vals = [econVar, varNp, varPar];
    const barColors = ["#f43f5e", "#0ea5e9", "#64748b"];
    const maxX = Math.max(scrMkt, econVar, varNp, varPar, 100) * 1.32;

    const traceBars = {
      type: "bar",
      orientation: "h",
      y: layers,
      x: vals,
      marker: { color: barColors, line: { width: 0 } },
      text: vals.map((v) => `${fmtNum(v, 0)}`),
      textposition: "outside",
      cliponaxis: false,
      textfont: { size: 10.5, color: theme.text, family: "ui-monospace, monospace" },
      hovertemplate: "<b>%{y}</b><br>VaR 99.5%: %{x:,.1f} KCZK<extra></extra>",
    };

    const layout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      margin: { l: 96, r: 62, t: 24, b: 28 },
      font: { color: theme.text, size: 10.5 },
      xaxis: {
        range: [0, maxX],
        gridcolor: theme.grid,
        zerolinecolor: theme.zeroLine,
        tickfont: { size: 9.5, color: theme.muted },
        title: { text: "KCZK", font: { size: 9.5, color: theme.muted }, standoff: 4 },
        automargin: true,
      },
      yaxis: {
        tickfont: { size: 10, color: theme.text },
        automargin: false,
      },
      shapes: [
        {
          type: "line",
          x0: scrMkt,
          x1: scrMkt,
          y0: -0.5,
          y1: 2.5,
          line: { color: theme.paradoxLine, width: 2, dash: "dash" },
        },
      ],
      annotations: [
        {
          x: scrMkt,
          y: 2.55,
          text: `SCR_mkt: ${fmtNum(scrMkt, 0)}`,
          showarrow: false,
          xanchor: scrMkt > maxX * 0.72 ? "right" : "left",
          font: { size: 10, color: theme.paradoxLine, family: "ui-monospace, monospace" },
        },
      ],
      showlegend: false,
    };

    Plotly.react("plot-inspector-attrib", [traceBars], layout, {
      displayModeBar: false,
      responsive: true,
    });

    const twistDelta = Math.max(0, varNp - varPar);
    const corrDelta = Math.max(0, econVar - varNp);
    document.getElementById("insp-attrib-note").textContent =
      `Incremental VaR: +${fmtNum(twistDelta, 0)} KCZK from non-parallel twist, +${fmtNum(corrDelta, 0)} KCZK from crisis correlation.`;
  }

  // ------------------------------------------------------------------------
  // Tab 1: 3D WebGL Failure Surface
  // ------------------------------------------------------------------------
  function renderSurface3D() {
    const slice = getActiveSlice();
    const { da, wPct, tmr, nDa, nW } = getAxes();
    const m = slice.metrics;
    const iTmr = state.tmrIdx;
    const theme = getThemeColors();
    const metricMeta = METRIC_META[state.zMetric];

    const zMat = [];
    const colorMat = [];
    const hoverMat = [];
    let zMin = Infinity;
    let zMax = -Infinity;

    for (let iw = 0; iw < nW; iw++) {
      const zRow = [];
      const cRow = [];
      const hRow = [];
      for (let ida = 0; ida < nDa; ida++) {
        const idx = flatIdx(ida, iw, iTmr);
        const zVal = displayMetricValue(m, idx, state.zMetric, state.zCap);
        zRow.push(zVal);
        if (zVal < zMin) zMin = zVal;
        if (zVal > zMax) zMax = zVal;

        if (state.colorMode === "driver") {
          cRow.push(m.dominant_failure_driver[idx]);
        } else if (state.colorMode === "failure_ratio") {
          const frCap = state.zCap > 0 ? state.zCap : 5.0;
          cRow.push(Math.min(m.failure_ratio[idx], frCap));
        } else {
          cRow.push(zVal);
        }

        const trueFr = trueFailureRatio(m, idx);
        const frStr = Number.isFinite(trueFr) ? `${trueFr.toFixed(2)}×` : "∞ (SCR = 0)";
        const drvName = state.bundle.metadata.driver_legend[m.dominant_failure_driver[idx]];
        const scen = state.bundle.metadata.scenario_legend[m.dominant_scenario[idx]];
        const srSf = m.scr_market[idx] <= 1e-6 ? "∞" : `${(m.solvency_ratio_sf[idx] * 100).toFixed(1)}%`;

        const sfPct = m.capital_shortfall_pct_bel ? m.capital_shortfall_pct_bel[idx] : 0.0;
        hRow.push(
          `<b>D_A = ${da[ida].toFixed(2)} yr · w_corp = ${wPct[iw]}% · TMR = ${(tmr[iTmr] * 100).toFixed(1)}%</b><br>` +
          `Failure Ratio: <b>${frStr}</b> · Shortfall: <b>${sfPct >= 0 ? "+" : ""}${sfPct.toFixed(2)}% BEL</b><br>` +
          `SCR_market (SF): ${fmtNum(m.scr_market[idx], 1)} KCZK (IR ${fmtNum(m.scr_ir[idx], 0)} / Sp ${fmtNum(m.scr_spread[idx], 0)})<br>` +
          `Economic VaR 99.5%: ${fmtNum(m.economic_var_995[idx], 1)} KCZK<br>` +
          `SR (SF / Econ): ${srSf} / ${(m.solvency_ratio_econ[idx] * 100).toFixed(1)}%<br>` +
          `DV01 Gap: ${m.dv01_gap[idx] >= 0 ? "+" : ""}${fmtNum(m.dv01_gap[idx], 1)} KCZK/bp · Shock: ${scen}<br>` +
          `Driver: <b>${drvName}</b>`
        );
      }
      zMat.push(zRow);
      colorMat.push(cRow);
      hoverMat.push(hRow);
    }

    const zSpan = Math.max(zMax - zMin, 0.5);
    const zLift = zSpan * 0.024;

    // Color scale setup
    let colorscale;
    let cmin;
    let cmax;
    let colorbar;

    if (state.colorMode === "driver") {
      colorscale = DRIVER_COLORSCALE;
      cmin = -0.5;
      cmax = 3.5;
      colorbar = {
        title: { text: "Driver", font: { size: 11, color: theme.text } },
        tickvals: [0, 1, 2, 3],
        ticktext: ["Compliant", "Twist", "Crisis Corr.", "Combined"],
        len: 0.55,
        thickness: 14,
        tickfont: { size: 10, color: theme.text },
      };
    } else if (state.colorMode === "failure_ratio") {
      cmin = 0.65;
      cmax = state.zCap > 0 ? state.zCap : 5.0;
      colorscale = buildFailureRatioColorscale(cmin, cmax);
      colorbar = {
        title: { text: "Failure<br>Ratio", font: { size: 11, color: theme.text } },
        len: 0.62,
        thickness: 14,
        ticksuffix: "×",
        tickfont: { size: 10, color: theme.text },
      };
    } else {
      cmin = zMin;
      cmax = zMax;
      if (state.zMetric === "failure_ratio") {
        colorscale = buildFailureRatioColorscale(Math.min(0.65, zMin), Math.max(1.5, zMax));
      } else if (state.zMetric === "capital_shortfall_pct_bel") {
        cmin = Math.min(-1.0, zMin);
        cmax = Math.max(2.0, zMax);
        colorscale = buildShortfallColorscale(cmin, cmax);
      } else if (state.zMetric === "solvency_ratio_sf" || state.zMetric === "solvency_ratio_econ") {
        colorscale = buildSolvencyRatioColorscale(Math.min(0.4, zMin), Math.max(1.5, zMax));
      } else {
        colorscale = "Viridis";
      }
      colorbar = {
        title: { text: metricMeta.short, font: { size: 11, color: theme.text } },
        len: 0.62,
        thickness: 14,
        ticksuffix: state.zMetric === "capital_shortfall_pct_bel" ? "%" : "",
        tickfont: { size: 10, color: theme.text },
      };
    }

    const traces = [
      {
        type: "surface",
        name: metricMeta.short,
        x: da,
        y: wPct,
        z: zMat,
        surfacecolor: colorMat,
        colorscale,
        cmin,
        cmax,
        colorbar,
        text: hoverMat,
        hoverinfo: "text",
        opacity: 0.96,
        lighting: { ambient: 0.62, diffuse: 0.72, specular: 0.22, roughness: 0.55 },
        contours: {
          z: {
            show: state.overlays.contours,
            usecolormap: true,
            highlightcolor: theme.contourHighlight,
            project: { z: state.overlays.contours },
          },
        },
      },
    ];

    // Overlay 1: Adequacy Plane (Z = 1.0 for Ratios, Z = 0.0% for Capital Shortfall)
    if (state.overlays.plane && metricMeta.hasPlaneOne) {
      const pLvl = metricMeta.planeLevel !== null && metricMeta.planeLevel !== undefined ? metricMeta.planeLevel : 1.0;
      traces.push({
        type: "surface",
        name: pLvl === 0.0 ? "Z = 0% Adequacy Plane" : "Z = 1.0 Adequacy Plane",
        x: [da[0], da[nDa - 1]],
        y: [wPct[0], wPct[nW - 1]],
        z: [
          [pLvl, pLvl],
          [pLvl, pLvl],
        ],
        surfacecolor: [
          [0, 0],
          [0, 0],
        ],
        colorscale: [
          [0, theme.planeColor],
          [1, theme.planeColor],
        ],
        showscale: false,
        opacity: 0.22,
        hoverinfo: "skip",
        showlegend: false,
      });
    }

    // Overlay 2: DV01 Immunization Line (DV01 Gap = 0)
    if (state.overlays.immunization) {
      const imm = computeImmunizationCurve(slice, iTmr, zMat);
      traces.push({
        type: "scatter3d",
        mode: "lines",
        name: "DV01 Immunization (Gap = 0)",
        x: imm.x,
        y: imm.y,
        z: imm.z.map((v) => v + zLift),
        line: { color: theme.immLine, width: 6 },
        hovertemplate: "<b>DV01 Immunization (Gap = 0)</b><br>D_A*: %{x:.2f} yr<br>w_corp: %{y}%<extra></extra>",
      });
    }

    // Overlay 3: Min SCR_market Ridge (Paradox Curve)
    if (state.overlays.paradox) {
      const par = computeMinScrCurve(slice, iTmr, zMat);
      traces.push({
        type: "scatter3d",
        mode: "lines",
        name: "Min SCR_market (Paradox Ridge)",
        x: par.x,
        y: par.y,
        z: par.z.map((v) => v + zLift * 1.15),
        line: { color: theme.paradoxLine, width: 6 },
        hovertemplate: "<b>Min SCR_market Ridge</b><br>D_A_min: %{x:.2f} yr<br>w_corp: %{y}%<extra></extra>",
      });
    }

    // Selected Point Pin Marker
    const zSel = zMat[state.selectedW][state.selectedDa];
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: "Selected Point",
      x: [da[state.selectedDa]],
      y: [wPct[state.selectedW]],
      z: [zSel + zLift * 2.1],
      marker: {
        size: 7,
        symbol: "diamond",
        color: "#ffffff",
        line: { color: "#f43f5e", width: 2.5 },
      },
      hovertemplate: `<b>Locked Inspector Point</b><br>D_A: ${da[state.selectedDa].toFixed(2)} yr<br>w_corp: ${wPct[state.selectedW]}%<extra></extra>`,
    });

    const zRange =
      state.zMetric === "capital_shortfall_pct_bel"
        ? [Math.min(-1.5, zMin * 1.1), Math.max(2.0, zMax * 1.08)]
        : metricMeta.isRatio && state.zCap > 0
        ? [Math.min(0.5, zMin), state.zCap * 1.04]
        : [Math.min(0, zMin), zMax * 1.06];

    const el = document.getElementById("plot-surface3d");
    const isInitialDraw = !el.data;

    const sceneConfig = {
      uirevision: "surface3d-cam-lock",
      bgcolor: theme.sceneBg,
      aspectmode: "manual",
      aspectratio: { x: 1.25, y: 1.05, z: 0.72 },
      xaxis: {
        title: { text: "Asset Mod. Duration D_A (yr)", font: { size: 11.5, color: theme.text } },
        gridcolor: theme.grid,
        zerolinecolor: theme.zeroLine,
        showbackground: false,
        tickfont: { size: 10, color: theme.muted },
      },
      yaxis: {
        title: { text: "Corporate Weight w_corp (%)", font: { size: 11.5, color: theme.text } },
        gridcolor: theme.grid,
        zerolinecolor: theme.zeroLine,
        showbackground: false,
        tickfont: { size: 10, color: theme.muted },
      },
      zaxis: {
        title: { text: metricMeta.label, font: { size: 11.5, color: theme.text } },
        range: zRange,
        gridcolor: theme.grid,
        zerolinecolor: theme.zeroLine,
        showbackground: false,
        tickfont: { size: 10, color: theme.muted },
      },
    };
    if (isInitialDraw) {
      sceneConfig.camera = CAMERA_PRESETS.iso;
    }

    const layout = {
      uirevision: "surface3d-cam-lock",
      paper_bgcolor: theme.paper,
      plot_bgcolor: theme.plot,
      margin: { l: 0, r: 10, t: 8, b: 0 },
      font: { color: theme.text, family: "-apple-system, BlinkMacSystemFont, Inter, sans-serif" },
      legend: {
        orientation: "h",
        x: 0.01,
        y: 0.99,
        bgcolor: "rgba(0,0,0,0)",
        font: { size: 11, color: theme.text },
      },
      scene: sceneConfig,
    };

    Plotly.react(el, traces, layout, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["toImage", "sendDataToCloud"],
    });

    if (!state.clickBound.surface3d) {
      el.on("plotly_click", (ev) => {
        if (!ev || !ev.points || !ev.points.length) return;
        const pt = ev.points[0];
        if (typeof pt.x !== "number" || typeof pt.y !== "number") return;
        const axes = getAxes();
        state.selectedDa = nearestIndex(axes.da, pt.x);
        state.selectedW = nearestIndex(axes.wPct, pt.y);
        renderPointInspector();
        renderSurface3D();
      });
      state.clickBound.surface3d = true;
    }
  }

  // ------------------------------------------------------------------------
  // Tab 2: 2D Contour Map & Immunization Paradox Cross-Section
  // ------------------------------------------------------------------------
  function renderTab2() {
    const slice = getActiveSlice();
    const { da, wPct, tmr, nDa, nW } = getAxes();
    const m = slice.metrics;
    const iTmr = state.tmrIdx;
    const theme = getThemeColors();
    const metricMeta = METRIC_META[state.zMetric];

    const zMat = [];
    const frMat = [];
    const hoverMat = [];
    let cMin = Infinity;
    let cMax = -Infinity;

    for (let iw = 0; iw < nW; iw++) {
      const zRow = [];
      const frRow = [];
      const hRow = [];
      for (let ida = 0; ida < nDa; ida++) {
        const idx = flatIdx(ida, iw, iTmr);
        const trueFr = trueFailureRatio(m, idx);
        frRow.push(Math.min(m.failure_ratio[idx], 10.0));

        let val;
        if (state.colorMode === "driver") {
          val = m.dominant_failure_driver[idx];
        } else if (state.colorMode === "failure_ratio") {
          const cap = state.zCap > 0 ? state.zCap : 5.0;
          val = Math.min(m.failure_ratio[idx], cap);
        } else {
          val = displayMetricValue(m, idx, state.zMetric, state.zCap);
        }
        zRow.push(val);
        if (val < cMin) cMin = val;
        if (val > cMax) cMax = val;

        const frStr = Number.isFinite(trueFr) ? `${trueFr.toFixed(2)}×` : "∞ (SCR = 0)";
        const drv = state.bundle.metadata.driver_legend[m.dominant_failure_driver[idx]];
        hRow.push(
          `<b>D_A = ${da[ida].toFixed(2)} yr · w_corp = ${wPct[iw]}%</b><br>` +
          `Failure Ratio: <b>${frStr}</b><br>` +
          `SCR_mkt: ${fmtNum(m.scr_market[idx], 0)} · VaR: ${fmtNum(m.economic_var_995[idx], 0)} KCZK<br>` +
          `Driver: ${drv}`
        );
      }
      zMat.push(zRow);
      frMat.push(frRow);
      hoverMat.push(hRow);
    }

    let baseTrace;
    if (state.colorMode === "driver") {
      baseTrace = {
        type: "heatmap",
        x: da,
        y: wPct,
        z: zMat,
        colorscale: DRIVER_COLORSCALE,
        zmin: -0.5,
        zmax: 3.5,
        text: hoverMat,
        hoverinfo: "text",
        colorbar: {
          tickvals: [0, 1, 2, 3],
          ticktext: ["Comp", "Twist", "Corr", "Comb"],
          thickness: 12,
          tickfont: { size: 10, color: theme.text },
        },
      };
    } else {
      const isFr = state.colorMode === "failure_ratio";
      const isSf = !isFr && state.zMetric === "capital_shortfall_pct_bel";
      const isSr =
        !isFr && (state.zMetric === "solvency_ratio_sf" || state.zMetric === "solvency_ratio_econ");
      const lo = isFr ? 0.65 : isSf ? Math.min(-1.0, cMin) : cMin;
      const hi = isFr ? (state.zCap > 0 ? state.zCap : 5.0) : isSf ? Math.max(2.0, cMax) : cMax;
      const cscale = isFr
        ? buildFailureRatioColorscale(lo, hi)
        : isSf
        ? buildShortfallColorscale(lo, hi)
        : isSr
        ? buildSolvencyRatioColorscale(Math.min(0.4, lo), Math.max(1.5, hi))
        : metricMeta.isRatio
        ? buildFailureRatioColorscale(Math.min(0.65, lo), Math.max(1.5, hi))
        : "Viridis";
      baseTrace = {
        type: "contour",
        x: da,
        y: wPct,
        z: zMat,
        colorscale: cscale,
        zmin: lo,
        zmax: hi,
        ncontours: 18,
        contours: { coloring: "heatmap", showlabels: false },
        line: { width: 0.6, color: "rgba(255,255,255,0.22)" },
        text: hoverMat,
        hoverinfo: "text",
        colorbar: {
          thickness: 12,
          ticksuffix: isFr ? "×" : "",
          tickfont: { size: 10, color: theme.text },
        },
      };
    }

    // Bold FR = 1.0 iso-contour
    const isoOneTrace = {
      type: "contour",
      name: "FR = 1.0 Boundary",
      x: da,
      y: wPct,
      z: frMat,
      contours: {
        coloring: "none",
        start: 1.0,
        end: 1.0,
        size: 1.0,
        showlabels: true,
        labelfont: { size: 10.5, color: theme.contourIso },
      },
      line: { color: theme.contourIso, width: 2.5 },
      showscale: false,
      hoverinfo: "skip",
    };

    const imm = computeImmunizationCurve(slice, iTmr, null);
    const par = computeMinScrCurve(slice, iTmr, null);

    const contourTraces = [baseTrace];
    if (state.overlays.plane) {
      contourTraces.push(isoOneTrace);
    }
    if (state.overlays.immunization) {
      contourTraces.push({
        type: "scatter",
        mode: "lines",
        name: "DV01 Gap = 0",
        x: imm.x,
        y: imm.y,
        line: { color: theme.immLine, width: 2.8, dash: "dash" },
        hoverinfo: "skip",
      });
    }
    if (state.overlays.paradox) {
      contourTraces.push({
        type: "scatter",
        mode: "lines",
        name: "Min SCR_market",
        x: par.x,
        y: par.y,
        line: { color: theme.paradoxLine, width: 2.8 },
        hoverinfo: "skip",
      });
    }
    contourTraces.push({
      type: "scatter",
      mode: "markers",
      name: "Selected Point",
      x: [da[state.selectedDa]],
      y: [wPct[state.selectedW]],
      marker: {
        size: 11,
        symbol: "cross-thin-open",
        color: theme.contourIso,
        line: { width: 2.5, color: theme.contourIso },
      },
      hoverinfo: "skip",
    });

    document.getElementById("contour-subtitle").textContent =
      `· TMR = ${(tmr[iTmr] * 100).toFixed(1)}% · ${SLICE_META[state.sliceId]?.short || state.sliceId}`;

    const contourLayout = {
      paper_bgcolor: theme.paper,
      plot_bgcolor: theme.plot,
      margin: { l: 52, r: 16, t: 10, b: 44 },
      font: { color: theme.text, size: 11 },
      legend: { orientation: "h", y: 1.09, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10.5 } },
      xaxis: {
        title: "Asset Mod. Duration D_A (yr)",
        gridcolor: theme.grid,
        tickfont: { color: theme.muted },
      },
      yaxis: {
        title: "Corporate Weight w_corp (%)",
        gridcolor: theme.grid,
        tickfont: { color: theme.muted },
      },
    };

    const elContour = document.getElementById("plot-contour2d");
    Plotly.react(elContour, contourTraces, contourLayout, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["toImage", "sendDataToCloud"],
    });

    if (!state.clickBound.contour2d) {
      elContour.on("plotly_click", (ev) => {
        if (!ev || !ev.points || !ev.points.length) return;
        const pt = ev.points[0];
        if (typeof pt.x !== "number" || typeof pt.y !== "number") return;
        const axes = getAxes();
        state.selectedDa = nearestIndex(axes.da, pt.x);
        state.selectedW = nearestIndex(axes.wPct, pt.y);
        renderPointInspector();
        renderTab2();
      });
      state.clickBound.contour2d = true;
    }

    // ---- Right Panel: 2D Paradox Cross-Section at selected w_corp & TMR ----
    const iw = state.selectedW;
    const scrIrArr = [];
    const scrSpArr = [];
    const scrMktArr = [];
    const varArr = [];
    let minScrVal = Infinity;
    let minScrIdx = 0;

    for (let ida = 0; ida < nDa; ida++) {
      const idx = flatIdx(ida, iw, iTmr);
      scrIrArr.push(m.scr_ir[idx]);
      scrSpArr.push(m.scr_spread[idx]);
      scrMktArr.push(m.scr_market[idx]);
      varArr.push(m.economic_var_995[idx]);
      if (m.scr_market[idx] < minScrVal) {
        minScrVal = m.scr_market[idx];
        minScrIdx = ida;
      }
    }

    const immDa = imm.x[iw];
    const immGridIdx = nearestIndex(da, immDa);
    const scrAtImm = scrMktArr[immGridIdx];
    const penaltyPct = minScrVal > 1e-3 ? ((scrAtImm - minScrVal) / minScrVal) * 100 : 0;

    document.getElementById("paradox-subtitle").textContent =
      `· w_corp = ${wPct[iw]}% · TMR = ${(tmr[iTmr] * 100).toFixed(1)}%`;
    const callout = document.getElementById("paradox-callout");
    if (wPct[iw] === 0) {
      callout.textContent = "0% Credit: No Paradox (SCR_spread = 0)";
    } else if (penaltyPct > 0.4) {
      callout.textContent = `Paradox: +${penaltyPct.toFixed(1)}% higher SCR at D_A* vs D_A=${da[minScrIdx].toFixed(1)}Y`;
    } else {
      callout.textContent = `Aligned: Min SCR ≈ D_A* (+${Math.max(0, penaltyPct).toFixed(1)}%)`;
    }

    const yMax = Math.max(...varArr, ...scrMktArr, 1000) * 1.12;

    const paradoxTraces = [
      {
        type: "scatter",
        mode: "lines",
        name: "SCR_ir",
        x: da,
        y: scrIrArr,
        line: { color: "#38bdf8", width: 1.8, dash: "dot" },
        hovertemplate: "D_A=%{x:.2f}Y<br>SCR_ir: %{y:,.1f} KCZK<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines",
        name: "SCR_spread",
        x: da,
        y: scrSpArr,
        line: { color: "#a78bfa", width: 1.8, dash: "dash" },
        hovertemplate: "D_A=%{x:.2f}Y<br>SCR_spread: %{y:,.1f} KCZK<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines+markers",
        name: "SCR_market (SF)",
        x: da,
        y: scrMktArr,
        line: { color: theme.paradoxLine, width: 3 },
        marker: { size: 4 },
        hovertemplate: "D_A=%{x:.2f}Y<br>SCR_market: %{y:,.1f} KCZK<extra></extra>",
      },
      {
        type: "scatter",
        mode: "lines+markers",
        name: "Economic VaR 99.5%",
        x: da,
        y: varArr,
        line: { color: "#f43f5e", width: 3 },
        marker: { size: 4 },
        hovertemplate: "D_A=%{x:.2f}Y<br>Econ VaR 99.5%: %{y:,.1f} KCZK<extra></extra>",
      },
      {
        type: "scatter",
        mode: "markers",
        name: "Locked D_A",
        x: [da[state.selectedDa], da[state.selectedDa]],
        y: [scrMktArr[state.selectedDa], varArr[state.selectedDa]],
        marker: { size: 9, symbol: "diamond", color: theme.contourIso, line: { color: "#f43f5e", width: 2 } },
        showlegend: false,
        hoverinfo: "skip",
      },
    ];

    const paradoxLayout = {
      paper_bgcolor: theme.paper,
      plot_bgcolor: theme.plot,
      margin: { l: 58, r: 16, t: 16, b: 44 },
      font: { color: theme.text, size: 11 },
      legend: { orientation: "h", y: 1.09, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10.5 } },
      xaxis: {
        title: "Asset Mod. Duration D_A (yr)",
        gridcolor: theme.grid,
        tickfont: { color: theme.muted },
      },
      yaxis: {
        title: "Capital Requirement / Loss (KCZK)",
        range: [0, yMax],
        gridcolor: theme.grid,
        zerolinecolor: theme.zeroLine,
        tickfont: { color: theme.muted },
      },
      shapes: [
        {
          type: "line",
          x0: immDa,
          x1: immDa,
          y0: 0,
          y1: yMax,
          line: { color: theme.immLine, width: 2, dash: "dash" },
        },
        {
          type: "line",
          x0: da[minScrIdx],
          x1: da[minScrIdx],
          y0: 0,
          y1: yMax,
          line: { color: theme.paradoxLine, width: 2, dash: "dot" },
        },
      ],
      annotations: [
        {
          x: immDa,
          y: yMax * 0.96,
          text: `DV01=0 (${immDa.toFixed(1)}Y)`,
          showarrow: false,
          xanchor: immDa > 18 ? "right" : "left",
          font: { size: 10, color: theme.immLine },
        },
        {
          x: da[minScrIdx],
          y: yMax * 0.87,
          text: `Min SCR (${da[minScrIdx].toFixed(1)}Y)`,
          showarrow: false,
          xanchor: da[minScrIdx] > 18 ? "right" : "left",
          font: { size: 10, color: theme.paradoxLine },
        },
      ],
    };

    Plotly.react("plot-paradox2d", paradoxTraces, paradoxLayout, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["toImage", "sendDataToCloud"],
    });
  }

  // ------------------------------------------------------------------------
  // Tab 3: Historical Crises, ECB PCA & SII 2027 Reform
  // ------------------------------------------------------------------------
  function renderTab3() {
    const flagship = getFlagshipSlice();
    const reviewSlice = state.bundle.slices.bbb_sii_review_2027;
    const replays = getActiveSlice().crisis_replays || flagship.crisis_replays;
    const theme = getThemeColors();

    // 1. SII 2015 vs SII 2027 Reform Cards
    const lrLegacy = replays.short_duration_legacy_6Y_50pct.Low_Rate_Trap_2020;
    const cardsEl = document.getElementById("sii-reform-cards");
    cardsEl.innerHTML = `
      <div class="reform-card">
        <span class="reform-card-tag">Low-Rate Trap (0.5%) · SCR_ir</span>
        <span class="reform-card-val pos">${fmtNum(lrLegacy.scr_ir_low_current, 0)} → ${fmtNum(lrLegacy.scr_ir_low_review, 0)}</span>
        <span class="reform-card-sub">2027 shifted IR (+125 bps) cures 2015 collapse (restores 98.5% of ${fmtNum(lrLegacy.scr_ir_base, 0)} KCZK)</span>
      </div>
      <div class="reform-card">
        <span class="reform-card-tag">Low-Rate Trap · Risk Margin Relief</span>
        <span class="reform-card-val pos">−${fmtNum(lrLegacy.rm_review_relief_kczk, 0)} KCZK</span>
        <span class="reform-card-sub">RM drops ${fmtNum(lrLegacy.rm_low_current, 0)} → ${fmtNum(lrLegacy.rm_low_review, 0)} (4.75% CoC + λ=0.975 taper)</span>
      </div>
      <div class="reform-card">
        <span class="reform-card-tag">Baseline Surface · Paradox &amp; Med FR</span>
        <span class="reform-card-val warn">+${flagship.summary.immunization_paradox_penalty_pct.toFixed(2)}% → +${reviewSlice.summary.immunization_paradox_penalty_pct.toFixed(2)}%</span>
        <span class="reform-card-sub">Median FR improves ${flagship.summary.median_failure_ratio.toFixed(2)}× → ${reviewSlice.summary.median_failure_ratio.toFixed(2)}× under 2027 Review</span>
      </div>
      <div class="reform-card">
        <span class="reform-card-tag">Unresolved Structural Blind Spot</span>
        <span class="reform-card-val neg">${flagship.summary.failure_zone_share_pct.toFixed(1)}% → ${reviewSlice.summary.failure_zone_share_pct.toFixed(1)}%</span>
        <span class="reform-card-sub">Failure share stays &gt;96% (Imm FR ${reviewSlice.summary.immunized_failure_ratio_4pct_50corp.toFixed(2)}×): Art. 164 &amp; parallel IR unchanged</span>
      </div>
    `;

    // 2. Crisis Portfolio Pills
    const pillBox = document.getElementById("crisis-portfolio-pills");
    pillBox.innerHTML = "";
    for (const p of CRISIS_PORTFOLIOS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill-btn${p.key === state.crisisFilter ? " active" : ""}`;
      btn.textContent = p.label;
      btn.addEventListener("click", () => {
        state.crisisFilter = p.key;
        renderTab3();
      });
      pillBox.appendChild(btn);
    }

    // 3. Crisis Replay Bar Chart
    const keysToShow =
      state.crisisFilter === "all"
        ? [
            "short_duration_legacy_6Y_50pct",
            "immunized_bullet_50pct",
            "immunized_barbell_50pct",
            "immunized_govt_only_0pct",
          ]
        : [state.crisisFilter];

    const labelsMap = {
      short_duration_legacy_6Y_50pct: "Legacy Short 6Y<br>(50% BBB)",
      immunized_bullet_50pct: "Immunized Bullet<br>(15.3Y, 50% BBB)",
      immunized_barbell_50pct: "Immunized Barbell<br>(15.3Y, 50% BBB)",
      immunized_govt_only_0pct: "Immunized Govt<br>(15.3Y, 0% Corp)",
    };

    const xLabels = keysToShow.map((k) => labelsMap[k]);
    const seriesDefs = [
      {
        name: "SCR_market (SF Baseline)",
        color: "#64748b",
        getVal: (r) => r.portfolio.scr_market_base,
        getExtra: (r) => `SR Base: ${r.portfolio.solvency_ratio_base ? (r.portfolio.solvency_ratio_base * 100).toFixed(1) + "%" : "∞"}`,
      },
      {
        name: "GFC 2008 (FTQ: −150/−80 bps, +450 bps)",
        color: "#f43f5e",
        getVal: (r) => r.GFC_2008_FlightToQuality.loss_kczk,
        getExtra: (r) =>
          r.GFC_2008_FlightToQuality.loss_to_scr_ratio !== null
            ? `${r.GFC_2008_FlightToQuality.loss_to_scr_ratio.toFixed(2)}× SCR_mkt`
            : "SCR_mkt = 0",
      },
      {
        name: "Inflation 2022 (+300/+200 bps, +200 bps)",
        color: "#f59e0b",
        getVal: (r) => r.Inflation_2022_Stagflation.loss_kczk,
        getExtra: (r) =>
          r.Inflation_2022_Stagflation.loss_to_scr_ratio !== null
            ? `${r.Inflation_2022_Stagflation.loss_to_scr_ratio.toFixed(2)}× SCR_mkt`
            : "SCR_mkt = 0",
      },
      {
        name: "PCA 3σ Non-Parallel Twist",
        color: "#0ea5e9",
        getVal: (r) => r.PCA_Bear_Steepener_Twist.loss_kczk,
        getExtra: (r) => r.PCA_Bear_Steepener_Twist.worst_direction,
      },
      {
        name: "Low-Rate Trap 2020 (0.50% Rates)",
        color: "#a78bfa",
        getVal: (r) => r.Low_Rate_Trap_2020.loss_kczk,
        getExtra: (r) =>
          `SCR_ir: ${fmtNum(r.Low_Rate_Trap_2020.scr_ir_low_current, 0)} (2015) vs ${fmtNum(r.Low_Rate_Trap_2020.scr_ir_low_review, 0)} (2027)`,
      },
    ];

    const crisisTraces = seriesDefs.map((s) => {
      const ys = keysToShow.map((k) => s.getVal(replays[k]));
      const extras = keysToShow.map((k) => s.getExtra(replays[k]));
      return {
        type: "bar",
        name: s.name,
        x: xLabels,
        y: ys,
        customdata: extras,
        marker: { color: s.color },
        text: ys.map((v) => (v >= 500 ? `${(v / 1000).toFixed(1)}k` : v > 0 ? `${v.toFixed(0)}` : "0")),
        textposition: "outside",
        textfont: { size: 10, color: theme.text },
        hovertemplate: "<b>%{x}</b><br>%{fullData.name}<br>Value: <b>%{y:,.1f} KCZK</b><br>%{customdata}<extra></extra>",
      };
    });

    Plotly.react(
      "plot-crises",
      crisisTraces,
      {
        barmode: "group",
        paper_bgcolor: theme.paper,
        plot_bgcolor: theme.plot,
        margin: { l: 60, r: 16, t: 18, b: 56 },
        font: { color: theme.text, size: 11 },
        legend: { orientation: "h", y: 1.13, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10.5 } },
        xaxis: { gridcolor: theme.grid, tickfont: { color: theme.text } },
        yaxis: {
          title: "Own Funds Loss / Statutory SCR (KCZK)",
          gridcolor: theme.grid,
          zerolinecolor: theme.zeroLine,
          tickfont: { color: theme.muted },
        },
      },
      { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "sendDataToCloud"] }
    );

    // 4. ECB PCA Loadings & Explained Variance Charts
    const pca = state.bundle.metadata.pca;
    document.getElementById("pca-meta-label").textContent =
      `${pca.date_start} to ${pca.date_end} · N=${pca.n_months} monthly obs.`;
    const cumEl = document.getElementById("pca-cum-label");
    if (cumEl) {
      cumEl.textContent = `PC1 + PC2 + PC3 = ${(pca.explained_variance_cum3 * 100).toFixed(2)}%`;
    }

    const pcNames = [
      `PC1 Level (${(pca.explained_variance_ratio[0] * 100).toFixed(1)}%)`,
      `PC2 Slope / Twist (${(pca.explained_variance_ratio[1] * 100).toFixed(1)}%)`,
      `PC3 Curvature / Butterfly (${(pca.explained_variance_ratio[2] * 100).toFixed(1)}%)`,
    ];
    const pcColors = ["#38bdf8", "#f59e0b", "#f43f5e"];

    const loadingTraces = [0, 1, 2].map((pcIdx) => ({
      type: "scatter",
      mode: "lines+markers",
      name: pcNames[pcIdx],
      x: pca.tenors,
      y: pca.loadings.map((row) => row[pcIdx]),
      line: { color: pcColors[pcIdx], width: 2.8 },
      marker: { size: 6 },
      hovertemplate: `${pcNames[pcIdx]}<br>Tenor: %{x}Y<br>Loading: %{y:.4f}<extra></extra>`,
    }));

    Plotly.react(
      "plot-pca-loadings",
      loadingTraces,
      {
        paper_bgcolor: theme.paper,
        plot_bgcolor: theme.plot,
        margin: { l: 50, r: 16, t: 10, b: 42 },
        font: { color: theme.text, size: 11 },
        legend: { orientation: "h", y: 1.14, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
        xaxis: {
          title: "Maturity Tenor (Years)",
          gridcolor: theme.grid,
          tickvals: pca.tenors,
          tickfont: { color: theme.muted },
        },
        yaxis: {
          title: "Eigenvector Loading",
          gridcolor: theme.grid,
          zerolinecolor: theme.zeroLine,
          tickfont: { color: theme.muted },
        },
      },
      { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "sendDataToCloud"] }
    );

    const evPct = pca.explained_variance_ratio.map((v) => v * 100);
    const residual = Math.max(0, (1 - pca.explained_variance_cum3) * 100);
    const cumPct = [
      evPct[0],
      evPct[0] + evPct[1],
      evPct[0] + evPct[1] + evPct[2],
      100.0,
    ];

    Plotly.react(
      "plot-pca-variance",
      [
        {
          type: "bar",
          name: "Individual %",
          x: ["PC1 Level", "PC2 Slope", "PC3 Curvature", "Residual"],
          y: [...evPct, residual],
          marker: { color: ["#38bdf8", "#f59e0b", "#f43f5e", "#64748b"] },
          text: [...evPct, residual].map((v) => `${v.toFixed(2)}%`),
          textposition: "outside",
          textfont: { size: 10.5, color: theme.text },
          hovertemplate: "%{x}: <b>%{y:.2f}%</b><extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines+markers",
          name: "Cumulative %",
          x: ["PC1 Level", "PC2 Slope", "PC3 Curvature", "Residual"],
          y: cumPct,
          line: { color: "#10b981", width: 2.5 },
          marker: { size: 6 },
          hovertemplate: "Cumulative (%{x}): <b>%{y:.2f}%</b><extra></extra>",
        },
      ],
      {
        paper_bgcolor: theme.paper,
        plot_bgcolor: theme.plot,
        margin: { l: 48, r: 16, t: 16, b: 42 },
        font: { color: theme.text, size: 11 },
        legend: { orientation: "h", y: 1.14, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10.5 } },
        xaxis: { gridcolor: theme.grid, tickfont: { color: theme.text } },
        yaxis: {
          title: "Variance Explained (%)",
          range: [0, 112],
          gridcolor: theme.grid,
          tickfont: { color: theme.muted },
        },
      },
      { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "sendDataToCloud"] }
    );
  }

  // ------------------------------------------------------------------------
  // Tab 4: Micro-Portfolio Validation & 6-Slice Summary
  // ------------------------------------------------------------------------
  function renderTab4() {
    const val = state.validation;
    const theme = getThemeColors();

    // Methodology Banner
    document.getElementById("val-method-banner").innerHTML =
      `<strong>Composite Abstraction Validation (${val.metadata.n_trials_per_anchor} randomized micro-portfolios × 3 anchors):</strong> ` +
      `${val.metadata.micro_portfolio_spec} matched via exponential tilting to exact MV, w<sub>corp</sub>, ModD<sub>A</sub>, and ModD<sub>L</sub> ` +
      `(max anchor error = 0.0000). ${val.metadata.methodological_note}`;

    const anchorOrder = ["Legacy_Short", "Immunized", "Over_Immunized"];
    const anchorLabels = [
      `Legacy Short<br>(${val.anchors.Legacy_Short.target_mod_dur_a.toFixed(1)}Y)`,
      `Immunized<br>(${val.anchors.Immunized.target_mod_dur_a.toFixed(2)}Y)`,
      `Over-Immunized<br>(${val.anchors.Over_Immunized.target_mod_dur_a.toFixed(1)}Y)`,
    ];

    function buildValPlot(elId, metricKey, barbellKey, yTitle, isFr = false) {
      const med = anchorOrder.map((k) => val.anchors[k][metricKey].micro_median);
      const errPlus = anchorOrder.map(
        (k) => val.anchors[k][metricKey].micro_p95 - val.anchors[k][metricKey].micro_median
      );
      const errMinus = anchorOrder.map(
        (k) => val.anchors[k][metricKey].micro_median - val.anchors[k][metricKey].micro_p05
      );
      const compBullet = anchorOrder.map((k) => val.anchors[k][metricKey].composite);
      const compBarbell = anchorOrder.map((k) => val.anchors[k].barbell_comparison[barbellKey]);

      const traces = [
        {
          type: "scatter",
          mode: "markers",
          name: "200 Micro Median [P05–P95]",
          x: anchorLabels,
          y: med,
          error_y: {
            type: "data",
            symmetric: false,
            array: errPlus,
            arrayminus: errMinus,
            color: theme.muted,
            thickness: 2.2,
            width: 7,
          },
          marker: { color: "#10b981", size: 10, symbol: "circle" },
          hovertemplate: isFr
            ? "<b>%{x}</b><br>Micro Median: %{y:.3f}×<extra></extra>"
            : "<b>%{x}</b><br>Micro Median: %{y:,.1f} KCZK<extra></extra>",
        },
        {
          type: "scatter",
          mode: "markers",
          name: "Composite (Bullet)",
          x: anchorLabels,
          y: compBullet,
          marker: { color: theme.immLine, size: 11, symbol: "diamond", line: { width: 1.5, color: theme.markerBorder } },
          hovertemplate: isFr
            ? "<b>%{x}</b><br>Bullet Composite: %{y:.3f}×<extra></extra>"
            : "<b>%{x}</b><br>Bullet Composite: %{y:,.1f} KCZK<extra></extra>",
        },
        {
          type: "scatter",
          mode: "markers",
          name: "Composite (Barbell)",
          x: anchorLabels,
          y: compBarbell,
          marker: { color: theme.paradoxLine, size: 10, symbol: "square", line: { width: 1.5, color: theme.markerBorder } },
          hovertemplate: isFr
            ? "<b>%{x}</b><br>Barbell Composite: %{y:.3f}×<extra></extra>"
            : "<b>%{x}</b><br>Barbell Composite: %{y:,.1f} KCZK<extra></extra>",
        },
      ];

      const shapes = isFr
        ? [
            {
              type: "line",
              xref: "paper",
              x0: 0,
              x1: 1,
              y0: 1.0,
              y1: 1.0,
              line: { color: "#f43f5e", width: 1.6, dash: "dash" },
            },
          ]
        : [];

      Plotly.react(
        elId,
        traces,
        {
          paper_bgcolor: theme.paper,
          plot_bgcolor: theme.plot,
          margin: { l: 54, r: 12, t: 10, b: 48 },
          font: { color: theme.text, size: 10.5 },
          legend: { orientation: "h", y: 1.15, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 9.5 } },
          xaxis: { gridcolor: theme.grid, tickfont: { color: theme.text } },
          yaxis: { title: yTitle, gridcolor: theme.grid, tickfont: { color: theme.muted } },
          shapes,
        },
        { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "sendDataToCloud"] }
      );
    }

    buildValPlot("plot-val-scr", "scr_market", "barbell_scr_market", "KCZK", false);
    buildValPlot("plot-val-var", "economic_var_995", "barbell_economic_var_995", "KCZK", false);
    buildValPlot("plot-val-fr", "failure_ratio", "barbell_failure_ratio", "Failure Ratio (×)", true);

    // MAPE Summary Strip
    const mapeEl = document.getElementById("val-mape-strip");
    mapeEl.innerHTML = anchorOrder
      .map((k) => {
        const a = val.anchors[k];
        const title = k.replace("_", " ");
        const frCls = a.failure_ratio.mape_pct < 8 ? "good" : "warn";
        const scrCls = a.scr_market.mape_pct < 8 ? "good" : "warn";
        const varCls = a.economic_var_995.mape_pct < 8 ? "good" : "warn";
        return `
          <div class="mape-card">
            <div class="mape-card-head">
              <span class="mape-card-title">${title} (D<sub>A</sub> = ${a.target_mod_dur_a.toFixed(2)}Y)</span>
              <span class="micro-meta">Micro FR: ${a.failure_ratio.micro_median.toFixed(2)}× [${a.failure_ratio.micro_p05.toFixed(2)}–${a.failure_ratio.micro_p95.toFixed(2)}]</span>
            </div>
            <div class="mape-badges">
              <span class="mape-badge ${scrCls}">SCR MAPE: ${a.scr_market.mape_pct.toFixed(1)}%</span>
              <span class="mape-badge ${varCls}">VaR MAPE: ${a.economic_var_995.mape_pct.toFixed(1)}%</span>
              <span class="mape-badge ${frCls}">FR MAPE: ${a.failure_ratio.mape_pct.toFixed(1)}%</span>
            </div>
          </div>
        `;
      })
      .join("");

    // 20-Year ECB+FRED MLE Student-t Parameter Strip
    const flCal = getFlagshipSlice().calibration_diagnostics;
    const pca = state.bundle.metadata.pca;
    const mleStripEl = document.getElementById("mle-param-strip");
    if (mleStripEl) {
      mleStripEl.innerHTML = `
        <div class="reform-card">
          <span class="reform-card-tag">20Y Joint Central-Bank Sample</span>
          <span class="reform-card-val">${flCal.sample_period || "2005-01 to 2024-12"}</span>
          <span class="reform-card-sub">${flCal.n_months || 240} aligned ECB+FRED months (${flCal.n_1y_windows || 228} rolling 1Y windows)</span>
        </div>
        <div class="reform-card">
          <span class="reform-card-tag">4D MLE Student-t Tail (ν̂)</span>
          <span class="reform-card-val warn">ν̂ = ${flCal.mle_nu !== null && flCal.mle_nu !== undefined ? Number(flCal.mle_nu).toFixed(2) : "—"}</span>
          <span class="reform-card-sub">Heavy joint tails estimated via ECME (zero arbitrary crisis weights)</span>
        </div>
        <div class="reform-card">
          <span class="reform-card-tag">Empirical ρ̂(ΔPC1, ΔBAA10Y)</span>
          <span class="reform-card-val">${flCal.empirical_pc1_spread_corr !== undefined ? (flCal.empirical_pc1_spread_corr >= 0 ? "+" : "") + Number(flCal.empirical_pc1_spread_corr).toFixed(4) : "—"}</span>
          <span class="reform-card-sub">2008 FTQ (−) &amp; 2022 Stagflation (+) offset linearly, co-move in Student-t tails</span>
        </div>
        <div class="reform-card">
          <span class="reform-card-tag">20Y ECB PCA Variance</span>
          <span class="reform-card-val pos">${(pca.explained_variance_cum3 * 100).toFixed(2)}%</span>
          <span class="reform-card-sub">PC1 ${(pca.explained_variance_ratio[0] * 100).toFixed(1)}% · PC2 ${(pca.explained_variance_ratio[1] * 100).toFixed(1)}% · PC3 ${(pca.explained_variance_ratio[2] * 100).toFixed(1)}%</span>
        </div>
      `;
    }

    // Dependence-Model Sensitivity Table (MLE vs Block Bootstrap vs 3-Regime Stress)
    const sensBody = document.getElementById("model-sensitivity-tbody");
    if (sensBody) {
      const sensRows = state.bundle.metadata.model_sensitivity || [];
      sensBody.innerHTML = sensRows
        .map(
          (r, i) => `
          <tr class="${i === 0 ? "active-row" : ""}">
            <td><strong>${r.label}</strong></td>
            <td><span class="slice-badge">${r.category}</span></td>
            <td><span class="micro-meta">${r.rho_spec}</span></td>
            <td class="num">${r.fail_share_pct.toFixed(1)}%</td>
            <td class="num"><strong>${r.median_failure_ratio.toFixed(2)}×</strong></td>
            <td class="num">${r.immunized_failure_ratio.toFixed(2)}×</td>
            <td class="num">${r.max_failure_ratio.toFixed(2)}×</td>
            <td class="num">${r.median_shortfall_pct_bel >= 0 ? "+" : ""}${r.median_shortfall_pct_bel.toFixed(2)}%</td>
            <td class="num">${r.max_shortfall_pct_bel >= 0 ? "+" : ""}${r.max_shortfall_pct_bel.toFixed(1)}%</td>
          </tr>
        `
        )
        .join("");
    }

    // 6-Slice Summary Table
    const tbody = document.getElementById("slice-summary-tbody");
    const nPts = state.bundle.metadata.n_points_per_slice;
    const legend = state.bundle.metadata.driver_legend;
    tbody.innerHTML = "";

    for (const sid of state.bundle.metadata.slice_order) {
      const sl = state.bundle.slices[sid];
      const s = sl.summary;
      const dc = s.driver_counts;
      const p0 = ((dc[legend[0]] || 0) / nPts) * 100;
      const p1 = ((dc[legend[1]] || 0) / nPts) * 100;
      const p2 = ((dc[legend[2]] || 0) / nPts) * 100;
      const p3 = ((dc[legend[3]] || 0) / nPts) * 100;
      const maxFrWc = s.max_failure_point ? s.max_failure_point.failure_ratio : s.max_failure_point_corp_positive.failure_ratio;
      const maxSf = s.max_capital_shortfall_pct_bel !== undefined ? s.max_capital_shortfall_pct_bel : 0.0;

      const tr = document.createElement("tr");
      if (sid === state.sliceId) tr.classList.add("active-row");
      tr.innerHTML = `
        <td>
          <strong>${SLICE_META[sid]?.short || sid}</strong><br />
          <span class="micro-hint">${sl.title}</span>
        </td>
        <td class="num">${s.failure_zone_share_pct.toFixed(1)}%</td>
        <td class="num"><strong>${s.median_failure_ratio.toFixed(2)}×</strong></td>
        <td class="num">${maxFrWc.toFixed(2)}×</td>
        <td class="num">${s.immunized_failure_ratio_4pct_50corp.toFixed(2)}×</td>
        <td class="num">${maxSf >= 0 ? "+" : ""}${maxSf.toFixed(1)}%</td>
        <td class="num">+${s.immunization_paradox_penalty_pct.toFixed(2)}%</td>
        <td>
          <div class="driver-bar-mini" title="Comp ${p0.toFixed(1)}% / Twist ${p1.toFixed(1)}% / Corr ${p2.toFixed(1)}% / Comb ${p3.toFixed(1)}%">
            <span style="width:${p0}%;background:${DRIVER_COLORS[0]}"></span>
            <span style="width:${p1}%;background:${DRIVER_COLORS[1]}"></span>
            <span style="width:${p2}%;background:${DRIVER_COLORS[2]}"></span>
            <span style="width:${p3}%;background:${DRIVER_COLORS[3]}"></span>
          </div>
          <div class="driver-pcts">${p0.toFixed(1)}% / ${p1.toFixed(1)}% / ${p2.toFixed(1)}% / ${p3.toFixed(1)}%</div>
        </td>
      `;
      tr.addEventListener("click", () => selectSlice(sid));
      tbody.appendChild(tr);
    }
  }

  // ------------------------------------------------------------------------
  // Orchestration & Actions
  // ------------------------------------------------------------------------
  function renderActiveTab() {
    updateHeaderAndControls();
    if (state.activeTab === "surface3d") {
      renderSurface3D();
      renderPointInspector();
    } else if (state.activeTab === "contour") {
      renderTab2();
      renderPointInspector();
    } else if (state.activeTab === "crises") {
      renderTab3();
    } else if (state.activeTab === "validation") {
      renderTab4();
    }
  }

  function selectSlice(sid) {
    if (!state.bundle.slices[sid]) return;
    state.sliceId = sid;
    renderActiveTab();
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    requestAnimationFrame(() => renderActiveTab());
  }

  function toggleTheme() {
    state.theme = state.theme === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", state.theme);
    const btn = document.getElementById("btn-theme");
    btn.setAttribute("aria-pressed", state.theme === "light" ? "true" : "false");
    document.getElementById("theme-icon").textContent = state.theme === "light" ? "🌙" : "☀️";
    document.getElementById("theme-label").textContent = state.theme === "light" ? "Dark Mode" : "Print / Light";
    renderActiveTab();
  }

  function setTmrPlaying(playing) {
    state.tmrPlaying = playing;
    const btn = document.getElementById("btn-tmr-play");
    btn.setAttribute("aria-pressed", playing ? "true" : "false");
    btn.textContent = playing ? "⏸ Pause TMR" : "▶ Play TMR";

    if (state.tmrTimer) {
      clearInterval(state.tmrTimer);
      state.tmrTimer = null;
    }
    if (playing) {
      const { nTmr } = getAxes();
      state.tmrTimer = setInterval(() => {
        state.tmrIdx = (state.tmrIdx + 1) % nTmr;
        document.getElementById("tmr-slider").value = String(state.tmrIdx);
        renderActiveTab();
      }, 750);
    }
  }

  function exportActivePlotPng() {
    const plotMap = {
      surface3d: "plot-surface3d",
      contour: "plot-contour2d",
      crises: "plot-crises",
      validation: "plot-val-fr",
    };
    const el = document.getElementById(plotMap[state.activeTab]);
    if (!el || typeof Plotly === "undefined") return;
    const tmrStr = Math.round(getAxes().tmr[state.tmrIdx] * 1000);
    Plotly.downloadImage(el, {
      format: "png",
      width: 1600,
      height: 1000,
      scale: 2,
      filename: `sii_${state.sliceId}_${state.activeTab}_tmr${tmrStr}`,
    });
  }

  function bindEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Theme toggle & PNG export
    document.getElementById("btn-theme").addEventListener("click", toggleTheme);
    document.getElementById("btn-export-png").addEventListener("click", exportActivePlotPng);

    // TMR slider & play/pause
    document.getElementById("tmr-slider").addEventListener("input", (e) => {
      if (state.tmrPlaying) setTmrPlaying(false);
      state.tmrIdx = Number(e.target.value);
      renderActiveTab();
    });
    document.getElementById("btn-tmr-play").addEventListener("click", () => {
      setTmrPlaying(!state.tmrPlaying);
    });

    // Z-metric select
    document.getElementById("z-metric-select").addEventListener("change", (e) => {
      state.zMetric = e.target.value;
      renderActiveTab();
    });

    // Z-cap segmented buttons
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.zCap = Number(btn.dataset.zcap);
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderActiveTab();
      });
    });

    // Color mode radios
    document.querySelectorAll('input[name="color-mode"]').forEach((rad) => {
      rad.addEventListener("change", (e) => {
        state.colorMode = e.target.value;
        renderActiveTab();
      });
    });

    // Overlay checkboxes
    document.getElementById("ov-plane").addEventListener("change", (e) => {
      state.overlays.plane = e.target.checked;
      renderActiveTab();
    });
    document.getElementById("ov-immunization").addEventListener("change", (e) => {
      state.overlays.immunization = e.target.checked;
      renderActiveTab();
    });
    document.getElementById("ov-paradox").addEventListener("change", (e) => {
      state.overlays.paradox = e.target.checked;
      renderActiveTab();
    });
    document.getElementById("ov-contours").addEventListener("change", (e) => {
      state.overlays.contours = e.target.checked;
      renderActiveTab();
    });

    // Camera presets
    document.querySelectorAll("[data-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = CAMERA_PRESETS[btn.dataset.cam];
        if (!preset || state.activeTab !== "surface3d") return;
        Plotly.relayout("plot-surface3d", { "scene.camera": preset });
      });
    });

    // Snap Inspector to Immunization
    document.getElementById("btn-snap-imm").addEventListener("click", () => {
      snapToImmunization(10);
      renderActiveTab();
    });

    // Responsive ResizeObserver
    let resizeTimer = null;
    const resizeVisiblePlots = () => {
      const ids =
        state.activeTab === "surface3d"
          ? ["plot-surface3d", "plot-inspector-attrib"]
          : state.activeTab === "contour"
          ? ["plot-contour2d", "plot-paradox2d", "plot-inspector-attrib"]
          : state.activeTab === "crises"
          ? ["plot-crises", "plot-pca-loadings", "plot-pca-variance"]
          : ["plot-val-scr", "plot-val-var", "plot-val-fr"];
      ids.forEach((id) => {
        const el = document.getElementById(id);
        if (el && el.data) Plotly.Plots.resize(el);
      });
    };

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(resizeVisiblePlots, 90);
      });
      ro.observe(document.querySelector(".main-stage"));
    } else {
      window.addEventListener("resize", () => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(resizeVisiblePlots, 120);
      });
    }
  }

  // ------------------------------------------------------------------------
  // Boot
  // ------------------------------------------------------------------------
  async function init() {
    const banner = document.getElementById("status-banner");
    try {
      const [bundleRes, valRes] = await Promise.all([
        fetch("/outputs/surface_3d_bundle.json", { cache: "no-store" }),
        fetch("/outputs/composite_validation.json", { cache: "no-store" }),
      ]);

      if (!bundleRes.ok) throw new Error(`HTTP ${bundleRes.status} loading surface_3d_bundle.json`);
      if (!valRes.ok) throw new Error(`HTTP ${valRes.status} loading composite_validation.json`);

      state.bundle = await bundleRes.json();
      state.validation = await valRes.json();
      state.sliceId = state.bundle.metadata.default_slice || "bbb_structural_bullet";

      // Lock default TMR to 4.0% (0.04)
      const { tmr } = getAxes();
      state.tmrIdx = nearestIndex(tmr, 0.04);
      document.getElementById("tmr-slider").max = String(tmr.length - 1);
      document.getElementById("tmr-slider").value = String(state.tmrIdx);

      // Lock default inspector point near DV01 immunization at w_corp = 50%
      snapToImmunization(10);

      renderSliceCards();
      bindEvents();
      renderActiveTab();
    } catch (err) {
      console.error(err);
      banner.classList.remove("hidden");
      banner.textContent =
        `Failed to load model outputs (${err.message}). Launch via: python model_v1/webapp/serve.py`;
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
