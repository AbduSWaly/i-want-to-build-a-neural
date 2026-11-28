/**
 * Interactive Formula Student Neural Engine Optimizer UI Controller.
 * Connects the 1D restrictor-first physics solver and the Neural Surrogate/Generator
 * optimizer to live telemetry cards, parametric CAD schematic, HiDPI charts, and controls.
 */

import {
  DESIGN_PARAMS,
  FUELS,
  GAMMA_AIR,
  GAS_R,
  evaluateEngine,
  getBaselineDesign,
  normalizeContext,
} from './physics/engineModel.js';
import {
  runNeuralEngineOptimizationAsync,
} from './nn/neuralOptimizer.js';

const state = {
  context: normalizeContext({
    restrictorMm: 20.0,
    fuelId: 'gasoline',
    cylinders: 4,
    weights: {
      powerband: 0.45,
      peakPower: 0.25,
      efficiency: 0.20,
      lightweight: 0.10,
    },
  }),
  baselineEval: null,
  optEval: null,
  currentDesign: null,
  currentEval: null,
  history: [],
  modelStats: null,
  isRunning: false,
};

const el = (id) => document.getElementById(id);

function formatNum(v, decimals = 1) {
  return Number.isFinite(v) ? v.toFixed(decimals) : '—';
}

function updateWeightsFromSliders() {
  const raw = {
    powerband: Number(el('wPowerband').value),
    peakPower: Number(el('wPeakPower').value),
    efficiency: Number(el('wEfficiency').value),
    lightweight: Number(el('wLightweight').value),
  };
  const sum = raw.powerband + raw.peakPower + raw.efficiency + raw.lightweight || 1;
  state.context.weights = {
    powerband: raw.powerband / sum,
    peakPower: raw.peakPower / sum,
    efficiency: raw.efficiency / sum,
    lightweight: raw.lightweight / sum,
  };
  el('wPowerbandVal').textContent = `${Math.round(state.context.weights.powerband * 100)}%`;
  el('wPeakPowerVal').textContent = `${Math.round(state.context.weights.peakPower * 100)}%`;
  el('wEfficiencyVal').textContent = `${Math.round(state.context.weights.efficiency * 100)}%`;
  el('wLightweightVal').textContent = `${Math.round(state.context.weights.lightweight * 100)}%`;
}

function updateRestrictorIdealHint() {
  const drMm = state.context.restrictorMm;
  const drM = drMm * 1e-3;
  const area = 0.25 * Math.PI * drM * drM;
  const psi = Math.sqrt(GAMMA_AIR / GAS_R) * Math.pow(2 / (GAMMA_AIR + 1), (GAMMA_AIR + 1) / (2 * (GAMMA_AIR - 1)));
  const mDotIdealGs = area * (state.context.ambientPressurePa / Math.sqrt(state.context.ambientTempK)) * psi * 1000;
  el('restrictorVal').textContent = `${drMm.toFixed(1)} mm`;
  el('idealChokeVal').textContent = `${mDotIdealGs.toFixed(1)} g/s`;
}

function renderKPIs() {
  const cur = state.currentEval;
  const base = state.baselineEval;
  if (!cur || !base) return;

  const cm = cur.metrics;
  const bm = base.metrics;
  const cg = cur.geometry;
  const cr = cur.restrictor;

  const pDelta = cm.peakPowerKw - bm.peakPowerKw;
  const pbDelta = cm.powerbandScoreKw - bm.powerbandScoreKw;

  el('kpiPower').textContent = `${formatNum(cm.peakPowerKw, 1)} kW (${formatNum(cm.peakPowerHp, 0)} HP)`;
  el('kpiPowerDelta').innerHTML = `@ ${cm.peakPowerRpm} RPM &middot; <span class="${pDelta >= 0 ? 'delta-pos' : 'delta-neg'}">${pDelta >= 0 ? '+' : ''}${formatNum(pDelta, 1)} kW vs base</span>`;

  el('kpiPowerband').textContent = `${formatNum(cm.powerbandScoreKw, 1)} kW`;
  el('kpiPowerbandDelta').innerHTML = `<span class="${pbDelta >= 0 ? 'delta-pos' : 'delta-neg'}">${pbDelta >= 0 ? '+' : ''}${formatNum(pbDelta, 1)} kW</span> vs baseline (${formatNum(bm.powerbandScoreKw, 1)})`;

  el('kpiTorque').textContent = `${formatNum(cm.peakTorqueNm, 1)} N·m`;
  el('kpiTorqueSub').textContent = `@ ${cm.peakTorqueRpm} RPM (mean ${formatNum(cm.meanTorqueNm, 1)} N·m)`;

  el('kpiChoke').textContent = `${formatNum(cr.mDotChoked * 1000, 1)} g/s`;
  el('kpiChokeSub').textContent = `Cd=${formatNum(cr.cdEffective, 3)} · Diffuser Cpr=${formatNum(cr.cpr, 2)}`;

  el('kpiBsfc').textContent = `${formatNum(cm.avgBsfcGPerKwh, 0)} g/kWh`;
  el('kpiFuelMass').textContent = `22km Endurance est: ${formatNum(cm.enduranceFuelKg, 2)} kg`;

  el('kpiMass').textContent = `${formatNum(cg.totalMassKg, 1)} kg`;
  el('kpiConstraints').textContent = `Knock=${formatNum(cm.maxKnockIndex, 2)} · Up=${formatNum(cm.maxPistonSpeedMs, 1)} m/s`;

  const badge = el('feasibilityBadge');
  if (cm.feasible) {
    badge.className = 'badge badge-ok';
    badge.textContent = 'FEASIBLE · ALL LIMITS OK';
  } else {
    badge.className = 'badge badge-warn';
    badge.textContent = `CONSTRAINT WARNING (Knock ${formatNum(cm.maxKnockIndex, 2)}, Up ${formatNum(cm.maxPistonSpeedMs, 1)})`;
  }
}

/**
 * Draw parametric SVG schematic: Restrictor -> Plenum -> Runner -> Cylinder -> Exhaust.
 */
function renderSchematic() {
  const ev = state.currentEval;
  if (!ev) return;
  const d = ev.design;
  const g = ev.geometry;
  const r = ev.restrictor;
  const drMm = state.context.restrictorMm;

  // Map physical sizes to schematic coordinates (viewBox 0 0 920 220)
  const midY = 108;
  const throatHalfH = Math.max(7, drMm * 0.65);
  const inletHalfH = throatHalfH * 2.1;
  const throatW = Math.max(8, d.throatLengthRatio * drMm * 0.9);
  const convW = Math.max(24, (inletHalfH - throatHalfH) / Math.tan((d.convergentAngleDeg * Math.PI) / 180) * 1.4);
  const diffHalfH = Math.min(36, Math.max(throatHalfH + 6, r.exitDiamMm * 0.55));
  const diffW = Math.min(185, Math.max(55, (diffHalfH - throatHalfH) / Math.tan((d.diffuserAngleDeg * Math.PI) / 180) * 0.65));

  const x0 = 28;
  const xConvEnd = x0 + convW;
  const xThroatEnd = xConvEnd + throatW;
  const xDiffEnd = xThroatEnd + diffW;

  const plenumW = Math.min(155, Math.max(68, 52 + d.plenumVolumeRatio * 18));
  const plenumHalfH = Math.min(64, Math.max(36, 28 + d.plenumVolumeRatio * 6));
  const xPlenumEnd = xDiffEnd + plenumW;

  const runW = Math.min(185, Math.max(65, d.runnerLengthMm * 0.38));
  const runHalfH = Math.max(8, d.runnerDiameterMm * 0.34);
  const xRunEnd = xPlenumEnd + runW;

  const cylW = Math.min(96, Math.max(56, g.boreMm * 0.95));
  const cylH = Math.min(108, Math.max(58, g.strokeMm * 1.25));
  const cylTop = midY - cylH * 0.42;
  const cylCenterX = xRunEnd + cylW * 0.5 + 14;

  const exhStartX = cylCenterX + cylW * 0.5;
  const exhW = Math.min(165, Math.max(60, d.exhaustLengthMm * 0.18));
  const exhHalfH = Math.max(7, d.exhaustDiameterMm * 0.32);

  const venturiPath = [
    `M ${x0} ${midY - inletHalfH}`,
    `L ${xConvEnd} ${midY - throatHalfH}`,
    `L ${xThroatEnd} ${midY - throatHalfH}`,
    `L ${xDiffEnd} ${midY - diffHalfH}`,
    `L ${xDiffEnd} ${midY + diffHalfH}`,
    `L ${xThroatEnd} ${midY + throatHalfH}`,
    `L ${xConvEnd} ${midY + throatHalfH}`,
    `L ${x0} ${midY + inletHalfH} Z`,
  ].join(' ');

  const svg = `
    <svg viewBox="0 0 940 225" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="airFlow" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.24"/>
          <stop offset="30%" stop-color="#22d3ee" stop-opacity="0.45"/>
          <stop offset="65%" stop-color="#38bdf8" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#f59e0b" stop-opacity="0.30"/>
        </linearGradient>
        <linearGradient id="exhaustGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#f97316" stop-opacity="0.45"/>
          <stop offset="100%" stop-color="#ef4444" stop-opacity="0.2"/>
        </linearGradient>
      </defs>

      <!-- Grid subtle baseline -->
      <line x1="15" y1="${midY}" x2="925" y2="${midY}" stroke="#1e293b" stroke-dasharray="4 4" stroke-width="1"/>

      <!-- Venturi Restrictor -->
      <path d="${venturiPath}" fill="url(#airFlow)" stroke="#38bdf8" stroke-width="2"/>
      <!-- Choke throat highlight -->
      <line x1="${(xConvEnd + xThroatEnd) / 2}" y1="${midY - throatHalfH - 6}" x2="${(xConvEnd + xThroatEnd) / 2}" y2="${midY + throatHalfH + 6}" stroke="#f59e0b" stroke-width="2" stroke-dasharray="3 2"/>

      <!-- Plenum -->
      <rect x="${xDiffEnd}" y="${midY - plenumHalfH}" width="${plenumW}" height="${plenumHalfH * 2}" rx="12" fill="rgba(56,189,248,0.12)" stroke="#60a5fa" stroke-width="2"/>

      <!-- Tuned Intake Runner -->
      <rect x="${xPlenumEnd}" y="${midY - runHalfH}" width="${runW}" height="${runHalfH * 2}" fill="rgba(167,139,250,0.18)" stroke="#a78bfa" stroke-width="2"/>

      <!-- Intake Valve -->
      <line x1="${xRunEnd + 4}" y1="${midY - runHalfH + 2}" x2="${xRunEnd + 16}" y2="${midY - 2}" stroke="#e2e8f0" stroke-width="2.5"/>
      <line x1="${xRunEnd + 16}" y1="${midY - 10}" x2="${xRunEnd + 16}" y2="${midY + 6}" stroke="#e2e8f0" stroke-width="2.5"/>

      <!-- Cylinder & Piston -->
      <rect x="${cylCenterX - cylW / 2}" y="${cylTop}" width="${cylW}" height="${cylH}" rx="4" fill="rgba(30,41,59,0.85)" stroke="#94a3b8" stroke-width="2"/>
      <!-- Combustion Chamber -->
      <rect x="${cylCenterX - cylW / 2 + 3}" y="${cylTop + 3}" width="${cylW - 6}" height="${Math.max(10, cylH * 0.16)}" fill="rgba(245,158,11,0.35)"/>
      <!-- Piston Crown -->
      <rect x="${cylCenterX - cylW / 2 + 4}" y="${cylTop + cylH * 0.45}" width="${cylW - 8}" height="${cylH * 0.34}" rx="3" fill="#475569" stroke="#cbd5e1" stroke-width="1.5"/>

      <!-- Exhaust Primary -->
      <rect x="${exhStartX}" y="${midY - exhHalfH}" width="${exhW}" height="${exhHalfH * 2}" fill="url(#exhaustGrad)" stroke="#fb923c" stroke-width="2"/>

      <!-- Engineering Callouts -->
      <g font-family="JetBrains Mono, monospace" font-size="10.5" fill="#cbd5e1" text-anchor="middle">
        <text x="${(xConvEnd + xThroatEnd) / 2}" y="22" fill="#38bdf8" font-weight="700">RESTRICTOR Ø${drMm.toFixed(1)}mm</text>
        <text x="${(xConvEnd + xThroatEnd) / 2}" y="35" fill="#94a3b8">αc=${d.convergentAngleDeg.toFixed(1)}° · L/D=${d.throatLengthRatio.toFixed(2)}</text>

        <text x="${(xThroatEnd + xDiffEnd) / 2}" y="200" fill="#38bdf8">Diffuser ${d.diffuserAngleDeg.toFixed(2)}°</text>
        <text x="${(xThroatEnd + xDiffEnd) / 2}" y="214" fill="#94a3b8">Cpr=${r.cpr.toFixed(2)} · ${(r.mDotChoked * 1000).toFixed(1)}g/s</text>

        <text x="${xDiffEnd + plenumW / 2}" y="22" fill="#60a5fa" font-weight="700">PLENUM ${g.plenumVolumeLiters.toFixed(2)}L</text>
        <text x="${xDiffEnd + plenumW / 2}" y="35" fill="#94a3b8">${d.plenumVolumeRatio.toFixed(2)}×Vd</text>

        <text x="${xPlenumEnd + runW / 2}" y="200" fill="#a78bfa" font-weight="700">RUNNER ${d.runnerLengthMm.toFixed(0)}×Ø${d.runnerDiameterMm.toFixed(1)}mm</text>
        <text x="${xPlenumEnd + runW / 2}" y="214" fill="#94a3b8">Ram @ ${g.rpmTunePrimary} RPM · IVC ${d.ivcDegAbdc.toFixed(0)}°</text>

        <text x="${cylCenterX}" y="22" fill="#f8fafc" font-weight="700">${g.cylinders}×${(g.displacementCc / g.cylinders).toFixed(0)}cc (${g.displacementCc.toFixed(0)}cc)</text>
        <text x="${cylCenterX}" y="35" fill="#94a3b8">B×S ${g.boreMm.toFixed(1)}×${g.strokeMm.toFixed(1)} · CR ${d.compressionRatio.toFixed(1)}:1</text>

        <text x="${exhStartX + exhW / 2}" y="200" fill="#fb923c" font-weight="700">EXH ${d.exhaustLengthMm.toFixed(0)}×Ø${d.exhaustDiameterMm.toFixed(1)}mm</text>
        <text x="${exhStartX + exhW / 2}" y="214" fill="#94a3b8">Scav @ ${g.rpmExhTune} RPM · ${d.redlineRpm.toFixed(0)} max</text>
      </g>
    </svg>
  `;
  el('schematicContainer').innerHTML = svg;
}

/**
 * Helper to prepare HiDPI canvas drawing context.
 */
function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, rect.width || 420);
  const h = Math.max(210, rect.height || 245);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawGridAndAxes(ctx, pad, plotW, plotH, xTicks, yTicks, xFmt, yFmt) {
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.fillStyle = '#94a3b8';

  for (const yt of yTicks) {
    const y = pad.top + plotH * (1 - yt.norm);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(yFmt(yt.val), pad.left - 6, y + 3);
  }

  for (const xt of xTicks) {
    const x = pad.left + plotW * xt.norm;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillText(xFmt(xt.val), x, pad.top + plotH + 14);
  }
}

function drawPolyline(ctx, pts, color, lineWidth = 2.2, dashed = false) {
  if (pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  if (dashed) ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i].x, pts[i].y);
  }
  ctx.stroke();
  ctx.restore();
}

function renderPowerTorqueChart() {
  const cur = state.currentEval;
  const base = state.baselineEval;
  if (!cur || !base) return;

  const { ctx, w, h } = setupCanvas(el('chartPowerTorque'));
  const pad = { top: 14, right: 42, bottom: 26, left: 42 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const allRpm = [...cur.sweep.map((s) => s.rpm), ...base.sweep.map((s) => s.rpm)];
  const minRpm = Math.min(...allRpm);
  const maxRpm = Math.max(...allRpm);

  const maxPower = Math.max(
    80,
    ...cur.sweep.map((s) => s.powerKw),
    ...base.sweep.map((s) => s.powerKw)
  );
  const yMax = Math.ceil(maxPower / 10) * 10;

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((n) => ({
    norm: n,
    val: minRpm + n * (maxRpm - minRpm),
  }));
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((n) => ({
    norm: n,
    val: n * yMax,
  }));

  drawGridAndAxes(
    ctx,
    pad,
    plotW,
    plotH,
    xTicks,
    yTicks,
    (v) => `${(v / 1000).toFixed(1)}k`,
    (v) => `${v.toFixed(0)}`
  );

  // Right axis label for Torque (Nm)
  ctx.fillStyle = '#f59e0b';
  ctx.textAlign = 'left';
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.fillText('kW', 6, 12);
  ctx.textAlign = 'right';
  ctx.fillText('N·m', w - 6, 12);

  const maxTq = Math.ceil(
    Math.max(70, ...cur.sweep.map((s) => s.torqueNm), ...base.sweep.map((s) => s.torqueNm)) / 10
  ) * 10;

  for (const yt of [0, 0.5, 1]) {
    const y = pad.top + plotH * (1 - yt);
    ctx.fillText(`${(yt * maxTq).toFixed(0)}`, w - 6, y + 3);
  }

  const toPt = (rpm, val, vMax) => ({
    x: pad.left + ((rpm - minRpm) / Math.max(1, maxRpm - minRpm)) * plotW,
    y: pad.top + (1 - Math.max(0, val) / vMax) * plotH,
  });

  drawPolyline(
    ctx,
    base.sweep.map((s) => toPt(s.rpm, s.powerKw, yMax)),
    '#64748b',
    1.8,
    true
  );
  drawPolyline(
    ctx,
    cur.sweep.map((s) => toPt(s.rpm, s.torqueNm, maxTq)),
    '#f59e0b',
    2.0,
    false
  );
  drawPolyline(
    ctx,
    cur.sweep.map((s) => toPt(s.rpm, s.powerKw, yMax)),
    '#38bdf8',
    2.6,
    false
  );
}

function renderRestrictorChart() {
  const cur = state.currentEval;
  if (!cur) return;

  const { ctx, w, h } = setupCanvas(el('chartRestrictor'));
  const pad = { top: 14, right: 40, bottom: 26, left: 42 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const sweep = cur.sweep;
  const minRpm = sweep[0].rpm;
  const maxRpm = sweep[sweep.length - 1].rpm;
  const mChokeGs = cur.restrictor.mDotChoked * 1000;
  const yMaxAir = Math.ceil((mChokeGs * 1.12) / 10) * 10;

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((n) => ({
    norm: n,
    val: minRpm + n * (maxRpm - minRpm),
  }));
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((n) => ({
    norm: n,
    val: n * yMaxAir,
  }));

  drawGridAndAxes(
    ctx,
    pad,
    plotW,
    plotH,
    xTicks,
    yTicks,
    (v) => `${(v / 1000).toFixed(1)}k`,
    (v) => `${v.toFixed(0)}`
  );

  // Choked ceiling horizontal line
  const yChoke = pad.top + (1 - mChokeGs / yMaxAir) * plotH;
  ctx.save();
  ctx.strokeStyle = 'rgba(239, 68, 68, 0.7)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.left, yChoke);
  ctx.lineTo(pad.left + plotW, yChoke);
  ctx.stroke();
  ctx.fillStyle = '#fca5a5';
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.textAlign = 'left';
  ctx.fillText(`Choke Ceiling ${mChokeGs.toFixed(1)} g/s`, pad.left + 4, yChoke - 4);
  ctx.restore();

  const toAirPt = (s) => ({
    x: pad.left + ((s.rpm - minRpm) / Math.max(1, maxRpm - minRpm)) * plotW,
    y: pad.top + (1 - s.mDotAirGs / yMaxAir) * plotH,
  });

  const toRatioPt = (s, val) => ({
    x: pad.left + ((s.rpm - minRpm) / Math.max(1, maxRpm - minRpm)) * plotW,
    y: pad.top + (1 - Math.min(1.2, Math.max(0, val)) / 1.2) * plotH,
  });

  drawPolyline(ctx, sweep.map((s) => toRatioPt(s, s.pPlenumRatio)), '#a78bfa', 2.0, false);
  drawPolyline(ctx, sweep.map((s) => toRatioPt(s, s.veEffective)), '#f472b6', 1.8, true);
  drawPolyline(ctx, sweep.map(toAirPt), '#22c55e', 2.5, false);

  ctx.fillStyle = '#22c55e';
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('g/s', 6, 12);
  ctx.fillStyle = '#a78bfa';
  ctx.textAlign = 'right';
  ctx.fillText('Ratio', w - 4, 12);
}

function renderConvergenceChart() {
  const hist = state.history;
  const { ctx, w, h } = setupCanvas(el('chartConvergence'));
  const pad = { top: 14, right: 44, bottom: 26, left: 44 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  if (!hist || hist.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.font = '12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Click "Train Neural Optimizer" to observe live convergence', w / 2, h / 2);
    return;
  }

  const maxRound = Math.max(1, hist[hist.length - 1].round);
  const scores = hist.map((p) => p.bestScore);
  const minScore = Math.floor(Math.min(...scores) * 20) / 20 - 0.02;
  const maxScore = Math.ceil(Math.max(...scores) * 20) / 20 + 0.02;
  const maxMse = Math.max(0.01, ...hist.map((p) => p.surrogateMse));

  const xTicks = hist.map((p) => ({
    norm: p.round / maxRound,
    val: p.round,
  }));
  const yTicks = [0, 0.33, 0.67, 1].map((n) => ({
    norm: n,
    val: minScore + n * (maxScore - minScore),
  }));

  drawGridAndAxes(
    ctx,
    pad,
    plotW,
    plotH,
    xTicks,
    yTicks,
    (v) => `R${Math.round(v)}`,
    (v) => v.toFixed(2)
  );

  const scorePts = hist.map((p) => ({
    x: pad.left + (p.round / maxRound) * plotW,
    y: pad.top + (1 - (p.bestScore - minScore) / Math.max(1e-4, maxScore - minScore)) * plotH,
  }));

  const msePts = hist.map((p) => ({
    x: pad.left + (p.round / maxRound) * plotW,
    y: pad.top + (1 - p.surrogateMse / maxMse) * plotH,
  }));

  drawPolyline(ctx, msePts, '#f59e0b', 2.0, true);
  drawPolyline(ctx, scorePts, '#38bdf8', 2.6, false);

  for (const pt of scorePts) {
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function renderParamExplorer() {
  const grid = el('paramGrid');
  const base = state.baselineEval ? state.baselineEval.design : getBaselineDesign(state.context);
  const opt = state.optEval ? state.optEval.design : base;
  const cur = state.currentDesign;

  if (grid.children.length === 0) {
    for (const p of DESIGN_PARAMS) {
      const card = document.createElement('div');
      card.className = 'param-card';
      card.innerHTML = `
        <div class="param-head">
          <span class="param-group">${p.group}</span>
          <span class="mono-val" id="pval-${p.key}"></span>
        </div>
        <div class="param-name">${p.label}</div>
        <input type="range" id="pslider-${p.key}" min="${p.min}" max="${p.max}" step="${(p.max - p.min) / 200}" />
        <div class="param-vals">
          <span id="pbase-${p.key}"></span>
          <span id="popt-${p.key}"></span>
        </div>
      `;
      grid.appendChild(card);

      const slider = card.querySelector(`#pslider-${p.key}`);
      slider.addEventListener('input', () => {
        state.currentDesign[p.key] = Number(slider.value);
        state.currentEval = evaluateEngine(state.currentDesign, state.context, { rpmPoints: 29 });
        refreshVisualsOnly();
      });
    }
  }

  for (const p of DESIGN_PARAMS) {
    const decimals = p.max - p.min <= 2 ? 2 : p.max >= 1000 ? 0 : 1;
    el(`pval-${p.key}`).textContent = `${cur[p.key].toFixed(decimals)} ${p.unit}`;
    el(`pslider-${p.key}`).value = cur[p.key];
    el(`pbase-${p.key}`).textContent = `Base: ${base[p.key].toFixed(decimals)}`;
    el(`popt-${p.key}`).textContent = `NN: ${opt[p.key].toFixed(decimals)}`;
  }
}

function renderNeuralStats() {
  if (!state.modelStats) return;
  el('statParams').textContent = state.modelStats.totalParams.toLocaleString();
  el('statSamples').textContent = state.modelStats.datasetSize.toString();
  el('statRmse').textContent = state.modelStats.surrogateRmse.toFixed(4);
  el('statTime').textContent = `${(state.modelStats.elapsedMs / 1000).toFixed(2)}s`;
}

function refreshVisualsOnly() {
  renderKPIs();
  renderSchematic();
  renderPowerTorqueChart();
  renderRestrictorChart();
  renderConvergenceChart();
  renderParamExplorer();
  renderNeuralStats();
}

function resetToBaselineOnly() {
  const base = getBaselineDesign(state.context);
  state.baselineEval = evaluateEngine(base, state.context, { rpmPoints: 29 });
  state.optEval = state.baselineEval;
  state.currentDesign = { ...base };
  state.currentEval = state.baselineEval;
  state.history = [];
  refreshVisualsOnly();
}

async function runOptimization() {
  if (state.isRunning) return;
  state.isRunning = true;
  el('btnOptimize').disabled = true;
  el('btnCompare').disabled = true;
  const pill = el('statusPill');
  pill.className = 'status-pill status-running';
  pill.textContent = 'Training Surrogate & Policy...';

  const base = getBaselineDesign(state.context);
  state.baselineEval = evaluateEngine(base, state.context, { rpmPoints: 29 });

  const result = await runNeuralEngineOptimizationAsync(state.context, {
    initialSamples: 150,
    activeRounds: 5,
    surrogateEpochsInit: 70,
    surrogateEpochsRefine: 30,
    multiStarts: 10,
    onProgress: (entry, bestEval, session) => {
      pill.textContent = `${entry.phase} · Score ${entry.bestScore.toFixed(3)}`;
      state.history = [...session.history];
      state.optEval = bestEval;
      state.currentDesign = { ...bestEval.design };
      state.currentEval = evaluateEngine(state.currentDesign, state.context, { rpmPoints: 29 });
      el('statSamples').textContent = entry.datasetSize.toString();
      refreshVisualsOnly();
    },
  });

  state.baselineEval = result.baseline;
  state.optEval = result.best;
  state.currentDesign = { ...result.best.design };
  state.currentEval = result.best;
  state.history = result.history;
  state.modelStats = result.modelStats;
  refreshVisualsOnly();

  pill.className = 'status-pill status-ready';
  pill.textContent = `Converged in ${(result.modelStats.elapsedMs / 1000).toFixed(2)}s`;
  el('btnOptimize').disabled = false;
  el('btnCompare').disabled = false;
  state.isRunning = false;
}

async function runArchitectureComparison() {
  if (state.isRunning) return;
  state.isRunning = true;
  el('btnOptimize').disabled = true;
  el('btnCompare').disabled = true;
  const pill = el('statusPill');
  pill.className = 'status-pill status-running';

  const configs = [1, 2, 4];
  const results = [];

  for (const cyl of configs) {
    pill.textContent = `Optimizing ${cyl}-Cylinder...`;
    const ctx = normalizeContext({
      ...state.context,
      cylinders: cyl,
    });
    const res = await runNeuralEngineOptimizationAsync(ctx, {
      initialSamples: 120,
      activeRounds: 4,
      surrogateEpochsInit: 60,
      surrogateEpochsRefine: 25,
      multiStarts: 8,
    });
    results.push(res);
  }

  const bestIdx = results.reduce(
    (bestI, r, i) => (r.best.metrics.objectiveScore > results[bestI].best.metrics.objectiveScore ? i : bestI),
    0
  );

  const tbody = el('compareTable').querySelector('tbody');
  tbody.innerHTML = '';
  results.forEach((res, idx) => {
    const b = res.best;
    const g = b.geometry;
    const m = b.metrics;
    const d = b.design;
    const tr = document.createElement('tr');
    if (idx === bestIdx) tr.className = 'best-row';
    tr.innerHTML = `
      <td>${g.cylinders}-Cyl (${FUELS[res.context.fuelId].id.toUpperCase()})</td>
      <td>${m.peakPowerKw.toFixed(1)} kW (${m.peakPowerHp.toFixed(0)} HP)</td>
      <td>${m.powerbandScoreKw.toFixed(1)} kW</td>
      <td>${m.peakTorqueNm.toFixed(1)} N·m</td>
      <td>${g.displacementCc.toFixed(0)}cc · ${g.boreMm.toFixed(1)}×${g.strokeMm.toFixed(1)}</td>
      <td>${d.plenumVolumeRatio.toFixed(2)}×Vd (${g.plenumVolumeLiters.toFixed(2)}L)</td>
      <td>CR ${d.compressionRatio.toFixed(1)} · ${d.runnerLengthMm.toFixed(0)}×Ø${d.runnerDiameterMm.toFixed(1)}</td>
      <td>${m.avgBsfcGPerKwh.toFixed(0)} g/kWh (${m.enduranceFuelKg.toFixed(2)}kg)</td>
      <td>${g.totalMassKg.toFixed(1)} kg</td>
      <td>${(m.peakPowerKw / g.totalMassKg).toFixed(2)} kW/kg</td>
      <td><strong>${m.objectiveScore.toFixed(3)}</strong></td>
    `;
    tbody.appendChild(tr);
  });

  el('comparePanel').classList.remove('hidden');
  pill.className = 'status-pill status-ready';
  pill.textContent = 'Comparison Ready';
  el('btnOptimize').disabled = false;
  el('btnCompare').disabled = false;
  state.isRunning = false;
}

async function runMasterStudyUI() {
  if (state.isRunning) return;
  state.isRunning = true;
  el('btnOptimize').disabled = true;
  el('btnCompare').disabled = true;
  el('btnMasterStudy').disabled = true;
  const pill = el('statusPill');
  pill.className = 'status-pill status-running';
  pill.textContent = 'Loading 13-Architecture Master Study...';

  try {
    const resp = await fetch('./study_results.json');
    const data = await resp.json();
    const tbody = el('compareTable').querySelector('tbody');
    tbody.innerHTML = '';

    data.forEach((r, idx) => {
      const tr = document.createElement('tr');
      if (idx === 0) tr.className = 'best-row';
      tr.innerHTML = `
        <td><strong>#${idx + 1}</strong> ${r.name}</td>
        <td>${r.peakPowerKw.toFixed(1)} kW (${r.peakPowerHp.toFixed(0)} HP)</td>
        <td>${r.powerbandScoreKw.toFixed(1)} kW</td>
        <td>${r.peakTorqueNm.toFixed(1)} N·m</td>
        <td>${r.displacementCc.toFixed(0)}cc · ${r.boreMm.toFixed(1)}×${r.strokeMm.toFixed(1)}</td>
        <td>${r.plenumVolumeRatio.toFixed(2)}×Vd (${r.plenumVolumeLiters.toFixed(2)}L)</td>
        <td>CR ${r.compressionRatio.toFixed(1)} · ${r.runnerLengthMm.toFixed(0)}×Ø${r.runnerDiameterMm.toFixed(1)}</td>
        <td>${r.avgBsfcGPerKwh.toFixed(0)} g/kWh (${r.enduranceFuelKg.toFixed(2)}kg)</td>
        <td>${r.totalMassKg.toFixed(1)} kg</td>
        <td>${r.powerToWeightKwKg.toFixed(2)} kW/kg</td>
        <td><strong>${r.score.toFixed(3)}</strong></td>
      `;
      tbody.appendChild(tr);
    });

    el('comparePanel').classList.remove('hidden');
    pill.className = 'status-pill status-ready';
    pill.textContent = `Master Study Loaded: #1 Winner ${data[0].name}`;
  } catch (err) {
    pill.textContent = 'Study load error';
  } finally {
    el('btnOptimize').disabled = false;
    el('btnCompare').disabled = false;
    el('btnMasterStudy').disabled = false;
    state.isRunning = false;
  }
}

function exportDesignJson() {
  if (!state.currentEval) return;
  const payload = {
    context: state.context,
    restrictor: state.currentEval.restrictor,
    geometry: state.currentEval.geometry,
    designParameters: state.currentEval.design,
    metrics: state.currentEval.metrics,
    modelStats: state.modelStats,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `fsae-${state.context.cylinders}cyl-${state.context.fuelId}-${state.context.restrictorMm}mm.json`;
  a.click();
  URL.revokeObjectURL(url);
}

function bindEvents() {
  el('fuelSelect').addEventListener('change', (e) => {
    const fuelId = e.target.value;
    state.context.fuelId = fuelId;
    const defMm = FUELS[fuelId].defaultRestrictorMm;
    state.context.restrictorMm = defMm;
    el('restrictorInput').value = defMm;
    updateRestrictorIdealHint();
    resetToBaselineOnly();
  });

  el('inductionSelect').addEventListener('change', (e) => {
    state.context.inductionId = e.target.value;
    state.context = normalizeContext(state.context);
    resetToBaselineOnly();
  });

  el('arrangementSelect').addEventListener('change', (e) => {
    state.context.arrangementId = e.target.value;
    state.context = normalizeContext(state.context);
    el('cylButtons').querySelectorAll('button').forEach((b) => {
      b.classList.toggle('active', Number(b.dataset.cyl) === state.context.cylinders);
    });
    resetToBaselineOnly();
  });

  el('restrictorInput').addEventListener('input', (e) => {
    state.context.restrictorMm = Number(e.target.value);
    updateRestrictorIdealHint();
    state.baselineEval = evaluateEngine(getBaselineDesign(state.context), state.context, { rpmPoints: 29 });
    state.currentEval = evaluateEngine(state.currentDesign, state.context, { rpmPoints: 29 });
    refreshVisualsOnly();
  });

  el('cylButtons').querySelectorAll('button').forEach((btn) => {
    btn.addEventListener('click', () => {
      el('cylButtons').querySelectorAll('button').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const cyl = Number(btn.dataset.cyl);
      state.context.cylinders = cyl;
      if (cyl === 1) state.context.arrangementId = 'single';
      else if (cyl === 2) state.context.arrangementId = 'parallel_twin_270';
      else if (cyl === 3) state.context.arrangementId = 'inline_3';
      else state.context.arrangementId = 'inline_4';
      el('arrangementSelect').value = state.context.arrangementId;
      state.context = normalizeContext(state.context);
      resetToBaselineOnly();
    });
  });

  for (const id of ['wPowerband', 'wPeakPower', 'wEfficiency', 'wLightweight']) {
    el(id).addEventListener('input', () => {
      updateWeightsFromSliders();
      if (state.currentDesign) {
        state.baselineEval = evaluateEngine(getBaselineDesign(state.context), state.context, { rpmPoints: 29 });
        state.currentEval = evaluateEngine(state.currentDesign, state.context, { rpmPoints: 29 });
        refreshVisualsOnly();
      }
    });
  }

  el('btnOptimize').addEventListener('click', runOptimization);
  el('btnCompare').addEventListener('click', runArchitectureComparison);
  el('btnExport').addEventListener('click', exportDesignJson);
  el('btnResetOpt').addEventListener('click', () => {
    if (!state.optEval) return;
    state.currentDesign = { ...state.optEval.design };
    state.currentEval = evaluateEngine(state.currentDesign, state.context, { rpmPoints: 29 });
    refreshVisualsOnly();
  });

  window.addEventListener('resize', () => {
    renderPowerTorqueChart();
    renderRestrictorChart();
    renderConvergenceChart();
  });
}

function init() {
  updateWeightsFromSliders();
  updateRestrictorIdealHint();
  bindEvents();
  resetToBaselineOnly();
  // Automatically run an initial neural optimization pass on load so the user lands on a live solved engine
  runOptimization();
}

init();
