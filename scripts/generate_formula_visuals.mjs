#!/usr/bin/env node
/**
 * Zero-dependency dark-studio SVG generator for the Spirit Realm Formula Ledger.
 *
 * Imports directly from `spirit-realm/src/engine/formulaLedger.ts` (Node 22+ native TS strip-types)
 * so there is ZERO duplicated data between the ratchet tests and the published charts.
 *
 * Generates:
 *   - docs/research/assets/formula-pareto-trajectory.svg
 *   - docs/research/assets/formula-causality-matrix.svg
 *   - docs/research/assets/formula-provenance-timeline.svg
 *
 * Usage:
 *   node scripts/generate_formula_visuals.mjs
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const REPO_ROOT = resolve(__dirname, "..");
const LEDGER_PATH = resolve(REPO_ROOT, "spirit-realm/src/engine/formulaLedger.ts");
const ASSETS_DIR = resolve(REPO_ROOT, "docs/research/assets");

const {
  HISTORICAL_MILESTONES,
  LEVEL_1C_LOO_MATRIX,
  LEVEL_1C_PASS1_PROBES,
  checkStrokeRatchet,
  scoreMilestone,
} = await import(pathToFileURL(LEDGER_PATH).href);

const FONT_SANS = "ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif";
const FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";

const COLORS = {
  bg: "#0b101b",
  panel: "#111827",
  panelAlt: "#0f172a",
  border: "#1f2937",
  grid: "#1e293b",
  axis: "#334155",
  text: "#f8fafc",
  textSec: "#cbd5e1",
  textMuted: "#94a3b8",
  textDim: "#64748b",
  T0_PURE_VFE: "#38bdf8",
  T1_WORLD_PHYSICS: "#2dd4bf",
  T2_EXPLICIT_PRIOR: "#a78bfa",
  T3_GRAFT_DEBT: "#fb7185",
  REDUCE: "#34d399",
  EXPAND: "#fbbf24",
  BASELINE: "#94a3b8",
  ILLEGAL: "#f87171",
  PASS: "#34d399",
  GAP: "#fb7185",
};

const TIER_ORDER = [
  "T0_PURE_VFE",
  "T1_WORLD_PHYSICS",
  "T2_EXPLICIT_PRIOR",
  "T3_GRAFT_DEBT",
];

const TIER_SHORT = {
  T0_PURE_VFE: "T0",
  T1_WORLD_PHYSICS: "T1",
  T2_EXPLICIT_PRIOR: "T2",
  T3_GRAFT_DEBT: "T3",
};

const TIER_LABEL = {
  T0_PURE_VFE: "T0 Pure VFE",
  T1_WORLD_PHYSICS: "T1 World Physics",
  T2_EXPLICIT_PRIOR: "T2 Explicit Prior",
  T3_GRAFT_DEBT: "T3 Graft Debt",
};

function esc(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

function fmtGrad(err) {
  if (err === null || err === undefined) return "no exact ∇F";
  return `max|∇F-FD| ${err.toExponential(2)}`;
}

/** Exact compact decimal formatter (keeps 36.75 exact, renders 12 as 12.0, 5.5 as 5.5). */
function fmtExact(v) {
  if (Number.isInteger(v)) return `${v}.0`;
  const s = Number(v.toFixed(2)).toString();
  return s.includes(".") ? s : `${s}.0`;
}

const milestonesById = new Map(
  HISTORICAL_MILESTONES.map((m) => [m.id, { milestone: m, score: scoreMilestone(m) }]),
);

// ============================================================================
// SVG 1: Complexity vs. Emergence Pareto Trajectory
// ============================================================================
function buildParetoSvg() {
  const W = 1040;
  const H = 620;
  const plotX = 84;
  const plotY = 92;
  const plotW = 916;
  const plotH = 440;
  const maxC = 42;
  const maxP = 14;

  const sx = (c) => plotX + (c / maxC) * plotW;
  const sy = (p) => plotY + plotH - (p / maxP) * plotH;

  const getPt = (id) => {
    const entry = milestonesById.get(id);
    if (!entry) throw new Error(`Missing milestone "${id}" in HISTORICAL_MILESTONES`);
    return {
      ...entry,
      cx: sx(entry.score.effectiveComplexity),
      cy: sy(entry.score.phenomenaCount),
    };
  };

  const p1a = getPt("level_1a");
  const pA = getPt("step_a");
  const p1b = getPt("level_1b");
  const p2p = getPt("level_2_proto");
  const p1c0 = getPt("level_1c_pass0");
  const p1c1 = getPt("level_1c_pass1");

  const xTicks = [0, 5, 10, 15, 20, 25, 30, 35, 40];
  const yTicks = [0, 2, 4, 6, 8, 10, 12, 14];

  const gridLines = [
    ...xTicks.map((t) => {
      const x = sx(t).toFixed(1);
      return `
        <line x1="${x}" y1="${plotY}" x2="${x}" y2="${plotY + plotH}" stroke="${COLORS.grid}" stroke-width="1" stroke-dasharray="${t === 0 ? "none" : "3 4"}" />
        <text x="${x}" y="${plotY + plotH + 20}" text-anchor="middle" fill="${COLORS.textMuted}" font-family="${FONT_MONO}" font-size="11">${t}</text>`;
    }),
    ...yTicks.map((t) => {
      const y = sy(t).toFixed(1);
      return `
        <line x1="${plotX}" y1="${y}" x2="${plotX + plotW}" y2="${y}" stroke="${COLORS.grid}" stroke-width="1" stroke-dasharray="${t === 0 ? "none" : "3 4"}" />
        <text x="${plotX - 12}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" fill="${COLORS.textMuted}" font-family="${FONT_MONO}" font-size="11">${t}</text>`;
    }),
  ].join("");

  function nodeRadius(debt) {
    return 8 + Math.sqrt(Math.max(0, debt)) * 1.45;
  }

  function curvedArrow(from, to, ctrlX, ctrlY, color, dashed, strokeWidth, markerId) {
    const rFrom = nodeRadius(from.score.graftDebtScore) + 5;
    const rTo = nodeRadius(to.score.graftDebtScore) + 8;

    const dx1 = ctrlX - from.cx;
    const dy1 = ctrlY - from.cy;
    const len1 = Math.hypot(dx1, dy1) || 1;
    const x1 = from.cx + (dx1 / len1) * rFrom;
    const y1 = from.cy + (dy1 / len1) * rFrom;

    const dx2 = to.cx - ctrlX;
    const dy2 = to.cy - ctrlY;
    const len2 = Math.hypot(dx2, dy2) || 1;
    const x2 = to.cx - (dx2 / len2) * rTo;
    const y2 = to.cy - (dy2 / len2) * rTo;

    return `<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}"
      fill="none" stroke="${color}" stroke-width="${strokeWidth}" ${dashed ? 'stroke-dasharray="7 5"' : ""}
      stroke-linecap="round" marker-end="url(#${markerId})" />`;
  }

  function renderNode(pt) {
    const phaseColor = COLORS[pt.milestone.phase] || COLORS.BASELINE;
    const r = nodeRadius(pt.score.graftDebtScore);
    const hasExactGrad = pt.milestone.maxGradErr !== null && pt.milestone.maxGradErr < 1e-6;
    const isIllegalSideBranch = pt.milestone.id === "level_2_proto";
    const fill = isIllegalSideBranch ? COLORS.ILLEGAL : phaseColor;

    return `
      <g>
        ${
          hasExactGrad
            ? `<circle cx="${pt.cx.toFixed(1)}" cy="${pt.cy.toFixed(1)}" r="${(r + 4.5).toFixed(1)}" fill="none" stroke="${COLORS.REDUCE}" stroke-width="1.5" stroke-opacity="0.72" />`
            : ""
        }
        <circle cx="${pt.cx.toFixed(1)}" cy="${pt.cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${fill}" fill-opacity="0.22" stroke="${fill}" stroke-width="2.4" />
        <circle cx="${pt.cx.toFixed(1)}" cy="${pt.cy.toFixed(1)}" r="4" fill="${fill}" />
      </g>`;
  }

  function renderCard(pt, cfg) {
    const { x, y, w, h, shortTitle, badgeText, badgeColor, borderColor, leader } = cfg;
    const s = pt.score;
    const m = pt.milestone;
    const line2 = `C=${fmtExact(s.effectiveComplexity)} · ${s.phenomenaCount} phen · T3 debt ${fmtExact(s.graftDebtScore)}`;
    const line3 = `${fmtGrad(m.maxGradErr)} · VFE ${(s.vfePurityRatio * 100).toFixed(0)}%`;

    const leaderEl = leader
      ? `<line x1="${leader.x1.toFixed(1)}" y1="${leader.y1.toFixed(1)}" x2="${leader.x2.toFixed(1)}" y2="${leader.y2.toFixed(1)}" stroke="${borderColor}" stroke-opacity="0.55" stroke-width="1.2" stroke-dasharray="3 3" />`
      : "";

    const pillW = Math.max(54, badgeText.length * 6.5 + 14);
    const pillX = x + w - pillW - 10;

    return `
      <g>
        ${leaderEl}
        <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${COLORS.panel}" stroke="${borderColor}" stroke-width="1.3" />
        <text x="${x + 11}" y="${y + 21}" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="12.5" font-weight="700">${esc(shortTitle)}</text>
        <rect x="${pillX.toFixed(1)}" y="${y + 8}" width="${pillW.toFixed(1)}" height="17" rx="4" fill="${badgeColor}" fill-opacity="0.16" stroke="${badgeColor}" stroke-opacity="0.55" stroke-width="0.9" />
        <text x="${(pillX + pillW / 2).toFixed(1)}" y="${y + 19.5}" text-anchor="middle" fill="${badgeColor}" font-family="${FONT_MONO}" font-size="9.5" font-weight="700">${esc(badgeText)}</text>
        <text x="${x + 11}" y="${y + 42}" fill="${COLORS.textSec}" font-family="${FONT_MONO}" font-size="10.2">${esc(line2)}</text>
        <text x="${x + 11}" y="${y + 59}" fill="${COLORS.textMuted}" font-family="${FONT_MONO}" font-size="9.8">${esc(line3)}</text>
      </g>`;
  }

  const cards = [
    renderCard(p1c1, {
      x: 312,
      y: 100,
      w: 274,
      h: 72,
      shortTitle: "Level 1c (Pass 1) ★",
      badgeText: "ZERO T3",
      badgeColor: COLORS.REDUCE,
      borderColor: COLORS.REDUCE,
      leader: { x1: 312, y1: 126, x2: p1c1.cx + 13, y2: p1c1.cy },
    }),
    renderCard(p1c0, {
      x: 428,
      y: 186,
      w: 252,
      h: 72,
      shortTitle: "Level 1c (Pass 0)",
      badgeText: "REDUCE",
      badgeColor: COLORS.T1_WORLD_PHYSICS,
      borderColor: COLORS.T1_WORLD_PHYSICS,
      leader: { x1: 428, y1: 222, x2: p1c0.cx + 14, y2: p1c0.cy },
    }),
    renderCard(p1b, {
      x: 716,
      y: 214,
      w: 266,
      h: 72,
      shortTitle: "Level 1b (Reduced Soup)",
      badgeText: "EXPAND",
      badgeColor: COLORS.EXPAND,
      borderColor: COLORS.EXPAND,
      leader: { x1: 728, y1: 286, x2: p1b.cx + 10, y2: p1b.cy - 14 },
    }),
    renderCard(pA, {
      x: 96,
      y: 274,
      w: 244,
      h: 72,
      shortTitle: "Step A (Minimal Soup)",
      badgeText: "REDUCE",
      badgeColor: COLORS.REDUCE,
      borderColor: COLORS.REDUCE,
      leader: { x1: pA.cx, y1: 346, x2: pA.cx, y2: pA.cy - 13 },
    }),
    renderCard(p1a, {
      x: 758,
      y: 438,
      w: 230,
      h: 72,
      shortTitle: "Level 1a (Sandbox)",
      badgeText: "BASELINE",
      badgeColor: COLORS.BASELINE,
      borderColor: "#475569",
      leader: { x1: p1a.cx, y1: 438, x2: p1a.cx, y2: p1a.cy + 19 },
    }),
    renderCard(p2p, {
      x: 454,
      y: 450,
      w: 250,
      h: 72,
      shortTitle: "Level 2 (Proto)",
      badgeText: "SIDE EXPAND",
      badgeColor: COLORS.ILLEGAL,
      borderColor: COLORS.ILLEGAL,
      leader: { x1: 704, y1: 472, x2: p2p.cx - 12, y2: p2p.cy + 12 },
    }),
  ].join("");

  const arrows = [
    curvedArrow(p1a, pA, 550, 424, COLORS.REDUCE, false, 2.2, "arr-reduce"),
    curvedArrow(pA, p1b, 430, 354, COLORS.EXPAND, false, 2.2, "arr-expand"),
    curvedArrow(p1b, p1c0, 505, 290, COLORS.T1_WORLD_PHYSICS, false, 2.4, "arr-reduce"),
    curvedArrow(p1c0, p1c1, 280, 178, COLORS.REDUCE, false, 3.0, "arr-reduce"),
    curvedArrow(pA, p2p, 420, 444, COLORS.ILLEGAL, true, 1.9, "arr-illegal"),
  ].join("");

  const edgeLabels = `
    <g font-family="${FONT_MONO}" font-size="9.6">
      <rect x="444" y="394" width="182" height="20" rx="4" fill="${COLORS.bg}" fill-opacity="0.93" stroke="${COLORS.REDUCE}" stroke-opacity="0.4" stroke-width="0.8" />
      <text x="535" y="407.5" text-anchor="middle" fill="${COLORS.REDUCE}">1. REDUCE: exact ∇F, T3→0</text>

      <rect x="374" y="346" width="186" height="20" rx="4" fill="${COLORS.bg}" fill-opacity="0.93" stroke="${COLORS.EXPAND}" stroke-opacity="0.4" stroke-width="0.8" />
      <text x="467" y="359.5" text-anchor="middle" fill="${COLORS.EXPAND}">2. EXPAND: IG_2D + flocks</text>

      <rect x="408" y="278" width="234" height="20" rx="4" fill="${COLORS.bg}" fill-opacity="0.94" stroke="${COLORS.T1_WORLD_PHYSICS}" stroke-opacity="0.5" stroke-width="0.9" />
      <text x="525" y="291.5" text-anchor="middle" fill="${COLORS.T1_WORLD_PHYSICS}">3. REDUCE (P0): z + gate (T3: 26→6)</text>

      <rect x="604" y="114" width="380" height="36" rx="6" fill="#0d2620" fill-opacity="0.95" stroke="${COLORS.REDUCE}" stroke-opacity="0.65" stroke-width="1.1" />
      <text x="616" y="129.5" fill="${COLORS.REDUCE}" font-weight="700">4. REDUCE (Pass 1): T3→0, Gaps A+B &amp; Parity Closed</text>
      <text x="616" y="143.5" fill="#a7f3d0" font-size="9.0">checkStrokeRatchet(1b → 1c P1) = { ok: true, violations: [] }</text>

      <rect x="112" y="454" width="306" height="35" rx="5" fill="#23121b" fill-opacity="0.94" stroke="${COLORS.ILLEGAL}" stroke-opacity="0.55" stroke-width="0.9" />
      <text x="123" y="468.5" fill="${COLORS.ILLEGAL}" font-weight="700">Side-branch from Step A (ratchet flagged)</text>
      <text x="123" y="482" fill="#fda4af" font-size="9.4">Illegal consecutive EXPAND vs 1b (+T3 debt)</text>
    </g>
  `;

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Complexity vs. Emergence Pareto Trajectory">
  <defs>
    <linearGradient id="pareto-glow" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="${COLORS.REDUCE}" stop-opacity="0.18" />
      <stop offset="65%" stop-color="${COLORS.REDUCE}" stop-opacity="0.03" />
      <stop offset="100%" stop-color="${COLORS.REDUCE}" stop-opacity="0" />
    </linearGradient>
    <marker id="arr-reduce" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="${COLORS.REDUCE}" />
    </marker>
    <marker id="arr-expand" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="${COLORS.EXPAND}" />
    </marker>
    <marker id="arr-illegal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="${COLORS.ILLEGAL}" />
    </marker>
  </defs>

  <rect width="${W}" height="${H}" rx="14" fill="${COLORS.bg}" />

  <!-- Header -->
  <text x="36" y="38" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="20" font-weight="700">Complexity vs. Emergence Pareto Trajectory</text>
  <text x="36" y="60" fill="${COLORS.textMuted}" font-family="${FONT_SANS}" font-size="12">Main causal-reduction spine (1a → Step A → 1b → 1c Pass 0 → 1c Pass 1: ZERO T3 debt, 13 verified phenomena) plus flagged Level 2 side-branch</text>

  <!-- Plot Container -->
  <rect x="${plotX}" y="${plotY}" width="${plotW}" height="${plotH}" rx="8" fill="${COLORS.panelAlt}" stroke="${COLORS.border}" stroke-width="1.2" />
  <rect x="${plotX}" y="${plotY}" width="260" height="165" rx="8" fill="url(#pareto-glow)" />

  <!-- Gridlines -->
  ${gridLines}

  <!-- Axes -->
  <line x1="${plotX}" y1="${plotY + plotH}" x2="${plotX + plotW}" y2="${plotY + plotH}" stroke="${COLORS.axis}" stroke-width="1.4" />
  <line x1="${plotX}" y1="${plotY}" x2="${plotX}" y2="${plotY + plotH}" stroke="${COLORS.axis}" stroke-width="1.4" />

  <!-- Axis Labels -->
  <text x="${plotX + plotW / 2}" y="${plotY + plotH + 42}" text-anchor="middle" fill="${COLORS.textSec}" font-family="${FONT_SANS}" font-size="12.5" font-weight="600">Effective Complexity  (0·T0 + 0.5·T1 + 1.0·T2 + 3.0·T3 + 0.25·DoF_noncore)</text>
  <text x="26" y="${plotY + plotH / 2}" text-anchor="middle" fill="${COLORS.textSec}" font-family="${FONT_SANS}" font-size="12.5" font-weight="600" transform="rotate(-90 26 ${plotY + plotH / 2})">Verified Emergent Phenomena (passing headless checks)</text>

  <!-- Target Frontier Badge -->
  <g>
    <rect x="${plotX + 12}" y="${plotY + 86}" width="188" height="44" rx="7" fill="#0d2620" stroke="${COLORS.REDUCE}" stroke-opacity="0.55" stroke-width="1.1" />
    <text x="${plotX + 22}" y="${plotY + 104}" fill="${COLORS.REDUCE}" font-family="${FONT_MONO}" font-size="10.2" font-weight="700">↖ TARGET PARETO FRONTIER</text>
    <text x="${plotX + 22}" y="${plotY + 120}" fill="#a7f3d0" font-family="${FONT_SANS}" font-size="10.5">More emergence · Zero T3 debt</text>
  </g>

  <!-- Trajectory Arrows -->
  ${arrows}

  <!-- Milestone Nodes -->
  ${renderNode(p1a)}
  ${renderNode(pA)}
  ${renderNode(p1b)}
  ${renderNode(p2p)}
  ${renderNode(p1c0)}
  ${renderNode(p1c1)}

  <!-- Callout Cards & Edge Annotations -->
  ${cards}
  ${edgeLabels}

  <!-- Legend Strip -->
  <g transform="translate(36, 592)" font-family="${FONT_SANS}" font-size="11" fill="${COLORS.textMuted}">
    <line x1="0" y1="0" x2="22" y2="0" stroke="${COLORS.REDUCE}" stroke-width="2.5" />
    <text x="28" y="4" fill="${COLORS.textSec}">REDUCE stroke</text>

    <line x1="136" y1="0" x2="158" y2="0" stroke="${COLORS.EXPAND}" stroke-width="2.5" />
    <text x="164" y="4" fill="${COLORS.textSec}">EXPAND stroke</text>

    <line x1="274" y1="0" x2="296" y2="0" stroke="${COLORS.ILLEGAL}" stroke-width="2.2" stroke-dasharray="5 4" />
    <text x="302" y="4" fill="${COLORS.ILLEGAL}">Illegal consecutive EXPAND</text>

    <circle cx="486" cy="0" r="6" fill="none" stroke="${COLORS.REDUCE}" stroke-width="1.5" />
    <circle cx="486" cy="0" r="3" fill="${COLORS.REDUCE}" />
    <text x="498" y="4" fill="${COLORS.textSec}">Double ring: exact ∇F (&lt; 1e-6)</text>

    <text x="968" y="4" text-anchor="end" fill="${COLORS.textDim}" font-family="${FONT_MONO}" font-size="10">Node radius ∝ √(Graft Debt)</text>
  </g>
</svg>
`;
}

// ============================================================================
// SVG 2: Term x Phenomenon Ablation Causality Matrix + Level 1c Pass-1 Scorecard
// ============================================================================
function buildCausalityMatrixSvg() {
  const W = 1120;
  const H = 684;

  const phenomenaCols = [
    { id: "living_flock", top: "Living", bot: "Flock" },
    { id: "plurality_2d", top: "2D", bot: "Plural" },
    { id: "binary_tribes", top: "Binary", bot: "Tribes" },
    { id: "hierarchy_insulation", top: "Kalman", bot: "Hier." },
    { id: "mask_snap_excomm", top: "Mask→", bot: "Excomm" },
    { id: "vitality_breakout", top: "Vitality", bot: "Break" },
  ];

  // Left panel geometry (generous label column + clear spacing below subtitle)
  const lpX = 28;
  const lpY = 84;
  const lpW = 608;
  const lpH = 550;

  const colStartX = lpX + 238;
  const colPitch = 53;
  const cellW = 47;
  const cellH = 36;
  const rowStartY = lpY + 94;
  const rowPitch = 46;
  const sumColX = colStartX + phenomenaCols.length * colPitch + 12;

  const colHeaders = phenomenaCols
    .map((c, idx) => {
      const cx = colStartX + idx * colPitch + cellW / 2;
      return `
        <text x="${cx.toFixed(1)}" y="${lpY + 68}" text-anchor="middle" fill="${COLORS.textSec}" font-family="${FONT_SANS}" font-size="10.5" font-weight="600">${esc(c.top)}</text>
        <text x="${cx.toFixed(1)}" y="${lpY + 81}" text-anchor="middle" fill="${COLORS.textMuted}" font-family="${FONT_SANS}" font-size="10.5" font-weight="600">${esc(c.bot)}</text>`;
    })
    .join("");

  const matrixRows = LEVEL_1C_LOO_MATRIX.map((row, rIdx) => {
    const ry = rowStartY + rIdx * rowPitch;
    const tierColor = COLORS[row.tier];
    const brokenSet = new Set(row.brokenPhenomena);
    const sum = row.brokenPhenomena.length;

    const cells = phenomenaCols
      .map((col, cIdx) => {
        const cx = colStartX + cIdx * colPitch;
        const isBreak = brokenSet.has(col.id);
        if (isBreak) {
          return `
            <rect x="${cx}" y="${ry}" width="${cellW}" height="${cellH}" rx="6" fill="${tierColor}" fill-opacity="0.22" stroke="${tierColor}" stroke-width="1.3" />
            <text x="${cx + cellW / 2}" y="${ry + 22}" text-anchor="middle" fill="${tierColor}" font-family="${FONT_MONO}" font-size="10" font-weight="700">BREAK</text>`;
        }
        return `
          <rect x="${cx}" y="${ry}" width="${cellW}" height="${cellH}" rx="6" fill="${COLORS.panelAlt}" stroke="${COLORS.grid}" stroke-width="1" />
          <text x="${cx + cellW / 2}" y="${ry + 22}" text-anchor="middle" fill="${COLORS.textDim}" font-family="${FONT_MONO}" font-size="10">ok</text>`;
      })
      .join("");

    const barMaxW = 24;
    const barW = Math.round((sum / 3) * barMaxW);

    return `
      <g>
        <rect x="${lpX + 12}" y="${ry}" width="4" height="${cellH}" rx="2" fill="${tierColor}" />
        <rect x="${lpX + 22}" y="${ry + 9}" width="24" height="18" rx="4" fill="${tierColor}" fill-opacity="0.18" stroke="${tierColor}" stroke-opacity="0.5" stroke-width="0.9" />
        <text x="${lpX + 34}" y="${ry + 21.5}" text-anchor="middle" fill="${tierColor}" font-family="${FONT_MONO}" font-size="9.5" font-weight="700">${TIER_SHORT[row.tier]}</text>
        <text x="${lpX + 54}" y="${ry + 22}" fill="${COLORS.text}" font-family="${FONT_MONO}" font-size="10.2">${esc(row.label)}</text>
        ${cells}
        <text x="${sumColX + 14}" y="${ry + 17}" text-anchor="middle" fill="${tierColor}" font-family="${FONT_MONO}" font-size="12" font-weight="700">${sum}</text>
        <rect x="${sumColX + 2}" y="${ry + 23}" width="${barMaxW}" height="5" rx="2.5" fill="${COLORS.grid}" />
        <rect x="${sumColX + 2}" y="${ry + 23}" width="${barW}" height="5" rx="2.5" fill="${tierColor}" />
      </g>`;
  }).join("");

  // Right panel: Level 1c Pass-1 Empirical Probe Scorecard (11/11 PASS, Gaps A & B closed!)
  const rpX = 652;
  const rpY = 84;
  const rpW = 440;
  const rpH = 550;
  const probeStartY = rpY + 58;
  const probePitch = 42.2;

  const probeRows = LEVEL_1C_PASS1_PROBES.map((p, idx) => {
    const py = probeStartY + idx * probePitch;
    const isGap = p.status === "GAP";
    const isClosedGap = p.id === "p1c_crowd" || p.id === "p1d_basin";
    const accent = isGap ? COLORS.GAP : COLORS.PASS;
    const rowFill = isGap ? "#24121b" : isClosedGap ? "#0d2620" : COLORS.panelAlt;
    const rowStroke = isGap ? "#881337" : isClosedGap ? "#065f46" : COLORS.grid;

    return `
      <g>
        <rect x="${rpX + 12}" y="${py.toFixed(1)}" width="${rpW - 24}" height="36" rx="7" fill="${rowFill}" stroke="${rowStroke}" stroke-width="1.1" />
        <rect x="${rpX + 20}" y="${(py + 8).toFixed(1)}" width="42" height="20" rx="4" fill="${accent}" fill-opacity="0.18" stroke="${accent}" stroke-opacity="0.65" stroke-width="0.9" />
        <text x="${rpX + 41}" y="${(py + 21.5).toFixed(1)}" text-anchor="middle" fill="${accent}" font-family="${FONT_MONO}" font-size="9.5" font-weight="700">${p.status}</text>

        <text x="${rpX + 70}" y="${(py + 15).toFixed(1)}" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="10.8" font-weight="700">${esc(p.probe)} · ${esc(p.title)}</text>
        <text x="${rpX + rpW - 20}" y="${(py + 14.5).toFixed(1)}" text-anchor="end" fill="${isClosedGap ? COLORS.REDUCE : COLORS.textDim}" font-family="${FONT_MONO}" font-size="8.6">${esc(p.tierSummary)}</text>
        <text x="${rpX + 70}" y="${(py + 29).toFixed(1)}" fill="${isClosedGap ? "#a7f3d0" : COLORS.textMuted}" font-family="${FONT_MONO}" font-size="8.7">${esc(p.metricSummary)}</text>
      </g>`;
  }).join("");

  const passCount = LEVEL_1C_PASS1_PROBES.filter((p) => p.status === "PASS").length;
  const gapCount = LEVEL_1C_PASS1_PROBES.filter((p) => p.status === "GAP").length;

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Term by Phenomenon Ablation Causality Matrix and Level 1c Pass-1 Probe Scorecard">
  <rect width="${W}" height="${H}" rx="14" fill="${COLORS.bg}" />

  <!-- Header -->
  <text x="28" y="36" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="19.5" font-weight="700">Causal Ablation Matrix (Level 1c) &amp; Empirical Probe Scorecard (Level 1c Pass 1)</text>
  <text x="28" y="58" fill="${COLORS.textMuted}" font-family="${FONT_SANS}" font-size="12">Every ablated Level-1c term breaks ≥1 phenomenon (zero dead weight, zero T3 rows); Pass-1 closes Gaps A &amp; B, full parity, and Atlas checks</text>

  <!-- Left Panel -->
  <rect x="${lpX}" y="${lpY}" width="${lpW}" height="${lpH}" rx="10" fill="${COLORS.panel}" stroke="${COLORS.border}" stroke-width="1.2" />
  <text x="${lpX + 16}" y="${lpY + 26}" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="13.5" font-weight="700">Level 1c — 7×6 LOO Ablation Causality Matrix</text>
  <text x="${lpX + 16}" y="${lpY + 43}" fill="${COLORS.textMuted}" font-family="${FONT_MONO}" font-size="9.8">Level1cModel (Level 1c) · verified cell-for-cell in formulaRatchet.test.ts</text>

  ${colHeaders}
  <text x="${sumColX + 14}" y="${lpY + 68}" text-anchor="middle" fill="${COLORS.textSec}" font-family="${FONT_SANS}" font-size="10" font-weight="700">Row</text>
  <text x="${sumColX + 14}" y="${lpY + 81}" text-anchor="middle" fill="${COLORS.textMuted}" font-family="${FONT_SANS}" font-size="10" font-weight="700">Sum</text>

  ${matrixRows}

  <rect x="${lpX + 14}" y="${lpY + lpH - 114}" width="${lpW - 28}" height="44" rx="7" fill="${COLORS.panelAlt}" stroke="${COLORS.grid}" stroke-width="1" />
  <text x="${lpX + 26}" y="${lpY + lpH - 96}" fill="${COLORS.textSec}" font-family="${FONT_SANS}" font-size="11" font-weight="600">Unification breadth finding:</text>
  <text x="${lpX + 26}" y="${lpY + lpH - 80}" fill="${COLORS.textMuted}" font-family="${FONT_MONO}" font-size="9.3">All 4 T0 terms + T2 κ_E unify 2–3 phenomena each (κ_E replaces Level 1b&apos;s T3 graft)</text>

  <rect x="${lpX + 14}" y="${lpY + lpH - 60}" width="${lpW - 28}" height="46" rx="7" fill="#0d2620" stroke="${COLORS.REDUCE}" stroke-opacity="0.5" stroke-width="1" />
  <text x="${lpX + 26}" y="${lpY + lpH - 42}" fill="${COLORS.REDUCE}" font-family="${FONT_SANS}" font-size="11" font-weight="700">Pass-1 Zero-Debt Closure:</text>
  <text x="${lpX + 26}" y="${lpY + lpH - 25}" fill="#a7f3d0" font-family="${FONT_MONO}" font-size="9.3">8-ray C^3 occlusion + DeltaPhi + J_auth delete ALL T3 grafts; zero-bias rim breakout = 2.04x</text>

  <!-- Right Panel -->
  <rect x="${rpX}" y="${rpY}" width="${rpW}" height="${rpH}" rx="10" fill="${COLORS.panel}" stroke="${COLORS.border}" stroke-width="1.2" />
  <text x="${rpX + 16}" y="${rpY + 26}" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="13.5" font-weight="700">Level 1c (Pass 1) — Empirical Probe Scorecard</text>
  <text x="${rpX + 16}" y="${rpY + 43}" fill="${COLORS.REDUCE}" font-family="${FONT_MONO}" font-size="9.6">MutableWorldEngine · ${passCount}/${LEVEL_1C_PASS1_PROBES.length} PASS · ${gapCount} GAPs · T3 Debt = 0.0</text>

  ${probeRows}

  <text x="${rpX + 16}" y="${rpY + rpH - 14}" fill="${COLORS.textMuted}" font-family="${FONT_MONO}" font-size="9.2">Highlighted rows = Pass-0 Gaps A &amp; B closed analytically in Pass 1 (0 T3)</text>

  <!-- Footer Legend -->
  <g transform="translate(28, 658)" font-family="${FONT_SANS}" font-size="11" fill="${COLORS.textMuted}">
    <rect x="0" y="-9" width="11" height="11" rx="2.5" fill="${COLORS.T0_PURE_VFE}" />
    <text x="17" y="1" fill="${COLORS.textSec}">T0 Pure VFE</text>

    <rect x="108" y="-9" width="11" height="11" rx="2.5" fill="${COLORS.T1_WORLD_PHYSICS}" />
    <text x="125" y="1" fill="${COLORS.textSec}">T1 World Physics</text>

    <rect x="242" y="-9" width="11" height="11" rx="2.5" fill="${COLORS.T2_EXPLICIT_PRIOR}" />
    <text x="259" y="1" fill="${COLORS.textSec}">T2 Explicit Prior</text>

    <rect x="374" y="-9" width="11" height="11" rx="2.5" fill="${COLORS.T3_GRAFT_DEBT}" />
    <text x="391" y="1" fill="${COLORS.textSec}">T3 Graft Debt</text>

    <text x="1064" y="1" text-anchor="end" fill="${COLORS.textDim}" font-family="${FONT_MONO}" font-size="10">Source: spirit-realm/src/engine/formulaLedger.ts</text>
  </g>
</svg>
`;
}

// ============================================================================
// SVG 3: Provenance Composition & DoF Breakdown Across All 6 Milestones
// ============================================================================
function buildProvenanceTimelineSvg() {
  const W = 1064;
  const H = 626;

  const displayOrder = [
    { id: "level_1a", short: "Level 1a", sub: "Sandbox · BASELINE" },
    { id: "step_a", short: "Step A", sub: "Minimal · REDUCE" },
    { id: "level_1b", short: "Level 1b", sub: "Flocks · EXPAND" },
    { id: "level_2_proto", short: "L2 Proto*", sub: "Side-branch · EXPAND" },
    { id: "level_1c_pass0", short: "Level 1c (P0)", sub: "Bare World · REDUCE" },
    { id: "level_1c_pass1", short: "Level 1c (P1)", sub: "Zero-Debt · REDUCE" },
  ];

  const rows = displayOrder.map((d) => {
    const entry = milestonesById.get(d.id);
    if (!entry) throw new Error(`Missing milestone "${d.id}"`);
    return { ...d, ...entry };
  });

  const lpX = 28;
  const lpY = 86;
  const lpW = 496;
  const lpH = 470;

  const rpX = 540;
  const rpY = 86;
  const rpW = 496;
  const rpH = 470;

  const rowStartY = lpY + 70;
  const rowPitch = 62;
  const barH = 28;

  // Left Panel: Terms stacked bar (generous 154px label column so zero text touches axis)
  const termBarX = lpX + 154;
  const termBarW = 228;
  const maxTerms = 20;

  const termGrid = [0, 5, 10, 15, 20]
    .map((t) => {
      const gx = termBarX + (t / maxTerms) * termBarW;
      return `
        <line x1="${gx.toFixed(1)}" y1="${lpY + 54}" x2="${gx.toFixed(1)}" y2="${lpY + lpH - 28}" stroke="${COLORS.grid}" stroke-width="1" stroke-dasharray="${t === 0 ? "none" : "3 4"}" />
        <text x="${gx.toFixed(1)}" y="${lpY + lpH - 12}" text-anchor="middle" fill="${COLORS.textDim}" font-family="${FONT_MONO}" font-size="10">${t}</text>`;
    })
    .join("");

  // Right Panel: DoF stacked bar
  const dofBarX = rpX + 102;
  const dofBarW = 272;
  const maxDof = 100;

  const dofGrid = [0, 25, 50, 75, 100]
    .map((d) => {
      const gx = dofBarX + (d / maxDof) * dofBarW;
      return `
        <line x1="${gx.toFixed(1)}" y1="${rpY + 54}" x2="${gx.toFixed(1)}" y2="${rpY + rpH - 28}" stroke="${COLORS.grid}" stroke-width="1" stroke-dasharray="${d === 0 ? "none" : "3 4"}" />
        <text x="${gx.toFixed(1)}" y="${rpY + rpH - 12}" text-anchor="middle" fill="${COLORS.textDim}" font-family="${FONT_MONO}" font-size="10">${d}</text>`;
    })
    .join("");

  const leftRowsSvg = rows
    .map((r, idx) => {
      const y = rowStartY + idx * rowPitch;
      const isHighlight = r.id === "level_1c_pass1";
      const totalTerms = r.milestone.terms.length;
      const purityPct = `${(r.score.vfePurityRatio * 100).toFixed(0)}%`;

      let curX = termBarX;
      const segs = TIER_ORDER.map((tier) => {
        const count = r.score.counts[tier];
        if (count <= 0) return "";
        const segW = (count / maxTerms) * termBarW;
        const x = curX;
        curX += segW;
        const label =
          segW >= 10
            ? `<text x="${(x + segW / 2).toFixed(1)}" y="${y + 18}" text-anchor="middle" fill="#090d16" font-family="${FONT_MONO}" font-size="${segW >= 16 ? "10.5" : "9"}" font-weight="800">${count}</text>`
            : "";
        return `
          <rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(2, segW - 1.2).toFixed(1)}" height="${barH}" rx="3" fill="${COLORS[tier]}" />
          ${label}`;
      }).join("");

      return `
        <g>
          ${
            isHighlight
              ? `<rect x="${lpX + 8}" y="${y - 9}" width="${lpW - 16}" height="${barH + 18}" rx="8" fill="${COLORS.REDUCE}" fill-opacity="0.08" stroke="${COLORS.REDUCE}" stroke-opacity="0.4" stroke-width="1" />`
              : ""
          }
          <text x="${lpX + 16}" y="${y + 12}" fill="${isHighlight ? COLORS.REDUCE : COLORS.text}" font-family="${FONT_SANS}" font-size="12" font-weight="700">${esc(r.short)}</text>
          <text x="${lpX + 16}" y="${y + 26}" fill="${r.id === "level_2_proto" ? COLORS.ILLEGAL : COLORS.textDim}" font-family="${FONT_MONO}" font-size="9">${esc(r.sub)}</text>
          ${segs}
          <text x="${termBarX + termBarW + 12}" y="${y + 12}" fill="${COLORS.text}" font-family="${FONT_MONO}" font-size="11" font-weight="700">${totalTerms} terms</text>
          <text x="${termBarX + termBarW + 12}" y="${y + 26}" fill="${COLORS.T1_WORLD_PHYSICS}" font-family="${FONT_MONO}" font-size="10">${purityPct} T0+T1</text>
        </g>`;
    })
    .join("");

  const rightRowsSvg = rows
    .map((r, idx) => {
      const y = rowStartY + idx * rowPitch;
      const isHighlight = r.id === "level_1c_pass1";
      const debt = r.score.graftDebtScore;
      const debtColor =
        debt === 0
          ? COLORS.REDUCE
          : debt <= 8
            ? COLORS.T1_WORLD_PHYSICS
            : debt <= 28
              ? COLORS.EXPAND
              : COLORS.T3_GRAFT_DEBT;

      let curX = dofBarX;
      const segs = TIER_ORDER.map((tier) => {
        const dof = r.score.dofByTier[tier];
        if (dof <= 0) return "";
        const segW = (dof / maxDof) * dofBarW;
        const x = curX;
        curX += segW;
        const label =
          segW >= 10
            ? `<text x="${(x + segW / 2).toFixed(1)}" y="${y + 18}" text-anchor="middle" fill="#090d16" font-family="${FONT_MONO}" font-size="${segW >= 18 ? "10" : "8.5"}" font-weight="800">${dof}</text>`
            : "";
        return `
          <rect x="${x.toFixed(1)}" y="${y}" width="${Math.max(2, segW - 1.2).toFixed(1)}" height="${barH}" rx="3" fill="${COLORS[tier]}" />
          ${label}`;
      }).join("");

      const badgeX = dofBarX + dofBarW + 12;
      const badgeW = 96;

      return `
        <g>
          ${
            isHighlight
              ? `<rect x="${rpX + 8}" y="${y - 9}" width="${rpW - 16}" height="${barH + 18}" rx="8" fill="${COLORS.REDUCE}" fill-opacity="0.08" stroke="${COLORS.REDUCE}" stroke-opacity="0.4" stroke-width="1" />`
              : ""
          }
          <text x="${rpX + 16}" y="${y + 12}" fill="${isHighlight ? COLORS.REDUCE : COLORS.textSec}" font-family="${FONT_SANS}" font-size="11.5" font-weight="700">${esc(r.short)}</text>
          <text x="${rpX + 16}" y="${y + 26}" fill="${COLORS.textDim}" font-family="${FONT_MONO}" font-size="9.8">${r.score.totalDof} DoF</text>
          ${segs}
          <rect x="${badgeX}" y="${y + 2}" width="${badgeW}" height="24" rx="5" fill="${debtColor}" fill-opacity="0.16" stroke="${debtColor}" stroke-opacity="0.6" stroke-width="1" />
          <text x="${badgeX + badgeW / 2}" y="${y + 17.5}" text-anchor="middle" fill="${debtColor}" font-family="${FONT_MONO}" font-size="10.5" font-weight="700">Debt ${fmtExact(debt)}</text>
        </g>`;
    })
    .join("");

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Provenance Composition and Free Constants Breakdown Across Milestones">
  <rect width="${W}" height="${H}" rx="14" fill="${COLORS.bg}" />

  <!-- Header -->
  <text x="28" y="36" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="19.5" font-weight="700">Provenance Composition &amp; Free-Constant (DoF) Collapse Across Milestones</text>
  <text x="28" y="58" fill="${COLORS.textMuted}" font-family="${FONT_SANS}" font-size="12">T3 graft debt collapses from 47.0 (1a) → 26.0 (1b) → 6.0 (1c Pass 0) → 0.0 (1c Pass 1, -100%) while expanding to 13 verified phenomena</text>

  <!-- Left Panel: Terms -->
  <rect x="${lpX}" y="${lpY}" width="${lpW}" height="${lpH}" rx="10" fill="${COLORS.panel}" stroke="${COLORS.border}" stroke-width="1.2" />
  <text x="${lpX + 16}" y="${lpY + 26}" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="13.5" font-weight="700">Dynamical Terms by Tier &amp; VFE Purity</text>
  <text x="${lpX + 16}" y="${lpY + 42}" fill="${COLORS.textMuted}" font-family="${FONT_MONO}" font-size="10">VFE Purity = (|T0| + |T1|) / |Total Terms|</text>

  ${termGrid}
  ${leftRowsSvg}

  <!-- Right Panel: DoF + Graft Debt -->
  <rect x="${rpX}" y="${rpY}" width="${rpW}" height="${rpH}" rx="10" fill="${COLORS.panel}" stroke="${COLORS.border}" stroke-width="1.2" />
  <text x="${rpX + 16}" y="${rpY + 26}" fill="${COLORS.text}" font-family="${FONT_SANS}" font-size="13.5" font-weight="700">Free Constants (DoF) by Tier &amp; Graft Debt Score</text>
  <text x="${rpX + 16}" y="${rpY + 42}" fill="${COLORS.textMuted}" font-family="${FONT_MONO}" font-size="10">Graft Debt = 3·|T3| + 0.5·DoF(T3) · lower is cleaner</text>

  ${dofGrid}
  ${rightRowsSvg}

  <!-- Footer Legend & Notes -->
  <g transform="translate(28, 584)" font-family="${FONT_SANS}" font-size="11">
    ${TIER_ORDER.map((tier, i) => {
      const x = i * 136;
      return `
        <rect x="${x}" y="-9" width="11" height="11" rx="2.5" fill="${COLORS[tier]}" />
        <text x="${x + 17}" y="1" fill="${COLORS.textSec}">${TIER_LABEL[tier]}</text>`;
    }).join("")}
    <text x="1008" y="1" text-anchor="end" fill="${COLORS.ILLEGAL}" font-family="${FONT_MONO}" font-size="9.8">*L2 Proto is an earlier Step-A side-branch (consecutive-EXPAND flagged)</text>
  </g>
  <text x="28" y="608" fill="${COLORS.textDim}" font-family="${FONT_MONO}" font-size="10">Generated directly from spirit-realm/src/engine/formulaLedger.ts via node scripts/generate_formula_visuals.mjs</text>
</svg>
`;
}

// ============================================================================
// Write SVGs & Print Live Audit Summary
// ============================================================================
mkdirSync(ASSETS_DIR, { recursive: true });

const outputs = [
  { file: "formula-pareto-trajectory.svg", svg: buildParetoSvg() },
  { file: "formula-causality-matrix.svg", svg: buildCausalityMatrixSvg() },
  { file: "formula-provenance-timeline.svg", svg: buildProvenanceTimelineSvg() },
];

for (const { file, svg } of outputs) {
  const fullPath = resolve(ASSETS_DIR, file);
  writeFileSync(fullPath, svg, "utf8");
  console.log(`Wrote ${fullPath} (${svg.length} bytes)`);
}

console.log("\n=== Live Formula Ledger Audit Summary ===");
for (const m of HISTORICAL_MILESTONES) {
  const s = scoreMilestone(m);
  console.log(
    `${m.id.padEnd(15)} | phase=${m.phase.padEnd(8)} | T0/1/2/3=${s.counts.T0_PURE_VFE}/${s.counts.T1_WORLD_PHYSICS}/${s.counts.T2_EXPLICIT_PRIOR}/${s.counts.T3_GRAFT_DEBT} | DoF=${String(s.totalDof).padStart(2)} (T3:${String(s.dofByTier.T3_GRAFT_DEBT).padStart(2)}) | Debt=${s.graftDebtScore.toFixed(1).padStart(4)} | C=${s.effectiveComplexity.toFixed(2).padStart(5)} | VFE=${(s.vfePurityRatio * 100).toFixed(1).padStart(4)}% | Grad=${(s.exactGradShare * 100).toFixed(1).padStart(4)}% | Phen=${s.phenomenaCount}`,
  );
}

const l1b = milestonesById.get("level_1b").milestone;
const l1c0 = milestonesById.get("level_1c_pass0").milestone;
const l1c1 = milestonesById.get("level_1c_pass1").milestone;
const l2p = milestonesById.get("level_2_proto").milestone;
console.log("\nRatchet checks:");
console.log("  level_1b -> level_2_proto :", checkStrokeRatchet(l1b, l2p));
console.log("  level_1b -> level_1c_pass0:", checkStrokeRatchet(l1b, l1c0));
console.log("  level_1b -> level_1c_pass1:", checkStrokeRatchet(l1b, l1c1));
console.log("  pass0    -> level_1c_pass1:", checkStrokeRatchet(l1c0, l1c1));
