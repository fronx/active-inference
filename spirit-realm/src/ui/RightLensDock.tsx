import { useCallback, useEffect, useRef, type ReactNode } from "react";
import { beliefVecColor, clamp } from "./colorMap.js";
import type { ContextMenuPos } from "./ContextMenu.js";
import {
  AgencySourceBars,
  FreeEnergyBowlSvg,
  PerceptionVsActionSvg,
} from "./MathDiagrams.js";
import type {
  RealmAgent,
  RealmSnapshot,
  ViewProjection,
} from "./realmTypes.js";

export interface RightDockState {
  belief: boolean;
  tree: boolean;
  mind: boolean;
  forces: boolean;
  errors: boolean;
  bowls: boolean;
}

interface Props {
  snapshot: RealmSnapshot;
  piWorldBase: number;
  selectedIds: number[];
  projection: ViewProjection;
  openSections: RightDockState;
  onToggleSection: (key: keyof RightDockState) => void;
  onSelectAgent: (id: number | null, toggle?: boolean) => void;
  onSelectIds?: (ids: number[]) => void;
  onDragBelief: (agentId: number | null, bx?: number, by?: number) => void;
  onPinBelief?: (agentId: number | null, bx?: number, by?: number) => void;
  onOpenContextMenu?: (menu: ContextMenuPos | null) => void;
  onExpandToMain: (proj: ViewProjection) => void;
  registerPipDraw: (fn: ((snap: RealmSnapshot) => void) | null) => void;
  extraMindContent?: (agent: RealmAgent, isMulti: boolean) => ReactNode;
}

const PIP_W = 266;
const BELIEF_H = 176;
const TREE_H = 164;

function ensureLen(buf: { current: Float64Array }, n: number): Float64Array {
  if (buf.current.length < n) {
    buf.current = new Float64Array(Math.max(n, buf.current.length * 2));
  }
  return buf.current;
}

function drawBeliefPip(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  snap: RealmSnapshot,
  selSet: ReadonlySet<number>,
  focalSelId: number,
  hitX: Float64Array,
  hitY: Float64Array,
) {
  ctx.fillStyle = "#080d18";
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.5;
  const unitR = Math.min(w, h) * 0.38;

  ctx.save();
  ctx.setLineDash([3, 4]);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.24)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, unitR, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = "rgba(148, 163, 184, 0.10)";
  ctx.beginPath();
  ctx.arc(cx, cy, unitR * 0.5, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = snap.binaryActive ? "rgba(251, 113, 133, 0.45)" : "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = snap.binaryActive ? 1.4 : 0.9;
  ctx.beginPath();
  ctx.moveTo(cx - unitR * 1.18, cy);
  ctx.lineTo(cx + unitR * 1.18, cy);
  ctx.stroke();

  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 0.9;
  ctx.beginPath();
  ctx.moveTo(cx, cy - unitR * 1.14);
  ctx.lineTo(cx, cy + unitR * 1.14);
  ctx.stroke();

  for (let k = 0; k < 12; k++) {
    const ang = (k / 12) * Math.PI * 2;
    ctx.fillStyle = beliefVecColor(Math.cos(ang), Math.sin(ang), 0.72);
    ctx.beginPath();
    ctx.arc(
      cx + Math.cos(ang) * (unitR + 4.5),
      cy - Math.sin(ang) * (unitR + 4.5),
      1.8,
      0,
      Math.PI * 2,
    );
    ctx.fill();
  }

  ctx.font = "600 8.5px ui-monospace, SFMono-Regular, monospace";
  ctx.fillStyle = "rgba(148, 163, 184, 0.58)";
  ctx.textAlign = "right";
  ctx.fillText(snap.binaryActive ? "+e₁" : "+b₁", w - 6, cy - 4);
  ctx.textAlign = "left";
  ctx.fillText(snap.binaryActive ? "−e₁" : "−b₁", 6, cy - 4);
  ctx.restore();

  const { agents, edges, metrics } = snap;
  const largeCrowd = agents.length > 160;
  for (let i = 0; i < agents.length; i++) {
    const a = agents[i]!;
    if (!a.alive) continue;
    const jAng = i * 2.3999632;
    const jRad = 2.2 * (0.4 + 0.6 * ((i % 5) / 4));
    hitX[i] = clamp(cx + a.bx * unitR + Math.cos(jAng) * jRad, 10, w - 10);
    hitY[i] = clamp(cy - a.by * unitR + Math.sin(jAng) * jRad, 10, h - 10);
  }

  if (!snap.commCut && (!largeCrowd || (selSet.size > 0 && selSet.size <= 24))) {
    let drawnEdges = 0;
    for (const e of edges) {
      if (e.effWeight < 0.2) continue;
      if (largeCrowd) {
        if (!selSet.has(e.from) && !selSet.has(e.to)) continue;
        if (drawnEdges >= 120) break;
      }
      const aFrom = agents[e.from];
      const aTo = agents[e.to];
      if (!aFrom?.alive || !aTo?.alive) continue;
      ctx.strokeStyle = beliefVecColor(0.5 * (aFrom.bx + aTo.bx), 0.5 * (aFrom.by + aTo.by), 0.14 * e.effWeight);
      ctx.lineWidth = e.isPrimaryBranch ? 1.2 : 0.7;
      ctx.beginPath();
      ctx.moveTo(hitX[e.from]!, hitY[e.from]!);
      ctx.lineTo(hitX[e.to]!, hitY[e.to]!);
      ctx.stroke();
      drawnEdges += 1;
    }
  }

  // Mask tethers for selected/masking agents (subsampled & capped cleanly for large crowds)
  const maskStride = largeCrowd ? 6 : 1;
  let drawnTethers = 0;
  const drawMaskTether = (a: RealmAgent) => {
    const sxP = clamp(cx + a.sx * unitR, 10, w - 10);
    const syP = clamp(cy - a.sy * unitR, 10, h - 10);
    ctx.save();
    ctx.setLineDash([2.5, 2.5]);
    ctx.strokeStyle = "rgba(192, 132, 252, 0.85)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(hitX[a.id]!, hitY[a.id]!);
    ctx.lineTo(sxP, syP);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = beliefVecColor(a.sx, a.sy, 0.95);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(sxP, syP, 3.2, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    drawnTethers += 1;
  };
  if (focalSelId >= 0) {
    const focalAgent = agents[focalSelId];
    if (focalAgent?.alive && focalAgent.maskGap >= 0.16) {
      drawMaskTether(focalAgent);
    }
  }
  for (let i = 0; i < agents.length; i++) {
    const a = agents[i]!;
    if (!a.alive || a.maskGap < 0.16 || a.id === focalSelId) continue;
    if (largeCrowd) {
      if (drawnTethers >= 40) break;
      if (selSet.size > 32 ? i % maskStride !== 0 : i % maskStride !== 0 && !selSet.has(a.id)) {
        continue;
      }
    }
    drawMaskTether(a);
  }

  if (snap.patch.active) {
    const rx = clamp(cx + snap.patch.bx * unitR, 12, w - 12);
    const ry = clamp(cy - snap.patch.by * unitR, 12, h - 12);
    ctx.fillStyle = beliefVecColor(snap.patch.bx, snap.patch.by, 0.96);
    ctx.beginPath();
    ctx.arc(rx, ry, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  const apexPresence = clamp((metrics.hierarchyAsymmetry - 0.18) / 0.22, 0, 1);
  const compactSelCrowd = largeCrowd && selSet.size > 32;
  const dotStride = largeCrowd ? Math.max(1, Math.floor(agents.length / 256)) : 1;
  const compactRingX: number[] = [];
  const compactRingY: number[] = [];
  for (let i = 0; i < agents.length; i++) {
    const a = agents[i]!;
    if (!a.alive) continue;
    const isSel = selSet.has(a.id);
    const isApex = metrics.apexId === a.id && apexPresence > 0.05;
    const isFocal = a.id === focalSelId;
    if (
      largeCrowd &&
      !isFocal &&
      !isApex &&
      i % dotStride !== 0 &&
      !(selSet.size > 0 && selSet.size <= 32 && isSel)
    ) {
      continue;
    }
    const ax = hitX[a.id]!;
    const ay = hitY[a.id]!;
    if (largeCrowd && !isSel && !isApex && !a.hasCustomOverrides && a.maskGap <= 0.16) {
      ctx.fillStyle = beliefVecColor(a.bx, a.by, 0.88);
      ctx.beginPath();
      ctx.arc(ax, ay, 2.1, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    if (compactSelCrowd && isSel && !isFocal && !isApex) {
      ctx.fillStyle = beliefVecColor(a.bx, a.by, 0.94);
      ctx.beginPath();
      ctx.arc(ax, ay, 2.6, 0, Math.PI * 2);
      ctx.fill();
      compactRingX.push(ax);
      compactRingY.push(ay);
      continue;
    }
    const r = isApex ? 5.8 : isSel ? 5.2 : largeCrowd ? 3.0 : 4.0;

    if (a.maskGap > 0.16 && (!largeCrowd || isSel || isApex)) {
      ctx.strokeStyle = "rgba(192, 132, 252, 0.88)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 2.2, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (isApex) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 2.6, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (a.hasCustomOverrides) {
      ctx.setLineDash([2, 2]);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 3.2, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = beliefVecColor(a.bx, a.by, 0.98);
    ctx.beginPath();
    ctx.arc(ax, ay, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = isSel ? "#ffffff" : beliefVecColor(a.sx, a.sy, 0.92);
    ctx.lineWidth = isSel ? 1.8 : 1.05;
    ctx.stroke();
  }
  if (compactRingX.length > 0) {
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let k = 0; k < compactRingX.length; k++) {
      const rx = compactRingX[k]!;
      const ry = compactRingY[k]!;
      ctx.moveTo(rx + 2.6, ry);
      ctx.arc(rx, ry, 2.6, 0, Math.PI * 2);
    }
    ctx.stroke();
  }
}

function drawTreePip(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  snap: RealmSnapshot,
  selectedIds: number[],
  selSet: ReadonlySet<number>,
  focalSelId: number,
  hitX: Float64Array,
  hitY: Float64Array,
) {
  ctx.fillStyle = "#080d18";
  ctx.fillRect(0, 0, w, h);

  const { agents, edges, metrics } = snap;
  const N = agents.length;
  const largeCrowd = N > 160;
  hitX.fill(-999, 0, N);
  hitY.fill(-999, 0, N);
  let maxDepth = 0;
  const byDepth: number[][] = [];
  const isolated: number[] = [];

  for (let i = 0; i < N; i++) {
    const a = agents[i]!;
    if (!a.alive) {
      continue;
    }
    if (a.parentId < 0 && a.inTrust < 0.14 && a.outTrust < 0.18) {
      isolated.push(i);
      continue;
    }
    const d = a.tierDepth;
    if (d > maxDepth) maxDepth = d;
    while (byDepth.length <= d) byDepth.push([]);
    byDepth[d]!.push(i);
  }

  if (maxDepth === 0) {
    const cx = w * 0.5;
    const cy = h * 0.5;
    const ringR = Math.min(w, h) * 0.35;
    const flatMax = largeCrowd ? 64 : N;
    const visibleFlat: number[] = [];
    if (!largeCrowd) {
      for (let i = 0; i < N; i++) {
        if (agents[i]?.alive) visibleFlat.push(i);
      }
    } else {
      const flatPicked = new Set<number>();
      if (metrics.apexId >= 0 && agents[metrics.apexId]?.alive) {
        visibleFlat.push(metrics.apexId);
        flatPicked.add(metrics.apexId);
      }
      if (focalSelId >= 0 && agents[focalSelId]?.alive && !flatPicked.has(focalSelId)) {
        visibleFlat.push(focalSelId);
        flatPicked.add(focalSelId);
      }
      if (selectedIds.length > 0) {
        const selCap = 32;
        const selStep = Math.max(1, Math.floor(selectedIds.length / selCap));
        for (let k = 0; k < selectedIds.length && visibleFlat.length < 34; k += selStep) {
          const id = selectedIds[k]!;
          if (agents[id]?.alive && !flatPicked.has(id)) {
            visibleFlat.push(id);
            flatPicked.add(id);
          }
        }
      }
      const rem = Math.max(1, flatMax - visibleFlat.length);
      const step = Math.max(1, Math.floor(N / rem));
      for (let i = 0; i < N && visibleFlat.length < flatMax; i += step) {
        if (agents[i]?.alive && !flatPicked.has(i)) {
          visibleFlat.push(i);
          flatPicked.add(i);
        }
      }
    }
    const flatCount = Math.max(1, visibleFlat.length);
    for (let k = 0; k < visibleFlat.length; k++) {
      const id = visibleFlat[k]!;
      const ang = (k / flatCount) * Math.PI * 2 - Math.PI * 0.5;
      hitX[id] = cx + Math.cos(ang) * ringR;
      hitY[id] = cy + Math.sin(ang) * ringR;
    }

    if (!snap.commCut && (!largeCrowd || (selSet.size > 0 && selSet.size <= 24))) {
      let flatEdges = 0;
      for (const e of edges) {
        if (hitX[e.from]! < 0 || hitX[e.to]! < 0) continue;
        if (largeCrowd) {
          if (!selSet.has(e.from) && !selSet.has(e.to)) continue;
          if (flatEdges >= 80) break;
        }
        ctx.strokeStyle = beliefVecColor(
          0.5 * (agents[e.from]!.sx + agents[e.to]!.sx),
          0.5 * (agents[e.from]!.sy + agents[e.to]!.sy),
          0.18 * e.weight,
        );
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        ctx.moveTo(hitX[e.from]!, hitY[e.from]!);
        ctx.lineTo(hitX[e.to]!, hitY[e.to]!);
        ctx.stroke();
        flatEdges += 1;
      }
    }

    for (const id of visibleFlat) {
      const a = agents[id]!;
      const isSel = selSet.has(a.id);
      if (a.hasCustomOverrides) {
        ctx.setLineDash([2, 2]);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(hitX[a.id]!, hitY[a.id]!, (isSel ? 5.2 : largeCrowd ? 2.6 : 3.9) + 2.8, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = beliefVecColor(a.bx, a.by, 0.96);
      ctx.beginPath();
      ctx.arc(hitX[a.id]!, hitY[a.id]!, isSel ? 5.2 : largeCrowd ? 2.6 : 3.9, 0, Math.PI * 2);
      ctx.fill();
      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    }

    ctx.font = "500 9px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillStyle = "rgba(148, 163, 184, 0.62)";
    ctx.textAlign = "center";
    ctx.fillText("Flat symmetric web (0 tiers)", cx, cy + 3);
    return;
  }

  const padTop = 20;
  const padBot = isolated.length > 0 ? 32 : 16;
  const usableH = h - padTop - padBot;

  const visibleIds: number[] = [];
  for (let d = 0; d <= maxDepth; d++) {
    const rawRow = byDepth[d] ?? [];
    let row = rawRow;
    if (largeCrowd && rawRow.length > 20) {
      const picked: number[] = [];
      const pickedSet = new Set<number>();
      const rowSel: number[] = [];
      const pushRowId = (id: number) => {
        if (!pickedSet.has(id)) {
          picked.push(id);
          pickedSet.add(id);
        }
      };
      for (const id of rawRow) {
        if (id === metrics.apexId || id === focalSelId) {
          pushRowId(id);
        } else if (selSet.has(id)) {
          rowSel.push(id);
        }
      }
      if (rowSel.length > 0 && picked.length < 20) {
        const selMax = Math.min(12, 20 - picked.length);
        const selStep = Math.max(1, Math.floor(rowSel.length / selMax));
        for (let k = 0; k < rowSel.length && picked.length < 20 && k < selStep * selMax; k += selStep) {
          pushRowId(rowSel[k]!);
        }
      }
      let customKeep = 0;
      for (let k = 0; k < rawRow.length && picked.length < 20 && customKeep < 4; k++) {
        const id = rawRow[k]!;
        if (agents[id]!.hasCustomOverrides && !pickedSet.has(id)) {
          pushRowId(id);
          customKeep += 1;
        }
      }
      const remaining = Math.max(0, 20 - picked.length);
      if (remaining > 0) {
        const step = Math.max(1, Math.floor(rawRow.length / remaining));
        for (let idx = 0; idx < rawRow.length && picked.length < 20; idx += step) {
          pushRowId(rawRow[idx]!);
        }
      }
      row = picked;
    }

    row.sort((ia, ib) => {
      const pa = agents[ia]!.parentId;
      const pb = agents[ib]!.parentId;
      const xa = pa >= 0 && hitX[pa]! > 0 ? hitX[pa]! : agents[ia]!.x * 100 + w * 0.5;
      const xb = pb >= 0 && hitX[pb]! > 0 ? hitX[pb]! : agents[ib]!.x * 100 + w * 0.5;
      return Math.abs(xa - xb) > 1 ? xa - xb : ia - ib;
    });
    const y = padTop + (d / Math.max(1, maxDepth)) * usableH;

    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
    ctx.beginPath();
    ctx.moveTo(22, y);
    ctx.lineTo(w - 8, y);
    ctx.stroke();
    ctx.font = "600 8px ui-monospace, SFMono-Regular, monospace";
    ctx.fillStyle = d === 0 ? "rgba(251, 191, 36, 0.72)" : "rgba(148, 163, 184, 0.48)";
    ctx.textAlign = "left";
    ctx.fillText(`T${d}`, 5, y + 3);
    ctx.restore();

    const count = row.length;
    const span = d === 0 ? Math.min(w - 90, (count - 1) * 42) : Math.min(w - 46, (count - 1) * 24);
    for (let idx = 0; idx < count; idx++) {
      const id = row[idx]!;
      const pa = agents[id]!.parentId;
      const frac = count === 1 ? 0 : idx / (count - 1) - 0.5;
      if (d >= 2 && count <= 2 && pa >= 0 && hitX[pa]! > 0) {
        const off = count === 1 ? 0 : idx === 0 ? -16 : 16;
        hitX[id] = clamp(hitX[pa]! + off, 26, w - 12);
      } else {
        hitX[id] = clamp(w * 0.52 + frac * span, 26, w - 12);
      }
      hitY[id] = y;
      visibleIds.push(id);
    }
  }

  const visIso = largeCrowd && isolated.length > 16 ? isolated.slice(0, 16) : isolated;
  for (let k = 0; k < visIso.length; k++) {
    const id = visIso[k]!;
    const frac = visIso.length === 1 ? 0 : k / (visIso.length - 1) - 0.5;
    hitX[id] = clamp(w * 0.52 + frac * Math.min(w - 60, (visIso.length - 1) * 28), 26, w - 12);
    hitY[id] = h - 13;
    visibleIds.push(id);
  }

  if (!snap.commCut) {
    for (const e of edges) {
      if (!e.isPrimaryBranch) continue;
      if (hitX[e.from]! < 0 || hitX[e.to]! < 0) continue;
      const parent = agents[e.to]!;
      const child = agents[e.from]!;
      const px = hitX[e.to]!;
      const py = hitY[e.to]!;
      const cx = hitX[e.from]!;
      const cy = hitY[e.from]!;
      const midY = py + (cy - py) * 0.55;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.bezierCurveTo(px, midY, cx, midY, cx, cy);
      ctx.strokeStyle =
        child.maskGap > 0.16
          ? "rgba(192, 132, 252, 0.82)"
          : beliefVecColor(parent.sx, parent.sy, parent.tierDepth === 0 ? 0.8 : 0.58);
      ctx.lineWidth = parent.tierDepth === 0 ? 2.0 : largeCrowd ? 0.9 : 1.2;
      ctx.stroke();
    }
  }

  const apexPresence = clamp((metrics.hierarchyAsymmetry - 0.18) / 0.22, 0, 1);
  for (const id of visibleIds) {
    const a = agents[id]!;
    const ax = hitX[id]!;
    const ay = hitY[id]!;
    if (ax < 0) continue;
    const isSel = selSet.has(a.id);
    const isApex = metrics.apexId === a.id && apexPresence > 0.05;
    const r = isApex ? (largeCrowd ? 4.4 : 5.8) : isSel ? (largeCrowd ? 4.0 : 5.1) : largeCrowd ? 2.6 : 3.9;

    if (a.maskGap > 0.16 && (!largeCrowd || isSel || isApex)) {
      ctx.strokeStyle = "rgba(192, 132, 252, 0.88)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 2.2, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (isApex) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 2.6, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (a.hasCustomOverrides) {
      ctx.setLineDash([2, 2]);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 3.2, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = beliefVecColor(a.bx, a.by, 0.98);
    ctx.beginPath();
    ctx.arc(ax, ay, r, 0, Math.PI * 2);
    ctx.fill();
    if (!largeCrowd || isSel || isApex) {
      ctx.strokeStyle = isSel ? "#ffffff" : beliefVecColor(a.sx, a.sy, 0.92);
      ctx.lineWidth = isSel ? 1.7 : 1.0;
      ctx.stroke();
    }
  }
}

export function RightLensDock({
  snapshot,
  piWorldBase,
  selectedIds,
  projection,
  openSections,
  onToggleSection,
  onSelectAgent,
  onSelectIds,
  onDragBelief,
  onPinBelief,
  onOpenContextMenu,
  onExpandToMain,
  registerPipDraw,
  extraMindContent,
}: Props) {
  const beliefCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const treeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const beliefHitX = useRef(new Float64Array(64));
  const beliefHitY = useRef(new Float64Array(64));
  const treeHitX = useRef(new Float64Array(64));
  const treeHitY = useRef(new Float64Array(64));
  const draggingPipIdRef = useRef<number | null>(null);
  const pendingPipRef = useRef<{ x: number; y: number; hitId: number | null; dragId: number } | null>(
    null,
  );
  const frameModRef = useRef(0);
  const selSetCacheRef = useRef<{ ids: number[]; set: Set<number> }>({ ids: [], set: new Set() });
  const lastDrawnPipRef = useRef<{
    snap: RealmSnapshot | null;
    selIds: number[] | null;
    bOpen: boolean;
    tOpen: boolean;
  }>({ snap: null, selIds: null, bOpen: false, tOpen: false });
  const uiRef = useRef({
    selectedIds,
    beliefOpen: openSections.belief,
    treeOpen: openSections.tree,
  });

  uiRef.current = {
    selectedIds,
    beliefOpen: openSections.belief,
    treeOpen: openSections.tree,
  };

  const drawPipsNow = useCallback((snap: RealmSnapshot) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { selectedIds: selIds, beliefOpen: bOpen, treeOpen: tOpen } = uiRef.current;
    lastDrawnPipRef.current = { snap, selIds, bOpen, tOpen };
    if (selSetCacheRef.current.ids !== selIds) {
      selSetCacheRef.current = { ids: selIds, set: new Set(selIds) };
    }
    const selSet = selSetCacheRef.current.set;
    const focalSelId = selIds.length > 0 ? selIds[selIds.length - 1]! : -1;
    const bHX = ensureLen(beliefHitX, snap.agents.length);
    const bHY = ensureLen(beliefHitY, snap.agents.length);
    const tHX = ensureLen(treeHitX, snap.agents.length);
    const tHY = ensureLen(treeHitY, snap.agents.length);

    if (bOpen && beliefCanvasRef.current) {
      const c = beliefCanvasRef.current;
      const tw = Math.round(PIP_W * dpr);
      const th = Math.round(BELIEF_H * dpr);
      if (c.width !== tw || c.height !== th) {
        c.width = tw;
        c.height = th;
      }
      const ctx = c.getContext("2d", { alpha: false });
      if (ctx) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawBeliefPip(ctx, PIP_W, BELIEF_H, snap, selSet, focalSelId, bHX, bHY);
      }
    }

    if (tOpen && treeCanvasRef.current) {
      const c = treeCanvasRef.current;
      const tw = Math.round(PIP_W * dpr);
      const th = Math.round(TREE_H * dpr);
      if (c.width !== tw || c.height !== th) {
        c.width = tw;
        c.height = th;
      }
      const ctx = c.getContext("2d", { alpha: false });
      if (ctx) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawTreePip(ctx, PIP_W, TREE_H, snap, selIds, selSet, focalSelId, tHX, tHY);
      }
    }
  }, []);

  const drawPips = useCallback(
    (snap: RealmSnapshot) => {
      const mod = snap.agents.length > 160 ? 3 : 2;
      frameModRef.current = (frameModRef.current + 1) % mod;
      if (frameModRef.current !== 0) return;
      drawPipsNow(snap);
    },
    [drawPipsNow],
  );

  useEffect(() => {
    registerPipDraw(drawPips);
    return () => registerPipDraw(null);
  }, [drawPips, registerPipDraw]);

  useEffect(() => {
    const prev = lastDrawnPipRef.current;
    if (
      prev.snap === snapshot &&
      prev.selIds === selectedIds &&
      prev.bOpen === openSections.belief &&
      prev.tOpen === openSections.tree
    ) {
      return;
    }
    drawPipsNow(snapshot);
  }, [drawPipsNow, snapshot, selectedIds, openSections.belief, openSections.tree]);

  const canvasCoords = (e: React.MouseEvent<HTMLCanvasElement>, w: number, h: number) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return [
      ((e.clientX - rect.left) / Math.max(1, rect.width)) * w,
      ((e.clientY - rect.top) / Math.max(1, rect.height)) * h,
    ] as const;
  };

  const hitAgentOnPip = (x: number, y: number, hitX: Float64Array, hitY: Float64Array): number | null => {
    let best: number | null = null;
    let bestD = 12;
    for (let i = 0; i < snapshot.agents.length; i++) {
      const a = snapshot.agents[i];
      if (!a?.alive) continue;
      const d = Math.hypot(x - (hitX[i] ?? -999), y - (hitY[i] ?? -999));
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  };

  const handleBeliefPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button === 2) return;
    const [x, y] = canvasCoords(e, PIP_W, BELIEF_H);
    const hitId = hitAgentOnPip(x, y, beliefHitX.current, beliefHitY.current);
    const curFocal = selectedIds.length > 0 ? selectedIds[selectedIds.length - 1]! : snapshot.focalId;
    if (hitId === null) {
      if (selectedIds.length > 0) {
        e.currentTarget.setPointerCapture(e.pointerId);
        draggingPipIdRef.current = curFocal;
        const unitR = Math.min(PIP_W, BELIEF_H) * 0.38;
        const bx = clamp((x - PIP_W * 0.5) / unitR, -1.1, 1.1);
        const by = clamp(-(y - BELIEF_H * 0.5) / unitR, -1.1, 1.1);
        onDragBelief(curFocal, bx, by);
      }
      return;
    }
    if (hitId === curFocal) {
      e.currentTarget.setPointerCapture(e.pointerId);
      draggingPipIdRef.current = hitId;
      return;
    }
    e.currentTarget.setPointerCapture(e.pointerId);
    pendingPipRef.current = { x, y, hitId, dragId: hitId };
  };

  const handleBeliefPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const [x, y] = canvasCoords(e, PIP_W, BELIEF_H);
    if (pendingPipRef.current && draggingPipIdRef.current === null) {
      const p = pendingPipRef.current;
      if (Math.hypot(x - p.x, y - p.y) > 4) {
        pendingPipRef.current = null;
        draggingPipIdRef.current = p.dragId;
        onSelectAgent(p.dragId, false);
      }
    }
    if (draggingPipIdRef.current !== null) {
      const unitR = Math.min(PIP_W, BELIEF_H) * 0.38;
      const bx = clamp((x - PIP_W * 0.5) / unitR, -1.1, 1.1);
      const by = clamp(-(y - BELIEF_H * 0.5) / unitR, -1.1, 1.1);
      onDragBelief(draggingPipIdRef.current, bx, by);
    }
  };

  const handleBeliefPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    if (pendingPipRef.current) {
      const { hitId } = pendingPipRef.current;
      pendingPipRef.current = null;
      if (hitId !== null) onSelectAgent(hitId, e.shiftKey || e.metaKey || e.ctrlKey);
      return;
    }
    if (draggingPipIdRef.current !== null) {
      draggingPipIdRef.current = null;
      onDragBelief(null);
    }
  };

  const handleTreeClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const [x, y] = canvasCoords(e, PIP_W, TREE_H);
    const hitId = hitAgentOnPip(x, y, treeHitX.current, treeHitY.current);
    onSelectAgent(hitId, e.shiftKey || e.metaKey || e.ctrlKey);
  };

  const handlePipContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    onOpenContextMenu?.({ x: e.clientX, y: e.clientY });
  };

  const selectedAgents = selectedIds
    .map((id) => snapshot.agents[id])
    .filter((ag): ag is RealmAgent => Boolean(ag && ag.alive));
  const isMulti = selectedAgents.length > 1;
  const primaryId = selectedAgents.length > 0 ? selectedAgents[selectedAgents.length - 1]!.id : null;
  const focalAgent =
    (primaryId !== null ? snapshot.agents[primaryId] : snapshot.agents[snapshot.focalId]) ??
    snapshot.agents[0];
  if (!focalAgent) return null;

  const editTargets = selectedAgents.length > 0 ? selectedAgents : [focalAgent];
  const a = focalAgent;
  const m = snapshot.metrics;
  const isApex = m.apexId === a.id && m.hierarchyAsymmetry > 0.19;
  const beliefOnMain = projection === "belief";
  const treeOnMain = projection === "tree";

  // Incoming & outgoing trust lists for focal agent (only when Mind inspector is open)
  const N = snapshot.agents.length;
  const outgoing: Array<{ id: number; w: number; logRatio: number }> = [];
  const incoming: Array<{ id: number; w: number; asym: number }> = [];
  if (openSections.mind && !snapshot.commCut && !isMulti) {
    for (let j = 0; j < N; j++) {
      if (j === a.id) continue;
      const other = snapshot.agents[j];
      if (!other?.alive) continue;
      const wOut = snapshot.W[a.id * N + j] ?? 0;
      const wIn = snapshot.W[j * N + a.id] ?? 0;
      if (wOut > 0.16) {
        outgoing.push({
          id: j,
          w: wOut,
          logRatio: Math.log(Math.max(1e-4, a.sigma2) / Math.max(1e-4, other.sigma2)),
        });
      }
      if (wIn > 0.16) {
        incoming.push({ id: j, w: wIn, asym: wIn - wOut });
      }
    }
    outgoing.sort((x, y) => y.w - x.w);
    incoming.sort((x, y) => y.w - x.w);
  }

  const tagPrefix =
    a.groupTag === "cult"
      ? "Cult · "
      : a.groupTag === "mainstream"
        ? "Mainstream · "
        : a.groupTag === "outsider"
          ? "Outsider · "
          : "";
  const roleSummary = isApex
    ? `${tagPrefix}Self-Made Leader (Lowest σ²)`
    : a.maskGap > 0.16
      ? `${tagPrefix}Masking (Inner b ≠ Outer Speech s)`
      : a.inTrust < 0.14 && a.outTrust < 0.18
        ? `${tagPrefix}Independent / Outside Cluster`
        : a.tierDepth === 1
          ? `${tagPrefix}Middle Tier (Relays Up & Down)`
          : a.tierDepth >= 2
            ? `${tagPrefix}Outer Tier · Defers Up`
            : `${tagPrefix}Egalitarian Peer`;

  const maxForce = Math.max(0.5, ...snapshot.focalForces.map((f) => f.mag));

  return (
    <aside className="sr-right-dock" aria-label="Views and Active Inference Lenses">
      {/* 1. Always-Live Belief Space PiP */}
      <section className={`sr-pip-card${openSections.belief ? " open" : ""}`}>
        <div className="sr-pip-head">
          <button
            type="button"
            className="sr-pip-toggle"
            onClick={() => onToggleSection("belief")}
            aria-expanded={openSections.belief}
          >
            <span className="sr-pip-caret">{openSections.belief ? "▾" : "▸"}</span>
            <strong>Belief Space</strong>
            <span className="sr-pip-sub">b ∈ ℝ²</span>
          </button>
          <button
            type="button"
            className={`sr-pip-expand${beliefOnMain ? " active" : ""}`}
            onClick={() => onExpandToMain(beliefOnMain ? "space" : "belief")}
            title={
              beliefOnMain
                ? "Return main canvas to Interaction Space"
                : "Expand Belief Space onto main canvas"
            }
          >
            {beliefOnMain ? "Main ✓" : "⤢"}
          </button>
        </div>
        {openSections.belief && (
          <div className="sr-pip-body">
            <canvas
              ref={beliefCanvasRef}
              className="sr-pip-canvas draggable-belief"
              style={{ width: "100%", height: BELIEF_H }}
              onPointerDown={handleBeliefPointerDown}
              onPointerMove={handleBeliefPointerMove}
              onPointerUp={handleBeliefPointerUp}
              onPointerCancel={handleBeliefPointerUp}
              onContextMenu={handlePipContextMenu}
            />
            <div className="sr-pip-caption">
              <span>
                {selectedIds.length > 0
                  ? "drag to move the selected belief · click a dot to switch"
                  : "drag a dot to move its belief"}
              </span>
              <span>violet = mask s</span>
            </div>
          </div>
        )}
      </section>

      {/* 2. Live Emergent Tree PiP */}
      <section className={`sr-pip-card${openSections.tree ? " open" : ""}`}>
        <div className="sr-pip-head">
          <button
            type="button"
            className="sr-pip-toggle"
            onClick={() => onToggleSection("tree")}
            aria-expanded={openSections.tree}
          >
            <span className="sr-pip-caret">{openSections.tree ? "▾" : "▸"}</span>
            <strong>Emergent Tree</strong>
            <span className="sr-pip-sub" title="What is measured in the group right now">
              {m.regimeLabel}
            </span>
          </button>
          <button
            type="button"
            className={`sr-pip-expand${treeOnMain ? " active" : ""}`}
            onClick={() => onExpandToMain(treeOnMain ? "space" : "tree")}
            title={
              treeOnMain
                ? "Return main canvas to Interaction Space"
                : "Expand Tree View onto main canvas"
            }
          >
            {treeOnMain ? "Main ✓" : "⤢"}
          </button>
        </div>
        {openSections.tree && (
          <div className="sr-pip-body">
            <canvas
              ref={treeCanvasRef}
              className="sr-pip-canvas"
              style={{ width: "100%", height: TREE_H }}
              onClick={handleTreeClick}
              onContextMenu={handlePipContextMenu}
            />
            <div className="sr-pip-caption">
              <span>y = Wᵢⱼ deference tier</span>
              <span>read-only · zero physics</span>
            </div>
          </div>
        )}
      </section>

      {/* 3. Selected / Focal Mind Inspector */}
      <section className={`sr-pip-card${openSections.mind ? " open" : ""}`}>
        <div className="sr-pip-head">
          <button
            type="button"
            className="sr-pip-toggle"
            onClick={() => onToggleSection("mind")}
            aria-expanded={openSections.mind}
          >
            <span className="sr-pip-caret">{openSections.mind ? "▾" : "▸"}</span>
            {isMulti ? (
              <>
                <span className="sr-ctx-swatches">
                  {selectedAgents.slice(0, 4).map((ag) => (
                    <i key={ag.id} style={{ background: beliefVecColor(ag.bx, ag.by, 1) }} />
                  ))}
                </span>
                <strong>{selectedAgents.length} Agents</strong>
                <span className="sr-pip-sub">Batch edit</span>
              </>
            ) : (
              <>
                <span
                  className="sr-mind-swatch"
                  style={{
                    width: 9,
                    height: 9,
                    background: beliefVecColor(a.bx, a.by, 1),
                    borderColor: beliefVecColor(a.sx, a.sy, 1),
                  }}
                />
                <strong>Agent #{a.id}</strong>
                <span className="sr-pip-sub">
                  {primaryId !== null ? `Tier ${a.tierDepth}` : "Click any node"}
                </span>
              </>
            )}
          </button>
          {selectedIds.length > 0 && (
            <button
              type="button"
              className="sr-pip-expand"
              onClick={() => (onSelectIds ? onSelectIds([]) : onSelectAgent(null, false))}
              title="Clear selection"
            >
              ×
            </button>
          )}
        </div>
        {openSections.mind && (
          <div className="sr-pip-content">
            <div className="sr-status-pill">
              {isMulti ? `Multi-Selection (${selectedAgents.length} agents · tune below)` : roleSummary}
            </div>
            <div className="sr-compact-strip">
              <div>
                <span>‖b‖</span>
                <strong style={{ color: beliefVecColor(a.bx, a.by, 1) }}>
                  {(
                    editTargets.reduce((s, ag) => s + Math.hypot(ag.bx, ag.by), 0) /
                    editTargets.length
                  ).toFixed(2)}
                </strong>
              </div>
              <div>
                <span>σ²</span>
                <strong style={{ color: a.sigma2 > 0.35 ? "#38bdf8" : "#fbbf24" }}>
                  {(editTargets.reduce((s, ag) => s + ag.sigma2, 0) / editTargets.length).toFixed(2)}
                </strong>
              </div>
              <div>
                <span>Auth</span>
                <strong style={{ color: "#fcd34d" }}>
                  {Math.round(
                    (editTargets.reduce((s, ag) => s + ag.authority, 0) / editTargets.length) * 100,
                  )}
                  %
                </strong>
              </div>
              <div>
                <span>F</span>
                <strong style={{ color: "#e2e8f0" }}>
                  {(editTargets.reduce((s, ag) => s + ag.freeEnergy, 0) / editTargets.length).toFixed(2)}
                </strong>
              </div>
            </div>

            {!isMulti && (
              <>
                <div className="sr-stat-grid">
                  <div>
                    <span>Others Trust Me</span>
                    <strong style={{ color: "#fbbf24" }}>{Math.round(a.inTrust * 100)}%</strong>
                  </div>
                  <div>
                    <span>I Defer</span>
                    <strong style={{ color: "#38bdf8" }}>{Math.round(a.outTrust * 100)}%</strong>
                  </div>
                  <div>
                    <span>Openness (g)</span>
                    <strong style={{ color: a.gate > 0.55 ? "#6ee7b7" : "#94a3b8" }}>
                      {Math.round(a.gate * 100)}%
                    </strong>
                  </div>
                  <div>
                    <span>{a.maskGap > 0.16 ? "Mask Split" : "Agency"}</span>
                    <strong style={{ color: a.maskGap > 0.16 ? "#c084fc" : "#34d399" }}>
                      {a.maskGap > 0.16
                        ? `${Math.round(a.maskGap * 100)}%`
                        : `${Math.round(a.empowerment * 100)}%`}
                    </strong>
                  </div>
                </div>

                {extraMindContent ? extraMindContent(a, isMulti) : <AgencySourceBars agent={a} />}

                <div className="sr-trust-list">
                  <div className="sr-pip-mini-label">Who I Listen To (Wᵢⱼ)</div>
                  {outgoing.slice(0, 3).map((it) => (
                    <button
                      key={`out-${it.id}`}
                      type="button"
                      className="sr-trust-row"
                      onClick={() => onSelectAgent(it.id, false)}
                    >
                      <span>{a.parentId === it.id ? "★ " : "→ "}Agent #{it.id}</span>
                      <span className="sr-mono">
                        W {it.w.toFixed(2)} · ln {it.logRatio >= 0 ? "+" : ""}
                        {it.logRatio.toFixed(1)}
                      </span>
                    </button>
                  ))}
                  {outgoing.length === 0 && (
                    <div className="sr-slider-hint">No trusted outgoing links (isolated).</div>
                  )}
                </div>

                <div className="sr-trust-list">
                  <div className="sr-pip-mini-label">Who Listens To Me (Wⱼᵢ)</div>
                  {incoming.slice(0, 3).map((it) => (
                    <button
                      key={`in-${it.id}`}
                      type="button"
                      className="sr-trust-row"
                      onClick={() => onSelectAgent(it.id, false)}
                    >
                      <span>← Agent #{it.id}</span>
                      <span
                        className="sr-mono"
                        style={{ color: it.asym > 0.12 ? "#fcd34d" : "#94a3b8" }}
                      >
                        W {it.w.toFixed(2)} ({it.asym >= 0 ? "+" : ""}
                        {it.asym.toFixed(2)})
                      </span>
                    </button>
                  ))}
                  {incoming.length === 0 && (
                    <div className="sr-slider-hint">No incoming deference links.</div>
                  )}
                </div>
              </>
            )}
          </div>
        )}
      </section>

      {/* 4. Forces (-∇F) */}
      <section className={`sr-pip-card${openSections.forces ? " open active-overlay" : ""}`}>
        <div className="sr-pip-head">
          <button
            type="button"
            className="sr-pip-toggle"
            onClick={() => onToggleSection("forces")}
            aria-expanded={openSections.forces}
          >
            <span className="sr-pip-caret">{openSections.forces ? "▾" : "▸"}</span>
            <strong>Forces</strong>
            <span className="sr-pip-sub">−∇F arrows</span>
          </button>
          <span className={`sr-pip-badge${openSections.forces ? " live" : ""}`}>
            {openSections.forces ? "LIVE" : "OFF"}
          </span>
        </div>
        {openSections.forces && (
          <div className="sr-pip-content">
            {snapshot.focalForces.map((row) => (
              <div key={row.id} className="sr-meter">
                <div className="sr-meter-head">
                  <span>{row.label}</span>
                  <span className="sr-mono">{row.mag.toFixed(2)}</span>
                </div>
                <div className="sr-meter-track">
                  <div
                    className="sr-meter-fill"
                    style={{
                      width: `${Math.min(100, (row.mag / maxForce) * 100)}%`,
                      background: row.color,
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* 5. Error Pipes */}
      <section className={`sr-pip-card${openSections.errors ? " open active-overlay" : ""}`}>
        <div className="sr-pip-head">
          <button
            type="button"
            className="sr-pip-toggle"
            onClick={() => onToggleSection("errors")}
            aria-expanded={openSections.errors}
          >
            <span className="sr-pip-caret">{openSections.errors ? "▾" : "▸"}</span>
            <strong>Error Pipes</strong>
            <span className="sr-pip-sub">ξ = Π‖ε‖</span>
          </button>
          <span className={`sr-pip-badge${openSections.errors ? " live" : ""}`}>
            {openSections.errors ? "LIVE" : "OFF"}
          </span>
        </div>
        {openSections.errors && (
          <div className="sr-pip-content">
            {snapshot.focalErrors.map((row) => (
              <div key={row.label} className="sr-meter">
                <div className="sr-meter-head">
                  <span>{row.label}</span>
                  <span className="sr-mono">{row.val.toFixed(2)}</span>
                </div>
                <div className="sr-meter-track">
                  <div
                    className="sr-meter-fill"
                    style={{
                      width: `${Math.min(100, row.val * 24)}%`,
                      background: row.color,
                    }}
                  />
                </div>
              </div>
            ))}
            <p className="sr-gate-note">
              <strong>Predictive Silence:</strong> agreeing edges fade dark while prediction errors
              glow orange on the canvas.
            </p>
          </div>
        )}
      </section>

      {/* 6. Energy Bowls (F) */}
      <section className={`sr-pip-card${openSections.bowls ? " open" : ""}`}>
        <div className="sr-pip-head">
          <button
            type="button"
            className="sr-pip-toggle"
            onClick={() => onToggleSection("bowls")}
            aria-expanded={openSections.bowls}
          >
            <span className="sr-pip-caret">{openSections.bowls ? "▾" : "▸"}</span>
            <strong>Energy Bowls</strong>
            <span className="sr-pip-sub">F(b) · #{a.id}</span>
          </button>
        </div>
        {openSections.bowls && (
          <div className="sr-pip-content">
            <FreeEnergyBowlSvg
              agent={a}
              snapshot={snapshot}
              piWorldBase={piWorldBase}
              mode="competing"
              interactive={Boolean(onPinBelief)}
              selectedCount={selectedAgents.length}
              onPinBelief={onPinBelief}
              onFocusAgent={(id) => onSelectAgent(id, false)}
            />
            <PerceptionVsActionSvg agent={a} snapshot={snapshot} />
          </div>
        )}
      </section>
    </aside>
  );
}
