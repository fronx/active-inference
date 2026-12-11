import { useCallback, useEffect, useRef } from "react";
import {
  beliefVecColor,
  beliefVecRGB,
  clamp,
  FIELD_N,
  hasCustomAgentOverrides,
  type AgentContextAction,
  type AgentOverridePatch,
  type FieldAgent,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";
import type { ViewProjection } from "./FieldCanvas";
import type { ContextMenuState } from "./NodeContextMenu";
import {
  EfePolicyBars,
  FreeEnergyBowlSvg,
  PerceptionVsActionSvg,
} from "./MathDiagrams";

export interface RightDockState {
  belief: boolean;
  tree: boolean;
  mind: boolean;
  forces: boolean;
  errors: boolean;
  bowls: boolean;
}

interface Props {
  snapshot: FieldSnapshot;
  params: FieldParams;
  W: Float64Array;
  selectedIds: number[];
  projection: ViewProjection;
  openSections: RightDockState;
  onToggleSection: (key: keyof RightDockState) => void;
  onSelectAgent: (id: number | null, toggle?: boolean) => void;
  onSelectIds?: (ids: number[]) => void;
  onDragBelief: (agentId: number | null, bx?: number, by?: number) => void;
  onDragInfluenceBelief?: (id: number, bx: number, by: number) => void;
  onRemoveInfluence?: (id: number) => void;
  onSetAgentsOverrides?: (ids: number[], patch: AgentOverridePatch) => void;
  onApplyAgentAction?: (ids: number[], action: AgentContextAction) => void;
  onOpenContextMenu?: (menu: ContextMenuState | null) => void;
  onExpandToMain: (proj: ViewProjection) => void;
  registerPipDraw: (fn: ((snap: FieldSnapshot, p: FieldParams) => void) | null) => void;
}

const PIP_W = 266;
const BELIEF_H = 176;
const TREE_H = 164;

function drawBeliefPip(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  snap: FieldSnapshot,
  params: FieldParams,
  selectedIds: number[],
  hitX: Float64Array,
  hitY: Float64Array,
  infHits: Array<{ id: number; x: number; y: number }>,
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

  ctx.strokeStyle =
    params.binaryPrior > 0.35 ? "rgba(251, 113, 133, 0.45)" : "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = params.binaryPrior > 0.35 ? 1.4 : 0.9;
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
  ctx.fillText(params.binaryPrior > 0.35 ? "+e₁" : "+b₁", w - 6, cy - 4);
  ctx.textAlign = "left";
  ctx.fillText(params.binaryPrior > 0.35 ? "−e₁" : "−b₁", 6, cy - 4);
  ctx.textAlign = "center";
  ctx.fillText("+b₂", cx, 11);
  ctx.restore();

  const { agents, edges, metrics, beacon, worldCitizens, influences } = snap;
  const N = agents.length;
  infHits.length = 0;

  // Ambient everyday world passersby in the moderate middle ring (||b|| ~ 0.42)
  const worldAlpha = clamp((params.realityExposure - 0.06) / 0.35, 0, 1);
  if (worldAlpha > 0.04 && worldCitizens.length > 0) {
    ctx.save();
    for (const wc of worldCitizens) {
      const wx = clamp(cx + wc.bx * unitR, 8, w - 8);
      const wy = clamp(cy - wc.by * unitR, 8, h - 8);
      ctx.fillStyle = beliefVecColor(wc.bx, wc.by, 0.28 * worldAlpha);
      ctx.beginPath();
      ctx.arc(wx, wy, 2.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = `rgba(203, 213, 225, ${0.38 * worldAlpha})`;
      ctx.lineWidth = 0.85;
      ctx.stroke();
    }
    ctx.restore();
  }

  for (let i = 0; i < N; i++) {
    const a = agents[i];
    const jAng = i * 2.3999632;
    const jRad = 2.6 * (0.4 + 0.6 * ((i % 5) / 4));
    hitX[i] = clamp(cx + a.bx * unitR + Math.cos(jAng) * jRad, 10, w - 10);
    hitY[i] = clamp(cy - a.by * unitR + Math.sin(jAng) * jRad, 10, h - 10);
  }

  for (const e of edges) {
    if (!e.isPrimaryBranch) continue;
    const child = agents[e.from];
    ctx.strokeStyle =
      child.maskGap > 0.18
        ? "rgba(192, 132, 252, 0.52)"
        : beliefVecColor(agents[e.to].sx, agents[e.to].sy, 0.28);
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    ctx.moveTo(hitX[e.to], hitY[e.to]);
    ctx.lineTo(hitX[e.from], hitY[e.from]);
    ctx.stroke();
  }

  if (beacon.active && beacon.strength > 0.04) {
    if (beacon.mode === "reality") {
      const rx = clamp(cx + beacon.targetBx * unitR, 12, w - 12);
      const ry = clamp(cy - beacon.targetBy * unitR, 12, h - 12);
      const [tr, tg, tb] = beliefVecRGB(beacon.targetBx, beacon.targetBy);
      ctx.save();
      ctx.setLineDash([2.5, 2.5]);
      ctx.strokeStyle = "rgba(226, 232, 240, 0.7)";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.arc(rx, ry, 11, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = `rgb(${tr}, ${tg}, ${tb})`;
      ctx.beginPath();
      ctx.arc(rx, ry, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    } else {
      const px = clamp(cx + beacon.predBx * unitR, 12, w - 12);
      const py = clamp(cy - beacon.predBy * unitR, 12, h - 12);
      const [pr, pg, pb] = beliefVecRGB(beacon.predBx, beacon.predBy);
      const isRivalLeader = metrics.predFollowersCount > 0 && !beacon.predConverted;
      for (const ag of agents) {
        if (!ag.alive || !ag.followsPredator) continue;
        ctx.strokeStyle = "rgba(251, 146, 60, 0.72)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(hitX[ag.id], hitY[ag.id]);
        ctx.stroke();
      }
      ctx.save();
      ctx.translate(px, py);
      ctx.beginPath();
      ctx.moveTo(7.5, 0);
      ctx.lineTo(-5, -5);
      ctx.lineTo(-2, 0);
      ctx.lineTo(-5, 5);
      ctx.closePath();
      ctx.fillStyle = `rgb(${pr}, ${pg}, ${pb})`;
      ctx.fill();
      ctx.strokeStyle = beacon.predConverted ? "#6ee7b7" : isRivalLeader ? "#fbbf24" : "#fb923c";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }
  }

  // Live dashed violet PIMO tethers: private b_i -> public mask s_i
  for (const a of agents) {
    if (!a.alive || a.maskGap < 0.14) continue;
    const sxP = clamp(cx + a.sx * unitR, 10, w - 10);
    const syP = clamp(cy - a.sy * unitR, 10, h - 10);
    ctx.save();
    ctx.setLineDash([2.5, 2.5]);
    ctx.strokeStyle = "rgba(192, 132, 252, 0.85)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(hitX[a.id], hitY[a.id]);
    ctx.lineTo(sxP, syP);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = beliefVecColor(a.sx, a.sy, 0.95);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(sxP, syP, 3.3, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  const apexPresence = clamp((metrics.hierarchyAsymmetry - 0.18) / 0.22, 0, 1);
  const selSet = new Set(selectedIds);
  for (const a of agents) {
    if (!a.alive) continue;
    const ax = hitX[a.id];
    const ay = hitY[a.id];
    const isSel = selSet.has(a.id);
    const isCustom = hasCustomAgentOverrides(a);
    const isApex = metrics.apexId === a.id && apexPresence > 0.05;
    const isApostate = a.stage === "apostate";
    const r = isApex ? 6.0 : isSel ? 5.4 : 4.1;

    if (isApostate) {
      ctx.strokeStyle = "#fb923c";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 3.0, 0, Math.PI * 2);
      ctx.stroke();
    } else if (a.maskGap > 0.16) {
      ctx.strokeStyle = "rgba(192, 132, 252, 0.88)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 2.3, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (isApex) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 2.6, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (isCustom) {
      ctx.setLineDash([2, 2]);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 3.4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = beliefVecColor(a.bx, a.by, 0.98);
    ctx.beginPath();
    ctx.arc(ax, ay, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = isSel ? "#ffffff" : beliefVecColor(a.sx, a.sy, 0.92);
    ctx.lineWidth = isSel ? 1.8 : 1.1;
    ctx.stroke();
  }

  // Draggable User-Placeable External Influences (white-bordered diamonds ◆) drawn on top!
  for (const inf of influences) {
    const ix = clamp(cx + inf.bx * unitR, 12, w - 12);
    const iy = clamp(cy - inf.by * unitR, 12, h - 12);
    infHits.push({ id: inf.id, x: ix, y: iy });
    const [ir, ig, ib] = beliefVecRGB(inf.bx, inf.by);
    ctx.save();
    ctx.translate(ix, iy);
    ctx.beginPath();
    ctx.moveTo(0, -6.5);
    ctx.lineTo(6.5, 0);
    ctx.lineTo(0, 6.5);
    ctx.lineTo(-6.5, 0);
    ctx.closePath();
    ctx.fillStyle = `rgb(${ir}, ${ig}, ${ib})`;
    ctx.fill();
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  }
}

function drawTreePip(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  snap: FieldSnapshot,
  selectedIds: number[],
  hitX: Float64Array,
  hitY: Float64Array,
) {
  ctx.fillStyle = "#080d18";
  ctx.fillRect(0, 0, w, h);

  const { agents, edges, metrics } = snap;
  const selSet = new Set(selectedIds);
  const N = agents.length;
  let maxDepth = 0;
  const byDepth: number[][] = [];
  const outcasts: number[] = [];

  for (let i = 0; i < N; i++) {
    const a = agents[i];
    if (!a.alive) {
      hitX[i] = -999;
      hitY[i] = -999;
      continue;
    }
    const isOutcast =
      a.stage === "apostate" ||
      a.stage === "pomo" ||
      (a.parentId < 0 && a.inTrust < 0.20 && a.outTrust < 0.24);
    if (isOutcast) {
      outcasts.push(i);
      continue;
    }
    const d = a.tierDepth;
    if (d > maxDepth) maxDepth = d;
    while (byDepth.length <= d) byDepth.push([]);
    byDepth[d].push(i);
  }

  if (maxDepth === 0) {
    const cx = w * 0.5;
    const cy = h * 0.5;
    const ringR = Math.min(w, h) * 0.35;
    let aliveIdx = 0;
    const aliveN = Math.max(1, metrics.aliveCount);
    for (let i = 0; i < N; i++) {
      if (!agents[i].alive) continue;
      const ang = (aliveIdx / aliveN) * Math.PI * 2 - Math.PI * 0.5;
      hitX[i] = cx + Math.cos(ang) * ringR;
      hitY[i] = cy + Math.sin(ang) * ringR;
      aliveIdx += 1;
    }

    for (const e of edges) {
      if (hitX[e.from] < 0 || hitX[e.to] < 0) continue;
      ctx.strokeStyle = beliefVecColor(
        0.5 * (agents[e.from].sx + agents[e.to].sx),
        0.5 * (agents[e.from].sy + agents[e.to].sy),
        0.18 * e.weight,
      );
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(hitX[e.from], hitY[e.from]);
      ctx.lineTo(hitX[e.to], hitY[e.to]);
      ctx.stroke();
    }

    for (const a of agents) {
      if (!a.alive) continue;
      const isSel = selSet.has(a.id);
      if (hasCustomAgentOverrides(a)) {
        ctx.setLineDash([2, 2]);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(hitX[a.id], hitY[a.id], (isSel ? 5.2 : 3.9) + 2.8, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.fillStyle = beliefVecColor(a.bx, a.by, 0.96);
      ctx.beginPath();
      ctx.arc(hitX[a.id], hitY[a.id], isSel ? 5.2 : 3.9, 0, Math.PI * 2);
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
  const padBot = outcasts.length > 0 ? 32 : 16;
  const usableH = h - padTop - padBot;

  for (let d = 0; d <= maxDepth; d++) {
    const row = byDepth[d] ?? [];
    row.sort((ia, ib) => {
      const pa = agents[ia].parentId;
      const pb = agents[ib].parentId;
      const xa = pa >= 0 ? hitX[pa] : agents[ia].x * 100 + w * 0.5;
      const xb = pb >= 0 ? hitX[pb] : agents[ib].x * 100 + w * 0.5;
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
      const id = row[idx];
      const pa = agents[id].parentId;
      const frac = count === 1 ? 0 : idx / (count - 1) - 0.5;
      if (d >= 2 && count <= 2 && pa >= 0 && hitX[pa] > 0) {
        const off = count === 1 ? 0 : idx === 0 ? -16 : 16;
        hitX[id] = clamp(hitX[pa] + off, 26, w - 12);
      } else {
        hitX[id] = clamp(w * 0.52 + frac * span, 26, w - 12);
      }
      hitY[id] = y;
    }
  }

  for (let k = 0; k < outcasts.length; k++) {
    const id = outcasts[k];
    const frac = outcasts.length === 1 ? 0 : k / (outcasts.length - 1) - 0.5;
    hitX[id] = clamp(w * 0.52 + frac * Math.min(w - 60, (outcasts.length - 1) * 28), 26, w - 12);
    hitY[id] = h - 13;
  }

  for (const e of edges) {
    if (!e.isPrimaryBranch) continue;
    if (hitX[e.from] < 0 || hitX[e.to] < 0) continue;
    const parent = agents[e.to];
    const child = agents[e.from];
    const px = hitX[e.to];
    const py = hitY[e.to];
    const cx = hitX[e.from];
    const cy = hitY[e.from];
    const midY = py + (cy - py) * 0.55;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.bezierCurveTo(px, midY, cx, midY, cx, cy);
    ctx.strokeStyle =
      child.maskGap > 0.18
        ? "rgba(192, 132, 252, 0.82)"
        : beliefVecColor(parent.sx, parent.sy, parent.tierDepth === 0 ? 0.8 : 0.58);
    ctx.lineWidth = parent.tierDepth === 0 ? 2.0 : 1.2;
    ctx.stroke();
    ctx.restore();
  }

  const apexPresence = clamp((metrics.hierarchyAsymmetry - 0.18) / 0.22, 0, 1);
  for (const a of agents) {
    if (!a.alive || hitX[a.id] < 0) continue;
    const ax = hitX[a.id];
    const ay = hitY[a.id];
    const isSel = selSet.has(a.id);
    const isCustom = hasCustomAgentOverrides(a);
    const isApex = metrics.apexId === a.id && apexPresence > 0.05;
    const isApostate = a.stage === "apostate";
    const r = isApex ? 6.0 : isSel ? 5.1 : 3.9;

    if (isApostate) {
      ctx.strokeStyle = "#fb923c";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 3, 0, Math.PI * 2);
      ctx.stroke();
    } else if (a.maskGap > 0.16) {
      ctx.strokeStyle = "rgba(192, 132, 252, 0.88)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 2.2, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (isApex) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(ax, ay, r + 2.6, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (isCustom) {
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
    ctx.lineWidth = isSel ? 1.7 : 1.0;
    ctx.stroke();
  }
}

export function RightLensDock({
  snapshot,
  params,
  W,
  selectedIds,
  projection,
  openSections,
  onToggleSection,
  onSelectAgent,
  onSelectIds,
  onDragBelief,
  onDragInfluenceBelief,
  onRemoveInfluence,
  onSetAgentsOverrides,
  onApplyAgentAction,
  onOpenContextMenu,
  onExpandToMain,
  registerPipDraw,
}: Props) {
  const beliefCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const treeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const beliefHitX = useRef(new Float64Array(FIELD_N));
  const beliefHitY = useRef(new Float64Array(FIELD_N));
  const infHitRef = useRef<Array<{ id: number; x: number; y: number }>>([]);
  const treeHitX = useRef(new Float64Array(FIELD_N));
  const treeHitY = useRef(new Float64Array(FIELD_N));
  const draggingPipIdRef = useRef<number | null>(null);
  const draggingPipInfIdRef = useRef<number | null>(null);
  const frameModRef = useRef(0);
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

  const drawPips = useCallback((snap: FieldSnapshot, curParams: FieldParams) => {
    frameModRef.current = (frameModRef.current + 1) % 2;
    if (frameModRef.current !== 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { selectedIds: selIds, beliefOpen: bOpen, treeOpen: tOpen } = uiRef.current;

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
        drawBeliefPip(
          ctx,
          PIP_W,
          BELIEF_H,
          snap,
          curParams,
          selIds,
          beliefHitX.current,
          beliefHitY.current,
          infHitRef.current,
        );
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
        drawTreePip(ctx, PIP_W, TREE_H, snap, selIds, treeHitX.current, treeHitY.current);
      }
    }
  }, []);

  useEffect(() => {
    registerPipDraw(drawPips);
    return () => registerPipDraw(null);
  }, [registerPipDraw, drawPips]);

  useEffect(() => {
    frameModRef.current = 1;
    drawPips(snapshot, params);
  }, [drawPips, snapshot, params, selectedIds, openSections.belief, openSections.tree]);

  const pipClientToBelief = (
    e: React.PointerEvent<HTMLCanvasElement>,
  ): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * PIP_W;
    const py = ((e.clientY - rect.top) / Math.max(1, rect.height)) * BELIEF_H;
    const cx = PIP_W * 0.5;
    const cy = BELIEF_H * 0.5;
    const unitR = Math.min(PIP_W, BELIEF_H) * 0.38;
    return [(px - cx) / unitR, -(py - cy) / unitR];
  };

  const handleBeliefPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button === 2) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * PIP_W;
    const py = ((e.clientY - rect.top) / Math.max(1, rect.height)) * BELIEF_H;

    // Prioritize dragging External Influence diamonds (◆) directly in Belief Space PiP!
    if (onDragInfluenceBelief) {
      for (let k = infHitRef.current.length - 1; k >= 0; k--) {
        const ih = infHitRef.current[k];
        if (Math.hypot(px - ih.x, py - ih.y) <= 13) {
          draggingPipInfIdRef.current = ih.id;
          e.currentTarget.setPointerCapture(e.pointerId);
          const [bx, by] = pipClientToBelief(e);
          onDragInfluenceBelief(ih.id, bx, by);
          return;
        }
      }
    }

    let bestId: number | null = null;
    let bestD = 15;
    for (let i = 0; i < FIELD_N; i++) {
      if (beliefHitX.current[i] < 0) continue;
      const d = Math.hypot(px - beliefHitX.current[i], py - beliefHitY.current[i]);
      if (d < bestD) {
        bestD = d;
        bestId = i;
      }
    }
    const modKey = e.shiftKey || e.metaKey || e.ctrlKey;
    const alreadyInMulti =
      bestId !== null && selectedIds.length > 1 && selectedIds.includes(bestId);
    if (modKey) {
      onSelectAgent(bestId, true);
      return;
    }
    if (!alreadyInMulti) {
      onSelectAgent(bestId, false);
    }
    if (bestId !== null) {
      draggingPipIdRef.current = bestId;
      e.currentTarget.setPointerCapture(e.pointerId);
      const [bx, by] = pipClientToBelief(e);
      onDragBelief(bestId, bx, by);
    }
  };

  const handleBeliefContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * PIP_W;
    const py = ((e.clientY - rect.top) / Math.max(1, rect.height)) * BELIEF_H;
    for (let k = infHitRef.current.length - 1; k >= 0; k--) {
      const ih = infHitRef.current[k];
      if (Math.hypot(px - ih.x, py - ih.y) <= 14) {
        if (onOpenContextMenu) {
          onOpenContextMenu({ kind: "influence", x: e.clientX, y: e.clientY, influenceId: ih.id });
        } else {
          onRemoveInfluence?.(ih.id);
        }
        return;
      }
    }
    let bestId: number | null = null;
    let bestD = 15;
    for (let i = 0; i < FIELD_N; i++) {
      if (beliefHitX.current[i] < 0) continue;
      const d = Math.hypot(px - beliefHitX.current[i], py - beliefHitY.current[i]);
      if (d < bestD) {
        bestD = d;
        bestId = i;
      }
    }
    if (bestId !== null && onOpenContextMenu) {
      const targets = selectedIds.includes(bestId) && selectedIds.length > 1 ? selectedIds : [bestId];
      if (!selectedIds.includes(bestId)) onSelectAgent(bestId, false);
      onOpenContextMenu({ kind: "agents", x: e.clientX, y: e.clientY, agentIds: targets });
    }
  };

  const handleTreeContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (!onOpenContextMenu) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * PIP_W;
    const py = ((e.clientY - rect.top) / Math.max(1, rect.height)) * TREE_H;
    let bestId: number | null = null;
    let bestD = 14;
    for (let i = 0; i < FIELD_N; i++) {
      if (treeHitX.current[i] < 0) continue;
      const d = Math.hypot(px - treeHitX.current[i], py - treeHitY.current[i]);
      if (d < bestD) {
        bestD = d;
        bestId = i;
      }
    }
    if (bestId !== null) {
      const targets = selectedIds.includes(bestId) && selectedIds.length > 1 ? selectedIds : [bestId];
      if (!selectedIds.includes(bestId)) onSelectAgent(bestId, false);
      onOpenContextMenu({ kind: "agents", x: e.clientX, y: e.clientY, agentIds: targets });
    }
  };

  const handleBeliefPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingPipInfIdRef.current !== null && onDragInfluenceBelief) {
      const [bx, by] = pipClientToBelief(e);
      onDragInfluenceBelief(draggingPipInfIdRef.current, bx, by);
      return;
    }
    if (draggingPipIdRef.current === null) return;
    const [bx, by] = pipClientToBelief(e);
    onDragBelief(draggingPipIdRef.current, bx, by);
  };

  const handleBeliefPointerUp = () => {
    if (draggingPipInfIdRef.current !== null) {
      draggingPipInfIdRef.current = null;
    }
    if (draggingPipIdRef.current !== null) {
      draggingPipIdRef.current = null;
      onDragBelief(null);
    }
  };

  const handleCanvasClick = (
    e: React.MouseEvent<HTMLCanvasElement>,
    hx: Float64Array,
    hy: Float64Array,
    logicalW: number,
    logicalH: number,
  ) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * logicalW;
    const py = ((e.clientY - rect.top) / rect.height) * logicalH;
    let bestId: number | null = null;
    let bestD = 14;
    for (let i = 0; i < FIELD_N; i++) {
      if (hx[i] < 0) continue;
      const d = Math.hypot(px - hx[i], py - hy[i]);
      if (d < bestD) {
        bestD = d;
        bestId = i;
      }
    }
    onSelectAgent(bestId, e.shiftKey || e.metaKey || e.ctrlKey);
  };

  const selectedAgents = selectedIds
    .map((id) => snapshot.agents[id])
    .filter((ag): ag is FieldAgent => Boolean(ag && ag.alive));
  const isMulti = selectedAgents.length > 1;
  const primaryId = selectedAgents.length > 0 ? selectedAgents[selectedAgents.length - 1].id : null;

  // Resolve focal mind (explicitly clicked mind, or most active mind if user opens Forces/Errors/Bowls directly)
  const focalAgent = (() => {
    if (primaryId !== null && snapshot.agents[primaryId]?.alive) {
      return snapshot.agents[primaryId];
    }
    const alive = snapshot.agents.filter((ag) => ag.alive);
    return (
      [...alive].sort(
        (x, y) =>
          y.maskGap * 4 + y.decomp.xiWorld + y.authority * 3 -
          (x.maskGap * 4 + x.decomp.xiWorld + x.authority * 3),
      )[0] ?? snapshot.agents[0]
    );
  })();
  const editTargets = selectedAgents.length > 0 ? selectedAgents : [focalAgent];
  const editTargetIds = editTargets.map((ag) => ag.id);

  const summarizeDockOverride = (
    key: "certaintyTrust" | "bmsSelectivity" | "conformityCost",
    globalVal: number,
  ) => {
    let allNull = true;
    let allCustom = true;
    let minV = Infinity;
    let maxV = -Infinity;
    let effSum = 0;
    for (const ag of editTargets) {
      const v = ag[key];
      if (v === null) {
        allCustom = false;
        effSum += globalVal;
      } else {
        allNull = false;
        effSum += v;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
    const avg = effSum / Math.max(1, editTargets.length);
    if (allNull) return { val: globalVal, state: "global" as const };
    if (allCustom && maxV - minV < 0.015) return { val: avg, state: "custom" as const };
    return { val: avg, state: "mixed" as const };
  };

  const m = snapshot.metrics;
  const a = focalAgent;
  const N = snapshot.agents.length;
  const isApex = m.apexId === a.id && m.hierarchyAsymmetry > 0.20;
  const beliefOnMain = projection === "belief";
  const treeOnMain = projection === "tree";

  const outgoing: Array<{ id: number; w: number; logRatio: number }> = [];
  const incoming: Array<{ id: number; w: number; asym: number }> = [];
  if (openSections.mind) {
    for (let j = 0; j < N; j++) {
      if (j === a.id || !snapshot.agents[j].alive) continue;
      const wij = W[a.id * N + j];
      const wji = W[j * N + a.id];
      const other = snapshot.agents[j];
      if (wij > 0.20) {
        outgoing.push({ id: j, w: wij, logRatio: Math.log(a.sigma2 / other.sigma2) });
      }
      if (wji > 0.20) {
        incoming.push({ id: j, w: wji, asym: wji - wij });
      }
    }
    outgoing.sort((x, y) => y.w - x.w);
    incoming.sort((x, y) => y.w - x.w);
  }

  const roleSummary = !a.alive
    ? "Casualty (Struck by Predator)"
    : a.followsPredator
      ? `Recruited by Rival Predator (Wₚ ${Math.round(a.predTrust * 100)}%)`
      : isApex
        ? "Self-Made Apex (Lowest σ² · Sheltered)"
      : a.stage === "apostate"
        ? `Endogenous Apostate (H ${Math.round(a.hostility * 100)}%)`
        : a.stage === "pomo"
          ? "Shunned POMO (Physically & Mentally Out)"
          : a.stage === "pimo" || a.maskGap > 0.18
            ? "Spontaneous PIMO (Inner b ≠ Outer Mask s)"
            : a.tierDepth === 1
              ? "Emergent Middle Tier (Relays Up & Down)"
              : a.tierDepth >= 2
                ? "Outer Leaf (Reality-Facing · Defers Up)"
                : "Egalitarian Peer";

  const fWorldM = Math.hypot(a.decomp.fWorld.x, a.decomp.fWorld.y);
  const fPeersM = Math.hypot(a.decomp.fPeers.x, a.decomp.fPeers.y);
  const fPriorM = Math.hypot(a.decomp.fPrior.x, a.decomp.fPrior.y);
  const fBinM = Math.hypot(a.decomp.fBinary.x, a.decomp.fBinary.y);
  const maxForce = Math.max(0.5, fWorldM, fPeersM, fPriorM, fBinM);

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
              onContextMenu={handleBeliefContextMenu}
            />
            <div className="sr-pip-caption">
              <span>
                {snapshot.influences.length > 0
                  ? "drag dots or ◆ influences"
                  : "drag any dot to edit b"}
              </span>
              <span>violet = mask s</span>
            </div>
          </div>
        )}
      </section>

      {/* 2. Live Emergent Tree PiP (underneath, collapsible) */}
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
            <span className="sr-pip-sub">
              {m.treeDepth >= 1 ? `${m.treeDepth + 1} tiers` : "Flat"}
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
              onClick={(e) =>
                handleCanvasClick(e, treeHitX.current, treeHitY.current, PIP_W, TREE_H)
              }
              onContextMenu={handleTreeContextMenu}
            />
            <div className="sr-pip-caption">
              <span>y = Wᵢⱼ deference tier</span>
              <span>read-only · zero physics</span>
            </div>
          </div>
        )}
      </section>

      {/* 3. Selected / Focal Mind Inspector (collapsible) */}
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
                <strong>{selectedAgents.length} Minds</strong>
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
                <strong>Mind #{a.id}</strong>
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
              {isMulti
                ? `Multi-Selection (${selectedAgents.length} minds · Right-click for quick menu)`
                : roleSummary}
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
                  {(
                    editTargets.reduce((s, ag) => s + ag.sigma2, 0) / editTargets.length
                  ).toFixed(2)}
                </strong>
              </div>
              <div>
                <span>Auth</span>
                <strong style={{ color: "#fcd34d" }}>
                  {Math.round(
                    (editTargets.reduce((s, ag) => s + ag.authority, 0) / editTargets.length) *
                      100,
                  )}
                  %
                </strong>
              </div>
              <div>
                <span>F</span>
                <strong style={{ color: "#e2e8f0" }}>
                  {(
                    editTargets.reduce((s, ag) => s + ag.freeEnergy, 0) / editTargets.length
                  ).toFixed(2)}
                </strong>
              </div>
            </div>

            {!isMulti && (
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
                  <span>Mask Split</span>
                  <strong style={{ color: a.maskGap > 0.18 ? "#c084fc" : "#94a3b8" }}>
                    {Math.round(a.maskGap * 100)}%
                  </strong>
                </div>
                <div>
                  <span>{a.hostility > 0.05 ? "Apostate Drive" : "World Exposure"}</span>
                  <strong
                    style={{
                      color:
                        a.hostility > 0.42
                          ? "#fb923c"
                          : a.exposure < 0.25
                            ? "#fbbf24"
                            : "#6ee7b7",
                    }}
                  >
                    {a.hostility > 0.05
                      ? `H ${Math.round(a.hostility * 100)}%`
                      : `${Math.round(a.exposure * 100)}%`}
                  </strong>
                </div>
              </div>
            )}

            {onSetAgentsOverrides &&
              (() => {
                const cSum = summarizeDockOverride("certaintyTrust", params.certaintyFeedback);
                const bSum = summarizeDockOverride("bmsSelectivity", params.bmsSelectivity);
                const mSum = summarizeDockOverride("conformityCost", params.conformityCost);
                return (
                  <div className="sr-node-overrides">
                    <div className={`sr-node-alpha${cSum.state !== "global" ? " custom" : ""}`}>
                      <div className="sr-node-alpha-head">
                        <span>Trust in Certainty (αᵢ)</span>
                        <span className="sr-node-alpha-right">
                          <strong>
                            {cSum.state === "global"
                              ? `Global (${Math.round(params.certaintyFeedback * 100)}%)`
                              : cSum.state === "mixed"
                                ? `Mixed (~${Math.round(cSum.val * 100)}%)`
                                : `${Math.round(cSum.val * 100)}%`}
                          </strong>
                          {cSum.state !== "global" && (
                            <button
                              type="button"
                              className="sr-alpha-reset"
                              onClick={() =>
                                onSetAgentsOverrides(editTargetIds, { certaintyTrust: null })
                              }
                            >
                              Reset
                            </button>
                          )}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.02}
                        value={cSum.val}
                        onChange={(e) =>
                          onSetAgentsOverrides(editTargetIds, {
                            certaintyTrust: parseFloat(e.target.value),
                          })
                        }
                      />
                      <div className="sr-node-alpha-scale">
                        <span>0% Skeptic</span>
                        <span>{cSum.state === "global" ? "inherits global α" : "custom αᵢ"}</span>
                        <span>100% Deferrer</span>
                      </div>
                    </div>

                    <div className={`sr-node-alpha${bSum.state !== "global" ? " custom" : ""}`}>
                      <div className="sr-node-alpha-head">
                        <span>Intolerance (Π_bms,ᵢ)</span>
                        <span className="sr-node-alpha-right">
                          <strong>
                            {bSum.state === "global"
                              ? `Global (${Math.round(params.bmsSelectivity * 100)}%)`
                              : bSum.state === "mixed"
                                ? `Mixed (~${Math.round(bSum.val * 100)}%)`
                                : `${Math.round(bSum.val * 100)}%`}
                          </strong>
                          {bSum.state !== "global" && (
                            <button
                              type="button"
                              className="sr-alpha-reset"
                              onClick={() =>
                                onSetAgentsOverrides(editTargetIds, { bmsSelectivity: null })
                              }
                            >
                              Reset
                            </button>
                          )}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.02}
                        value={bSum.val}
                        onChange={(e) =>
                          onSetAgentsOverrides(editTargetIds, {
                            bmsSelectivity: parseFloat(e.target.value),
                          })
                        }
                      />
                    </div>

                    <div className={`sr-node-alpha${mSum.state !== "global" ? " custom" : ""}`}>
                      <div className="sr-node-alpha-head">
                        <span>Mask Pressure (λᵢ)</span>
                        <span className="sr-node-alpha-right">
                          <strong>
                            {mSum.state === "global"
                              ? `Global (${Math.round(params.conformityCost * 100)}%)`
                              : mSum.state === "mixed"
                                ? `Mixed (~${Math.round(mSum.val * 100)}%)`
                                : `${Math.round(mSum.val * 100)}%`}
                          </strong>
                          {mSum.state !== "global" && (
                            <button
                              type="button"
                              className="sr-alpha-reset"
                              onClick={() =>
                                onSetAgentsOverrides(editTargetIds, { conformityCost: null })
                              }
                            >
                              Reset
                            </button>
                          )}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.02}
                        value={mSum.val}
                        onChange={(e) =>
                          onSetAgentsOverrides(editTargetIds, {
                            conformityCost: parseFloat(e.target.value),
                          })
                        }
                      />
                    </div>

                    {onApplyAgentAction && (
                      <div className="sr-ctx-actions">
                        <button
                          type="button"
                          className="sr-ctx-act"
                          onClick={() => onApplyAgentAction(editTargetIds, "certainty")}
                        >
                          ⚡ Certainty
                        </button>
                        <button
                          type="button"
                          className="sr-ctx-act"
                          onClick={() => onApplyAgentAction(editTargetIds, "doubt")}
                        >
                          ☁ Doubt
                        </button>
                        <button
                          type="button"
                          className="sr-ctx-act"
                          onClick={() => onApplyAgentAction(editTargetIds, "flip_belief")}
                        >
                          ⇄ Flip b
                        </button>
                        <button
                          type="button"
                          className="sr-ctx-act"
                          onClick={() => onApplyAgentAction(editTargetIds, "reset_overrides")}
                        >
                          ↺ Global
                        </button>
                      </div>
                    )}
                  </div>
                );
              })()}

            {params.enablePlanning && !isMulti && <EfePolicyBars agent={a} />}

            {!isMulti && (
              <>
                <div className="sr-trust-list">
                  <div className="sr-pip-mini-label">Who I Listen To (Wᵢⱼ)</div>
                  {outgoing.slice(0, 3).map((it) => (
                    <button
                      key={`out-${it.id}`}
                      type="button"
                      className="sr-trust-row"
                      onClick={() => onSelectAgent(it.id, false)}
                    >
                      <span>
                        {a.parentId === it.id ? "★ " : "→ "}Mind #{it.id}
                      </span>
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
                      <span>← Mind #{it.id}</span>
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

      {/* 4. Forces (−∇F) — expanding lights up live Force Arrows on the canvas! */}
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
            {[
              { label: "World Evidence", val: fWorldM, color: "#e2e8f0" },
              { label: "Trusted Peers", val: fPeersM, color: "#38bdf8" },
              { label: "Innate Prior", val: fPriorM, color: "#a78bfa" },
              { label: "Binary / Shell", val: fBinM, color: "#fb7185" },
            ].map((row) => (
              <div key={row.label} className="sr-meter">
                <div className="sr-meter-head">
                  <span>{row.label}</span>
                  <span className="sr-mono">{row.val.toFixed(2)}</span>
                </div>
                <div className="sr-meter-track">
                  <div
                    className="sr-meter-fill"
                    style={{
                      width: `${Math.min(100, (row.val / maxForce) * 100)}%`,
                      background: row.color,
                    }}
                  />
                </div>
              </div>
            ))}
            <div className="sr-kin-grid">
              <div className="sr-kin-cell">
                <span>
                  <i className="sr-swatch" style={{ background: "#38bdf8" }} /> Flock
                </span>
                <strong>{Math.hypot(a.decomp.kinFlock.x, a.decomp.kinFlock.y).toFixed(2)}</strong>
              </div>
              <div className="sr-kin-cell">
                <span>
                  <i className="sr-swatch" style={{ background: "#fb923c" }} /> Evasion
                </span>
                <strong>{Math.hypot(a.decomp.kinBeacon.x, a.decomp.kinBeacon.y).toFixed(2)}</strong>
              </div>
              <div className="sr-kin-cell">
                <span>
                  <i className="sr-swatch" style={{ background: "#fbbf24" }} /> Mentor
                </span>
                <strong>{Math.hypot(a.decomp.kinMentor.x, a.decomp.kinMentor.y).toFixed(2)}</strong>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* 5. Error Pipes (ξ = Π‖ε‖) — expanding turns on Predictive Silence overlay on canvas! */}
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
            {[
              { label: "World Error ξ_world", val: a.decomp.xiWorld, color: "#e2e8f0" },
              { label: "Peer Error ξ_peers", val: a.decomp.xiPeers, color: "#fb923c" },
              { label: "Mask Strain ξ_mask", val: a.decomp.xiMask, color: "#c084fc" },
            ].map((row) => (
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

      {/* 6. Energy Bowls (F) — no duplicate Belief Compass since Belief Space PiP is right at top! */}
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
            <FreeEnergyBowlSvg agent={a} snapshot={snapshot} W={W} mode="competing" />
            <PerceptionVsActionSvg agent={a} snapshot={snapshot} W={W} />
            {params.enablePlanning && <EfePolicyBars agent={a} />}
          </div>
        )}
      </section>
    </aside>
  );
}
