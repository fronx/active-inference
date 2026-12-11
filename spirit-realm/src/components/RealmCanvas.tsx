import { useEffect, useRef } from "react";
import type { RealmParams, RealmSnapshot } from "../engine/types";

export type SelectedEntity =
  | { kind: "whole" }
  | { kind: "unit"; id: number }
  | { kind: "agent"; id: number }
  | null;

interface Props {
  snapshot: RealmSnapshot;
  params: RealmParams;
  selected: SelectedEntity;
  hasRightPanel: boolean;
  onSelect: (entity: SelectedEntity) => void;
  onMoveBeacon: (x: number, y: number) => void;
}

/** Map epistemic scalar in [-1, +1] to cyan (external reality) <-> slate (neutral) <-> rose-crimson (spirit). */
function beliefColor(val: number, alpha = 1): string {
  const t = Math.max(-1, Math.min(1, val));
  let r: number;
  let g: number;
  let b: number;
  if (t < 0) {
    // Neutral #94a3b8 -> Reality cyan #22d3ee
    const u = -t;
    r = Math.round(148 + (34 - 148) * u);
    g = Math.round(163 + (211 - 163) * u);
    b = Math.round(184 + (238 - 184) * u);
  } else {
    // Neutral #94a3b8 -> Spirit crimson-rose #f43f5e
    const u = t;
    r = Math.round(148 + (244 - 148) * u);
    g = Math.round(163 + (63 - 163) * u);
    b = Math.round(184 + (94 - 184) * u);
  }
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

interface Viewport {
  w: number;
  h: number;
  cx: number;
  cy: number;
  scale: number;
}

function getViewport(w: number, h: number, hasRightPanel: boolean): Viewport {
  // World box: x in [-1, 1], y in [-0.62, 0.62]
  const padLeft = w > 960 ? 336 : 24;
  const padRight = hasRightPanel && w > 1060 ? 296 : 28;
  const padTop = 80;
  const padBottom = 88;
  const usableW = Math.max(300, w - padLeft - padRight);
  const usableH = Math.max(260, h - padTop - padBottom);
  const scale = Math.min(usableW / 2.08, usableH / 1.26);
  const cx = padLeft + usableW / 2;
  const cy = padTop + usableH / 2;
  return { w, h, cx, cy, scale };
}

function toScreen(wx: number, wy: number, vp: Viewport): [number, number] {
  return [vp.cx + wx * vp.scale, vp.cy + wy * vp.scale];
}

function toWorld(sx: number, sy: number, vp: Viewport): [number, number] {
  return [(sx - vp.cx) / vp.scale, (sy - vp.cy) / vp.scale];
}

export function RealmCanvas({
  snapshot,
  params,
  selected,
  hasRightPanel,
  onSelect,
  onMoveBeacon,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingBeaconRef = useRef(false);
  const vpRef = useRef<Viewport>({ w: 1200, h: 760, cx: 600, cy: 380, scale: 420 });

  // Draw snapshot cleanly whenever it updates
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width));
    const ch = Math.max(1, Math.round(rect.height));
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const vp = getViewport(cw, ch, hasRightPanel);
    vpRef.current = vp;

    // 1. Deep Luminous Obsidian Studio backdrop
    const bg = ctx.createRadialGradient(vp.cx, vp.cy - 40, 20, vp.cx, vp.cy, Math.max(cw, ch) * 0.72);
    bg.addColorStop(0, "#0f1729");
    bg.addColorStop(0.55, "#090d16");
    bg.addColorStop(1, "#05070d");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cw, ch);

    // Subtle spatial depth dots
    ctx.fillStyle = "rgba(148, 163, 184, 0.08)";
    const gridStep = 44;
    for (let gx = (vp.cx % gridStep); gx < cw; gx += gridStep) {
      for (let gy = (vp.cy % gridStep); gy < ch; gy += gridStep) {
        ctx.fillRect(gx, gy, 1.2, 1.2);
      }
    }

    const spiritVis = Math.max(0, Math.min(1, params.normativeSpirit));
    const unitVis = Math.max(spiritVis, params.unitSpecialization * 0.9);
    const { whole, units, agents, beacon } = snapshot;

    // 2. Collective Membrane Boundary (proportional to normativeSpirit & policing)
    if (spiritVis > 0.18 && (params.policing > 0.08 || params.exclusivity > 0.08)) {
      const memAlpha = spiritVis * (0.16 + 0.50 * Math.max(params.policing, params.exclusivity));
      const [mcx, mcy] = toScreen(0, -0.02, vp);
      const rx = 0.80 * vp.scale;
      const ry = 0.50 * vp.scale;

      ctx.save();
      ctx.beginPath();
      ctx.ellipse(mcx, mcy, rx, ry, 0, 0, Math.PI * 2);
      const polGlow = Math.min(1, whole.meanPolicing * 1.4);
      ctx.fillStyle = `rgba(244, 63, 94, ${(0.03 + 0.04 * polGlow) * spiritVis})`;
      ctx.fill();
      ctx.setLineDash([7, 6]);
      ctx.lineWidth = 1.4 + polGlow * 2.0;
      ctx.strokeStyle =
        polGlow > 0.15
          ? `rgba(245, 158, 11, ${Math.min(0.85, memAlpha + polGlow * 0.4)})`
          : `rgba(148, 163, 184, ${memAlpha * 0.65})`;
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.font = "600 10px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillStyle = `rgba(148, 163, 184, ${memAlpha * 0.9})`;
      ctx.textAlign = "center";
      ctx.fillText("COLLECTIVE MEMBRANE", mcx, mcy + ry + 15);
      ctx.restore();
    }

    // 3. Interactive Reality / Predator Beacon Field
    if (beacon.active) {
      const [bx, by] = toScreen(beacon.x, beacon.y, vp);
      const br = beacon.radius * vp.scale;
      const isPred = beacon.mode === "predator";
      const rgb = isPred ? "56, 189, 248" : "34, 211, 238";

      const grad = ctx.createRadialGradient(bx, by, 4, bx, by, br);
      grad.addColorStop(0, `rgba(${rgb}, 0.28)`);
      grad.addColorStop(0.65, `rgba(${rgb}, 0.09)`);
      grad.addColorStop(1, `rgba(${rgb}, 0.0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(bx, by, br, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = `rgba(${rgb}, 0.55)`;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(bx, by, br, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Draggable core handle
      ctx.fillStyle = `rgba(${rgb}, 0.95)`;
      ctx.beginPath();
      ctx.arc(bx, by, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillStyle = `rgba(${rgb}, 0.95)`;
      ctx.textAlign = "center";
      ctx.fillText(isPred ? "PREDATOR · DRAG" : "REALITY · DRAG", bx, by - 14);
      ctx.restore();
    }

    // 4. Local Topological Neighbor Filaments (Murmuration, Millipus & Free-Flying Schismed Units!)
    const flockLineBase = Math.max(0.06, 1 - spiritVis * 0.9);
    for (const a of agents) {
      const isFree = a.standing < 0.25 || units[a.unitId].standing < 0.25;
      const lineAlpha = isFree ? 0.24 : 0.16 * flockLineBase;
      if (lineAlpha < 0.03) continue;

      const [ax, ay] = toScreen(a.x, a.y, vp);
      for (const j of a.neighbors) {
        if (j <= a.id) continue; // draw undirected once
        const b = agents[j];
        const [bx, by] = toScreen(b.x, b.y, vp);
        ctx.strokeStyle = beliefColor(0.5 * (a.belief + b.belief), lineAlpha);
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.stroke();
      }
    }

    // 5. Hierarchical Tree Branches (Whole -> Inner Units -> Individuals) — driven strictly by w_i and W_u!
    const [wx, wy] = toScreen(whole.x, whole.y, vp);

    if (spiritVis > 0.08) {
      for (const unit of units) {
        const [ux, uy] = toScreen(unit.x, unit.y, vp);
        const Wu = unit.standing;
        const severed = Wu < 0.28;

        // Whole -> Unit trunk branch
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(wx, wy + 18);
        const midY = (wy + uy) * 0.5;
        ctx.bezierCurveTo(wx, midY, ux, midY, ux, uy - 16);
        if (severed) {
          ctx.setLineDash([4, 6]);
          ctx.strokeStyle = `rgba(148, 163, 184, ${0.14 * spiritVis})`;
          ctx.lineWidth = 1.1;
        } else {
          ctx.strokeStyle = beliefColor(unit.consensus, (0.18 + 0.62 * Wu) * spiritVis);
          ctx.lineWidth = 1.2 + 3.2 * Wu * spiritVis;
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    if (unitVis > 0.12) {
      for (const a of agents) {
        const unit = units[a.unitId];
        const [ux, uy] = toScreen(unit.x, unit.y, vp);
        const [ax, ay] = toScreen(a.x, a.y, vp);
        const w = a.standing;
        const severed = w < 0.25;

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(ux, uy + 10);
        const midY = uy + (ay - uy) * 0.52;
        ctx.bezierCurveTo(ux, midY, ax, midY, ax, ay - 10);
        if (severed) {
          ctx.setLineDash([3, 6]);
          ctx.strokeStyle = `rgba(148, 163, 184, ${0.14 * unitVis})`;
          ctx.lineWidth = 0.9;
        } else {
          const alpha = (0.14 + 0.48 * w) * unitVis;
          ctx.strokeStyle =
            a.maskGap > 0.22
              ? `rgba(167, 139, 250, ${Math.min(0.85, alpha + 0.25)})`
              : beliefColor(a.expression, alpha);
          ctx.lineWidth = 0.8 + 1.8 * w * unitVis;
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    // 6. Real Kinetic Motion Trails (only when actually moving!)
    for (const a of agents) {
      const speed = Math.hypot(a.vx, a.vy);
      if (speed < 0.045 || a.trail.length < 2) continue;
      for (let k = 1; k < a.trail.length; k++) {
        const p0 = a.trail[k - 1];
        const p1 = a.trail[k];
        const frac = k / a.trail.length;
        const [x0, y0] = toScreen(p0.x, p0.y, vp);
        const [x1, y1] = toScreen(p1.x, p1.y, vp);
        ctx.strokeStyle = beliefColor(a.belief, frac * 0.36 * Math.min(1, speed * 3.5));
        ctx.lineWidth = 0.8 + frac * 1.8;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
    }

    // 7. Inner Unit Nodes (Tier 1)
    if (unitVis > 0.14) {
      for (const unit of units) {
        const [ux, uy] = toScreen(unit.x, unit.y, vp);
        const isSel = selected?.kind === "unit" && selected.id === unit.id;
        const r = isSel ? 18 : 15;

        ctx.save();
        ctx.globalAlpha = Math.min(1, unitVis * 1.15);

        // Unit policing amber glow
        if (unit.policing > 0.12) {
          const pg = ctx.createRadialGradient(ux, uy, r, ux, uy, r + 14 + unit.policing * 10);
          pg.addColorStop(0, `rgba(245, 158, 11, ${Math.min(0.45, unit.policing * 0.35)})`);
          pg.addColorStop(1, "rgba(245, 158, 11, 0)");
          ctx.fillStyle = pg;
          ctx.beginPath();
          ctx.arc(ux, uy, r + 22, 0, Math.PI * 2);
          ctx.fill();
        }

        // Core disc
        ctx.fillStyle = "#0b1120";
        ctx.beginPath();
        ctx.arc(ux, uy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = beliefColor(unit.meanBelief, 0.28);
        ctx.fill();

        // Left arc: Unit's alignment with Whole (coral-rose)
        ctx.lineWidth = 3.0;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
        ctx.beginPath();
        ctx.arc(ux, uy, r + 3.5, Math.PI * 0.55, Math.PI * 1.45);
        ctx.stroke();
        ctx.strokeStyle = "#fb7185";
        ctx.beginPath();
        ctx.arc(ux, uy, r + 3.5, Math.PI * 0.55, Math.PI * 0.55 + Math.PI * 0.90 * unit.alignWhole);
        ctx.stroke();

        // Right arc: Unit internal cohesion (emerald)
        ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
        ctx.beginPath();
        ctx.arc(ux, uy, r + 3.5, -Math.PI * 0.45, Math.PI * 0.45);
        ctx.stroke();
        ctx.strokeStyle = "#34d399";
        ctx.beginPath();
        ctx.arc(ux, uy, r + 3.5, Math.PI * 0.45 - Math.PI * 0.90 * unit.cohesion, Math.PI * 0.45);
        ctx.stroke();

        // Selection ring
        if (isSel) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(ux, uy, r + 7, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Unit label & compact alignment pill cleanly above node (zero overlap with circle!)
        const displayName = params.unitSpecialization > 0.45 ? unit.roleLabel : unit.name;
        const metricText =
          unit.standing < 0.25
            ? `SCHISM · U ${Math.round(unit.cohesion * 100)}%`
            : `W ${Math.round(unit.alignWhole * 100)}% · U ${Math.round(unit.cohesion * 100)}%`;

        ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.fillStyle = "#f1f5f9";
        ctx.textAlign = "center";
        ctx.fillText(displayName, ux, uy - r - 23);

        ctx.font = "600 9.5px ui-monospace, SFMono-Regular, monospace";
        const tw = ctx.measureText(metricText).width + 10;
        ctx.fillStyle = "rgba(7, 11, 20, 0.85)";
        ctx.beginPath();
        ctx.roundRect(ux - tw / 2, uy - r - 19, tw, 14, 7);
        ctx.fill();
        ctx.strokeStyle = unit.standing < 0.25 ? "rgba(34, 211, 238, 0.45)" : "rgba(148, 163, 184, 0.22)";
        ctx.lineWidth = 0.8;
        ctx.stroke();
        ctx.fillStyle = unit.standing < 0.25 ? "#67e8f9" : "#cbd5e1";
        ctx.fillText(metricText, ux, uy - r - 9);
        ctx.restore();
      }
    }

    // 8. Crown / Whole Node (Tier 2 — fades in with normativeSpirit!)
    if (spiritVis > 0.14) {
      const isSel = selected?.kind === "whole";
      const cr = isSel ? 23 : 20;
      ctx.save();
      ctx.globalAlpha = Math.min(1, spiritVis * 1.15);

      const halo = ctx.createRadialGradient(wx, wy, 4, wx, wy, cr + 26);
      halo.addColorStop(0, beliefColor(whole.consensus, 0.36));
      halo.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(wx, wy, cr + 26, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#0b1120";
      ctx.beginPath();
      ctx.arc(wx, wy, cr, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = beliefColor(whole.consensus, 0.95);
      ctx.lineWidth = 2.6;
      ctx.stroke();

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(wx, wy, cr + 5, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.font = "700 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillStyle = "#f8fafc";
      ctx.textAlign = "center";
      ctx.fillText("THE WHOLE", wx, wy - cr - 8);

      ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(`H ${Math.round(whole.hierarchyIndex * 100)}%`, wx, wy + 3.5);
      ctx.restore();
    }

    // 9. Individual Nodes (24 living agents) with Dual Alignment Arcs + Private Core / Public Mask!
    for (const a of agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      const isSel = selected?.kind === "agent" && selected.id === a.id;
      const isFocal = a.id === params.focalNodeId;
      const speed = Math.hypot(a.vx, a.vy);
      const isFlying = speed > 0.11;

      // Active policing amber halo (strictly 0 when not policing!)
      if (a.policing > 0.12) {
        const pr = 14 + a.policing * 10;
        const pg = ctx.createRadialGradient(ax, ay, 5, ax, ay, pr);
        pg.addColorStop(0, `rgba(245, 158, 11, ${Math.min(0.55, a.policing * 0.42)})`);
        pg.addColorStop(1, "rgba(245, 158, 11, 0)");
        ctx.fillStyle = pg;
        ctx.beginPath();
        ctx.arc(ax, ay, pr, 0, Math.PI * 2);
        ctx.fill();
      }

      // PIMO violet strain aura when private self diverges sharply from public mask
      if (a.maskGap > 0.20) {
        const mr = 16 + a.maskGap * 12;
        const mg = ctx.createRadialGradient(ax, ay, 5, ax, ay, mr);
        mg.addColorStop(0, `rgba(167, 139, 250, ${Math.min(0.55, a.maskGap * 0.75)})`);
        mg.addColorStop(1, "rgba(167, 139, 250, 0)");
        ctx.fillStyle = mg;
        ctx.beginPath();
        ctx.arc(ax, ay, mr, 0, Math.PI * 2);
        ctx.fill();
      }

      // Direct sensory flash ring when sensing Predator/Reality Beacon
      if (a.sensorySignal > 0.15) {
        ctx.strokeStyle = `rgba(34, 211, 238, ${a.sensorySignal * 0.75})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(ax, ay, 14 + a.sensorySignal * 5, 0, Math.PI * 2);
        ctx.stroke();
      }

      const r = isSel ? 10.5 : isFocal ? 9.5 : 8.2;

      // DUAL ALIGNMENT ARCS around every individual node:
      // Left semicircle = Alignment with THE WHOLE (coral #fb7185)
      // Right semicircle = Alignment with INNER UNIT (emerald #34d399)
      const arcR = r + 4.2;
      ctx.lineWidth = isSel || isFocal ? 2.6 : 2.1;
      // Subtle empty track
      ctx.strokeStyle = "rgba(148, 163, 184, 0.15)";
      ctx.beginPath();
      ctx.arc(ax, ay, arcR, 0, Math.PI * 2);
      ctx.stroke();

      // Left arc (Whole alignment: 95° -> 265°)
      const leftSpan = Math.PI * 0.88 * a.alignWhole;
      ctx.strokeStyle = "rgba(251, 113, 133, 0.92)";
      ctx.beginPath();
      ctx.arc(ax, ay, arcR, Math.PI * 0.56, Math.PI * 0.56 + leftSpan);
      ctx.stroke();

      // Right arc (Inner Unit alignment: +85° upward toward -85°)
      const rightSpan = Math.PI * 0.88 * a.alignUnit;
      ctx.strokeStyle = "rgba(52, 211, 153, 0.92)";
      ctx.beginPath();
      ctx.arc(ax, ay, arcR, Math.PI * 0.44 - rightSpan, Math.PI * 0.44);
      ctx.stroke();

      if (isFlying) {
        // Real directional bird/agent wing pointing strictly along velocity vector (vx, vy)
        const ang = Math.atan2(a.vy, a.vx);
        ctx.save();
        ctx.translate(ax, ay);
        ctx.rotate(ang);
        ctx.beginPath();
        ctx.moveTo(r + 2.5, 0);
        ctx.lineTo(-r * 0.85, -r * 0.72);
        ctx.lineTo(-r * 0.35, 0);
        ctx.lineTo(-r * 0.85, r * 0.72);
        ctx.closePath();
        ctx.fillStyle = beliefColor(a.belief, 0.95);
        ctx.fill();
        ctx.strokeStyle = beliefColor(a.expression, 0.95);
        ctx.lineWidth = a.maskGap > 0.18 ? 2.2 : 1.2;
        ctx.stroke();
        ctx.restore();
      } else {
        // Settled/tethered node: Inner disc = Private Belief b_i, Outer shell = Public Mask s_i
        ctx.fillStyle = beliefColor(a.belief, 0.96);
        ctx.beginPath();
        ctx.arc(ax, ay, r - 1.5, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = beliefColor(a.expression, 0.98);
        ctx.lineWidth = a.maskGap > 0.18 ? 3.4 : 2.2;
        ctx.beginPath();
        ctx.arc(ax, ay, r, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (isSel) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(ax, ay, arcR + 3.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Crisp inline callout ONLY when PIMO, Excommunicated, or Selected (zero label soup!)
      if (isSel || isFocal || a.maskGap > 0.24 || a.standing < 0.20) {
        ctx.font = "600 9.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "center";
        if (a.standing < 0.20) {
          ctx.fillStyle = "#22d3ee";
          ctx.fillText("OUT · FREE", ax, ay + arcR + 12);
        } else if (a.maskGap > 0.24) {
          ctx.fillStyle = "#c4b5fd";
          ctx.fillText("PIMO MASK", ax, ay + arcR + 12);
        } else if (isSel) {
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(a.label, ax, ay + arcR + 12);
        }
      }
    }
  }, [snapshot, params, selected, hasRightPanel]);

  // Pointer interactions: drag Beacon OR click any node (Agent / Unit / Whole)
  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const vp = vpRef.current;

    // 1. Check Beacon handle first
    if (snapshot.beacon.active) {
      const [bx, by] = toScreen(snapshot.beacon.x, snapshot.beacon.y, vp);
      if (Math.hypot(px - bx, py - by) <= 24) {
        draggingBeaconRef.current = true;
        canvas.setPointerCapture(e.pointerId);
        return;
      }
    }

    // 2. Check individual agents
    for (const a of snapshot.agents) {
      const [ax, ay] = toScreen(a.x, a.y, vp);
      if (Math.hypot(px - ax, py - ay) <= 18) {
        onSelect({ kind: "agent", id: a.id });
        return;
      }
    }

    // 3. Check Inner Units
    if (params.normativeSpirit > 0.14 || params.unitSpecialization > 0.14) {
      for (const u of snapshot.units) {
        const [ux, uy] = toScreen(u.x, u.y, vp);
        if (Math.hypot(px - ux, py - uy) <= 24) {
          onSelect({ kind: "unit", id: u.id });
          return;
        }
      }
    }

    // 4. Check Whole Crown
    if (params.normativeSpirit > 0.14) {
      const [wx, wy] = toScreen(snapshot.whole.x, snapshot.whole.y, vp);
      if (Math.hypot(px - wx, py - wy) <= 28) {
        onSelect({ kind: "whole" });
        return;
      }
    }

    // Click empty space: if beacon is active, move beacon there; else clear selection
    if (snapshot.beacon.active) {
      const [wx, wy] = toWorld(px, py, vp);
      onMoveBeacon(Math.max(-0.92, Math.min(0.92, wx)), Math.max(-0.54, Math.min(0.54, wy)));
      draggingBeaconRef.current = true;
      canvas.setPointerCapture(e.pointerId);
    } else {
      onSelect(null);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draggingBeaconRef.current) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const [wx, wy] = toWorld(px, py, vpRef.current);
    onMoveBeacon(Math.max(-0.92, Math.min(0.92, wx)), Math.max(-0.54, Math.min(0.54, wy)));
  };

  const handlePointerUp = () => {
    draggingBeaconRef.current = false;
  };

  return (
    <canvas
      ref={canvasRef}
      className="realm-canvas"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
    />
  );
}
