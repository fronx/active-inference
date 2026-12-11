import { useEffect, useRef, useState } from "react";
import {
  beliefVecColor,
  clamp,
  type FieldAgent,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";

function peerMeanVec(
  a: FieldAgent,
  snap: FieldSnapshot,
  W: Float64Array,
): { mx: number; my: number; totalW: number } {
  const N = snap.agents.length;
  let sx = 0;
  let sy = 0;
  let den = 0;
  for (let j = 0; j < N; j++) {
    if (j === a.id || !snap.agents[j].alive) continue;
    const wij = W[a.id * N + j];
    if (wij > 0.08) {
      sx += wij * snap.agents[j].sx;
      sy += wij * snap.agents[j].sy;
      den += wij;
    }
  }
  return {
    mx: den > 0.05 ? sx / den : a.sx,
    my: den > 0.05 ? sy / den : a.sy,
    totalW: den,
  };
}

function clientToSvgX(e: React.PointerEvent<SVGSVGElement>, viewW: number): number {
  const rect = e.currentTarget.getBoundingClientRect();
  return ((e.clientX - rect.left) / Math.max(1, rect.width)) * viewW;
}

function clientToSvgY(e: React.PointerEvent<SVGSVGElement>, viewH: number): number {
  const rect = e.currentTarget.getBoundingClientRect();
  return ((e.clientY - rect.top) / Math.max(1, rect.height)) * viewH;
}

/**
 * Live 2D Belief Space Compass: plots all 24 agents at their actual (bx, by) coordinates in R^2!
 * Shows visually how 360° Plurality collapses onto a 1D binary axis when Binary Worldview rises!
 */
export function BeliefCompass2DSvg({
  snapshot,
  params,
  focalId,
}: {
  snapshot: FieldSnapshot;
  params: FieldParams;
  focalId: number | null;
}) {
  const size = 104;
  const cx = 146;
  const cy = 52;
  const rad = 40;
  const toX = (bx: number) => cx + clamp(bx, -1.1, 1.1) * (rad / 1.1);
  const toY = (by: number) => cy - clamp(by, -1.1, 1.1) * (rad / 1.1);
  const bin = clamp(params.binaryPrior, 0, 1);

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>Live 2D Belief Space (b ∈ ℝ²)</span>
        <span className="sr-mono" style={{ color: bin > 0.45 ? "#fda4af" : "#67e8f9" }}>
          2D Spread {Math.round(snapshot.metrics.dimensionality * 100)}%
        </span>
      </div>
      <svg viewBox={`0 0 292 ${size}`} className="sr-svg-plot">
        <circle
          cx={cx}
          cy={cy}
          r={rad}
          fill="rgba(15,23,42,0.55)"
          stroke="rgba(148,163,184,0.24)"
          strokeDasharray="3 3"
        />
        <line x1={cx - rad - 6} y1={cy} x2={cx + rad + 6} y2={cy} stroke="rgba(148,163,184,0.16)" />
        <line x1={cx} y1={cy - rad - 4} x2={cx} y2={cy + rad + 4} stroke="rgba(148,163,184,0.16)" />

        {bin > 0.05 && (
          <line
            x1={cx - rad * 1.05}
            y1={cy}
            x2={cx + rad * 1.05}
            y2={cy}
            stroke={`rgba(244, 63, 94, ${0.25 + 0.60 * bin})`}
            strokeWidth={1.2 + 1.6 * bin}
          />
        )}

        {snapshot.agents.map((a) => {
          if (!a.alive) return null;
          const x = toX(a.bx);
          const y = toY(a.by);
          const isFocal = a.id === focalId || a.id === snapshot.metrics.apexId;
          return (
            <circle
              key={a.id}
              cx={x}
              cy={y}
              r={isFocal ? 4.4 : 3.0}
              fill={beliefVecColor(a.bx, a.by, 0.96)}
              stroke={
                a.id === snapshot.metrics.apexId
                  ? "#fbbf24"
                  : a.id === focalId
                    ? "#ffffff"
                    : "#0b1120"
              }
              strokeWidth={isFocal ? 1.5 : 0.8}
            />
          );
        })}

        <text x={12} y={24} fontSize="8.5" fill="#94a3b8">
          Angle = Stance Hue
        </text>
        <text x={12} y={36} fontSize="8.5" fill="#94a3b8">
          Radius = Conviction
        </text>
        <text x={12} y={88} fontSize="8.5" fill={bin > 0.45 ? "#fda4af" : "#6ee7b7"}>
          {bin > 0.45 ? "Binary Axis Active" : "Open 360° Pluralism"}
        </text>
        <text x={280} y={55} textAnchor="end" fontSize="8" fill="#fda4af">
          +e₁
        </text>
        <text x={cx - rad - 10} y={55} textAnchor="end" fontSize="8" fill="#67e8f9">
          −e₁
        </text>
      </svg>
    </div>
  );
}

/**
 * Live 1D Slice of Free-Energy Bowl F(b).
 * When interactive=true & onPinBelief is provided: dragging & holding the ball pins the live agent's
 * real belief b_i up the parabola wall so you can watch reality-misalignment recoil, sigma^2 swell &
 * motor jitter live on the canvas — and releasing lets real db/dt = -dF/db roll it back downhill!
 */
export function FreeEnergyBowlSvg({
  agent,
  snapshot,
  W,
  mode,
  interactive = false,
  selectedCount = 1,
  onProbe,
  onPinBelief,
  onFocusAgent,
}: {
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  W: Float64Array;
  mode: "single" | "competing";
  interactive?: boolean;
  selectedCount?: number;
  onProbe?: () => void;
  onPinBelief?: (agentId: number | null, bx?: number, by?: number) => void;
  onFocusAgent?: (agentId: number) => void;
}) {
  const w = 292;
  const h = 92;
  const padX = 16;
  const baseY = h - 14;
  const topY = 14;
  const plotW = w - padX * 2;
  const plotH = baseY - topY;

  const { mx, my, totalW } = peerMeanVec(agent, snapshot, W);

  // Freeze the 1D slice axis during an active drag so the bowl never flips under the user's cursor!
  const [dragState, setDragState] = useState<{
    agentId: number;
    ax: number;
    ay: number;
    perp: number;
    b: number;
  } | null>(null);
  const draggingRef = useRef(false);
  const onPinRef = useRef(onPinBelief);
  useEffect(() => {
    onPinRef.current = onPinBelief;
  }, [onPinBelief]);

  // Safety cleanup: never leave an agent pinned if the lesson unmounts mid-drag
  useEffect(() => {
    return () => {
      if (draggingRef.current) {
        draggingRef.current = false;
        onPinRef.current?.(null);
      }
    };
  }, []);

  let ax = 1;
  let ay = 0;
  if (dragState && dragState.agentId === agent.id) {
    ax = dragState.ax;
    ay = dragState.ay;
  } else if (mode === "competing") {
    const dx = mx - agent.targetBx;
    const dy = my - agent.targetBy;
    const aLen = Math.hypot(dx, dy);
    if (aLen > 0.12) {
      ax = dx / aLen;
      ay = dy / aLen;
    } else {
      const bdx = agent.bx - agent.targetBx;
      const bdy = agent.by - agent.targetBy;
      const bLen = Math.hypot(bdx, bdy);
      if (bLen > 0.12) {
        ax = bdx / bLen;
        ay = bdy / bLen;
      }
    }
  } else {
    const yLen = Math.hypot(agent.targetBx, agent.targetBy);
    if (yLen > 0.12) {
      ax = agent.targetBx / yLen;
      ay = agent.targetBy / yLen;
    } else {
      const bLen = Math.hypot(agent.bx, agent.by);
      if (bLen > 0.12) {
        ax = agent.bx / bLen;
        ay = agent.by / bLen;
      }
    }
  }
  const proj = (x: number, y: number) => clamp(x * ax + y * ay, -1.1, 1.1);

  const bProj = proj(agent.bx, agent.by);
  const yWorld = proj(agent.targetBx, agent.targetBy);
  const yPeers = proj(mx, my);

  const piWorld = clamp(agent.piExt, 0.25, 6.0);
  const piPeers = mode === "competing" ? clamp(totalW > 0.1 ? 2.4 : 0.3, 0.2, 3.2) : 0;

  const evalWorld = (b: number) => 0.5 * piWorld * (b - yWorld) * (b - yWorld);
  const evalPeers = (b: number) => 0.5 * piPeers * (b - yPeers) * (b - yPeers);
  const evalTotal = (b: number) => evalWorld(b) + evalPeers(b);
  const gradTotal = (b: number) => piWorld * (b - yWorld) + piPeers * (b - yPeers);

  const bStar =
    piWorld + piPeers > 1e-4 ? (piWorld * yWorld + piPeers * yPeers) / (piWorld + piPeers) : 0;
  const fMin = evalTotal(bStar);

  // Fallback local probe (only used if no onPinBelief engine hook is provided)
  const [localProbeB, setLocalProbeB] = useState<number | null>(null);
  const paramsRef = useRef({ piWorld, piPeers, yWorld, yPeers, bStar });
  useEffect(() => {
    paramsRef.current = { piWorld, piPeers, yWorld, yPeers, bStar };
  });

  useEffect(() => {
    if (onPinBelief || localProbeB === null || draggingRef.current) return;
    let raf = 0;
    let cur = localProbeB;
    let last = performance.now();
    const tick = (now: number) => {
      if (draggingRef.current) return;
      const dt = Math.min(0.04, (now - last) / 1000);
      last = now;
      const { piWorld: pw, piPeers: pp, yWorld: yw, yPeers: yp, bStar: bs } = paramsRef.current;
      const dF = pw * (cur - yw) + pp * (cur - yp);
      cur = clamp(cur - dt * 1.45 * dF, -1.08, 1.08);
      if (Math.abs(cur - bs) < 0.015) {
        setLocalProbeB(null);
        return;
      }
      setLocalProbeB(cur);
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [localProbeB, onPinBelief]);

  const samples = 44;
  const valsTotal: number[] = [];
  const valsWorld: number[] = [];
  const valsPeers: number[] = [];
  let maxVal = 0.42;
  for (let k = 0; k <= samples; k++) {
    const b = -1.1 + (2.2 * k) / samples;
    const fw = evalWorld(b);
    const fp = evalPeers(b);
    const ft = fw + fp;
    valsWorld.push(fw);
    valsPeers.push(fp);
    valsTotal.push(ft);
    if (ft > maxVal) maxVal = ft;
  }
  const yCap = Math.min(maxVal, 7.5);
  const toX = (b: number) => padX + ((clamp(b, -1.1, 1.1) + 1.1) / 2.2) * plotW;
  const fromX = (sx: number) => clamp(((sx - padX) / plotW) * 2.2 - 1.1, -1.08, 1.08);
  const toY = (v: number) => baseY - (Math.min(v, yCap) / yCap) * plotH;

  const poly = (arr: number[]) =>
    arr
      .map((v, k) => {
        const b = -1.1 + (2.2 * k) / samples;
        return `${k === 0 ? "M" : "L"}${toX(b).toFixed(1)},${toY(v).toFixed(1)}`;
      })
      .join(" ");

  const isHolding = dragState !== null && dragState.agentId === agent.id;
  const activeB = isHolding ? dragState.b : localProbeB !== null ? localProbeB : bProj;
  const activeF = evalTotal(activeB);
  const forceVal = -gradTotal(activeB);
  const ballX = toX(activeB);
  const ballY = toY(activeF);
  const arrowDx = clamp(forceVal * 15, -62, 62);
  const liveStrainPct = Math.round(agent.realityStrain * 100);

  const pushLivePin = (basis: { agentId: number; ax: number; ay: number; perp: number }, bVal: number) => {
    if (!onPinBelief) return;
    // Shrink orthogonal component near extremes so dragging to the wall achieves maximal 2D opposition to Reality y!
    const perpScale = Math.max(0, 1 - Math.abs(bVal) / 1.08);
    const p = basis.perp * perpScale;
    let bx = bVal * basis.ax - p * basis.ay;
    let by = bVal * basis.ay + p * basis.ax;
    const mag = Math.hypot(bx, by);
    if (mag > 1.08) {
      bx = (bx / mag) * 1.08;
      by = (by / mag) * 1.08;
    }
    onPinBelief(basis.agentId, bx, by);
  };

  const handleDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!interactive) return;
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    const bNew = fromX(clientToSvgX(e, w));
    const perp = agent.bx * -ay + agent.by * ax;
    const basis = { agentId: agent.id, ax, ay, perp };
    if (onPinBelief) {
      if (selectedCount <= 1) onFocusAgent?.(agent.id);
      setDragState({ ...basis, b: bNew });
      pushLivePin(basis, bNew);
    } else {
      setLocalProbeB(bNew);
    }
    onProbe?.();
  };

  const handleMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!interactive || !draggingRef.current) return;
    const bNew = fromX(clientToSvgX(e, w));
    if (onPinBelief && dragState) {
      setDragState((prev) => (prev ? { ...prev, b: bNew } : null));
      pushLivePin(dragState, bNew);
    } else if (!onPinBelief) {
      setLocalProbeB(bNew);
    }
  };

  const handleUp = () => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    if (onPinBelief) {
      setDragState(null);
      onPinBelief(null);
    } else {
      setLocalProbeB((cur) => (cur !== null ? cur + 1e-6 : null));
    }
  };

  const highStrain = isHolding || agent.realityStrain > 0.25;

  return (
    <div className={`sr-diagram-card${interactive ? " interactive" : ""}`}>
      <div className="sr-diagram-head">
        <span>
          {mode === "single"
            ? selectedCount > 1
              ? `Free-Energy Bowl F(b) · ${selectedCount} Agents`
              : `Free-Energy Bowl F(b) · #${agent.id}`
            : selectedCount > 1
              ? `Competing Bowls · ${selectedCount} Agents`
              : `Competing Bowls · #${agent.id}`}
        </span>
        <span
          className="sr-mono"
          style={{
            color:
              liveStrainPct >= 35
                ? "#fda4af"
                : isHolding || localProbeB !== null
                  ? "#fde68a"
                  : "#7dd3fc",
          }}
        >
          {isHolding
            ? liveStrainPct >= 10
              ? `HOLD · F ${activeF.toFixed(1)} · Strain ${liveStrainPct}%`
              : `HOLD · −∂F/∂b ${forceVal >= 0 ? "+" : ""}${forceVal.toFixed(1)}`
            : localProbeB !== null
              ? `−∂F/∂b ${forceVal >= 0 ? "+" : ""}${forceVal.toFixed(1)}`
              : `F = ${activeF.toFixed(2)}`}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className={`sr-svg-plot${interactive ? " draggable" : ""}`}
        onPointerDown={handleDown}
        onPointerMove={handleMove}
        onPointerUp={handleUp}
        onPointerCancel={handleUp}
      >
        <line x1={padX} y1={baseY} x2={w - padX} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        {mode === "competing" && (
          <>
            <path d={poly(valsWorld)} fill="none" stroke="#e2e8f0" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.72" />
            <path d={poly(valsPeers)} fill="none" stroke="#fb7185" strokeWidth="1.2" strokeDasharray="3 3" opacity="0.72" />
            {fMin > 0.08 && (
              <>
                <line
                  x1={padX}
                  y1={toY(fMin)}
                  x2={w - padX}
                  y2={toY(fMin)}
                  stroke="rgba(192,132,252,0.55)"
                  strokeDasharray="2 2"
                />
                <text x={w - padX - 2} y={toY(fMin) - 3} textAnchor="end" fontSize="8.5" fill="#d8b4fe">
                  floor F_min = {fMin.toFixed(2)}
                </text>
              </>
            )}
          </>
        )}

        <path
          d={poly(valsTotal)}
          fill="none"
          stroke={mode === "single" ? "#38bdf8" : "#f8fafc"}
          strokeWidth="2.1"
        />

        <circle cx={toX(yWorld)} cy={baseY} r="3" fill="#f8fafc" />
        {mode === "competing" && <circle cx={toX(yPeers)} cy={baseY} r="3" fill="#fb7185" />}

        {/* Live downhill gradient force arrow −∂F/∂b */}
        {Math.abs(arrowDx) > 4 && (
          <>
            <line
              x1={ballX}
              y1={ballY}
              x2={ballX + arrowDx}
              y2={ballY}
              stroke={liveStrainPct >= 35 ? "#fb7185" : "#fbbf24"}
              strokeWidth="2.1"
              strokeLinecap="round"
            />
            <polygon
              points={
                arrowDx > 0
                  ? `${ballX + arrowDx + 3},${ballY} ${ballX + arrowDx - 3},${ballY - 3} ${ballX + arrowDx - 3},${ballY + 3}`
                  : `${ballX + arrowDx - 3},${ballY} ${ballX + arrowDx + 3},${ballY - 3} ${ballX + arrowDx + 3},${ballY + 3}`
              }
              fill={liveStrainPct >= 35 ? "#fb7185" : "#fbbf24"}
            />
          </>
        )}

        {highStrain && (
          <circle
            cx={ballX}
            cy={ballY}
            r="9.5"
            fill="none"
            stroke={liveStrainPct >= 35 ? "rgba(251,113,133,0.55)" : "rgba(251,191,36,0.45)"}
            strokeWidth="1.4"
          />
        )}

        <circle
          cx={ballX}
          cy={ballY}
          r={isHolding || localProbeB !== null ? "5.8" : "5"}
          fill={
            isHolding
              ? liveStrainPct >= 35
                ? "#fb7185"
                : "#fbbf24"
              : localProbeB !== null
                ? "#fbbf24"
                : beliefVecColor(agent.bx, agent.by, 1)
          }
          stroke="#ffffff"
          strokeWidth="1.6"
        />

        <text x={padX} y={h - 2} fontSize="8.5" fill={isHolding ? "#fde68a" : "#cbd5e1"}>
          {isHolding
            ? "pinning live agent — watch map recoil & jitter!"
            : interactive
              ? "↔ drag & hold ball up wall to pin live belief"
              : "world evidence"}
        </text>
        <text x={w - padX} y={h - 2} textAnchor="end" fontSize="8.5" fill="#fda4af">
          {mode === "competing" ? "peer consensus" : `b* = ${bStar.toFixed(2)}`}
        </text>
      </svg>
    </div>
  );
}

/**
 * Live Perception (b_i) vs Active Public Speech / Mask (s_i) split gauge.
 * When interactive=true: drag either b (top track) or s (bottom track) directly to feel PIMO tension!
 */
export function PerceptionVsActionSvg({
  agent,
  snapshot,
  W,
  interactive = false,
  onProbe,
}: {
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  W: Float64Array;
  interactive?: boolean;
  onProbe?: () => void;
}) {
  const w = 292;
  const h = 80;
  const padX = 20;
  const plotW = w - padX * 2;
  const { mx, my } = peerMeanVec(agent, snapshot, W);
  let ax = mx - agent.targetBx;
  let ay = my - agent.targetBy;
  const aLen = Math.hypot(ax, ay);
  if (aLen > 0.12) {
    ax /= aLen;
    ay /= aLen;
  } else {
    ax = 1;
    ay = 0;
  }
  const toNorm = (vx: number, vy: number) => clamp(vx * ax + vy * ay, -1, 1);
  const normToX = (u: number) => padX + ((clamp(u, -1, 1) + 1) / 2) * plotW;
  const xToNorm = (sx: number) => clamp(((sx - padX) / plotW) * 2 - 1, -1, 1);

  const liveB = toNorm(agent.bx, agent.by);
  const liveS = toNorm(agent.sx, agent.sy);
  const rNorm = toNorm(agent.targetBx, agent.targetBy);
  const pNorm = toNorm(mx, my);

  const [probe, setProbe] = useState<{ track: "b" | "s"; val: number } | null>(null);
  const draggingRef = useRef(false);

  const activeB = probe?.track === "b" ? probe.val : liveB;
  const activeS = probe?.track === "s" ? probe.val : liveS;
  const bx = normToX(activeB);
  const sx = normToX(activeS);
  const rx = normToX(rNorm);
  const px = normToX(pNorm);
  const splitGap = Math.abs(activeS - activeB) * 0.5;
  const isPimo = splitGap > 0.18;

  const handleDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!interactive) return;
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    const sy = clientToSvgY(e, h);
    const track: "b" | "s" = sy < h * 0.5 ? "b" : "s";
    setProbe({ track, val: xToNorm(clientToSvgX(e, w)) });
    onProbe?.();
  };

  const handleMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!interactive || !draggingRef.current) return;
    setProbe((cur) => (cur ? { ...cur, val: xToNorm(clientToSvgX(e, w)) } : null));
  };

  const handleUp = () => {
    draggingRef.current = false;
    setProbe(null);
  };

  const authCost = 0.5 * 1.55 * (activeS - activeB) ** 2;
  const socCost = 0.5 * 5.2 * (activeS - pNorm) ** 2;

  return (
    <div className={`sr-diagram-card${interactive ? " interactive" : ""}`}>
      <div className="sr-diagram-head">
        <span>Perception (b) vs Mask (s) · #{agent.id}</span>
        <span className="sr-mono" style={{ color: isPimo ? "#d8b4fe" : "#94a3b8" }}>
          {probe
            ? `auth ${authCost.toFixed(2)} · soc ${socCost.toFixed(2)}`
            : `split ${Math.round(splitGap * 100)}%`}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className={`sr-svg-plot${interactive ? " draggable" : ""}`}
        onPointerDown={handleDown}
        onPointerMove={handleMove}
        onPointerUp={handleUp}
        onPointerCancel={handleUp}
      >
        <text x={padX} y={13} fontSize="8.5" fill="#94a3b8">
          INNER BELIEF b {interactive ? "(↔ drag)" : ""}
        </text>
        <line x1={padX} y1={25} x2={w - padX} y2={25} stroke="rgba(148,163,184,0.22)" strokeWidth="2" />
        <circle cx={rx} cy={25} r="3" fill="#f8fafc" opacity="0.85" />

        <text x={padX} y={73} fontSize="8.5" fill="#94a3b8">
          PUBLIC MASK s {interactive ? "(↔ drag)" : ""}
        </text>
        <line x1={padX} y1={54} x2={w - padX} y2={54} stroke="rgba(148,163,184,0.22)" strokeWidth="2" />
        <circle cx={px} cy={54} r="3" fill="#fb7185" opacity="0.85" />

        <line
          x1={bx}
          y1={25}
          x2={sx}
          y2={54}
          stroke={isPimo ? "#c084fc" : "rgba(148,163,184,0.45)"}
          strokeWidth={isPimo ? "2.6" : "1.2"}
          strokeDasharray={isPimo ? "3 2" : undefined}
        />

        <circle
          cx={bx}
          cy={25}
          r={probe?.track === "b" ? "6.2" : "5.5"}
          fill={beliefVecColor(agent.bx, agent.by, 1)}
          stroke="#ffffff"
          strokeWidth="1.5"
        />
        <circle
          cx={sx}
          cy={54}
          r={probe?.track === "s" ? "6.2" : "5.5"}
          fill="#0f172a"
          stroke={probe?.track === "s" ? "#d8b4fe" : beliefVecColor(agent.sx, agent.sy, 1)}
          strokeWidth="3.2"
        />

        <text x={w - padX} y={13} textAnchor="end" fontSize="8.5" fill="#e2e8f0">
          ● world y
        </text>
        <text x={w - padX} y={73} textAnchor="end" fontSize="8.5" fill="#fda4af">
          ● mentors s̄
        </text>
      </svg>
    </div>
  );
}

/**
 * Live BMS Sigmoid Cliff W_ij(||b_i - s_j||) matching exact predictive-coding engine math.
 * When interactive=true: drag a test peer horizontally along ||b_i - s_j|| to feel the trust cliff drop!
 */
export function BmsSigmoidCliffSvg({
  agent,
  snapshot,
  params,
  W,
  interactive = false,
  onProbe,
}: {
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  params: FieldParams;
  W: Float64Array;
  interactive?: boolean;
  onProbe?: (wVal: number) => void;
}) {
  const w = 292;
  const h = 90;
  const padL = 26;
  const padR = 14;
  const topY = 14;
  const baseY = h - 16;
  const plotW = w - padL - padR;
  const plotH = baseY - topY;

  const sel = clamp(params.bmsSelectivity, 0, 1);
  const piBms = 0.45 + 48.0 * sel * sel * sel * sel;
  const cPrior = 1.28 - 0.96 * sel;
  const toX = (diff: number) => padL + (clamp(diff, 0, 2.0) / 2.0) * plotW;
  const fromX = (sx: number) => clamp(((sx - padL) / plotW) * 2.0, 0, 2.0);
  const toY = (weight: number) => baseY - clamp(weight, 0, 1) * plotH;
  const evalW = (d: number) => 1 / (1 + Math.exp(-clamp(cPrior - 0.5 * piBms * d * d, -5, 5)));

  const [probeD, setProbeD] = useState<number | null>(null);
  const draggingRef = useRef(false);

  const pts: string[] = [];
  for (let k = 0; k <= 40; k++) {
    const d = (2.0 * k) / 40;
    pts.push(`${k === 0 ? "M" : "L"}${toX(d).toFixed(1)},${toY(evalW(d)).toFixed(1)}`);
  }

  const N = snapshot.agents.length;
  const peers: Array<{ id: number; diff: number; wij: number; bx: number; by: number }> = [];
  for (let j = 0; j < N; j++) {
    if (j === agent.id || !snapshot.agents[j].alive) continue;
    const other = snapshot.agents[j];
    const wij = W[agent.id * N + j];
    const diff = Math.hypot(agent.bx - other.sx, agent.by - other.sy);
    if (wij > 0.05 || diff > 0.7) {
      peers.push({ id: j, diff, wij, bx: other.bx, by: other.by });
    }
  }

  const handleDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!interactive) return;
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    const d = fromX(clientToSvgX(e, w));
    setProbeD(d);
    onProbe?.(evalW(d));
  };

  const handleMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!interactive || !draggingRef.current) return;
    const d = fromX(clientToSvgX(e, w));
    setProbeD(d);
    onProbe?.(evalW(d));
  };

  const handleUp = () => {
    draggingRef.current = false;
  };

  const probeW = probeD !== null ? evalW(probeD) : null;

  return (
    <div className={`sr-diagram-card${interactive ? " interactive" : ""}`}>
      <div className="sr-diagram-head">
        <span>Trust Cliff Wᵢⱼ(‖bᵢ−sⱼ‖) · #{agent.id}</span>
        <span
          className="sr-mono"
          style={{
            color: probeW !== null ? (probeW < 0.25 ? "#fda4af" : "#6ee7b7") : "#fbbf24",
          }}
        >
          {probeD !== null && probeW !== null
            ? `Δ=${probeD.toFixed(2)} → W=${probeW.toFixed(2)}`
            : `Π_bms = ${piBms.toFixed(1)}`}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className={`sr-svg-plot${interactive ? " draggable" : ""}`}
        onPointerDown={handleDown}
        onPointerMove={handleMove}
        onPointerUp={handleUp}
        onPointerCancel={handleUp}
      >
        <line x1={padL} y1={baseY} x2={w - padR} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        <line x1={padL} y1={topY} x2={padL} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        <line
          x1={padL}
          y1={toY(0.5)}
          x2={w - padR}
          y2={toY(0.5)}
          stroke="rgba(148,163,184,0.16)"
          strokeDasharray="2 3"
        />
        <path d={pts.join(" ")} fill="none" stroke="#38bdf8" strokeWidth="2.0" />
        {peers.slice(0, 14).map((p) => (
          <circle
            key={p.id}
            cx={toX(p.diff)}
            cy={toY(p.wij)}
            r="3.0"
            fill={beliefVecColor(p.bx, p.by, 0.92)}
            stroke="#0b1120"
            strokeWidth="0.9"
          />
        ))}
        {probeD !== null && probeW !== null && (
          <>
            <line
              x1={toX(probeD)}
              y1={topY}
              x2={toX(probeD)}
              y2={baseY}
              stroke="rgba(251,191,36,0.45)"
              strokeDasharray="2 2"
            />
            <circle
              cx={toX(probeD)}
              cy={toY(probeW)}
              r="5.2"
              fill={probeW < 0.25 ? "#fb7185" : "#34d399"}
              stroke="#ffffff"
              strokeWidth="1.6"
            />
          </>
        )}
        <text x={padL - 4} y={topY + 3} textAnchor="end" fontSize="8" fill="#94a3b8">
          1.0
        </text>
        <text x={padL - 4} y={baseY + 2} textAnchor="end" fontSize="8" fill="#94a3b8">
          0.0
        </text>
        <text x={padL} y={h - 3} fontSize="8.5" fill="#6ee7b7">
          {interactive ? "↔ drag along curve" : "agree (0)"}
        </text>
        <text x={w - padR} y={h - 3} textAnchor="end" fontSize="8.5" fill="#fda4af">
          disagree (‖Δ‖=2)
        </text>
      </svg>
    </div>
  );
}

/**
 * Live Gaussian Precision Bell Curves (Sharp Sheltered Apex vs Wide Exposed Leaf).
 * When interactive=true: drag horizontally to sharpen/widen a test bell σ²_test and watch α·ln(σ²/σ²) flip sign!
 */
export function PrecisionBellsSvg({
  snapshot,
  params,
  interactive = false,
  onProbe,
}: {
  snapshot: FieldSnapshot;
  params: FieldParams;
  interactive?: boolean;
  onProbe?: () => void;
}) {
  const w = 292;
  const h = 90;
  const padX = 16;
  const baseY = h - 16;
  const topY = 14;
  const plotW = w - padX * 2;
  const plotH = baseY - topY;

  const alive = snapshot.agents.filter((a) => a.alive);
  const sorted = [...alive].sort((a, b) => a.sigma2 - b.sigma2);
  const topMind =
    snapshot.metrics.apexId >= 0 && snapshot.agents[snapshot.metrics.apexId]?.alive
      ? snapshot.agents[snapshot.metrics.apexId]
      : sorted[0] ?? snapshot.agents[0];
  const leafMind = sorted[sorted.length - 1] ?? snapshot.agents[0];

  const [probeSig2, setProbeSig2] = useState<number | null>(null);
  const draggingRef = useRef(false);

  const effLeafSig2 = probeSig2 ?? leafMind.sigma2;
  const sigA = Math.sqrt(Math.max(0.012, topMind.sigma2));
  const sigB = Math.sqrt(Math.max(0.012, effLeafSig2));
  const logRatio = Math.log(effLeafSig2 / topMind.sigma2);
  const bonus = params.certaintyFeedback * 2.1 * logRatio;

  const toX = (b: number) => padX + ((clamp(b, -1.35, 1.35) + 1.35) / 2.7) * plotW;
  const peakRef = 1 / Math.sqrt(0.015);

  const bellPath = (mu: number, sig: number) => {
    const pts: string[] = [];
    for (let k = 0; k <= 48; k++) {
      const x = -1.35 + (2.7 * k) / 48;
      const z = (x - mu) / sig;
      const pdf = (1 / sig) * Math.exp(-0.5 * z * z);
      const y = baseY - clamp(pdf / peakRef, 0, 1.02) * plotH;
      pts.push(`${k === 0 ? "M" : "L"}${toX(x).toFixed(1)},${y.toFixed(1)}`);
    }
    return pts.join(" ");
  };

  const xToSig2 = (sx: number) => {
    const frac = clamp((sx - padX) / plotW, 0, 1);
    return clamp(0.015 + frac * frac * 0.86, 0.015, 0.88);
  };

  const handleDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!interactive) return;
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    setProbeSig2(xToSig2(clientToSvgX(e, w)));
    onProbe?.();
  };

  const handleMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!interactive || !draggingRef.current) return;
    setProbeSig2(xToSig2(clientToSvgX(e, w)));
  };

  const handleUp = () => {
    draggingRef.current = false;
  };

  return (
    <div className={`sr-diagram-card${interactive ? " interactive" : ""}`}>
      <div className="sr-diagram-head">
        <span>
          Precision Bells: #{topMind.id} vs {probeSig2 !== null ? "Probe" : `#${leafMind.id}`}
        </span>
        <span
          className="sr-mono"
          style={{ color: bonus >= 0 ? "#fcd34d" : "#67e8f9" }}
        >
          Δℓ = {bonus >= 0 ? "+" : ""}
          {bonus.toFixed(1)} {bonus >= 0.4 ? "(defer ↑)" : bonus <= -0.4 ? "(lead ↓)" : "(flat)"}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className={`sr-svg-plot${interactive ? " draggable" : ""}`}
        onPointerDown={handleDown}
        onPointerMove={handleMove}
        onPointerUp={handleUp}
        onPointerCancel={handleUp}
        onDoubleClick={() => setProbeSig2(null)}
      >
        <line x1={padX} y1={baseY} x2={w - padX} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        <path
          d={bellPath(probeSig2 !== null ? 0.35 : leafMind.bx, sigB)}
          fill="rgba(56,189,248,0.16)"
          stroke="#38bdf8"
          strokeWidth="1.7"
        />
        <path
          d={bellPath(probeSig2 !== null ? -0.35 : topMind.bx, sigA)}
          fill="rgba(251,191,36,0.20)"
          stroke="#fbbf24"
          strokeWidth="2.0"
        />
        <text x={padX} y={h - 3} fontSize="8.5" fill="#fde68a">
          Apex σ²={topMind.sigma2.toFixed(2)}
        </text>
        <text x={w - padX} y={h - 3} textAnchor="end" fontSize="8.5" fill="#7dd3fc">
          {interactive ? `↔ drag width σ²=${effLeafSig2.toFixed(2)}` : `Leaf σ²=${effLeafSig2.toFixed(2)}`}
        </text>
      </svg>
    </div>
  );
}

/**
 * Live Multi-Step Expected Free Energy G(pi) Policy Ranking (Risk - Info Gain).
 */
export function EfePolicyBars({ agent }: { agent: FieldAgent }) {
  const plan = agent.plan;
  if (!plan) {
    return (
      <div className="sr-diagram-card">
        <div className="sr-diagram-head">
          <span>Expected Free Energy G(π)</span>
          <span className="sr-mono" style={{ color: "#64748b" }}>
            OFF
          </span>
        </div>
        <div className="sr-slider-hint" style={{ padding: "2px 0" }}>
          Enable <strong>G(π) Plan</strong> to evaluate multi-step Risk − Info Gain policies.
        </div>
      </div>
    );
  }
  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>G(π) = Risk − Info Gain · #{agent.id}</span>
        <span className="sr-mono" style={{ color: "#67e8f9" }}>
          {plan.winningSocial}
        </span>
      </div>
      <div className="sr-efe-list">
        {plan.socialPolicies.map((pol) => {
          const isWin = pol.id === plan.winningSocial;
          return (
            <div key={pol.id} className={`sr-efe-row${isWin ? " win" : ""}`}>
              <div className="sr-efe-head">
                <span>{pol.label}</span>
                <span className="sr-efe-nums">
                  <em className="risk">R {pol.risk.toFixed(1)}</em>
                  <em className="info">I {pol.infoGain.toFixed(1)}</em>
                  <strong>{Math.round(pol.prob * 100)}%</strong>
                </span>
              </div>
              <div className="sr-efe-track">
                <div
                  className="sr-efe-fill"
                  style={{
                    width: `${Math.round(pol.prob * 100)}%`,
                    background: isWin ? "#38bdf8" : "rgba(148,163,184,0.45)",
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
