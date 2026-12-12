import { useEffect, useRef, useState } from "react";
import { beliefVecColor, clamp } from "./colorMap.js";
import type { RealmAgent, RealmSnapshot } from "./realmTypes.js";

function peerMeanVec(
  a: RealmAgent,
  snap: RealmSnapshot,
): { mx: number; my: number; totalW: number } {
  const N = snap.agents.length;
  let sx = 0;
  let sy = 0;
  let den = 0;
  for (let j = 0; j < N; j++) {
    if (j === a.id || !snap.agents[j]?.alive) continue;
    const wij = snap.W[a.id * N + j] ?? 0;
    if (wij > 0.08) {
      sx += wij * snap.agents[j]!.sx;
      sy += wij * snap.agents[j]!.sy;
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

export interface MiniCurveSpec {
  readonly fn: (x: number) => number;
  readonly label: string;
  readonly emphasis?: boolean;
}

export function MiniCurve({
  domain,
  curves,
  xLabel,
  yLabel,
  xTicks,
}: {
  domain: readonly [number, number];
  curves: readonly MiniCurveSpec[];
  xLabel: string;
  yLabel: string;
  xTicks: readonly { readonly x: number; readonly label: string }[];
}) {
  const W = 300;
  const H = 128;
  const padL = 30;
  const padR = 8;
  const padT = 8;
  const padB = 22;
  const sx = (x: number) => padL + ((x - domain[0]) / (domain[1] - domain[0])) * (W - padL - padR);
  const sy = (y: number) => padT + (1 - y) * (H - padT - padB);

  const path = (fn: (x: number) => number) => {
    const n = 80;
    let d = "";
    for (let k = 0; k <= n; k++) {
      const x = domain[0] + (k / n) * (domain[1] - domain[0]);
      d += `${k === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(clamp(fn(x), 0, 1)).toFixed(1)}`;
    }
    return d;
  };

  const faint = curves.filter((c) => !c.emphasis);
  const main = curves.find((c) => c.emphasis);

  return (
    <figure className="sr-explain-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} against ${xLabel}`}>
        {[0, 0.5, 1].map((y) => (
          <g key={y}>
            <line x1={padL} x2={W - padR} y1={sy(y)} y2={sy(y)} className="grid" />
            <text x={padL - 5} y={sy(y) + 3} textAnchor="end" className="tick">
              {Math.round(y * 100)}%
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t.label} x={sx(t.x)} y={H - 7} textAnchor="middle" className="tick">
            {t.label}
          </text>
        ))}
        {faint.map((c) => (
          <path key={c.label} d={path(c.fn)} className="curve faint" />
        ))}
        {main && <path d={path(main.fn)} className="curve main" />}
      </svg>
      <figcaption>
        <span className="axis">
          ↑ {yLabel} · → {xLabel}
        </span>
        <span className="legend">
          {main && (
            <span className="key main">
              <i /> {main.label}
            </span>
          )}
          {faint.map((c) => (
            <span key={c.label} className="key faint">
              <i /> {c.label}
            </span>
          ))}
        </span>
      </figcaption>
    </figure>
  );
}

export function BeliefCompass2DSvg({
  snapshot,
  binaryStrength,
  focalId,
}: {
  snapshot: RealmSnapshot;
  binaryStrength: number;
  focalId: number | null;
}) {
  const size = 104;
  const cx = 146;
  const cy = 52;
  const rad = 40;
  const toX = (bx: number) => cx + clamp(bx, -1.1, 1.1) * (rad / 1.1);
  const toY = (by: number) => cy - clamp(by, -1.1, 1.1) * (rad / 1.1);
  const bin = clamp(binaryStrength, 0, 1);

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
            stroke={`rgba(244, 63, 94, ${0.25 + 0.6 * bin})`}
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

export function FreeEnergyBowlSvg({
  agent,
  snapshot,
  piWorldBase,
  mode,
  interactive = false,
  selectedCount = 1,
  onPinBelief,
  onFocusAgent,
}: {
  agent: RealmAgent;
  snapshot: RealmSnapshot;
  piWorldBase: number;
  mode: "single" | "competing";
  interactive?: boolean;
  selectedCount?: number;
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

  const { mx, my, totalW } = peerMeanVec(agent, snapshot);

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
    const dx = mx - agent.localWorldBx;
    const dy = my - agent.localWorldBy;
    const aLen = Math.hypot(dx, dy);
    if (aLen > 0.12) {
      ax = dx / aLen;
      ay = dy / aLen;
    } else {
      const bdx = agent.bx - agent.localWorldBx;
      const bdy = agent.by - agent.localWorldBy;
      const bLen = Math.hypot(bdx, bdy);
      if (bLen > 0.12) {
        ax = bdx / bLen;
        ay = bdy / bLen;
      }
    }
  } else {
    const yLen = Math.hypot(agent.localWorldBx, agent.localWorldBy);
    if (yLen > 0.12) {
      ax = agent.localWorldBx / yLen;
      ay = agent.localWorldBy / yLen;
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
  const yWorld = proj(agent.localWorldBx, agent.localWorldBy);
  const yPeers = proj(mx, my);

  const piWorld = clamp(piWorldBase * Math.max(0.25, agent.effExposure), 0.18, 4.0);
  const piPeers = mode === "competing" ? clamp(totalW > 0.1 ? 2.2 : 0.3, 0.2, 3.2) : 0;

  const evalWorld = (b: number) => 0.5 * piWorld * (b - yWorld) * (b - yWorld);
  const evalPeers = (b: number) => 0.5 * piPeers * (b - yPeers) * (b - yPeers);
  const evalTotal = (b: number) => evalWorld(b) + evalPeers(b);
  const gradTotal = (b: number) => piWorld * (b - yWorld) + piPeers * (b - yPeers);

  const bStar =
    piWorld + piPeers > 1e-4 ? (piWorld * yWorld + piPeers * yPeers) / (piWorld + piPeers) : 0;
  const fMin = evalTotal(bStar);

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
            ? `HOLD · F ${activeF.toFixed(1)}`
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

        <circle
          cx={ballX}
          cy={ballY}
          r={isHolding ? 6.2 : 5.2}
          fill={beliefVecColor(agent.bx, agent.by, 1)}
          stroke={highStrain ? "#fb7185" : "#ffffff"}
          strokeWidth={highStrain ? "2.0" : "1.5"}
        />

        <text x={padX} y={topY + 4} fontSize="8.5" fill="#cbd5e1">
          {interactive ? "↔ drag ball to test belief clash" : "world"}
        </text>
      </svg>
    </div>
  );
}

export function PerceptionVsActionSvg({
  agent,
  snapshot,
}: {
  agent: RealmAgent;
  snapshot: RealmSnapshot;
}) {
  const w = 292;
  const h = 84;
  const padX = 24;
  const plotW = w - padX * 2;
  const { mx, my } = peerMeanVec(agent, snapshot);

  let ax = mx - agent.localWorldBx;
  let ay = my - agent.localWorldBy;
  const len = Math.hypot(ax, ay);
  if (len > 0.12) {
    ax /= len;
    ay /= len;
  } else {
    ax = 1;
    ay = 0;
  }
  const toNorm = (vx: number, vy: number) => clamp((vx * ax + vy * ay + 1.1) / 2.2, 0.04, 0.96);
  const toX = (n: number) => padX + clamp(n, 0.04, 0.96) * plotW;

  const bx = toX(toNorm(agent.bx, agent.by));
  const sx = toX(toNorm(agent.sx, agent.sy));
  const rx = toX(toNorm(agent.localWorldBx, agent.localWorldBy));
  const px = toX(toNorm(mx, my));
  const isMasked = agent.maskGap > 0.16;

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>Belief (b) vs Public Mask (s) · #{agent.id}</span>
        <span className="sr-mono" style={{ color: isMasked ? "#d8b4fe" : "#94a3b8" }}>
          split {Math.round(agent.maskGap * 100)}%
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="sr-svg-plot">
        <text x={padX} y={13} fontSize="8.5" fill="#94a3b8">
          INNER BELIEF b
        </text>
        <line x1={padX} y1={25} x2={w - padX} y2={25} stroke="rgba(148,163,184,0.22)" strokeWidth="2" />
        <circle cx={rx} cy={25} r="3" fill="#f8fafc" opacity="0.85" />

        <text x={padX} y={73} fontSize="8.5" fill="#94a3b8">
          PUBLIC SPEECH s
        </text>
        <line x1={padX} y1={54} x2={w - padX} y2={54} stroke="rgba(148,163,184,0.22)" strokeWidth="2" />
        <circle cx={px} cy={54} r="3" fill="#fb7185" opacity="0.85" />

        <line
          x1={bx}
          y1={25}
          x2={sx}
          y2={54}
          stroke={isMasked ? "#c084fc" : "rgba(148,163,184,0.45)"}
          strokeWidth={isMasked ? "2.6" : "1.2"}
          strokeDasharray={isMasked ? "3 2" : undefined}
        />

        <circle
          cx={bx}
          cy={25}
          r="5.5"
          fill={beliefVecColor(agent.bx, agent.by, 1)}
          stroke="#ffffff"
          strokeWidth="1.5"
        />
        <circle
          cx={sx}
          cy={54}
          r="5.5"
          fill="#0f172a"
          stroke={beliefVecColor(agent.sx, agent.sy, 1)}
          strokeWidth="3.2"
        />

        <text x={w - padX} y={13} textAnchor="end" fontSize="8.5" fill="#e2e8f0">
          ● world z
        </text>
        <text x={w - padX} y={73} textAnchor="end" fontSize="8.5" fill="#fda4af">
          ● peers s̄
        </text>
      </svg>
    </div>
  );
}

export function PrecisionBellsSvg({
  snapshot,
  certaintyDeference,
}: {
  snapshot: RealmSnapshot;
  certaintyDeference: number;
}) {
  const w = 292;
  const h = 90;
  const padX = 16;
  const baseY = h - 16;
  const topY = 14;
  const plotW = w - padX * 2;
  const plotH = baseY - topY;

  const sorted = [...snapshot.agents].filter((a) => a.alive).sort((a, b) => a.sigma2 - b.sigma2);
  const topMind =
    snapshot.metrics.apexId >= 0 && snapshot.agents[snapshot.metrics.apexId]?.alive
      ? snapshot.agents[snapshot.metrics.apexId]!
      : sorted[0] ?? snapshot.agents[0]!;
  const leafMind = sorted[sorted.length - 1] ?? snapshot.agents[0]!;

  const sigA = Math.sqrt(Math.max(0.012, topMind.sigma2));
  const sigB = Math.sqrt(Math.max(0.012, leafMind.sigma2));
  const c = clamp(certaintyDeference, 0, 1);
  const sigSoc2 = 2.4 * Math.pow(0.008 / 2.4, c * c);
  const igLeafToTop = Math.log1p(leafMind.sigma2 / (topMind.sigma2 + sigSoc2));
  const igTopToLeaf = Math.log1p(topMind.sigma2 / (leafMind.sigma2 + sigSoc2));
  const bonus = 1.45 * c * (igLeafToTop - igTopToLeaf);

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

  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>
          Precision Bells: #{topMind.id} vs #{leafMind.id}
        </span>
        <span className="sr-mono" style={{ color: bonus >= 0.2 ? "#fcd34d" : "#67e8f9" }}>
          ΔIG = {bonus >= 0 ? "+" : ""}
          {bonus.toFixed(2)}
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="sr-svg-plot">
        <line x1={padX} y1={baseY} x2={w - padX} y2={baseY} stroke="rgba(148,163,184,0.22)" />
        <path
          d={bellPath(leafMind.bx, sigB)}
          fill="rgba(56,189,248,0.16)"
          stroke="#38bdf8"
          strokeWidth="1.7"
        />
        <path
          d={bellPath(topMind.bx, sigA)}
          fill="rgba(251,191,36,0.20)"
          stroke="#fbbf24"
          strokeWidth="2.0"
        />
        <text x={padX} y={h - 3} fontSize="8.5" fill="#fde68a">
          Surest σ²={topMind.sigma2.toFixed(2)}
        </text>
        <text x={w - padX} y={h - 3} textAnchor="end" fontSize="8.5" fill="#7dd3fc">
          Outer σ²={leafMind.sigma2.toFixed(2)}
        </text>
      </svg>
    </div>
  );
}

export function AgencySourceBars({ agent }: { agent: RealmAgent }) {
  const rW = clamp(Math.tanh(agent.worldResp), 0, 1);
  const rS = clamp(Math.tanh(2.6 * agent.socialResp), 0, 1);
  const rows = [
    { label: "Shaping the world", val: rW, color: "#34d399" },
    { label: "Moving peers", val: rS, color: "#38bdf8" },
  ];
  return (
    <div className="sr-diagram-card">
      <div className="sr-diagram-head">
        <span>Where agency comes from · #{agent.id}</span>
        <span className="sr-mono" style={{ color: agent.agencyDeficit > 0.1 ? "#fbbf24" : "#6ee7b7" }}>
          E {Math.round(agent.empowerment * 100)}%
        </span>
      </div>
      <div className="sr-efe-list">
        {rows.map((row) => (
          <div key={row.label} className="sr-efe-row">
            <div className="sr-efe-head">
              <span>{row.label}</span>
              <span className="sr-efe-nums">
                <strong>{Math.round(row.val * 100)}%</strong>
              </span>
            </div>
            <div className="sr-efe-track">
              <div
                className="sr-efe-fill"
                style={{ width: `${Math.round(row.val * 100)}%`, background: row.color }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
