import { useEffect, useState } from "react";
import {
  clamp,
  type FieldAgent,
  type FieldParams,
  type FieldSnapshot,
} from "../engine/fieldEngine";
import {
  ActiveInferenceLoop,
  type LoopChapterFocus,
  type LoopSlotId,
} from "./ActiveInferenceLoop";
import { AIF_ROLES, type AifRole, type MathSymbolInfo } from "./mathRoles";
import { MBrace, MFrac, MNorm, MOp, MTerm, MVar } from "./MathTypeset";

type EqDisplayMode = "words" | "symbols" | "numbers";

interface Props {
  focus: LoopChapterFocus;
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  params: FieldParams;
  W: Float64Array;
  activeRole: AifRole | null;
  onHoverRole: (role: AifRole | null) => void;
  sheetMode?: boolean;
}

function computeAgentStats(
  a: FieldAgent,
  snapshot: FieldSnapshot,
  params: FieldParams,
  W: Float64Array,
) {
  const N = snapshot.agents.length;
  const piWorld = clamp(a.piExt, 0.25, 6.0);
  const worldErr = Math.hypot(a.bx - a.targetBx, a.by - a.targetBy);
  const worldTerm = 0.5 * piWorld * worldErr * worldErr;

  let socSq = 0;
  let wSum = 0;
  let meanD = 0;
  let dCnt = 0;
  for (let j = 0; j < N; j++) {
    if (j === a.id || !snapshot.agents[j].alive) continue;
    const d2 = (a.bx - snapshot.agents[j].sx) ** 2 + (a.by - snapshot.agents[j].sy) ** 2;
    meanD += Math.sqrt(d2);
    dCnt += 1;
    const wij = W[a.id * N + j];
    if (wij > 0.08) {
      socSq += wij * d2;
      wSum += wij;
    }
  }
  const peerTerm = wSum > 0.05 ? 0.5 * (2.4 / (wSum + 0.9)) * socSq : 0;
  const maskTerm = 0.5 * 1.55 * (a.maskGap * 2) ** 2;
  const fTot = worldTerm + peerTerm + maskTerm;

  const sel = clamp(params.bmsSelectivity, 0, 1);
  const piBms = 0.45 + 48.0 * sel * sel * sel * sel;
  const cPrior = 1.28 - 0.96 * sel;

  const alive = snapshot.agents.filter((x) => x.alive);
  const sorted = [...alive].sort((x, y) => x.sigma2 - y.sigma2);
  const topSig2 = sorted[0]?.sigma2 ?? 0.04;
  const leafSig2 = sorted[sorted.length - 1]?.sigma2 ?? 0.65;
  const defBonus = params.certaintyFeedback * 2.1 * Math.log(leafSig2 / Math.max(0.012, topSig2));

  const win = a.plan?.socialPolicies.find((p) => p.id === a.plan?.winningSocial);

  return {
    piWorld,
    worldErr,
    worldTerm,
    peerTerm,
    maskTerm,
    fTot,
    meanD: dCnt > 0 ? meanD / dCnt : 0,
    piBms,
    cPrior,
    topSig2,
    leafSig2,
    defBonus,
    win,
  };
}

/**
 * Progressive 3Blue1Brown-Style Master System Card.
 *
 * Three readable modes on the exact same 4-equation system:
 *   - "Words"   : plain-English toolkit view ("Surprise = World Gap + Peer Gap + Mask Strain")
 *   - "Symbols" : clean serif math with stacked fractions & semantic color-coding
 *   - "Numbers" : live substituted values from the running agent
 */
export function MasterSystemCard({
  focus,
  agent,
  snapshot,
  params,
  W,
  activeRole,
  onHoverRole,
  sheetMode = false,
}: Props) {
  const [mode, setMode] = useState<EqDisplayMode>("words");
  const [hoverSym, setHoverSym] = useState<MathSymbolInfo | null>(null);
  const [pinnedSym, setPinnedSym] = useState<MathSymbolInfo | null>(null);
  const [manualToggle, setManualToggle] = useState<Record<string, boolean>>({});

  const s = computeAgentStats(agent, snapshot, params, W);
  const showNumbers = mode === "numbers";
  const showWords = mode === "words";
  const inspectSym = pinnedSym ?? hoverSym;

  const handleInspect = (info: MathSymbolInfo | null, pin = false) => {
    if (pin && info) {
      setPinnedSym((cur) => (cur?.id === info.id ? null : info));
      onHoverRole(info.role);
      return;
    }
    setHoverSym(info);
    if (!pinnedSym) onHoverRole(info ? info.role : null);
  };

  const rowLit = (row: "F" | "dyn" | "gate" | "plan"): boolean => {
    if (!params.enableAif) return false;
    if (sheetMode || focus === "loop") return true;
    if (focus === "perception") return row === "F" || row === "dyn";
    if (focus === "action") return row === "F" || row === "dyn";
    if (focus === "blanket") return row === "gate";
    if (focus === "precision") return row === "gate";
    return row === "plan";
  };

  const rowOpen = (row: "F" | "dyn" | "gate" | "plan"): boolean => {
    if (sheetMode || focus === "loop") return true;
    if (manualToggle[row] !== undefined) return manualToggle[row];
    return rowLit(row);
  };

  const toggleRow = (row: "F" | "dyn" | "gate" | "plan") => {
    if (sheetMode) return;
    setManualToggle((prev) => ({ ...prev, [row]: !rowOpen(row) }));
  };

  const termDim = (part: "world" | "peers" | "mask" | "perc" | "act" | "bms" | "def"): boolean => {
    if (sheetMode || focus === "loop") return false;
    if (focus === "perception") return part === "mask" || part === "act";
    if (focus === "action") return part === "world" || part === "perc";
    if (focus === "blanket") return part === "def" || part === "mask";
    if (focus === "precision") return part === "bms";
    return false;
  };

  // Live-bound symbol metadata
  const symF: MathSymbolInfo = {
    id: "F",
    role: "energy",
    sym: "Fᵢ",
    name: "Variational Free Energy",
    val: s.fTot.toFixed(2),
    meaning: "Total precision-weighted surprise — the ONE score every perception and action update reduces.",
  };
  const symWorldChunk: MathSymbolInfo = {
    id: "worldChunk",
    role: "sense",
    sym: "½ Πw ‖bᵢ − yᵢ‖²",
    name: "World Mismatch",
    val: s.worldTerm.toFixed(2),
    meaning: "Empirical pull: how far private belief bᵢ sits from external Reality yᵢ, weighted by exposure Πw.",
  };
  const symPeerChunk: MathSymbolInfo = {
    id: "peerChunk",
    role: "precision",
    sym: "½ Σ Wᵢⱼ ‖bᵢ − sⱼ‖²",
    name: "Trusted Peers Mismatch",
    val: s.peerTerm.toFixed(2),
    meaning: "Social pull from neighbors' public speech sⱼ, gated by each neighbor's trust weight Wᵢⱼ from Eq. 3.",
  };
  const symMaskChunk: MathSymbolInfo = {
    id: "maskChunk",
    role: "active",
    sym: "Mask Strain (Πₐ, Πc)",
    name: "Mask / Conformity Strain",
    val: s.maskTerm.toFixed(2),
    meaning: "Balances inner authenticity (sᵢ ≈ bᵢ) against social pressure (sᵢ ≈ peers). High Πc opens a violet PIMO mask.",
  };
  const isBinary = params.binaryPrior >= 0.45;
  const symPriorChunk: MathSymbolInfo = {
    id: "priorChunk",
    role: "internal",
    sym: isBinary ? "U_bin(bᵢ)" : "U_ring(bᵢ)",
    name: isBinary ? "Black-and-white prior (two poles)" : "Nuanced prior (open plane)",
    val: isBinary ? `bin ${Math.round(params.binaryPrior * 100)}%` : "360° ℝ²",
    meaning: isBinary
      ? "Plugs an anisotropic double-well into Fᵢ: crushes perpendicular bᵧ → 0 and pulls bₓ toward ±0.88 (Us-vs-Them)."
      : "Plugs a rotationally symmetric ring prior into Fᵢ: every 360° direction has equal prior energy (2D Plurality).",
  };
  const symPerc: MathSymbolInfo = {
    id: "perc",
    role: "internal",
    sym: "dbᵢ/dt = −∂Fᵢ/∂bᵢ",
    name: "Perception (Change Mind)",
    val: `‖b‖ = ${Math.hypot(agent.bx, agent.by).toFixed(2)}`,
    meaning: "Updates hidden belief bᵢ downhill in Fᵢ so predictions match incoming sensations.",
  };
  const symAct: MathSymbolInfo = {
    id: "act",
    role: "active",
    sym: "dsᵢ/dt = −∂Fᵢ/∂sᵢ,  −∇ₓFᵢ",
    name: "Action (Mask & Move)",
    val: `mask ${Math.round(agent.maskGap * 100)}%`,
    meaning: "Reduces the SAME Fᵢ by shifting public speech sᵢ or steering in space — changing what peers sense next.",
  };
  const symW: MathSymbolInfo = {
    id: "Wij",
    role: "precision",
    sym: "Wᵢⱼ",
    name: "Blanket Trust Weight",
    val: agent.outTrust.toFixed(2),
    meaning: "Probability [0..1] that neighbor j stays inside your generative model (plugs straight into Eq. 1).",
  };
  const symBms: MathSymbolInfo = {
    id: "bms",
    role: "precision",
    sym: "−½ Πbms ‖bᵢ − sⱼ‖²",
    name: "Sensitivity to disagreement",
    val: `Π = ${s.piBms.toFixed(1)}`,
    meaning: "How fast trust Wᵢⱼ falls as a neighbour's words sⱼ drift from my belief bᵢ. High settings turn it into a cliff (separate clusters, shunning).",
  };
  const symDef: MathSymbolInfo = {
    id: "def",
    role: "precision",
    sym: "+α ln(σᵢ² / σⱼ²)",
    name: "Trust in confident people",
    val: `${s.defBonus >= 0 ? "+" : ""}${s.defBonus.toFixed(1)}`,
    meaning: "Uncertain outer leaves (wide σᵢ²) defer upward to confident sheltered cores (narrow σⱼ²), building Pyramids.",
  };
  const symG: MathSymbolInfo = {
    id: "G",
    role: "energy",
    sym: "G(π)",
    name: "Expected Free Energy",
    val: s.win ? (s.win.risk - s.win.infoGain).toFixed(1) : "OFF",
    meaning: "Scores imagined 5-step future trajectories π — lowest G(π) wins softmax policy selection.",
  };
  const symRisk: MathSymbolInfo = {
    id: "risk",
    role: "world",
    sym: "Risk(π)",
    name: "Pragmatic Risk",
    val: s.win ? s.win.risk.toFixed(1) : "—",
    meaning: "Expected future predator collision or projected shunning cost.",
  };
  const symInfo: MathSymbolInfo = {
    id: "info",
    role: "active",
    sym: "InfoGain(π)",
    name: "Epistemic Curiosity",
    val: s.win ? s.win.infoGain.toFixed(1) : "—",
    meaning: "Expected uncertainty reduction ½ ln(1 + σ²Π) from investigating Counter-Reality.",
  };

  const activeRoleMeta = activeRole ? AIF_ROLES[activeRole] : null;

  return (
    <div className={`sr-master-eq${sheetMode ? " sheet" : ""}`}>
      <div className="sr-master-eq-head">
        <div className="sr-master-eq-title-wrap">
          <span className="sr-master-eq-kicker">
            {sheetMode ? "Four Connected Laws · Tap Any Piece" : "4-Equation System"}
          </span>
        </div>

        <div className="sr-live-eq-toggle" role="group" aria-label="Equation display mode">
          <button
            type="button"
            className={mode === "words" ? "active" : ""}
            onClick={() => setMode("words")}
          >
            Words
          </button>
          <button
            type="button"
            className={mode === "symbols" ? "active" : ""}
            onClick={() => setMode("symbols")}
          >
            Symbols
          </button>
          <button
            type="button"
            className={mode === "numbers" ? "active" : ""}
            onClick={() => setMode("numbers")}
          >
            Numbers
          </button>
        </div>
      </div>

      {/* === ROW 1: VARIATIONAL FREE ENERGY F_i === */}
      <div className={`sr-eq-block${rowLit("F") ? " lit" : " dim"}${rowOpen("F") ? "" : " collapsed"}`}>
        <button
          type="button"
          className="sr-eq-block-tag"
          onClick={() => toggleRow("F")}
          disabled={sheetMode}
        >
          <span className="sr-eq-num">1</span>
          <span className="sr-eq-block-name">Total Surprise (Free Energy Fᵢ)</span>
          {!rowOpen("F") && (
            <span className="sr-eq-collapsed-val">F = {s.fTot.toFixed(2)}</span>
          )}
          <span className="sr-eq-tag-pill pure">Pure AIF</span>
          {!sheetMode && <span className="sr-eq-caret">{rowOpen("F") ? "▾" : "▸"}</span>}
        </button>

        {rowOpen("F") && (
          <div className={`sr-m-display${showWords ? " words" : ""}`}>
            <MTerm
              info={symF}
              showNumbers={showNumbers}
              activeRole={activeRole}
              activeSymId={inspectSym?.id ?? null}
              onInspect={handleInspect}
            >
              {showWords ? <span className="sr-m-word">Surprise Fᵢ</span> : <MVar v="F" sub="i" />}
            </MTerm>
            <MOp>=</MOp>
            <MBrace
              label="Reality o"
              role="sense"
              dim={termDim("world")}
              lit={activeRole === "sense"}
              onHover={onHoverRole}
            >
              <MTerm
                info={symWorldChunk}
                showNumbers={showNumbers}
                activeRole={activeRole}
                activeSymId={inspectSym?.id ?? null}
                onInspect={handleInspect}
              >
                {showWords ? (
                  <span className="sr-m-word">World Gap</span>
                ) : (
                  <>
                    <MFrac num="1" den="2" compact />
                    <MVar v="Π" sub="w" roman />
                    <MNorm>
                      <MVar v="b" sub="i" vec />
                      <MOp>−</MOp>
                      <MVar v="y" sub="i" vec />
                    </MNorm>
                  </>
                )}
              </MTerm>
            </MBrace>
            <MOp>+</MOp>
            <MBrace
              label="Peers (via Eq. 3)"
              role="precision"
              dim={termDim("peers")}
              lit={activeRole === "precision"}
              onHover={onHoverRole}
            >
              <MTerm
                info={symPeerChunk}
                showNumbers={showNumbers}
                activeRole={activeRole}
                activeSymId={inspectSym?.id ?? null}
                onInspect={handleInspect}
              >
                {showWords ? (
                  <span className="sr-m-word">Peer Gap</span>
                ) : (
                  <>
                    <MFrac num="1" den="2" compact />
                    <span className="sr-m-sum">
                      Σ<sub>j</sub>
                    </span>
                    <MVar v="W" sub="ij" />
                    <MNorm>
                      <MVar v="b" sub="i" vec />
                      <MOp>−</MOp>
                      <MVar v="s" sub="j" vec />
                    </MNorm>
                  </>
                )}
              </MTerm>
            </MBrace>
            <MOp>+</MOp>
            <MBrace
              label={isBinary ? "Prior μ (±e₁)" : "Prior μ (ℝ²)"}
              role="internal"
              lit={activeRole === "internal"}
              onHover={onHoverRole}
            >
              <MTerm
                info={symPriorChunk}
                showNumbers={showNumbers}
                activeRole={activeRole}
                activeSymId={inspectSym?.id ?? null}
                onInspect={handleInspect}
              >
                {showWords ? (
                  <span className="sr-m-word">{isBinary ? "±e₁ Double-Well" : "360° Ring Prior"}</span>
                ) : (
                  <>
                    <MVar v="U" sub={isBinary ? "bin" : "ring"} />(<MVar v="b" sub="i" vec />)
                  </>
                )}
              </MTerm>
            </MBrace>
            <MOp>+</MOp>
            <MBrace
              label="Mask Action a"
              role="active"
              dim={termDim("mask")}
              lit={activeRole === "active"}
              onHover={onHoverRole}
            >
              <MTerm
                info={symMaskChunk}
                showNumbers={showNumbers}
                activeRole={activeRole}
                activeSymId={inspectSym?.id ?? null}
                onInspect={handleInspect}
              >
                {showWords ? (
                  <span className="sr-m-word">Mask Strain</span>
                ) : (
                  <>
                    <MVar v="Π" sub="a" roman />
                    <MNorm>
                      <MVar v="s" sub="i" vec />
                      <MOp>−</MOp>
                      <MVar v="b" sub="i" vec />
                    </MNorm>
                    <MOp>+</MOp>
                    <MVar v="Π" sub="c" roman />
                    <MNorm>
                      <MVar v="s" sub="i" vec />
                      <MOp>−</MOp>
                      <MVar v="s̄" sub="i" vec />
                    </MNorm>
                  </>
                )}
              </MTerm>
            </MBrace>
          </div>
        )}
      </div>

      {/* === ROW 2: PERCEPTION & ACTION === */}
      <div className={`sr-eq-block${rowLit("dyn") ? " lit" : " dim"}${rowOpen("dyn") ? "" : " collapsed"}`}>
        <button
          type="button"
          className="sr-eq-block-tag"
          onClick={() => toggleRow("dyn")}
          disabled={sheetMode}
        >
          <span className="sr-eq-num">2</span>
          <span className="sr-eq-block-name">Perception &amp; Action (Both Descend Eq. 1)</span>
          {!rowOpen("dyn") && <span className="sr-eq-collapsed-val">−∂F/∂b · −∂F/∂s</span>}
          <span className="sr-eq-tag-pill pure">Same Fᵢ</span>
          {!sheetMode && <span className="sr-eq-caret">{rowOpen("dyn") ? "▾" : "▸"}</span>}
        </button>

        {rowOpen("dyn") && (
          <div className={`sr-m-display split${showWords ? " words" : ""}`}>
            <MBrace
              label="Perception (o → μ)"
              role="internal"
              dim={termDim("perc")}
              lit={activeRole === "internal"}
              onHover={onHoverRole}
            >
              <MTerm
                info={symPerc}
                showNumbers={showNumbers}
                activeRole={activeRole}
                activeSymId={inspectSym?.id ?? null}
                onInspect={handleInspect}
              >
                {showWords ? (
                  <span className="sr-m-word">Update Mind bᵢ ↓ Fᵢ</span>
                ) : (
                  <>
                    <MFrac
                      num={
                        <>
                          d<MVar v="b" sub="i" vec />
                        </>
                      }
                      den="dt"
                    />
                    <MOp>=</MOp>
                    <MOp>−</MOp>
                    <MFrac
                      num={
                        <>
                          ∂<MVar v="F" sub="i" />
                        </>
                      }
                      den={
                        <>
                          ∂<MVar v="b" sub="i" vec />
                        </>
                      }
                    />
                  </>
                )}
              </MTerm>
            </MBrace>

            <span className="sr-m-sep" aria-hidden="true" />

            <MBrace
              label="Action (μ → a → η)"
              role="active"
              dim={termDim("act")}
              lit={activeRole === "active"}
              onHover={onHoverRole}
            >
              <MTerm
                info={symAct}
                showNumbers={showNumbers}
                activeRole={activeRole}
                activeSymId={inspectSym?.id ?? null}
                onInspect={handleInspect}
              >
                {showWords ? (
                  <span className="sr-m-word">Mask sᵢ &amp; Move ↓ Fᵢ</span>
                ) : (
                  <>
                    <MFrac
                      num={
                        <>
                          d<MVar v="s" sub="i" vec />
                        </>
                      }
                      den="dt"
                    />
                    <MOp>=</MOp>
                    <MOp>−</MOp>
                    <MFrac
                      num={
                        <>
                          ∂<MVar v="F" sub="i" />
                        </>
                      }
                      den={
                        <>
                          ∂<MVar v="s" sub="i" vec />
                        </>
                      }
                    />
                    <MOp>,</MOp>
                    <MOp>−</MOp>
                    <MVar v="∇" sub="x" roman />
                    <MVar v="F" sub="i" />
                  </>
                )}
              </MTerm>
            </MBrace>
          </div>
        )}
      </div>

      {/* === ROW 3: BLANKET TRUST GATE W_ij === */}
      <div className={`sr-eq-block${rowLit("gate") ? " lit" : " dim"}${rowOpen("gate") ? "" : " collapsed"}`}>
        <button
          type="button"
          className="sr-eq-block-tag"
          onClick={() => toggleRow("gate")}
          disabled={sheetMode}
        >
          <span className="sr-eq-num">3</span>
          <span className="sr-eq-block-name">Blanket Trust Gate Wᵢⱼ (Feeds Eq. 1)</span>
          {!rowOpen("gate") && (
            <span className="sr-eq-collapsed-val">W̄ = {agent.outTrust.toFixed(2)}</span>
          )}
          <span className="sr-eq-tag-pill seam">Model Priors</span>
          {!sheetMode && <span className="sr-eq-caret">{rowOpen("gate") ? "▾" : "▸"}</span>}
        </button>

        {rowOpen("gate") && (
          <div className={`sr-m-display${showWords ? " words" : ""}`}>
            <MTerm
              info={symW}
              showNumbers={showNumbers}
              activeRole={activeRole}
              activeSymId={inspectSym?.id ?? null}
              onInspect={handleInspect}
            >
              {showWords ? <span className="sr-m-word">Trust Wᵢⱼ</span> : <MVar v="W" sub="ij" />}
            </MTerm>
            <MOp>=</MOp>
            <span className="sr-m-group-nowrap">
              <MVar v="σ" roman />
              <span className="sr-m-paren">(</span>
              {!showWords && (
                <>
                  <MVar v="C" sub="0" />
                  <MOp>−</MOp>
                </>
              )}
              <MBrace
                label="Disagreement sensitivity"
                role="precision"
                dim={termDim("bms")}
                lit={activeRole === "precision" && focus === "blanket"}
                onHover={onHoverRole}
              >
                <MTerm
                  info={symBms}
                  showNumbers={showNumbers}
                  activeRole={activeRole}
                  activeSymId={inspectSym?.id ?? null}
                  onInspect={handleInspect}
                >
                  {showWords ? (
                    <span className="sr-m-word">− Dissent Cost</span>
                  ) : (
                    <>
                      <MFrac num="1" den="2" compact />
                      <MVar v="Π" sub="bms" roman />
                      <MNorm>
                        <MVar v="b" sub="i" vec />
                        <MOp>−</MOp>
                        <MVar v="s" sub="j" vec />
                      </MNorm>
                    </>
                  )}
                </MTerm>
              </MBrace>
              <MOp>+</MOp>
              <MBrace
                label="Trust in the confident"
                role="precision"
                dim={termDim("def")}
                lit={activeRole === "precision" && focus === "precision"}
                onHover={onHoverRole}
              >
                <MTerm
                  info={symDef}
                  showNumbers={showNumbers}
                  activeRole={activeRole}
                  activeSymId={inspectSym?.id ?? null}
                  onInspect={handleInspect}
                >
                  {showWords ? (
                    <span className="sr-m-word">Confidence Bonus</span>
                  ) : (
                    <>
                      <MVar v="α" />
                      <MOp>ln</MOp>
                      <MFrac
                        num={<MVar v="σ" sub="i" sup="2" />}
                        den={<MVar v="σ" sub="j" sup="2" />}
                        compact
                      />
                    </>
                  )}
                </MTerm>
              </MBrace>
              <span className="sr-m-paren">)</span>
            </span>
          </div>
        )}
      </div>

      {/* === ROW 4: EXPECTED FREE ENERGY G(π) === */}
      <div className={`sr-eq-block${rowLit("plan") ? " lit" : " dim"}${rowOpen("plan") ? "" : " collapsed"}`}>
        <button
          type="button"
          className="sr-eq-block-tag"
          onClick={() => toggleRow("plan")}
          disabled={sheetMode}
        >
          <span className="sr-eq-num">4</span>
          <span className="sr-eq-block-name">Multi-Step Future Planning G(π)</span>
          {!rowOpen("plan") && (
            <span className="sr-eq-collapsed-val">
              {params.enablePlanning && s.win ? `π: ${s.win.id}` : "OFF"}
            </span>
          )}
          <span className={`sr-eq-tag-pill ${params.enablePlanning ? "pure" : "muted"}`}>
            {params.enablePlanning ? "G(π) ON" : "Ch. 06"}
          </span>
          {!sheetMode && <span className="sr-eq-caret">{rowOpen("plan") ? "▾" : "▸"}</span>}
        </button>

        {rowOpen("plan") && (
          <div className={`sr-m-display${showWords ? " words" : ""}`}>
            <MTerm
              info={symG}
              showNumbers={showNumbers}
              activeRole={activeRole}
              activeSymId={inspectSym?.id ?? null}
              onInspect={handleInspect}
            >
              {showWords ? (
                <span className="sr-m-word">Future Cost G(π)</span>
              ) : (
                <>
                  <MVar v="G" />(<MVar v="π" />)
                </>
              )}
            </MTerm>
            <MOp>=</MOp>
            <MBrace label="Danger & Shunning" role="world" onHover={onHoverRole}>
              <MTerm
                info={symRisk}
                showNumbers={showNumbers}
                activeRole={activeRole}
                activeSymId={inspectSym?.id ?? null}
                onInspect={handleInspect}
              >
                {showWords ? (
                  <span className="sr-m-word">Expected Risk</span>
                ) : (
                  <>
                    <MVar v="Risk" roman />(<MVar v="π" />)
                  </>
                )}
              </MTerm>
            </MBrace>
            <MOp>−</MOp>
            <MBrace label="Curiosity" role="active" onHover={onHoverRole}>
              <MTerm
                info={symInfo}
                showNumbers={showNumbers}
                activeRole={activeRole}
                activeSymId={inspectSym?.id ?? null}
                onInspect={handleInspect}
              >
                {showWords ? (
                  <span className="sr-m-word">Info Gain</span>
                ) : (
                  <>
                    <MVar v="InfoGain" roman />(<MVar v="π" />)
                  </>
                )}
              </MTerm>
            </MBrace>
          </div>
        )}
      </div>

      {/* === LIVE DECODE BAR === */}
      <div className="sr-master-eq-note">
        {inspectSym ? (
          <>
            <span
              className="sr-role-pill"
              style={{
                color: AIF_ROLES[inspectSym.role].color,
                background: AIF_ROLES[inspectSym.role].tint,
                borderColor: AIF_ROLES[inspectSym.role].border,
              }}
            >
              {AIF_ROLES[inspectSym.role].short}
            </span>
            <strong style={{ color: AIF_ROLES[inspectSym.role].color }}>
              {inspectSym.name}
              {inspectSym.val ? ` · ${inspectSym.val}` : ""}
            </strong>
            <span> — {inspectSym.meaning}</span>
          </>
        ) : activeRoleMeta ? (
          <>
            <span
              className="sr-role-pill"
              style={{
                color: activeRoleMeta.color,
                background: activeRoleMeta.tint,
                borderColor: activeRoleMeta.border,
              }}
            >
              {activeRoleMeta.short}
            </span>
            <strong style={{ color: activeRoleMeta.color }}>{activeRoleMeta.label}</strong>
            <span> — {activeRoleMeta.summary}</span>
          </>
        ) : (
          <span className="sr-eq-note-muted">
            Switch <strong>Words → Symbols → Numbers</strong> above, or tap any colored term to trace its role in the Active Inference loop.
          </span>
        )}
      </div>
    </div>
  );
}

/**
 * Spacious Full-Screen 3Blue1Brown Study Sheet Overlay ("⤢ Full Math Sheet").
 * Generous 1180px poster layout designed to fit comfortably inside 1440×900 with large readable type!
 */
export function FullMathSheetModal({
  open,
  focus,
  agent,
  snapshot,
  params,
  W,
  onClose,
}: {
  open: boolean;
  focus: LoopChapterFocus;
  agent: FieldAgent;
  snapshot: FieldSnapshot;
  params: FieldParams;
  W: Float64Array;
  onClose: () => void;
}) {
  const [activeRole, setActiveRole] = useState<AifRole | null>(null);
  const [selectedSlot, setSelectedSlot] = useState<LoopSlotId | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleSelectSheetSlot = (slot: LoopSlotId | null) => {
    setSelectedSlot((cur) => {
      const next = slot === null || cur === slot ? null : slot;
      setActiveRole(next === "sense" ? "precision" : next);
      return next;
    });
  };

  return (
    <div
      className="sr-math-sheet-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Complete Active Inference System Sheet"
      onClick={onClose}
    >
      <div className="sr-math-sheet" onClick={(e) => e.stopPropagation()}>
        <div className="sr-math-sheet-head">
          <div>
            <div className="sr-math-sheet-kicker">SPIRIT REALM · ACTIVE INFERENCE ARCHITECTURE</div>
            <h2>One Closed Loop, Four Connected Equations</h2>
          </div>
          <button
            type="button"
            className="sr-math-sheet-close"
            onClick={onClose}
            aria-label="Close Full Math Sheet"
          >
            ✕ Close (Esc)
          </button>
        </div>

        {/* Color-Coded Markov Blanket Legend Strip */}
        <div className="sr-math-role-strip">
          {(["world", "sense", "internal", "precision", "active", "energy"] as AifRole[]).map(
            (r) => {
              const meta = AIF_ROLES[r];
              const lit = activeRole === r;
              return (
                <button
                  key={r}
                  type="button"
                  className={`sr-role-chip${lit ? " lit" : ""}`}
                  style={{
                    color: meta.color,
                    borderColor: lit ? meta.color : meta.border,
                    background: lit ? meta.tint : "rgba(15, 23, 42, 0.72)",
                  }}
                  onMouseEnter={() => setActiveRole(r)}
                  onMouseLeave={() => setActiveRole(null)}
                  onClick={() => setActiveRole((cur) => (cur === r ? null : r))}
                >
                  <strong>{meta.symbol}</strong>
                  <span>{meta.short}</span>
                </button>
              );
            },
          )}
        </div>

        <div className="sr-math-sheet-grid">
          <div className="sr-math-sheet-left">
            <ActiveInferenceLoop
              focus="loop"
              agent={agent}
              params={params}
              activeRole={activeRole}
              selectedSlot={selectedSlot}
              onHoverRole={(r) => {
                if (!selectedSlot) setActiveRole(r);
              }}
              onSelectSlot={handleSelectSheetSlot}
              large
            />
            <div className="sr-math-sheet-explain">
              <h4>How the Modeling Toolkit Fits Together</h4>
              <ul>
                <li>
                  <strong style={{ color: AIF_ROLES.energy.color }}>Eq. 1 · One Score:</strong>{" "}
                  Free Energy <em>Fᵢ</em> adds up World gap, Peer gap, and Mask strain.
                </li>
                <li>
                  <strong style={{ color: AIF_ROLES.internal.color }}>Eq. 2 · Perception vs. Action:</strong>{" "}
                  Change your hidden belief <strong>bᵢ</strong>, or change your outer speech{" "}
                  <strong>sᵢ</strong> and move — closing the loop into peers’ sensations.
                </li>
                <li>
                  <strong style={{ color: AIF_ROLES.precision.color }}>Eq. 3 · The Blanket Gate:</strong>{" "}
                  Dissent cliff &amp; certainty deferral set <em>Wᵢⱼ</em> inside Eq. 1 — spawning Plurality, Tribes, or Pyramids.
                </li>
                <li>
                  <strong style={{ color: AIF_ROLES.active.color }}>Eq. 4 · Looking Ahead:</strong>{" "}
                  Optional <em>G(π)</em> rolls the loop forward 5 steps to trade Risk against Curiosity.
                </li>
              </ul>
            </div>
          </div>

          <div className="sr-math-sheet-right">
            <MasterSystemCard
              focus={focus}
              agent={agent}
              snapshot={snapshot}
              params={params}
              W={W}
              activeRole={activeRole}
              onHoverRole={setActiveRole}
              sheetMode
            />
          </div>
        </div>
      </div>
    </div>
  );
}
