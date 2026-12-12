import {
  DIDACTIC_SCENARIOS,
  didacticControlsToLevel1cPatch,
  type DidacticControls,
  type DidacticExplainKey,
} from "../models/level1cDidacticAdapter.js";
import {
  AgencySourceBars,
  BeliefCompass2DSvg,
  FreeEnergyBowlSvg,
  MFrac,
  MNorm,
  MOp,
  MVar,
  MiniCurve,
  PerceptionVsActionSvg,
  PrecisionBellsSvg,
  clamp,
  type RealmAgent,
  type RealmExplainerSpec,
  type RealmSnapshot,
} from "../ui/index.js";

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

function level1cTrustCurveConstants(c: DidacticControls) {
  const p = didacticControlsToLevel1cPatch(c);
  return {
    piBms: p.piBms ?? 2.0,
    c0: p.c0 ?? 0.65,
    igWeight: p.igWeight ?? 1.0,
    sigmaSoc2: p.sigmaSoc2 ?? 0.5,
  };
}

export function buildLevel1cExplainer(
  key: DidacticExplainKey,
  controls: DidacticControls,
  snapshot: RealmSnapshot,
  agent: RealmAgent,
  onTry: (k: DidacticExplainKey) => void,
): RealmExplainerSpec {
  const p = didacticControlsToLevel1cPatch(controls);
  const piWorldBase = p.piWorld ?? 0.6;
  const tc = level1cTrustCurveConstants(controls);
  const sc = DIDACTIC_SCENARIOS[key];

  switch (key) {
    case "exposure":
      return {
        title: "Contact with outside reality",
        plain: [
          "Besides listening to peers, agents sample local world states within their horizon. Agents on the outer rim see further into the world, while sheltered insiders are blocked by neighboring bodies.",
          "This slider also raises each agent's natural openness gate, deciding how strongly outside reality pulls on belief.",
        ],
        low: "The group is sheltered. Beliefs are driven almost purely by peers.",
        high: "Outside evidence hits hard on exposed edges and keeps beliefs anchored to the world.",
        liveDiagram: (
          <FreeEnergyBowlSvg
            agent={agent}
            snapshot={snapshot}
            piWorldBase={piWorldBase}
            mode="competing"
          />
        ),
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MVar v="F" sub="world" />
              <MOp>=</MOp>
              <MFrac num="1" den="2" compact />
              <MVar v="Π" sub="w" />
              <MVar v="e" sub="geom" />
              <MVar v="g" sub="i" />
              <MNorm>
                <MVar v="b" sub="i" vec />
                <MOp>−</MOp>
                <MVar v="z" vec />
              </MNorm>
            </>
          ),
          symbols: [
            { sym: <MVar v="Π" sub="w" />, meaning: "Precision weight given to local world observations.", now: piWorldBase.toFixed(2) },
            { sym: <MVar v="e" sub="geom" />, meaning: "Geometric horizon openness (0 if surrounded, ~1 on outer edge).", now: `${Math.round(agent.geomExposure * 100)}%` },
            { sym: <MVar v="g" sub="i" />, meaning: "Active sensory gate chosen by agent i.", now: `${Math.round(agent.gate * 100)}%` },
            { sym: <MVar v="z" vec />, meaning: "Local mutable world field vector at position x_i." },
          ],
          fits: "Connects the World box (η) through horizon geometry and active gate g_i into Sensation (o).",
        },
      };

    case "malleability": {
      const lam = snapshot.terrainMode === "pockets_and_basins" ? 0.55 : 1.0;
      const at = (etaW: number) => (cFactor: number) => {
        const cap = etaW * cFactor;
        return cap / (lam + cap);
      };
      return {
        title: "Shapeable world",
        plain: [
          "What an agent believes and enacts can reshape its corner of the world — turning private belief into actual local state.",
          "Low malleability leaves reality stubborn and fixed. High malleability lets even small teams carve lasting epistemic ground, especially on soft pockets.",
        ],
        low: "World is hard stone: agents adapt completely to existing terrain.",
        high: "World is clay: committed individuals and aligned teams reshape reality itself.",
        chart: (
          <MiniCurve
            domain={[0.1, 3.0]}
            xLabel="enacted collective effort C"
            yLabel="world shift fraction α"
            xTicks={[
              { x: 0.2, label: "solo" },
              { x: 1.5, label: "small group" },
              { x: 2.9, label: "team" },
            ]}
            curves={[
              { fn: at(0.4), label: "stiff world" },
              { fn: at(2.2), label: "malleable world" },
              { fn: at(p.etaW ?? 1.0), label: `your setting (${Math.round(controls.worldMalleability * 100)}%)`, emphasis: true },
            ]}
          />
        ),
        liveDiagram: <AgencySourceBars agent={agent} />,
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MFrac num={<>∂<MVar v="z" sub="g" vec /></>} den="∂t" />
              <MOp>=</MOp>
              <MVar v="λ" sub="g" />(<MVar v="e" sub="g" vec /><MOp>−</MOp><MVar v="z" sub="g" vec />)
              <MOp>+</MOp>
              <MVar v="η" sub="w" />
              <MVar v="C" sub="g" />(<MVar v="s" vec /><MOp>−</MOp><MVar v="z" sub="g" vec />)
            </>
          ),
          symbols: [
            { sym: <MVar v="z" sub="g" vec />, meaning: "Mutable world field at cell g." },
            { sym: <MVar v="λ" sub="g" />, meaning: "Terrain stubbornness restoring baseline environment e_g." },
            { sym: <MVar v="η" sub="w" />, meaning: "World malleability controlled by this slider.", now: (p.etaW ?? 1.0).toFixed(2) },
            { sym: <MVar v="s" vec />, meaning: "Enacted public speech/work of nearby open-eyed agents." },
          ],
          fits: "Closes the Action → World arc: enacted states physically alter the generative world z(x, t).",
        },
      };
    }

    case "intolerance": {
      const lo = didacticControlsToLevel1cPatch({ disagreementSensitivity: 0 });
      const hi = didacticControlsToLevel1cPatch({ disagreementSensitivity: 1 });
      const at = (pi: number, c0: number) => (d: number) => sigmoid(clamp(c0 - 0.5 * pi * d * d, -5.5, 5.5));
      return {
        title: "Sensitivity to disagreement",
        plain: [
          "Each agent compares a neighbor's public speech against its own private belief. Large prediction error lowers Bayesian model-selection trust W_ij.",
          "At high sensitivity, even small differences snap trust shut and smooth repulsion pushes disagreeing camps apart in space.",
        ],
        low: "Disagreement rarely breaks trust; diverse views stay in one community.",
        high: "Tiny gaps break trust and separate the room into hardened bubbles.",
        chart: (
          <MiniCurve
            domain={[0, 1.5]}
            xLabel="gap between what they say and what I believe"
            yLabel="trust weight Wᵢⱼ"
            xTicks={[
              { x: 0, label: "agree" },
              { x: 0.75, label: "moderate" },
              { x: 1.5, label: "opposite" },
            ]}
            curves={[
              { fn: at(lo.piBms!, lo.c0!), label: "thick-skinned" },
              { fn: at(hi.piBms!, hi.c0!), label: "thin-skinned" },
              { fn: at(tc.piBms, tc.c0), label: `your setting (${Math.round(controls.disagreementSensitivity * 100)}%)`, emphasis: true },
            ]}
          />
        ),
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MVar v="W" sub="ij" />
              <MOp>=</MOp>
              <MVar v="σ" roman />(
              <MVar v="ℓ" sub="prior" />
              <MOp>+</MOp>
              <MVar v="K" sub="ij" />(
              <MVar v="C" sub="0" />
              <MOp>−</MOp>
              <MFrac num="1" den="2" compact />
              <MVar v="Π" sub="bms" />
              <MNorm>
                <MVar v="b" sub="i" vec />
                <MOp>−</MOp>
                <MVar v="s" sub="j" vec />
              </MNorm>
              ))
            </>
          ),
          symbols: [
            { sym: <MVar v="Π" sub="bms" />, meaning: "Precision on belief-speech mismatch.", now: tc.piBms.toFixed(1) },
            { sym: <MVar v="C" sub="0" />, meaning: "Baseline social trust tolerance.", now: tc.c0.toFixed(2) },
            { sym: <MVar v="W" sub="ij" />, meaning: "Markov-blanket gate from peer j into belief i.", now: `avg ${agent.outTrust.toFixed(2)}` },
          ],
          fits: "Runs on every peer connection across the Markov blanket (Sensation o), descending KL + expected error.",
        },
      };
    }

    case "certainty": {
      const at = (igW: number, sSoc: number) => (logSigRatio: number) => {
        const sSelf = 0.2;
        const sPeer = sSelf * Math.exp(-logSigRatio);
        const igIJ = Math.log1p(sSelf / (sPeer + sSoc));
        const igJI = Math.log1p(sPeer / (sSelf + sSoc));
        return sigmoid(-0.15 + igW * (igIJ - igJI));
      };
      const lo = didacticControlsToLevel1cPatch({ certaintyDeference: 0 });
      const hi = didacticControlsToLevel1cPatch({ certaintyDeference: 1 });
      return {
        title: "Defer to the certain",
        plain: [
          "Through 2D Bayesian Information Gain, unsure agents gain more information from hearing a confident peer than vice versa — while confident insiders gain little from noisy outer peers.",
          "Turning this up deepens epistemic asymmetry and lets self-organized hierarchies form without any hardcoded leader role.",
        ],
        low: "High social noise floor: every voice weighs nearly equally regardless of certainty.",
        high: "Strong information-gain asymmetry: sheltered low-variance nodes anchor tiers below them.",
        chart: (
          <MiniCurve
            domain={[-2, 2]}
            xLabel="relative neighbor certainty ln(σᵢ²/σⱼ²)"
            yLabel="prior trust πᵢⱼ"
            xTicks={[
              { x: -2, label: "less sure" },
              { x: 0, label: "equal" },
              { x: 2, label: "much surer" },
            ]}
            curves={[
              { fn: at(lo.igWeight!, lo.sigmaSoc2!), label: "equal voices" },
              { fn: at(hi.igWeight!, hi.sigmaSoc2!), label: "full deference" },
              { fn: at(tc.igWeight, tc.sigmaSoc2), label: `your setting (${Math.round(controls.certaintyDeference * 100)}%)`, emphasis: true },
            ]}
          />
        ),
        liveDiagram: (
          <PrecisionBellsSvg snapshot={snapshot} certaintyDeference={controls.certaintyDeference} />
        ),
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MVar v="IG" sub="ij" roman />
              <MOp>=</MOp>
              <MOp>ln</MOp>
              (1 +
              <MFrac num={<MVar v="σ" sub="i" sup="2" />} den={<><MVar v="σ" sub="j" sup="2" /><MOp>+</MOp><MVar v="σ" sub="soc" sup="2" /></>} compact />
              )
            </>
          ),
          symbols: [
            { sym: <MVar v="IG" sub="ij" roman />, meaning: "Exact 2D Gaussian Bayesian information gain of i from j." },
            { sym: <MVar v="σ" sub="soc" sup="2" />, meaning: "Social certainty skepticism floor.", now: tc.sigmaSoc2.toFixed(3) },
            { sym: <MVar v="σ" sub="i" sup="2" />, meaning: "Agent i's posterior uncertainty.", now: agent.sigma2.toFixed(2) },
          ],
          fits: "Sets the Bernoulli KL prior π_ij in social belief selection (zero heuristic certainty multiplier).",
        },
      };
    }

    case "binary":
      return {
        title: "Black-and-white thinking",
        plain: [
          "Beliefs live on an isotropic 2D plane where any hue and nuance is possible. Raising this setting turns on a double-well regime prior along one axis, pulling beliefs into two opposing poles.",
        ],
        low: "Nuanced 2D pluralism: beliefs can explore 360° around the conviction ring.",
        high: "Either-or polarization: middle ground destabilizes and camps lock into ±e₁.",
        liveDiagram: (
          <BeliefCompass2DSvg
            snapshot={snapshot}
            binaryStrength={controls.binaryThinking}
            focalId={agent.id}
          />
        ),
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MVar v="F" sub="bin" />
              <MOp>=</MOp>
              <MVar v="g" sub="bin" />
              (<MFrac num="1" den="2" compact /><MVar v="b" sub="x" sup="2" /><MOp>−</MOp><MFrac num="m" den="k" compact /><MOp>ln cosh</MOp>(k<MVar v="b" sub="x" />)<MOp>+</MOp><MFrac num="3" den="4" compact /><MVar v="b" sub="y" sup="2" />)
            </>
          ),
          symbols: [
            { sym: <MVar v="g" sub="bin" />, meaning: "Strength of the double-well prior.", now: (p.gBinary ?? 0).toFixed(2) },
            { sym: <MVar v="b" sub="x" />, meaning: "Primary polarized axis (±0.88 attractor)." },
            { sym: <MVar v="b" sub="y" />, meaning: "Orthogonal nuance squeezed toward 0." },
          ],
          fits: "An explicit T2 generative-model prior inside Model (μ).",
        },
      };

    case "mask":
      return {
        title: "Pressure to fit in",
        plain: [
          "What an agent says out loud (s_i) does not have to equal what it believes privately (b_i). With strong conformity pressure, agents mask dissenting beliefs behind compliant public speech.",
        ],
        low: "High authenticity: public speech mirrors private conviction.",
        high: "Strong conformity mask: outer members echo trusted leaders while secretly disagreeing.",
        liveDiagram: <PerceptionVsActionSvg agent={agent} snapshot={snapshot} />,
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MVar v="F" sub="speech" />
              <MOp>=</MOp>
              <MFrac num="1" den="2" compact />
              <MVar v="Π" sub="auth" />
              <MNorm><MVar v="s" sub="i" vec /><MOp>−</MOp><MVar v="b" sub="i" vec /></MNorm>
              <MOp>+</MOp>
              <MFrac num="1" den="2" compact />
              <MVar v="Π" sub="c" />
              <MOp>Σ</MOp>
              <MVar v="W" sub="ij" />
              <MNorm><MVar v="s" sub="i" vec /><MOp>−</MOp><MVar v="s" sub="j" vec /></MNorm>
            </>
          ),
          symbols: [
            { sym: <MVar v="Π" sub="c" />, meaning: "Trusted-peer conformity precision.", now: (p.piConformity ?? 0.3).toFixed(2) },
            { sym: <MVar v="Π" sub="auth" />, meaning: "Internal authenticity precision.", now: (p.piAuth ?? 1.25).toFixed(2) },
            { sym: <MVar v="mask" roman />, meaning: "Normalized split between b_i and s_i.", now: `${Math.round(agent.maskGap * 100)}%` },
          ],
          fits: "Balances internal integrity against social friction inside Action (a).",
        },
      };

    case "agency":
      return {
        title: "Need for agency",
        plain: [
          "In Level 1c, agents care about actually making a difference — either by shaping their corner of the physical world (R_world) or moving their peers (R_social).",
          "When an agent's counterfactual empowerment falls below its target need, an empowerment deficit drives outreach toward convertible outsiders or movement toward open soft ground.",
        ],
        low: "No agency drive: agents passively settle without seeking causal impact.",
        high: "Strong agency deficit drive: evangelists seek unsure converts and craft teams sculpt the world.",
        liveDiagram: <AgencySourceBars agent={agent} />,
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MVar v="F" sub="E" />
              <MOp>=</MOp>
              <MFrac num="1" den="2" compact />
              <MVar v="κ" sub="E" />
              [<MOp>max</MOp>(0, <MVar v="E" sub="pref" /><MOp>−</MOp><MVar v="E" sub="i" />)]<sup className="sr-m-sup">2</sup>
            </>
          ),
          symbols: [
            { sym: <MVar v="E" sub="i" />, meaning: "Agent i's marginal world + social empowerment.", now: `${Math.round(agent.empowerment * 100)}%` },
            { sym: <MVar v="E" sub="pref" />, meaning: "Target empowerment appetite.", now: `${Math.round((p.ePref ?? 0.55) * 100)}%` },
            { sym: <MVar v="κ" sub="E" />, meaning: "Agency deficit precision.", now: (p.kappaE ?? 10).toFixed(1) },
          ],
          fits: "Pure active-inference counterfactual empowerment across both World crafting and Social persuasion.",
        },
      };
  }
}
