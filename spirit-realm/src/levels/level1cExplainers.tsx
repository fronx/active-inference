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
    eOut: p.eOut ?? 0.08,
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
          "Besides listening to peers, agents sample local world states within their horizon: exposed rim agents see further into the world, while sheltered insiders are blocked by neighboring bodies. (By contrast, manually placed Reality ◎ patches act as direct-contact counter-evidence that bypasses shelter and voluntary gating.)",
          "This slider sets both world precision (Π_w) and each agent's baseline openness prior (g_0), while every agent still adapts its active sensory gate g_i continuously via ∇_g F_i.",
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
            { sym: <MVar v="Π" sub="w" />, meaning: "World observation precision (set by this slider).", now: piWorldBase.toFixed(2) },
            { sym: <MVar v="g" sub="0" />, meaning: "Baseline openness prior in κ_g KL(g_i ‖ g_0) (also set by this slider).", now: `${Math.round((p.g0 ?? 0.55) * 100)}%` },
            { sym: <MVar v="e" sub="geom" />, meaning: "Geometric horizon openness (0 if surrounded, ~1 on outer edge).", now: `${Math.round(agent.geomExposure * 100)}%` },
            { sym: <MVar v="g" sub="i" />, meaning: "Active sensory gate adapted continuously by agent i via ∇_g F_i.", now: `${Math.round(agent.gate * 100)}%` },
            { sym: <MVar v="z" vec />, meaning: "Local mutable world field vector at position x_i (gated by e_geom · g_i)." },
          ],
          fits: "Connects the World box (η) through horizon geometry e_geom and active gate g_i (anchored by prior g_0) into Sensation (o). Exogenous Reality ◎ patches add an ungated direct-contact shock.",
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
      const at = (pi: number, c0: number, eOut: number) => (d: number) => {
        const errB = 0.5 * pi * d * d;
        const psi = 1 - Math.exp(-errB);
        return sigmoid(clamp(c0 - errB + eOut * psi, -5.5, 5.5));
      };
      return {
        title: "Sensitivity to disagreement",
        plain: [
          "Each agent scores a neighbor's public speech against its own private belief (errB = ½ Π_bms ‖b_i − s_j‖²). Large prediction error drives Bayesian model-selection trust W_ij down relative to baseline social affinity C_0.",
          "Once trust closes, the Welsch out-group clash term (1 − W_ij) E_out (1 − exp(−errB)) takes over — creating smooth spatial repulsion (−∇_x F_soc) that separates disagreeing camps without any hardcoded shunning rule.",
        ],
        low: "Disagreement rarely breaks trust; diverse views stay in one community.",
        high: "Tiny gaps snap trust shut and Welsch out-group clash pushes camps into hardened bubbles.",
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
              { fn: at(lo.piBms ?? 1.2, lo.c0 ?? tc.c0, lo.eOut ?? 0.04), label: "thick-skinned" },
              { fn: at(hi.piBms ?? 11.0, hi.c0 ?? tc.c0, hi.eOut ?? 0.92), label: "thin-skinned" },
              { fn: at(tc.piBms, tc.c0, tc.eOut), label: `your setting (${Math.round(controls.disagreementSensitivity * 100)}%)`, emphasis: true },
            ]}
          />
        ),
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MVar v="F" sub="soc" />
              <MOp>=</MOp>
              <MFrac num="1" den={<MVar v="Z" sub="0" />} compact />
              <MOp>Σ</MOp>
              <MVar v="K" sub="ij" />
              [
              <MVar v="W" sub="ij" />
              (<MVar v="errB" roman /><MOp>−</MOp><MVar v="C" sub="0" />)
              <MOp>+</MOp>
              (1<MOp>−</MOp><MVar v="W" sub="ij" />)
              <MVar v="E" sub="out" />
              (1<MOp>−</MOp><MOp>exp</MOp>(<MOp>−</MOp><MVar v="errB" roman />))
              ]
            </>
          ),
          symbols: [
            { sym: <MVar v="Π" sub="bms" />, meaning: "Precision on belief-speech mismatch in errB = ½ Π_bms ‖b_i − s_j‖².", now: tc.piBms.toFixed(1) },
            { sym: <MVar v="E" sub="out" />, meaning: "Welsch out-group clash weight driving smooth spatial repulsion when W_ij → 0.", now: tc.eOut.toFixed(2) },
            { sym: <MVar v="C" sub="0" />, meaning: "Baseline social affinity (held constant, not pulled down by this slider).", now: tc.c0.toFixed(2) },
            { sym: <MVar v="W" sub="ij" />, meaning: "Markov-blanket trust gate from peer j into belief i.", now: `avg ${agent.outTrust.toFixed(2)}` },
          ],
          fits: "Runs on every peer connection across the Markov blanket (Sensation o), descending KL(W_ij ‖ π_ij) plus in-group error and Welsch out-group clash.",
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
          "Certainty differences (σ_i²) emerge directly from the environment: exposed rim agents experience empirical world surprise that raises σ_i², while sheltered insiders are shielded from outside volatility and reinforced by confirming peer precision, pulling σ_i² down.",
          "Through 2D Bayesian Information Gain, unsure agents gain more information from hearing a confident peer than vice versa. Turning this up deepens that epistemic asymmetry, closing the feedback loop that builds self-organized hierarchies without any hardcoded leader role.",
        ],
        low: "High social skepticism floor: every voice weighs nearly equally regardless of certainty.",
        high: "Strong information-gain asymmetry: sheltered low-variance insiders anchor tiers below them.",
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
              { fn: at(lo.igWeight ?? 0.25, lo.sigmaSoc2 ?? 2.2), label: "equal voices" },
              { fn: at(hi.igWeight ?? 1.4, hi.sigmaSoc2 ?? 0.008), label: "full deference" },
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
            { sym: <MVar v="σ" sub="i" sup="2" />, meaning: "Agent i's posterior uncertainty (empirical world surprise / sheltered peer precision).", now: agent.sigma2.toFixed(2) },
          ],
          fits: "Sets the Bernoulli KL prior π_ij in social belief selection. Because σ_i² rises with empirical world surprise on exposed rims and falls with sheltered peer precision in occluded cores, IG asymmetry drives self-organized hierarchies with zero hardcoded leader role.",
        },
      };
    }

    case "binary":
      return {
        title: "Black-and-white thinking (Us vs. everyone else)",
        plain: [
          "Rather than collapsing everyone onto a single left-right axis, this rotationally invariant relational prior lets arbitrarily many distinct groups practice binary thinking: 'we are the good ones, everyone else is the bad ones to stay away from.'",
          "The concave α_bin W_ij(1 − W_ij) term destabilizes lukewarm middle-ground trust toward crisp 0 or 1, while β_out(1 − W_ij) welsch(E_b) sharpens ideological and spatial avoidance against all out-groups without sacrificing 2D belief diversity.",
        ],
        low: "Nuanced relational trust: intermediate trust weights persist and diverse 2D views coexist smoothly.",
        high: "Us-vs-everyone-else polarization: trust snaps toward 0 or 1 and 3+ distinct tribes physically and ideologically separate from all out-groups.",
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
              <MFrac num={<MVar v="g" sub="bin" />} den={<MVar v="Z" sub="0" />} compact />
              <MOp>Σ</MOp>
              <MVar v="K" sub="ij" />
              [
              <MVar v="α" sub="bin" />
              <MVar v="W" sub="ij" />(1<MOp>−</MOp><MVar v="W" sub="ij" />)
              <MOp>+</MOp>
              <MVar v="β" sub="out" />(1<MOp>−</MOp><MVar v="W" sub="ij" />)
              (1<MOp>−</MOp><MOp>exp</MOp>(<MOp>−</MOp><MVar v="E" sub="b" />))
              ]
            </>
          ),
          symbols: [
            { sym: <MVar v="g" sub="bin" />, meaning: "Strength of the Us-vs-Everyone-Else relational binary prior.", now: (p.gBinary ?? 0).toFixed(2) },
            { sym: <MVar v="α" sub="bin" />, meaning: "Concave trust-snapping weight destabilizing W_ij ≈ 0.5 toward 0 or 1.", now: "2.40" },
            { sym: <MVar v="β" sub="out" />, meaning: "Out-group rejection weight driving ideological & spatial avoidance of all out-groups.", now: "0.75" },
          ],
          fits: "An explicit T2 rotationally invariant relational prior across peer links inside Model (μ) and Sensation (o).",
        },
      };

    case "mask":
      return {
        title: "Pressure to fit in",
        plain: [
          "What an agent says out loud (s_i) does not have to equal what it believes privately (b_i). With strong conformity pressure (Π_c) relative to authenticity (Π_auth), agents mask dissenting beliefs behind compliant public speech.",
          "High conformity pressure relative to authenticity also lowers speech authorship J_auth = Π_auth / (Π_auth + Π_c Σ K W / Z_0), which naturally slows agent cruising speed (v_pref = v_max A_aim J_auth) so high-conformity hierarchies settle and park without any hardcoded freeze switch.",
        ],
        low: "High authenticity: public speech mirrors private conviction and flocks cruise freely.",
        high: "Strong conformity mask: outer members echo trusted leaders while secretly disagreeing, and lowered J_auth naturally parks the hierarchy.",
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
              <MFrac num={<MVar v="Π" sub="c" />} den={<>2<MVar v="Z" sub="0" /></>} compact />
              <MOp>Σ</MOp>
              <MVar v="K" sub="ij" />
              <MVar v="W" sub="ij" />
              <MNorm><MVar v="s" sub="i" vec /><MOp>−</MOp><MVar v="s" sub="j" vec /></MNorm>
            </>
          ),
          symbols: [
            { sym: <MVar v="Π" sub="c" />, meaning: "Trusted-peer conformity precision.", now: (p.piConformity ?? 0.3).toFixed(2) },
            { sym: <MVar v="Π" sub="auth" />, meaning: "Internal authenticity precision.", now: (p.piAuth ?? 1.25).toFixed(2) },
            { sym: <MVar v="J" sub="auth" />, meaning: "Speech authorship Π_auth / (Π_auth + Π_c Σ K W / Z_0) scaling v_pref = v_max A_aim J_auth." },
            { sym: <MVar v="mask" roman />, meaning: "Normalized split between b_i and s_i.", now: `${Math.round(agent.maskGap * 100)}%` },
          ],
          fits: "Balances internal integrity against social friction inside Action (a); its equilibrium Jacobian J_auth = ∂s_i*/∂b_i couples conformity directly to cruising speed with zero hardcoded freeze switch.",
        },
      };

    case "agency":
      return {
        title: "Need for agency",
        plain: [
          "In Level 1c, agents care about actually making a difference — either by shaping their corner of the physical world (counterfactual work ΔΦ) or moving peers who listen to them (Kalman social reach R_soc).",
          "When an agent's empowerment E_i falls below its target appetite E_pref, an agency deficit drives outreach toward convertible outsiders or movement toward open soft ground. Setting this slider to 0% sets κ_E = 0, truly disabling the agency deficit drive.",
        ],
        low: "At 0% (κ_E = 0), the agency deficit drive is fully disabled; agents settle without seeking causal impact.",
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
            { sym: <MVar v="E" sub="i" />, meaning: "Agent i's empowerment A_aim tanh(γ_w Σ w_A ΔΦ_ig + w_soc R_soc,i) over world work and social reach.", now: `${Math.round(agent.empowerment * 100)}%` },
            { sym: <MVar v="E" sub="pref" />, meaning: "Target empowerment appetite.", now: `${Math.round((p.ePref ?? 0.51) * 100)}%` },
            { sym: <MVar v="κ" sub="E" />, meaning: "Agency deficit precision (0 at 0%, truly disabling F_E).", now: (p.kappaE ?? 0).toFixed(1) },
          ],
          fits: "An explicit T2 homeostatic agency prior inside Model (μ) over counterfactual world work (ΔΦ) and precision-normalized Kalman social reach (R_soc), analytically differentiated in ∇_x F_i and ∇_g F_i.",
        },
      };

    case "needs": {
      const etaW = p.etaW ?? 0.68;
      const mal = 0.2 + 1.4 * clamp(etaW, 0, 1.5);
      const hillYield = (K: number) => (work: number) => {
        const eff = Math.max(0, work) * mal;
        if (eff <= 1e-6) return 0;
        const wn = Math.pow(eff, 2.4);
        return wn / (wn + Math.pow(K, 2.4));
      };
      return {
        title: "Needs layer: Vitality & collective sites",
        plain: [
          "Off by default to keep the epistemic playground uncluttered. When switched ON, each individual maintains metabolic Vitality V_i ∈ [0, 1] and navigates between two kinds of World Resource Sites that relocate once harvested.",
          "Soft emerald sites (K = 0.42) sustain even a single active agent (~85% yield). Stubborn amber sites (K = 2.60) lock out solitary effort (<25% yield alone), requiring 6–8+ aligned agents teaming up with Shapeable world (η_W).",
        ],
        low: "Needs OFF: pure epistemic/social Active Inference with zero metabolic drive or resource sites.",
        high: "Needs ON: hunger urgency (1 − V_i) opens the sensory gate g_i, mobilizes movement (even in strict hierarchies), and rewards coordinated teams.",
        chart: (
          <MiniCurve
            domain={[0.2, 8.5]}
            xLabel="aligned collective work W"
            yLabel="harvest yield Y_s"
            xTicks={[
              { x: 1.0, label: "1 agent" },
              { x: 4.5, label: "small crew" },
              { x: 8.0, label: "8 team" },
            ]}
            curves={[
              { fn: hillYield(0.42), label: "Soft emerald site (K=0.42)", emphasis: true },
              { fn: hillYield(2.6), label: "Stubborn amber site (K=2.60)" },
            ]}
          />
        ),
        tryLabel: sc.label,
        onTry: () => onTry(key),
        math: {
          formula: (
            <>
              <MVar v="Y" sub="s" />
              <MOp>=</MOp>
              <MFrac
                num={
                  <>
                    (<MVar v="η" sub="W" /><MVar v="W" sub="s" />)<sup className="sr-m-sup">2.4</sup>
                  </>
                }
                den={
                  <>
                    (<MVar v="η" sub="W" /><MVar v="W" sub="s" />)<sup className="sr-m-sup">2.4</sup>
                    <MOp>+</MOp>
                    <MVar v="K" sub="s" /><sup className="sr-m-sup">2.4</sup>
                  </>
                }
                compact
              />
            </>
          ),
          symbols: [
            { sym: <MVar v="V" sub="i" />, meaning: "Individual Vitality ring around each agent (green >=45%, amber <45%).", now: agent.vitality !== undefined ? `${Math.round(agent.vitality * 100)}%` : "OFF" },
            { sym: <MVar v="K" sub="s" />, meaning: "Site threshold: 0.42 (soft solo) vs. 2.60 (stubborn team)." },
            { sym: <MVar v="η" sub="W" />, meaning: "Shapeable world dial scaling effective collective work.", now: etaW.toFixed(2) },
          ],
          fits: "Couples hunger urgency (1 − V_i) into sensory gate opening (∇_g F), foraging affordance motion (∇_x F), and shared World work via η_W without adding extra per-agent dials.",
        },
      };
    }
  }
}
