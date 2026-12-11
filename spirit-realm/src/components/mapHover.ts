import {
  beliefVecColor,
  clamp,
  hasCustomAgentOverrides,
  type FieldAgent,
  type FieldSnapshot,
} from "../engine/fieldEngine";

/**
 * Decomposition tooltips for the map: the hovered thing drawn as it looks on the map,
 * then pulled apart into its visual layers, each drawn on its own with what it means.
 *
 * Colours, dashes and thresholds mirror what FieldCanvas draws, so a tooltip only shows
 * layers that are actually on that agent or line. Keep them in sync with the canvas.
 */

export type HoverTarget =
  | { kind: "agent"; id: number }
  | { kind: "edge"; from: number; to: number; branch: boolean }
  | { kind: "citizen"; id: number }
  | { kind: "predator" }
  | { kind: "reality" }
  | { kind: "influence"; id: number };

/** One drawable visual layer, in a 16×16 box */
export type LayerIcon =
  | { type: "fill"; color: string }
  | { type: "outline"; color: string; width: number }
  | { type: "ring"; color: string; dash?: string; width?: number }
  | { type: "line"; color: string; width: number }
  | { type: "curve"; from: string; to: string; width: number }
  | { type: "trail"; color: string }
  | { type: "cross" }
  | { type: "arrowhead"; fill: string; stroke: string }
  | { type: "diamond"; fill: string }
  | { type: "reach"; color: string }
  | { type: "dot"; fill: string; stroke: string };

export interface HoverLayer {
  icon: LayerIcon;
  /** Name of the visual feature, e.g. "Fill", "Gold ring" */
  name: string;
  /** What it means here */
  text: string;
}

export interface HoverText {
  /** The layers composed, as the thing looks on the map */
  composite: LayerIcon[];
  title: string;
  sub?: string;
  layers: HoverLayer[];
  hint?: string;
}

export function hoverKey(t: HoverTarget | null): string {
  if (!t) return "";
  switch (t.kind) {
    case "agent":
    case "citizen":
    case "influence":
      return `${t.kind}:${t.id}`;
    case "edge":
      return `edge:${t.from}:${t.to}`;
    default:
      return t.kind;
  }
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

const GOLD = "#fbbf24";
const VIOLET = "#c084fc";
const SLATE = "#94a3b8";
const ORANGE = "#fb923c";
const BLUE = "#38bdf8";
const ROSE = "#fb7185";

function certaintyWord(sigma2: number): string {
  if (sigma2 < 0.12) return "certain";
  if (sigma2 < 0.4) return "fairly sure";
  return "unsure";
}

function isLeader(a: FieldAgent, s: FieldSnapshot): boolean {
  // FieldCanvas: apexPresence = clamp((hierarchyAsymmetry - 0.18) / 0.22) > 0.05
  return s.metrics.apexId === a.id && s.metrics.hierarchyAsymmetry > 0.19;
}

function roleWord(a: FieldAgent, s: FieldSnapshot): string {
  if (isLeader(a, s)) return "Leader";
  if (a.stage === "apostate") return "Hostile outcast";
  if (a.stage === "pomo") return "Left the group";
  if (a.stage === "pimo") return "Masking";
  return a.tierDepth > 0 && s.metrics.hierarchyAsymmetry > 0.12 ? `Follower · tier ${a.tierDepth}` : "Member";
}

function describeAgent(a: FieldAgent, s: FieldSnapshot, showErrors: boolean): HoverText {
  if (!a.alive) {
    return {
      composite: [{ type: "cross" }],
      title: `Agent #${a.id}`,
      sub: "Knocked out",
      layers: [{ icon: { type: "cross" }, name: "Red cross", text: "caught by the predator; no longer takes part" }],
      hint: "Reset brings everyone back",
    };
  }
  const belief = beliefVecColor(a.bx, a.by, 1);
  const speech = beliefVecColor(a.sx, a.sy, 1);
  const masking = a.maskGap > 0.18;
  const layers: HoverLayer[] = [
    { icon: { type: "fill", color: belief }, name: "Fill", text: "what it privately believes" },
    {
      icon: { type: "outline", color: speech, width: masking ? 3.2 : 2 },
      name: masking ? "Thick outline" : "Outline",
      text: masking ? "what it says, which differs from what it believes" : "what it says out loud",
    },
  ];
  if (isLeader(a, s)) layers.push({ icon: { type: "ring", color: GOLD, width: 2 }, name: "Gold ring", text: "the group's leader" });
  if (a.maskGap > 0.16) {
    layers.push({
      icon: { type: "ring", color: VIOLET, width: 2 },
      name: "Violet ring",
      text: `wears a mask: speech and belief differ by ${pct(a.maskGap)}`,
    });
  }
  if (a.sigma2 > 0.42) {
    layers.push({ icon: { type: "ring", color: SLATE, dash: "2.4 2.4" }, name: "Dashed grey ring", text: "unsure of its view, so easy to pull along" });
  }
  if (a.isBeliefPinned) {
    layers.push({ icon: { type: "ring", color: GOLD, dash: "3 2" }, name: "Pulsing ring", text: "you pinned its belief" });
  } else if (a.realityStrain > 0.12) {
    const strong = a.realityStrain > 0.45;
    layers.push({
      icon: { type: "ring", color: strong ? ROSE : GOLD, dash: "3 2" },
      name: strong ? "Pulsing red ring" : "Pulsing amber ring",
      text: strong ? "its belief clashes strongly with outside evidence" : "its belief clashes with outside evidence",
    });
  }
  if (hasCustomAgentOverrides(a)) {
    layers.push({ icon: { type: "ring", color: BLUE, dash: "2 2" }, name: "Dashed blue ring", text: "has its own settings (see its card)" });
  }
  if (a.stage === "apostate") {
    layers.push({ icon: { type: "ring", color: ORANGE, width: 2 }, name: "Orange ring", text: "shunned by the group and turned hostile" });
  }
  if (showErrors && a.decomp.xiWorld + a.decomp.xiMask > 0.45) {
    layers.push({ icon: { type: "ring", color: ORANGE, width: 1.6 }, name: "Orange halo", text: "under a lot of surprise right now" });
  }
  if (a.hitFlash > 0.05) {
    layers.push({ icon: { type: "ring", color: "#f43f5e", width: 2.4 }, name: "Red flash", text: "just hit by the predator" });
  }
  if (a.wingMorph >= 0.06) layers.push({ icon: { type: "trail", color: belief }, name: "Trail", text: "moving fast" });
  if (a.followsPredator) {
    layers.push({ icon: { type: "curve", from: ORANGE, to: ORANGE, width: 2 }, name: "Orange curve", text: "now follows the predator" });
  }

  const extra: string[] = [];
  if (a.inTrust < 0.2 && a.outTrust < 0.24) extra.push("isolated");
  return {
    composite: layers.filter((l) => l.icon.type !== "trail" && l.icon.type !== "curve").map((l) => l.icon),
    title: `Agent #${a.id}`,
    sub: [roleWord(a, s), certaintyWord(a.sigma2), ...extra].join(" · "),
    layers,
    hint: "Click for its card",
  };
}

function describeEdge(
  t: Extract<HoverTarget, { kind: "edge" }>,
  s: FieldSnapshot,
  showErrors: boolean,
): HoverText {
  const e = s.edges.find((x) => x.from === t.from && x.to === t.to);
  const a = s.agents[t.from];
  const b = s.agents[t.to];
  if (!e || !a || !b) return { composite: [], title: "Connection", layers: [] };

  if (t.branch) {
    // The branch runs from the parent (e.to = b) down to the child (e.from = a)
    const top = beliefVecColor(b.sx, b.sy, 1);
    const bottom = beliefVecColor(a.sx, a.sy, 1);
    const width = b.tierDepth === 0 ? 3.2 : b.tierDepth === 1 ? 2.2 : 1.4;
    const flux = showErrors && e.errorFlux > 0.14;
    const masked = !showErrors && a.maskGap > 0.18;
    const shown: LayerIcon = flux
      ? { type: "curve", from: ORANGE, to: ORANGE, width }
      : masked
        ? { type: "curve", from: VIOLET, to: VIOLET, width }
        : { type: "curve", from: top, to: bottom, width };
    const layers: HoverLayer[] = [
      { icon: { type: "curve", from: SLATE, to: SLATE, width: 2 }, name: "Curve", text: `#${a.id} looks up to #${b.id}` },
    ];
    if (flux) {
      layers.push({ icon: shown, name: "Orange", text: "their views clash, so surprise flows here" });
    } else if (masked) {
      layers.push({ icon: shown, name: "Violet", text: `#${a.id} only pretends to agree` });
    } else {
      layers.push({ icon: shown, name: "Colour", text: `fades from what #${b.id} says to what #${a.id} says` });
    }
    layers.push({
      icon: { type: "line", color: SLATE, width },
      name: "Thickness",
      text: b.tierDepth === 0 ? "thickest: right below the leader" : `tier ${b.tierDepth + 1} of the hierarchy`,
    });
    return {
      composite: [shown],
      title: `#${a.id} follows #${b.id}`,
      sub: `Trust ${pct(e.weight)} · one-sided ${pct(clamp(e.asymmetry, 0, 1))}`,
      layers,
    };
  }

  const avg = beliefVecColor((a.sx + b.sx) / 2, (a.sy + b.sy) / 2, 1);
  const council = !showErrors && s.metrics.hierarchyAsymmetry > 0.25 && a.tierDepth === 0 && b.tierDepth === 0;
  const flux = showErrors && e.errorFlux > 0.12;
  const shown: LayerIcon = flux
    ? { type: "line", color: ORANGE, width: 1 + 2 * clamp(e.errorFlux / 1.1, 0, 1) }
    : { type: "line", color: council ? GOLD : avg, width: council ? 1.6 : 1.2 };
  const layers: HoverLayer[] = [
    { icon: { type: "line", color: SLATE, width: 1.2 }, name: "Thin line", text: "they listen to each other" },
  ];
  if (flux) layers.push({ icon: shown, name: "Orange, thicker", text: "their views clash, so surprise flows between them" });
  else if (council) layers.push({ icon: shown, name: "Gold", text: "both are in the top tier" });
  else layers.push({ icon: shown, name: "Colour", text: "the mix of what the two say" });
  layers.push({
    icon: { type: "line", color: "rgba(148,163,184,0.45)", width: 1.2 },
    name: "Brightness",
    text: `how much they trust each other (${pct(e.weight)})`,
  });
  return { composite: [shown], title: `#${a.id} and #${b.id} trust each other`, layers };
}

export function describeHover(t: HoverTarget, s: FieldSnapshot, showErrors: boolean): HoverText | null {
  switch (t.kind) {
    case "agent": {
      const a = s.agents[t.id];
      return a ? describeAgent(a, s, showErrors) : null;
    }
    case "edge":
      return describeEdge(t, s, showErrors);
    case "citizen": {
      const w = s.worldCitizens.find((x) => x.id === t.id);
      if (!w) return null;
      const view = beliefVecColor(w.bx, w.by, 1);
      if (w.stage === "convert") {
        const layers: HoverLayer[] = [
          { icon: { type: "dot", fill: view, stroke: "#fde68a" }, name: "Dot", text: "an outsider, coloured by its view" },
          { icon: { type: "ring", color: GOLD, width: 2 }, name: "Gold ring", text: "won over by a very sure group" },
          { icon: { type: "line", color: GOLD, width: 1.2 }, name: "Dashed gold line", text: "ties it to the member who drew it in" },
        ];
        return { composite: [layers[0].icon, layers[1].icon], title: "Outsider · won over", layers };
      }
      if (w.stage === "enraged") {
        const layers: HoverLayer[] = [
          { icon: { type: "arrowhead", fill: view, stroke: ORANGE }, name: "Orange arrow", text: "an outsider turned hostile; it hunts members" },
          { icon: { type: "ring", color: ORANGE, dash: "3 3" }, name: "Dashed orange ring", text: "how angry it is" },
        ];
        return {
          composite: [layers[1].icon, layers[0].icon],
          title: "Outsider · turned hostile",
          layers,
          hint: "Black-and-white thinking pushed it away",
        };
      }
      const layers: HoverLayer[] = [
        { icon: { type: "dot", fill: view, stroke: "#e2e8f0" }, name: "Small dot", text: "someone outside the group, coloured by its view" },
      ];
      if (w.outrage > 0.18) layers.push({ icon: { type: "ring", color: ORANGE, dash: "2.5 2.5" }, name: "Dashed orange ring", text: "getting angry at the group" });
      else if (w.cultTrust > 0.18) layers.push({ icon: { type: "ring", color: GOLD, dash: "2.5 2.5" }, name: "Dashed amber ring", text: "being drawn in by the group" });
      return {
        composite: layers.map((l) => l.icon),
        title: "Outsider",
        layers,
        hint: "Drag it into the group to see what happens",
      };
    }
    case "predator": {
      const b = s.beacon;
      const followers = s.metrics.predFollowersCount;
      const tamed = b.predConverted;
      const head: LayerIcon = {
        type: "arrowhead",
        fill: tamed ? "#6ee7b7" : "#f43f5e",
        stroke: tamed ? "#6ee7b7" : followers > 0 ? GOLD : "#fdba74",
      };
      const layers: HoverLayer[] = [
        { icon: head, name: "Arrowhead", text: tamed ? "the predator, won over by the group (mint)" : "the predator, pointing where it heads" },
        { icon: { type: "reach", color: tamed ? "#6ee7b7" : ORANGE }, name: "Dashed circle", text: "its reach: agents inside flee or get knocked out" },
      ];
      if (followers > 0 && !tamed) {
        layers.push({ icon: { type: "curve", from: ORANGE, to: ORANGE, width: 2 }, name: "Orange curves", text: `lead to its ${followers} follower${followers === 1 ? "" : "s"}` });
      }
      return {
        composite: [layers[1].icon, head],
        title: "Predator",
        sub: tamed ? "Won over by the group" : followers > 0 ? "Leading its own followers" : "Hunting",
        layers,
        hint: "Drag to move · click to change its settings",
      };
    }
    case "reality": {
      const b = s.beacon;
      const view = beliefVecColor(b.targetBx, b.targetBy, 1);
      const layers: HoverLayer[] = [
        { icon: { type: "dot", fill: view, stroke: "#f8fafc" }, name: "Centre colour", text: "the view the evidence points to" },
        { icon: { type: "reach", color: "#e2e8f0" }, name: "Dashed circle", text: "who can see it; exposed agents feel it most" },
      ];
      return {
        composite: [layers[1].icon, layers[0].icon],
        title: "Source of outside evidence",
        layers,
        hint: "Drag to move · click to change what it shows",
      };
    }
    case "influence": {
      const inf = s.influences.find((x) => x.id === t.id);
      if (!inf) return null;
      const view = beliefVecColor(inf.bx, inf.by, 1);
      const layers: HoverLayer[] = [
        { icon: { type: "diamond", fill: view }, name: "Diamond colour", text: "the view it keeps broadcasting" },
        { icon: { type: "reach", color: view }, name: "Dashed circle", text: `its reach (strength ${pct(inf.strength)})` },
      ];
      return {
        composite: [layers[1].icon, layers[0].icon],
        title: `Influence #${inf.id}`,
        layers,
        hint: "Drag to move · click to adjust · right-click to remove",
      };
    }
  }
}
