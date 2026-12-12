/**
 * Generic Declarative Layout & Archetype Loader (`level1cLayoutLoader.ts`).
 *
 * Interprets pure JSON layout/archetype specs from `../data/level1cLayouts.json`
 * for both preset initialization (`Level1cModel`) and runtime group spawning
 * (`level1cDidacticAdapter`), eliminating duplicated coordinate/override loops.
 */

import rawLayoutsData from "../data/level1cLayouts.json";

export interface AgentArchetypeData {
  readonly groupTag?: string | null;
  readonly sigma2?: number;
  readonly gateLogit?: number;
  readonly belief?: readonly [number, number];
  readonly beliefSpread?: readonly [number, number];
  readonly overrides?: Readonly<Record<string, number>>;
}

interface LayoutGroupBase {
  readonly archetype?: string;
  readonly groupTag?: string | null;
  readonly belief?: readonly [number, number];
  readonly beliefSpread?: readonly [number, number];
  readonly sigma2?: number;
  readonly gateLogit?: number;
  readonly overrides?: Readonly<Record<string, number>>;
  readonly pinOverrides?: boolean;
  readonly syncGateFromG0?: boolean;
}

export interface PointsLayoutGroup extends LayoutGroupBase {
  readonly kind: "points";
  readonly points: ReadonlyArray<readonly [number, number] | readonly [number, number, number]>;
}

export interface RingLayoutGroup extends LayoutGroupBase {
  readonly kind: "ring";
  readonly count: number;
  readonly center: readonly [number, number];
  readonly rx: number;
  readonly ry: number;
  readonly innerCount?: number;
  readonly innerRadius?: number;
  readonly swirlSpeed?: number;
}

export interface ConcentricLayoutGroup extends LayoutGroupBase {
  readonly kind: "concentric";
  readonly center: readonly [number, number];
  readonly rings: ReadonlyArray<{ readonly count: number; readonly r: number; readonly sigma2?: number }>;
}

export type LayoutGroupSpec = PointsLayoutGroup | RingLayoutGroup | ConcentricLayoutGroup;

export interface LayoutSpec {
  readonly expectedCount: number;
  readonly groups: readonly LayoutGroupSpec[];
}

export interface ExpandedAgentPlacement {
  readonly x: number;
  readonly y: number;
  readonly vx: number;
  readonly vy: number;
  readonly bx: number;
  readonly by: number;
  readonly sigma2?: number;
  readonly gateLogit?: number;
  readonly groupTag?: string | null;
  readonly overrides?: Readonly<Record<string, number>>;
  readonly pinOverrides: boolean;
  readonly syncGateFromG0: boolean;
}

interface LayoutsFileSchema {
  readonly archetypes: Readonly<Record<string, AgentArchetypeData>>;
  readonly layouts: Readonly<Record<string, LayoutSpec>>;
}

const DATA = rawLayoutsData as unknown as LayoutsFileSchema;

export function getAgentArchetype(name: string): AgentArchetypeData | undefined {
  return DATA.archetypes[name];
}

export function getLayoutSpec(layoutId: string): LayoutSpec | undefined {
  return DATA.layouts[layoutId];
}

function clampVal(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function resolveGroupDefaults(g: LayoutGroupBase) {
  const arch = g.archetype ? DATA.archetypes[g.archetype] : undefined;
  const overrides =
    arch?.overrides || g.overrides
      ? { ...(arch?.overrides ?? {}), ...(g.overrides ?? {}) }
      : undefined;
  return {
    belief: g.belief ?? arch?.belief ?? ([0.78, 0.0] as const),
    beliefSpread: g.beliefSpread ?? arch?.beliefSpread,
    sigma2: g.sigma2 ?? arch?.sigma2,
    gateLogit: g.gateLogit ?? arch?.gateLogit,
    groupTag: g.groupTag !== undefined ? g.groupTag : arch?.groupTag,
    overrides,
    pinOverrides: Boolean(g.pinOverrides),
    syncGateFromG0: Boolean(g.syncGateFromG0),
  };
}

/** Expand a single declarative placement group (`points`, `ring`, or `concentric`) into agent records. */
export function expandLayoutGroup(group: LayoutGroupSpec): ExpandedAgentPlacement[] {
  const def = resolveGroupDefaults(group);
  const out: ExpandedAgentPlacement[] = [];

  if (group.kind === "points") {
    for (const pt of group.points) {
      out.push({
        x: pt[0],
        y: pt[1],
        vx: 0,
        vy: 0,
        bx: def.belief[0],
        by: def.belief[1],
        sigma2: pt.length >= 3 ? pt[2] : def.sigma2,
        gateLogit: def.gateLogit,
        groupTag: def.groupTag,
        overrides: def.overrides,
        pinOverrides: def.pinOverrides,
        syncGateFromG0: def.syncGateFromG0,
      });
    }
    return out;
  }

  if (group.kind === "ring") {
    const [cx, cy] = group.center;
    const n = Math.max(1, group.count);
    const innerN = group.innerCount ?? 0;
    const innerR = group.innerRadius ?? group.rx;
    const swirl = group.swirlSpeed ?? 0;
    for (let i = 0; i < n; i++) {
      const ang = (i / n) * Math.PI * 2;
      const rx = i < innerN ? innerR : group.rx;
      const ry = i < innerN ? innerR : group.ry;
      let bx = def.belief[0];
      let by = def.belief[1];
      if (def.beliefSpread) {
        const spread = (i % 3) * 0.16 - 0.16;
        bx = clampVal(bx + spread * def.beliefSpread[0], -0.95, 0.95);
        by = clampVal(by + spread * def.beliefSpread[1], -0.95, 0.95);
      }
      out.push({
        x: cx + Math.cos(ang) * rx,
        y: cy + Math.sin(ang) * ry,
        vx: swirl !== 0 ? -Math.sin(ang) * swirl : 0,
        vy: swirl !== 0 ? Math.cos(ang) * swirl : 0,
        bx,
        by,
        sigma2: def.sigma2,
        gateLogit: def.gateLogit,
        groupTag: def.groupTag,
        overrides: def.overrides,
        pinOverrides: def.pinOverrides,
        syncGateFromG0: def.syncGateFromG0,
      });
    }
    return out;
  }

  // kind === "concentric"
  const [cx, cy] = group.center;
  for (const ring of group.rings) {
    const cnt = Math.max(0, ring.count);
    for (let k = 0; k < cnt; k++) {
      const ang = cnt > 1 ? (k / cnt) * Math.PI * 2 : 0;
      out.push({
        x: cx + Math.cos(ang) * ring.r,
        y: cy + Math.sin(ang) * ring.r,
        vx: 0,
        vy: 0,
        bx: def.belief[0],
        by: def.belief[1],
        sigma2: ring.sigma2 ?? def.sigma2,
        gateLogit: def.gateLogit,
        groupTag: def.groupTag,
        overrides: def.overrides,
        pinOverrides: def.pinOverrides,
        syncGateFromG0: def.syncGateFromG0,
      });
    }
  }
  return out;
}

/** Expand a named layout from `level1cLayouts.json` when its `expectedCount` matches `agentCount`. */
export function expandNamedLayout(
  layoutId: string | undefined,
  agentCount: number,
): ExpandedAgentPlacement[] | null {
  if (!layoutId) return null;
  const spec = DATA.layouts[layoutId];
  if (!spec || spec.expectedCount !== agentCount) return null;
  const out: ExpandedAgentPlacement[] = [];
  for (const g of spec.groups) {
    out.push(...expandLayoutGroup(g));
  }
  return out;
}
