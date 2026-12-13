/**
 * Optional "Needs" layer for Spirit Realm Level 1c.
 *
 * Designed as a clean, zero-graft-debt extension (off by default):
 * - Individuals share the same single need: metabolic Vitality [0..1].
 * - World Resource Sites sit at fixed capacities across the arena:
 *   - Soft sites (kind = 0, emerald): threshold K = 0.42 — one active agent can
 *     harvest high yield (~85%) via Shapeable world (etaWorld).
 *   - Stubborn sites (kind = 1, amber): threshold K = 2.60 — a lone agent
 *     yields < 25%, requiring 6–8+ aligned agents teaming up with Shapeable world.
 * - Depleted sites deterministically relocate via golden-angle stepping so even
 *   a solitary agent (N = 1) stays in an active sense-act foraging loop.
 */

export const MAX_RESOURCE_SITES = 6;
export const NEEDS_UNIFORM_FLOATS = 52; // 4 header floats + 6 * 8 site floats
export const NEEDS_UNIFORM_BYTES = NEEDS_UNIFORM_FLOATS * 4; // 208 bytes (multiple of 16)

export const DEFAULT_INITIAL_VITALITY = 0.78;
export const SOLO_INITIAL_VITALITY = 0.62;

export const SOFT_SITE_THRESHOLD = 0.42;
export const STUBBORN_SITE_THRESHOLD = 2.60;
export const HILL_EXPONENT = 2.4;

export const NEEDS_BETA = 4.5;
export const NEEDS_FORAGE_HORIZON_FRAC = 0.36;
export const NEEDS_DIST_WEIGHT = 1 / NEEDS_FORAGE_HORIZON_FRAC;
export const NEEDS_PULL_BASE = 0.0;
export const NEEDS_PULL_URGENCY = 5.4;
export const NEEDS_GATE_BASE = 0.0;
export const NEEDS_GATE_URGENCY = 1.6;
export const NEEDS_STUBBORN_SOCIAL_COEF = 0.65;
export const NEEDS_INTEROCEPTIVE_ERR = 1.8;
export const NEEDS_HARVEST_PREC = 6.0;

export type ResourceSiteKind = 0 | 1; // 0 = soft (solo), 1 = stubborn (team)

/**
 * Expected utility / reward for a resource site, interlocking social responsiveness
 * with stubborn collective thresholds so coordinated hierarchies mobilize toward
 * stubborn sites while solo agents prefer soft emerald sites.
 */
export function computeNeedsSiteReward(
  kind: ResourceSiteKind,
  energyFrac: number,
  lastYield: number,
  socialResp: number,
): number {
  const feas =
    kind === 0
      ? 1.05
      : 0.25 +
        1.25 * clamp(lastYield, 0, 1) +
        NEEDS_STUBBORN_SOCIAL_COEF * clamp(socialResp, 0, 1);
  return (kind === 0 ? 1.0 : 1.35) * clamp(energyFrac, 0, 1) * feas;
}

/**
 * Agent effective work contribution at a resource site, coupling world-openness
 * (sensory gate `g_i`) with epistemic/empowerment aim (`actionAim`).
 */
export function computeNeedsAgentWork(actionAim: number, gate: number): number {
  return (0.35 + 0.65 * clamp(gate, 0, 1)) * (0.4 + 0.6 * clamp(actionAim, 0, 1));
}

/**
 * Compute distance decay `c_dist` and urgency-scaled EFE weights `kappa_need` /
 * `kappa_g_need` for `LEVEL1C_TERMS.needs_foraging`.
 */
export function computeNeedsKappa(
  urgency: number,
  arenaRadius: number,
): { readonly cDist: number; readonly kappaNeed: number; readonly kappaGNeed: number } {
  const u = clamp(urgency, 0, 1);
  const cDist = NEEDS_DIST_WEIGHT / Math.max(0.6, arenaRadius);
  return {
    cDist,
    kappaNeed: (NEEDS_PULL_BASE + NEEDS_PULL_URGENCY * u) / cDist,
    kappaGNeed: NEEDS_GATE_BASE + NEEDS_GATE_URGENCY * u * u,
  };
}

/**
 * Compute pure-AIF interoceptive surprisal volume (`NEEDS_INTEROCEPTIVE_ERR * (1 - V)^3`)
 * and pragmatic harvest confirmation precision (`NEEDS_HARVEST_PREC * intake`) for Laplace
 * Empirical-Bayes posterior variance (`sigma_i^2`). Zero effect when Needs is OFF.
 */
export function computeNeedsLaplaceTerms(
  urgency: number,
  intake: number,
): { readonly errVol: number; readonly harvestPrec: number } {
  const u = clamp(urgency, 0, 1);
  return {
    errVol: NEEDS_INTEROCEPTIVE_ERR * u * u * u,
    harvestPrec: NEEDS_HARVEST_PREC * Math.max(0, intake),
  };
}

export interface ResourceSite {
  id: number;
  x: number;
  y: number;
  radius: number;
  threshold: number;
  energy: number;
  maxEnergy: number;
  kind: ResourceSiteKind;
  harvestRate: number;
  lastYield: number;
  relocations: number;
}

export interface SiteGatherSample {
  /** World-space position of agent */
  x: number;
  y: number;
  /** Agent agency / work contribution scalar (0.2..1.5) */
  work: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Deterministic Hill-function yield in [0, 1] combining local aligned work and
 * the "Shapeable world" (etaWorld) dial.
 */
export function evalSiteYield(
  work: number,
  threshold: number,
  etaWorld: number,
): number {
  const safeWork = Math.max(0, work);
  const safeThreshold = Math.max(0.05, threshold);
  const malleability = 0.2 + 1.4 * clamp(etaWorld, 0, 1.5);
  const effWork = safeWork * malleability;
  if (effWork <= 1e-6) return 0;
  const wn = Math.pow(effWork, HILL_EXPONENT);
  const kn = Math.pow(safeThreshold, HILL_EXPONENT);
  return wn / (wn + kn);
}

/**
 * Creates 6 deterministic arena resource sites (3 soft solo emerald + 3
 * stubborn collective amber sites) scaled cleanly to arenaRadius.
 */
export function createInitialResourceSites(arenaRadius = 0.92): ResourceSite[] {
  const rScale = Math.max(0.5, arenaRadius);
  const radius = clamp(0.145 * Math.pow(rScale / 0.92, 0.35), 0.125, 0.24);
  const layout: readonly [number, number, ResourceSiteKind][] = [
    [0.42, 0.36, 0],
    [1.65, 0.66, 1],
    [2.58, 0.58, 0],
    [3.82, 0.64, 1],
    [4.62, 0.54, 0],
    [5.55, 0.68, 1],
  ];
  const sites: ResourceSite[] = [];
  for (let i = 0; i < MAX_RESOURCE_SITES; i++) {
    const [angle, radialFrac, kind] = layout[i]!;
    const radial = radialFrac * rScale;
    const maxEnergy = kind === 0 ? 1.0 : 1.65;
    sites.push({
      id: i,
      x: Math.cos(angle) * radial,
      y: Math.sin(angle) * radial,
      radius,
      threshold: kind === 0 ? SOFT_SITE_THRESHOLD : STUBBORN_SITE_THRESHOLD,
      energy: maxEnergy,
      maxEnergy,
      kind,
      harvestRate: 0,
      lastYield: 0,
      relocations: 0,
    });
  }
  return sites;
}

function relocateSite(site: ResourceSite, arenaRadius: number): void {
  const nextStep = site.relocations + 1;
  site.relocations = nextStep;
  const seed = site.id * 17.31 + nextStep * 2.399963229728653;
  const angle = seed % (Math.PI * 2);
  const band = 0.38 + 0.38 * ((Math.sin(seed * 1.73 + 0.5) * 0.5 + 0.5));
  const dist = band * Math.max(0.5, arenaRadius);
  site.x = Math.cos(angle) * dist;
  site.y = Math.sin(angle) * dist;
  site.energy = site.maxEnergy;
  site.harvestRate = 0;
  site.lastYield = 0;
}

/**
 * Advances resource site energy, Hill yields, and relocations on depletion.
 * Normalizes agent work density via popNorm = min(1, 24 / N) so 1k+ crowds do
 * not drain a site in a single frame while preserving N <= 24 (incl. N = 1).
 */
export function stepResourceSites(
  sites: ResourceSite[],
  agents: readonly SiteGatherSample[],
  dt: number,
  etaWorld: number,
  arenaRadius: number,
): void {
  const n = agents.length;
  if (sites.length === 0 || dt <= 0) return;
  const popNorm = n > 24 ? Math.min(1, 24 / n) : 1;

  for (let sIdx = 0; sIdx < sites.length; sIdx++) {
    const site = sites[sIdx];
    const r = site.radius;
    const r2 = r * r;
    let rawWork = 0;
    for (let i = 0; i < n; i++) {
      const a = agents[i];
      const dx = a.x - site.x;
      const dy = a.y - site.y;
      const d2 = dx * dx + dy * dy;
      if (d2 < r2) {
        const falloff = 1 - Math.sqrt(d2) / r;
        rawWork += a.work * (0.55 + 0.45 * falloff);
      }
    }

    const effectiveGroupWork = rawWork * popNorm;
    const yieldFrac =
      rawWork > 1e-4 ? evalSiteYield(effectiveGroupWork, site.threshold, etaWorld) : 0;
    site.lastYield = yieldFrac;

    const drain =
      rawWork > 1e-4
        ? (site.kind === 0 ? 0.16 : 0.13) * yieldFrac * Math.min(2.6, effectiveGroupWork) * dt
        : 0;
    const regen = rawWork < 1e-4 ? 0.035 * dt : 0.008 * dt;

    site.harvestRate = drain / Math.max(1e-4, dt);
    site.energy = clamp(site.energy - drain + regen, 0, site.maxEnergy);

    if (site.energy <= 0.05) {
      relocateSite(site, arenaRadius);
    }
  }
}

/**
 * Packs Needs uniforms into a Float32Array(52) (208 bytes) for GPU upload.
 */
export function packNeedsUniforms(
  out: Float32Array,
  enabled: boolean,
  sites: readonly ResourceSite[],
  etaWorld: number,
  agentCount: number,
): Float32Array {
  if (out.length < NEEDS_UNIFORM_FLOATS) {
    throw new RangeError(
      `packNeedsUniforms requires at least ${NEEDS_UNIFORM_FLOATS} floats (got ${out.length})`,
    );
  }
  out.fill(0);
  const count = enabled ? Math.min(MAX_RESOURCE_SITES, sites.length) : 0;
  const popNorm = agentCount > 24 ? Math.min(1, 24 / agentCount) : 1;
  out[0] = enabled ? 1 : 0;
  out[1] = count;
  out[2] = etaWorld;
  out[3] = popNorm;

  for (let i = 0; i < count; i++) {
    const s = sites[i];
    const base = 4 + i * 8;
    out[base + 0] = s.x;
    out[base + 1] = s.y;
    out[base + 2] = s.radius;
    out[base + 3] = s.threshold;
    out[base + 4] = s.energy;
    out[base + 5] = s.maxEnergy;
    out[base + 6] = s.lastYield;
    out[base + 7] = s.kind;
  }
  return out;
}
