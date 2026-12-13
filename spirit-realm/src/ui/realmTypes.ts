/**
 * Pure Layer-3 engine-agnostic view contracts shared across Spirit Realm levels (`src/ui/`).
 *
 * Strictly ZERO imports from `../engine/*`.
 */

import type { ReactNode } from "react";
import type { WorldFrameSoA } from "../../../packages/aif-ts/src/runtime/protocol.js";
import type { AifRole } from "./mathRoles.js";

export type ViewProjection = "space" | "belief" | "tree";

export type TerrainDisplayMode = "uniform" | "pockets_and_basins";

export interface RealmAgent {
  readonly id: number;
  readonly alive: boolean;
  readonly x: number;
  readonly y: number;
  readonly vx: number;
  readonly vy: number;
  readonly bx: number;
  readonly by: number;
  readonly sx: number;
  readonly sy: number;
  readonly sigma2: number;
  readonly pinnedSigma2: number | null;
  readonly isBeliefPinned: boolean;
  readonly gate: number;
  readonly geomExposure: number;
  readonly effExposure: number;
  readonly actionAim: number;
  readonly empowerment: number;
  readonly worldResp: number;
  readonly socialResp: number;
  readonly agencyDeficit: number;
  readonly freeEnergy: number;
  readonly maskGap: number;
  readonly inTrust: number;
  readonly outTrust: number;
  readonly authority: number;
  readonly parentId: number;
  readonly tierDepth: number;
  readonly clusterId: number;
  readonly wingMorph: number;
  readonly localWorldBx: number;
  readonly localWorldBy: number;
  readonly realityStrain: number;
  readonly xiWorld: number;
  readonly xiPeers: number;
  readonly xiMask: number;
  readonly vitality?: number;
  readonly groupTag: string | null;
  readonly hasCustomOverrides: boolean;
  readonly trailX: readonly number[];
  readonly trailY: readonly number[];
  readonly extra?: Readonly<Record<string, unknown>>;
}

export interface RealmCluster {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly size: number;
  readonly meanBx: number;
  readonly meanBy: number;
  /** 0..1 enclosure depth: drives slow organic condensation of cult membranes on the canvas. */
  readonly enclosure: number;
}

export interface RealmEdge {
  readonly from: number;
  readonly to: number;
  readonly weight: number;
  readonly effWeight: number;
  readonly isPrimaryBranch: boolean;
  readonly surprise: number;
  readonly maskStrain: number;
}

export interface RealmGrid {
  readonly gridN: number;
  readonly halfExtent: number;
  readonly zx: Float32Array;
  readonly zy: Float32Array;
  readonly lambda: Float32Array;
  readonly alpha: Float32Array;
}

export interface RealmPatch {
  readonly active: boolean;
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly strength: number;
  readonly bx: number;
  readonly by: number;
}

export interface RealmMetrics {
  readonly aliveCount: number;
  readonly apexId: number;
  readonly hierarchyAsymmetry: number;
  readonly maxTierDepth: number;
  readonly maskingCount: number;
  readonly isolatedCount: number;
  readonly clusterCount: number;
  readonly dimensionality: number;
  readonly localCoherence: number;
  readonly meanEmpowerment: number;
  readonly worldCoverage: number;
  readonly regimeLabel: string;
}

export interface RealmForceItem {
  readonly id: string;
  readonly label: string;
  readonly color: string;
  readonly x: number;
  readonly y: number;
  readonly mag: number;
}

export interface RealmErrorItem {
  readonly label: string;
  readonly color: string;
  readonly val: number;
}

export interface RealmResourceSite {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly threshold: number;
  readonly energy: number;
  readonly maxEnergy: number;
  readonly kind: 0 | 1;
  readonly harvestRate: number;
  readonly lastYield: number;
}

export interface RealmSnapshot {
  readonly t: number;
  readonly arenaRadius: number;
  readonly terrainMode: TerrainDisplayMode;
  readonly loopEnabled: boolean;
  readonly commCut: boolean;
  readonly binaryActive: boolean;
  readonly needsEnabled?: boolean;
  readonly resourceSites?: readonly RealmResourceSite[];
  readonly agents: readonly RealmAgent[];
  readonly clusters: readonly RealmCluster[];
  readonly edges: readonly RealmEdge[];
  readonly W: Float64Array;
  readonly grid: RealmGrid;
  readonly patch: RealmPatch;
  readonly metrics: RealmMetrics;
  readonly focalId: number;
  readonly focalForces: readonly RealmForceItem[];
  readonly focalErrors: readonly RealmErrorItem[];
  /** Optional zero-copy typed-array SoA frame populated for large sparse crowds (`N > 120`) for WebGL2 instanced rendering. */
  readonly soa?: WorldFrameSoA;
}

export interface RealmPresetChip {
  readonly id: string;
  readonly label: string;
  readonly title?: string;
}

export interface RealmToolbarItem {
  readonly kind: string;
  readonly icon: string;
  readonly name: string;
  readonly what: string;
  readonly mode: "drag-or-click" | "toggle";
  readonly styleClass: "predator" | "reality" | "influence";
  readonly active: boolean;
  readonly selected: boolean;
  readonly countBadge?: number;
  readonly dragHint?: string;
}

export interface RealmEventItem {
  readonly kind: string;
  readonly name: string;
  readonly what: string;
}

export interface RealmContextAction {
  readonly id: string;
  readonly label: string;
  readonly badge?: string | number;
  readonly tone?: "normal" | "accent" | "danger";
  readonly onSelect: () => void;
}

export type RealmLayerIcon =
  | { type: "fill"; color: string }
  | { type: "outline"; color: string; width: number }
  | { type: "ring"; color: string; dash?: string; width?: number }
  | { type: "line"; color: string; width: number }
  | { type: "curve"; from: string; to: string; width: number }
  | { type: "trail"; color: string }
  | { type: "dot"; fill: string; stroke: string }
  | { type: "reach"; color: string };

export interface RealmHoverLayer {
  readonly icon: RealmLayerIcon;
  readonly name: string;
  readonly text: string;
}

export interface RealmHoverText {
  readonly composite: readonly RealmLayerIcon[];
  readonly title: string;
  readonly sub?: string;
  readonly layers: readonly RealmHoverLayer[];
  readonly hint?: string;
}

export type RealmHoverTarget =
  | { kind: "agent"; id: number }
  | { kind: "edge"; from: number; to: number; branch: boolean }
  | { kind: "site"; id: number }
  | { kind: "reality" };

export type RealmEntitySelection = { kind: "reality" } | { kind: "paint" };

export type LoopSlotId = "world" | "sense" | "internal" | "active" | "energy";

export interface RealmExplainerSymbolRow {
  readonly sym: ReactNode;
  readonly meaning: string;
  readonly now?: string;
}

export interface RealmExplainerSpec {
  readonly title: string;
  readonly plain: readonly string[];
  readonly low: string;
  readonly high: string;
  readonly chart?: ReactNode;
  readonly liveDiagram?: ReactNode;
  readonly tryLabel?: string;
  readonly onTry?: () => void;
  readonly math: {
    readonly formula: ReactNode;
    readonly symbols: readonly RealmExplainerSymbolRow[];
    readonly fits: string;
  };
}

export type { AifRole };
