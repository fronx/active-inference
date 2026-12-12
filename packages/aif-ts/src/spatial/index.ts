/**
 * `aif-ts/spatial` — Tier-1 O(N * k) spatial scaling primitives:
 * compact C2 radial kernels (Wendland C2, Quintic-Tapered Gaussian),
 * zero-allocation counting-sort `SpatialIndex2D`, and open-addressed
 * Option-A `SparseCouplingChannel`.
 */

export * from "./kernels.js";
export * from "./spatialHash.js";
export * from "./sparseChannel.js";
