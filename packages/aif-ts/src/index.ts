/**
 * `aif-ts` — Zero-dependency, Float64Array-backed TypeScript Active Inference toolkit.
 *
 * Layered architecture mirroring `python/src/aif`:
 * - `core`: StateLayout, SimulationResult, FreeEnergyTrace, MultiTrialResult, unified solve()
 * - `math`: Pure-TS Float64 linalg, generalized-coordinate operators, discrete tensors/Dirichlet,
 *           Kalman/Laplace/Bernoulli primitives, and exact reverse-mode AD (Tape/Var)
 * - `solvers`: SPM12-verified continuous `solveAdem`, discrete `solveMdpVbX`, and real-time `VariationalStepper`
 * - `dsl`: Provenance-tracked EnergyTerm / CompositeFreeEnergy, ContinuousSystem, Population, SpatialGridField, CouplingChannel
 * - `workbench`: verifyGradients, diagnostics, sweeps, FormulaLedger, TwoStrokeRatchet / checkStrokeRatchet, runAblationMatrix
 * - `runtime`: Transport-agnostic SimulationSession / ModelSpec contracts, locked binary WorldFrameSoA codec, and BinaryReplaySession
 * - `spatial`: Compact C2 kernels (Wendland C2, Quintic-Tapered Gaussian), zero-allocation SpatialIndex2D, and Option-A SparseCouplingChannel
 * - `models`: Reference Psychology v2, 3-arm T-Maze, and SocialFieldProto models
 */

export * from "./core/index.js";
export * from "./math/index.js";
export * from "./solvers/index.js";
export * from "./dsl/index.js";
export * from "./workbench/index.js";
export * from "./runtime/index.js";
export * from "./spatial/index.js";
export * from "./models/index.js";
