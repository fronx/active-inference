/**
 * Unified top-level `solve()` entry point across continuous and discrete models.
 */

import {
  type ADEMProblem,
  type ADEMResult,
  solveAdem,
} from "../solvers/adem.js";
import {
  type MDPOptions,
  type MDPProblem,
  type MDPResult,
  solveMdpVbX,
} from "../solvers/mdpVbX.js";
import {
  type ActiveInferenceAdapter,
  type MultiTrialResult,
  type SimulationResult,
  type SolveOptions,
  createRng,
  isActiveInferenceAdapter,
} from "./types.js";

function isAdemProblem(x: unknown): x is ADEMProblem {
  return typeof x === "object" && x !== null && "M" in x && "G" in x && "C" in x;
}

function isMdpProblem(x: unknown): x is MDPProblem {
  return typeof x === "object" && x !== null && "A" in x && "B" in x && Array.isArray((x as MDPProblem).A);
}

export function solve<TCompiled, TResult extends SimulationResult | MultiTrialResult>(
  model: ActiveInferenceAdapter<TCompiled, TResult>,
  options?: SolveOptions,
): TResult;
export function solve(model: ADEMProblem, options?: SolveOptions): ADEMResult;
export function solve(model: MDPProblem, options?: SolveOptions & { mdpOptions?: MDPOptions }): MDPResult;
export function solve(
  model: readonly MDPProblem[],
  options?: SolveOptions & { mdpOptions?: MDPOptions },
): MDPResult[];
export function solve(
  model: ActiveInferenceAdapter | ADEMProblem | MDPProblem | readonly MDPProblem[],
  options: SolveOptions & { mdpOptions?: MDPOptions } = {},
): SimulationResult | MultiTrialResult | ADEMResult | MDPResult | MDPResult[] {
  const rng = options.rng ?? (options.seed !== undefined ? createRng(options.seed) : undefined);
  const resolvedOpts: SolveOptions = rng !== undefined ? { ...options, rng } : options;

  if (isActiveInferenceAdapter(model)) {
    return model.solve(resolvedOpts);
  }
  if (isAdemProblem(model)) {
    return solveAdem(model, { diff: options.diff, rng, seed: options.seed });
  }
  if (isMdpProblem(model)) {
    return solveMdpVbX(model, { options: options.mdpOptions, rng, seed: options.seed });
  }
  if (Array.isArray(model) && model.length > 0 && isMdpProblem(model[0])) {
    return solveMdpVbX(model as readonly MDPProblem[], {
      options: options.mdpOptions,
      rng,
      seed: options.seed,
    });
  }

  throw new TypeError(
    "Unsupported model passed to solve(). Expected an ActiveInferenceAdapter, ADEMProblem, or MDPProblem(s).",
  );
}
