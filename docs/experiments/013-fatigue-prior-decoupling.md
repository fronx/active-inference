# Experiment 013: Fatigue-Prior Decoupling

Status: completed

Date: 2026-03-31

## Belief

The repeated depressed over-mobilization suggests a semantic conflict:

- high fatigue priors are meant to discourage action
- but if fatigue priors are also strongly matched as desired sensations, behavior can self-fulfill fatigue instead of suppressing mobilization

A clean fix is to reduce direct fatigue-prior matching in the observation model while keeping fatigue as an inhibitory term in activation policy.

## Action

Adjust only one semantic lever:

- lower `beliefWeightFatigue` in the generative model observation mapping

Everything else remains as in experiment 012.

## Expected

If this is correct:

- depressed should stop over-producing fatigue-matching behavior
- depressed output should fall below healthy from the same shared starting body
- mania should remain elevated mainly through reward/opportunity mobilization, not fatigue matching artifacts

## Observed

Decoupling fatigue priors from direct sensory matching was not enough.

Current 48-step summaries:

- healthy: `felt_peak ~= 0.736`, `energy_peak ~= 0.260`, `capacity 1.000 -> 0.888`
- depressed: `felt_peak ~= 0.956`, `energy_peak ~= 0.291`, `capacity 1.000 -> 0.685`
- manic: `felt_peak ~= 0.902`, `energy_peak ~= 0.272`, `capacity 1.000 -> 0.983`

What changed:

- healthy and manic changed only modestly
- depressed remained strongly mobilized and still exceeded healthy output

Interpretation:

- direct fatigue-prior matching was not the dominant cause of depressed over-mobilization
- the remaining issue is likely upstream in action/mobilization policy inference itself, not in the observation-weight semantics

## Figure

![Experiment 013 figure](assets/013-fatigue-prior-decoupling.png)

## Update

Negative result. Useful for narrowing the search.

The model still needs a stronger mechanism that suppresses depressed mobilization from the shared starting body. Further observation-side tweaks are unlikely to solve this.

## Next

1. Diagnose action-target dynamics by regime to confirm where depressed mobilization is being driven.
2. Introduce one explicit depressed-side mobilization brake in policy inference rather than observation mapping.
