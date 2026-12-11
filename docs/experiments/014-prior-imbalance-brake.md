# Experiment 014: Prior-Imbalance Brake

Status: completed

Date: 2026-03-31

## Belief

The diagnostics show that depressed `actionTarget` is still high, so the core issue is upstream mobilization policy.

A simple, interpretable policy rule is:

- when expected fatigue exceeds expected reward, mobilization should be inhibited

This should affect depressed presets strongly (`fatigue > reward`) while leaving healthy and manic less affected.

## Action

Add one activation-policy term in the generative model dynamics:

- subtract an imbalance brake proportional to `max(expected_fatigue - expected_reward, 0)`

No new states are added. Observation mapping remains simple.

## Expected

If this works:

- depressed action and output should finally separate below healthy
- healthy should remain close to baseline
- manic should keep elevated mobilization because its reward expectation exceeds fatigue expectation

## Observed

The imbalance brake changed action policy slightly but did not resolve depressed over-output.

Current 48-step summaries:

- healthy: `felt_peak ~= 0.735`, `energy_peak ~= 0.260`, `capacity_end ~= 0.800`, `action_mean ~= 2.928`
- depressed: `felt_peak ~= 0.979`, `energy_peak ~= 0.300`, `capacity_end ~= 0.685`, `action_mean ~= 2.684`
- manic: `felt_peak ~= 0.897`, `energy_peak ~= 0.271`, `capacity_end ~= 0.952`, `action_mean ~= 5.047`

What changed:

- depressed mean action dropped slightly below healthy
- manic action remained the highest

What still failed:

- depressed still exceeded healthy on peak output and felt energy
- policy braking by `max(fatigue - reward, 0)` alone is insufficient

## Figure

![Experiment 014 figure](assets/014-prior-imbalance-brake.png)

## Update

Partial effect, but not enough.

The result suggests depressed over-output is not simply a missing imbalance penalty term. A deeper issue remains in how inferred action translates into realized activation/energy under the current shared-body dynamics.

## Next

1. Diagnose why depressed gets higher realized output despite only slightly lower mean action.
2. Consider revising the action-to-activation transfer (still keeping the model simple).
