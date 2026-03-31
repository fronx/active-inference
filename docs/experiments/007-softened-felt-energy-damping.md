# Experiment 007: Softened Felt-Energy Damping

Status: completed

Date: 2026-03-31

## Belief

Experiment 006 identified the right dependency but applied it too strongly.

Subjective vitality should still depend on bodily availability, but not linearly. A somewhat depleted body should feel less energized than a fully supported one, yet it should not collapse nearly to zero if there is still meaningful activation and opportunity present.

## Action

Soften the body-availability term in `feltEnergy`.

Current intervention:

- keep reserve-scaling in the `feltEnergy` observation
- raise the floor of that scaling
- make the scaling concave so moderate availability is not punished as harshly as in experiment 006

The intention is to preserve the insight from 006 while restoring more felt lift for healthy and manic runs.

## Expected

If this is the right correction:

- healthy felt energy should rebound from the overly muted level seen in 006
- manic should regain a clearer early vitality advantage
- depressed should remain lower than the earlier over-energized versions

## Observed

The softer mapping partly corrected experiment 006, but not enough.

Current 48-step summaries:

- healthy: `felt_peak ~= 0.488`, `energy_peak ~= 0.246`, `capacity 1.000 -> 0.844`
- depressed: `felt_peak ~= 0.624`, `energy_peak ~= 0.208`, `capacity 0.615 -> 0.469`
- manic: `felt_peak ~= 0.413`, `energy_peak ~= 0.346`, `capacity 1.259 -> 1.068`

What improved:

- healthy regained some subjective vitality relative to experiment 006
- manic retained the highest actual output and reward peak
- depressed still showed lower actual output and continued atrophy

What still failed:

- depressed felt energy remained too high relative to healthy
- manic still did not recover a clear early subjective high
- the subjective layer still seems too tightly yoked to fatigue

## Figure

![Experiment 007 figure](assets/007-softened-felt-energy-damping.png)

## Update

This confirms that softer reserve-scaling alone is not enough.

The next refinement should let strong activation temporarily buffer the felt impact of fatigue. That would preserve the bodily cost while allowing a short-run subjective high to emerge more clearly when mobilization is intense.

## Next

1. Add an activation-based buffer to the felt-energy fatigue penalty.
2. Reassess whether healthy capacity erosion still needs a separate fix.
3. Revisit manic short-run reserve advantage only if the buffered felt-energy mapping is still not enough.
