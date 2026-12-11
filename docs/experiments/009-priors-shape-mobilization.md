# Experiment 009: Priors Shape Mobilization

Status: completed

Date: 2026-03-31

## Belief

The model has become harder to read because too much of the regime separation has been pushed into observation tuning and regime-specific body initial conditions.

The cleaner hypothesis is:

- all regimes should start from the same body
- the main differences should live in how priors shape `targetActivation`
- downstream changes in `reserves`, `fatigue`, and `capacity` should emerge from those different mobilization policies

## Action

Refactor toward a simpler causal story.

Current intervention:

- use shared initial body conditions across regimes in the generative process
- simplify `feltEnergy` back to a direct readout of activation with opportunity boost and fatigue penalty
- concentrate regime differences in the generative model through activation baseline and drive terms

That means depression and mania differ primarily in how they mobilize the same body, not in starting with a specially depressed or manic body.

## Expected

If this is the right simplification:

- depressed should mobilize less from the same starting body and then drift into lower reserves/capacity through underuse
- manic should mobilize more from the same starting body and then drift into higher fatigue and more damage through overuse
- `feltEnergy` should become easier to interpret because it is no longer carrying multiple corrective hacks

## Observed

The simpler causal story is easier to read, but it does not yet solve the depressed activation problem.

Current 48-step summaries:

- healthy: `felt_peak ~= 0.716`, `energy_peak ~= 0.259`, `capacity 1.000 -> 0.900`
- depressed: `felt_peak ~= 0.868`, `energy_peak ~= 0.259`, `capacity 1.000 -> 0.677`
- manic: `felt_peak ~= 0.953`, `energy_peak ~= 0.355`, `capacity 1.000 -> 0.987`

What improved:

- the model is mechanically easier to interpret
- all regimes now start from the same body, so later divergence can be read as a consequence of policy
- manic has the clearest short-run high so far on both felt energy and reward
- depressed now shows stronger downstream atrophy from the shared starting point

What still fails:

- depressed still mobilizes too strongly and ends up nearly matching healthy on actual output
- manic capacity erosion is milder than expected
- the depressed self-model is still not inhibitory enough upstream

## Figure

![Experiment 009 figure](assets/009-priors-shape-mobilization.png)

## Update

This experiment was worthwhile even though it did not fully solve the behavior.

It reduced conceptual clutter and made the remaining problem sharper: the main issue is no longer the observation layer or regime-specific body hacks. The main issue is that the depressed activation policy itself is still too permissive.

## Next

1. Make the depressed activation policy more inhibitory without reintroducing observation complexity.
2. Strengthen manic long-run damage only if the simpler policy split still leaves the crash too mild.
3. Consider renaming the first belief dimension from `energy` to `vitality` once the behavior stabilizes.
