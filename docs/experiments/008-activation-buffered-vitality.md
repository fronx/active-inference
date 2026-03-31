# Experiment 008: Activation-Buffered Vitality

Status: completed

Date: 2026-03-31

## Belief

The current subjective layer still collapses too directly under fatigue.

That makes depressed feel too similar to healthy in some windows and prevents mania from showing a clear short-run subjective high. The likely missing mechanism is that strong mobilization should temporarily buffer the felt impact of fatigue, even though the underlying cost is still accumulating.

## Action

Refine the `feltEnergy` observation again.

Current intervention:

- keep reserve-scaling in `feltEnergy`
- keep the opportunity boost
- reduce the fatigue penalty when activation is high
- retain the full fatigue dynamics in the body state so the cost is delayed in experience, not removed from the system

## Expected

If this is the right refinement:

- manic should regain a clearer early felt-energy advantage
- depressed should remain lower because it has both less bodily support and less activation
- healthy should sit in the middle rather than being dragged down with depression

## Observed

The activation buffer helped somewhat, but it did not solve the deeper ordering problem.

Current 48-step summaries:

- healthy: `felt_peak ~= 0.530`, `energy_peak ~= 0.254`, `capacity 1.000 -> 0.853`
- depressed: `felt_peak ~= 0.674`, `energy_peak ~= 0.210`, `capacity 0.615 -> 0.466`
- manic: `felt_peak ~= 0.429`, `energy_peak ~= 0.344`, `capacity 1.259 -> 1.065`

What improved:

- healthy recovered some subjective vitality relative to experiment 007
- manic regained a little more felt-energy lift
- depressed still stayed below healthy on actual output and continued to atrophy

What still failed:

- depressed remained too high on felt energy relative to healthy
- manic still did not clearly dominate healthy on subjective vitality
- this suggests the deeper issue is not only the observation mapping, but the activation dynamics feeding into it

## Figure

![Experiment 008 figure](assets/008-activation-buffered-vitality.png)

## Update

This pass suggests we have reached the limit of what observation-only tuning can do.

The next problem is upstream: depressed `activation` itself is still too high, so even improved felt-energy mappings keep inheriting too much mobilization. The next experiment should therefore target the latent activation dynamics or the depressed self-model directly, rather than continuing to massage the observation layer in isolation.

## Next

1. Reduce depressed activation directly in the self-model or action policy.
2. Check whether healthy capacity erosion still needs a separate correction.
3. Revisit manic short-run reserve advantage after the depressed activation problem is solved.
