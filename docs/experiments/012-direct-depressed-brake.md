# Experiment 012: Direct Depressed Brake

Status: completed

Date: 2026-03-31

## Belief

Experiment 011 showed that globally amplifying prior-to-bias gain is too blunt and can push depression in the wrong direction.

The cleaner fix is:

- keep the prior-to-bias mapping simple
- apply stronger inhibition directly to depressed activation-policy terms
- avoid adding observation complexity

## Action

Target the depressed side of `targetActivation` policy more directly.

Current intervention:

- revert `psychology_regime_bias` to the simpler linear mapping
- increase depression-specific inhibitory weight in activation baseline and reward/opportunity drive
- increase depression-specific fatigue and reserve drag
- lower depressed initial expected activation further

## Expected

If this works:

- depressed should finally fall below healthy on both felt energy and output
- healthy should remain stable
- manic should retain elevated short-run mobilization without requiring body hacks

## Observed

The direct depressed brake improved little and still failed the core separation test.

Current 48-step summaries:

- healthy: `felt_peak ~= 0.716`, `energy_peak ~= 0.259`, `capacity 1.000 -> 0.900`
- depressed: `felt_peak ~= 0.972`, `energy_peak ~= 0.297`, `capacity 1.000 -> 0.693`
- manic: `felt_peak ~= 0.907`, `energy_peak ~= 0.274`, `capacity 1.000 -> 0.935`

What failed:

- depressed remained too mobilized and still exceeded healthy on output
- manic stayed close to healthy on output
- targeted policy inhibition alone did not overcome the current fatigue-prior semantics

## Figure

![Experiment 012 figure](assets/012-direct-depressed-brake.png)

## Update

Negative result. The activation-policy brake was not sufficient.

The likely structural issue is that the third prior component (`expected fatigue`) can still act partly like a desired sensory target, so high depressed fatigue priors may be self-fulfilled by behavior. The next clean step should weaken direct fatigue-prior matching in the observation model, while keeping fatigue as an inhibitory policy signal.

## Next

1. Reduce direct matching weight for fatigue priors in observation prediction.
2. Keep fatigue as a policy inhibitor, but not a strongly desired sensory endpoint.
3. Re-check depressed and manic separation under the same shared-body setup.
