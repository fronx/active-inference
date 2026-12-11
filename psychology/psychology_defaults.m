function [PG, PM, xG0, xM0, action, observation] = psychology_defaults(beliefPrior)
% Shared setup for the psychology model.
%
% PG  - generative process parameters (body reality)
% PM  - generative model parameters (self-model of the body)
% xG0 - initial hidden states of the process
% xM0 - initial hidden states expected by the model

if nargin < 1 || isempty(beliefPrior)
    beliefPrior = [1.0; 0.5; 0.3];
end

bias = psychology_regime_bias(beliefPrior);
maniaBias = max(bias, 0);
depressionBias = max(-bias, 0);

% generative process: physical body and environment
PG = struct();

PG.softplusScale      = 2.6;
PG.activationMax      = 1.55;

PG.opportunityBase    = 0.04;
PG.opportunityAmp     = 0.96;
PG.opportunityWidth   = 0.045;
PG.opportunityCenters = [0.10 0.30 0.50 0.70 0.90];
PG.opportunityBeliefBase = 0.18;

PG.reserveRecover        = 0.48;
PG.reserveSpend          = 0.95;
PG.fatigueBuild          = 0.88;
PG.fatigueDecay          = 0.14;
PG.activationTau         = 0.40;
PG.activationBaseline    = -1.45;
PG.activationOpportunity = 2.10;
PG.activationFatigueDrag = 1.80;
PG.activationReserveDrag = 1.35;
PG.actionActivationGain  = 2.05;

PG.capacityBaseline      = 1.05;
PG.capacityHomeostasis   = 0.05;
PG.capacityBuild         = 0.02;
PG.capacityAtrophy       = 0.12;
PG.capacityDamage        = 0.18;
PG.moderateUseCenter     = 0.30;
PG.moderateUseWidth      = 0.10;
PG.underuseThreshold     = 0.10;
PG.underuseScale         = 0.04;
PG.overuseThreshold      = 0.40;
PG.overuseScale          = 0.06;

PG.rewardFatiguePenalty  = 0.09;
PG.observedFatigueLoad   = 0.24;
PG.feltEnergyOpportunityBoost = 0.12;
PG.feltEnergyFatiguePenalty   = 0.14;

% generative process starts from a shared body; downstream differences
% should emerge from different mobilization policies rather than body hacks.
capacity0   = 1.00;
reserves0   = 0.82;
fatigue0    = 0.12;
activation0 = 0.10;

% generative model: beliefs about the body
PM = PG;
PM.activationBaseline    = PG.activationBaseline ...
    + 0.25 * maniaBias ...
    - 1.20 * depressionBias;
PM.activationOpportunity = PG.activationOpportunity ...
    * exp(0.35 * maniaBias - 1.10 * depressionBias);
PM.activationFatigueDrag = PG.activationFatigueDrag ...
    * exp(-0.25 * maniaBias + 1.20 * depressionBias);
PM.activationReserveDrag = PG.activationReserveDrag ...
    * exp(-0.12 * maniaBias + 0.55 * depressionBias);

PM.modelDriveEnergy      = 0.55 * exp(0.15 * maniaBias - 0.45 * depressionBias);
PM.modelDriveReward      = 1.30 * exp(0.45 * maniaBias - 1.20 * depressionBias);
PM.modelDriveFatigue     = 1.90 * exp(-0.45 * maniaBias + 1.30 * depressionBias);
PM.modelDriveImbalance   = 1.40;
PM.beliefWeightEnergy    = 0.38;
PM.beliefWeightReward    = 0.54;
PM.beliefWeightFatigue   = 0.04;

% model initial conditions: self-estimate of the body differs by regime.
capacityM   = capacity0 * exp(0.10 * bias);
reservesM   = reserves0 * exp(0.08 * bias);
fatigueM    = fatigue0  * exp(-0.18 * bias);
activationM = activation0 + 0.10 * maniaBias - 0.30 * depressionBias;

xG0 = [inv_softplus(reserves0, PG.softplusScale);
       inv_softplus(fatigue0, PG.softplusScale);
       inv_sigmoid(activation0 / PG.activationMax);
       inv_softplus(capacity0, PG.softplusScale)];

xM0 = [inv_softplus(reservesM, PM.softplusScale);
       inv_softplus(fatigueM, PM.softplusScale);
       inv_sigmoid(clamp01(activationM / PM.activationMax));
       inv_softplus(capacityM, PM.softplusScale)];

action.energy = 0;

observation.energy      = 0;
observation.feltEnergy  = 0;
observation.reward      = 0;
observation.fatigue     = 0;
observation.opportunity = 0;

end

function z = inv_sigmoid(y)
y = clamp01(y);
z = log(y ./ (1 - y));
end

function z = inv_softplus(y, scale)
y = max(y, exp(-8));
z = log(exp(scale * y) - 1) / scale;
end

function y = clamp01(x)
y = min(max(x, 1e-4), 1 - 1e-4);
end
