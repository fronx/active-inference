function generate_spm_fixtures()
% Generate deterministic golden fixtures from Octave + SPM12 for Python parity tests.
% Run from repository root:
%   octave --no-gui --eval "addpath('python/scripts'); generate_spm_fixtures()"

clear global;

repo_root = pwd;
addpath(fullfile(repo_root, 'spm12'));
addpath(fullfile(repo_root, 'spm12', 'toolbox', 'DEM'));
addpath(fullfile(repo_root, 'psychology'));

out_dir = fullfile(repo_root, 'python', 'fixtures');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

fprintf('=== Generating math_continuous.mat ===\n');
mc = struct();
% spm_DEM_R
[mc.R_gauss_4_1, mc.V_gauss_4_1] = spm_DEM_R(4, 1.0, 'Gaussian');
[mc.R_gauss_3_05, mc.V_gauss_3_05] = spm_DEM_R(3, 0.5, 'Gaussian');
[mc.R_1f_4_1, mc.V_1f_4_1] = spm_DEM_R(4, 1.0, '1/f');
% spm_DEM_T
mc.T_4_neg05 = full(spm_DEM_T(4, -0.5));
mc.T_3_025   = full(spm_DEM_T(3, 0.25));
% spm_DEM_embed
t_grid = linspace(0, 2*pi, 16);
Y_embed = [sin(t_grid); cos(2*t_grid); 0.1 * (1:16)];
mc.Y_embed = Y_embed;
mc.embed_t1  = cell2mat(cellfun(@full, spm_DEM_embed(Y_embed, 4, 1, 1.0), 'UniformOutput', false)');
mc.embed_t8  = cell2mat(cellfun(@full, spm_DEM_embed(Y_embed, 4, 8, 1.0), 'UniformOutput', false)');
mc.embed_t16 = cell2mat(cellfun(@full, spm_DEM_embed(Y_embed, 4, 16, 1.0), 'UniformOutput', false)');
mc.embed_dt05_t5 = cell2mat(cellfun(@full, spm_DEM_embed(Y_embed, 3, 5, 0.5), 'UniformOutput', false)');
% spm_dx
J_dx = [-1.5, 0.4, -0.1; -0.2, -2.0, 0.3; 0.1, -0.5, -0.8];
f_dx = [0.7; -0.4; 1.2];
mc.J_dx = J_dx;
mc.f_dx = f_dx;
mc.dx_t1   = full(spm_dx(J_dx, f_dx, 1.0));
mc.dx_t025 = full(spm_dx(J_dx, f_dx, 0.25));
mc.dx_tinf = full(spm_dx(J_dx, f_dx, Inf));
mc.dx_reg2 = full(spm_dx(J_dx, f_dx, {2.0}));
% spm_inv & spm_logdet
A_spd = [4.0, 1.0, 0.2; 1.0, 3.0, -0.5; 0.2, -0.5, 2.0];
A_rankdef = [1.0, 2.0, 0.0; 2.0, 4.0, 0.0; 0.0, 0.0, 0.0];
A_asym = [2.0, 1.5, -0.3; -0.4, 3.0, 0.7; 0.2, -0.1, 1.5];
mc.A_spd = A_spd;
mc.A_rankdef = A_rankdef;
mc.A_asym = A_asym;
mc.inv_spd = full(spm_inv(A_spd));
mc.inv_rankdef = full(spm_inv(A_rankdef));
mc.logdet_spd = full(spm_logdet(A_spd));
mc.logdet_rankdef = full(spm_logdet(A_rankdef));
mc.logdet_asym = full(spm_logdet(A_asym));
% spm_svd
[U_svd, S_svd, V_svd] = spm_svd(A_spd);
mc.svd_U = full(U_svd);
mc.svd_S = full(S_svd);
mc.svd_V = full(V_svd);
save('-v7', fullfile(out_dir, 'math_continuous.mat'), '-struct', 'mc');

fprintf('=== Generating math_discrete.mat ===\n');
md = struct();
X_sm = [1.0, -2.0, 0.5; 2.0, 0.0, 0.5; -1.0, 3.0, 0.5];
md.X_sm = X_sm;
md.softmax_default = spm_softmax(X_sm);
md.softmax_k2 = spm_softmax(X_sm, 2.5);
% spm_dot and spm_cross
A1 = zeros(5, 4, 2);
A1(:, :, 1) = [1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1; 0 0 0 0];
A1(:, :, 2) = [1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 0; 0 0 0 1];
A2 = zeros(3, 4, 2);
a_val = 0.98; b_val = 0.02;
A2(:, :, 1) = [1 0 0 1; 0 a_val b_val 0; 0 b_val a_val 0];
A2(:, :, 2) = [1 0 0 1; 0 b_val a_val 0; 0 a_val b_val 0];
x1 = [0.1; 0.2; 0.3; 0.4];
x2 = [0.6; 0.4];
o1 = [0; 0; 0; 1; 0];
md.A1 = A1; md.A2 = A2; md.x1 = x1; md.x2 = x2; md.o1 = o1;
md.dot_A1_x = spm_dot(A1, {x1, x2});
md.dot_A1_o = spm_dot(A1, o1);
md.dot_L_omit1 = spm_dot(spm_dot(A1, o1), {x1, x2}, 1);
md.dot_L_omit2 = spm_dot(spm_dot(A1, o1), {x1, x2}, 2);
md.cross_x1_x2 = spm_cross(x1, x2);
md.cross_o1_x = spm_cross(o1, x1, x2);
md.G_info_gain = spm_MDP_G({A1, A2}, {x1, x2});
% spm_KL_dir
p_dir = [1.0, 2.0; 2.0, 1.0; 3.0, 4.0];
q_dir = [2.5, 2.0; 3.0, 1.5; 4.5, 6.0];
md.p_dir = p_dir;
md.q_dir = q_dir;
md.kl_dir = spm_KL_dir(q_dir, p_dir);
save('-v7', fullfile(out_dir, 'math_discrete.mat'), '-struct', 'md');

fprintf('=== Generating synthetic_adem.mat ===\n');
% Small 2-level continuous dynamical active inference test case (fast, clean)
clear global t;
N_syn = 16;
M_s(1).E.d = 2;
M_s(1).E.n = 3;
M_s(1).E.s = 1;
M_s(1).f = @(x, v, P) -0.5 * x + 0.8 * v;
M_s(1).g = @(x, v, P) [x(1); 0.5 * x(1) + 0.5 * v(1)];
M_s(1).x = [0.1];
M_s(1).v = [0.1; 0.05];
M_s(1).V = exp(4);
M_s(1).W = exp(2);
M_s(1).pE = 0;
M_s(1).pC = 0;
M_s(2).v = [0.0];
M_s(2).V = exp(0);

G_s(1).f = @(x, v, a, P) -0.5 * x + 0.6 * a;
G_s(1).g = @(x, v, a, P) [x(1); 0.5 * x(1) + 0.3 * a(1)];
G_s(1).x = [0.1];
G_s(1).v = [0.1; 0.05];
G_s(1).V = exp(16);
G_s(1).W = exp(16);
G_s(1).U = exp(2);
G_s(1).pE = 0;
G_s(2).a = [0.0];
G_s(2).v = [0.0];
G_s(2).V = exp(16);

DEM_s.M = M_s;
DEM_s.G = G_s;
DEM_s.C = zeros(1, N_syn);
DEM_s.U = 1.0 * ones(1, N_syn);
DEM_s.db = 0;
DEM_s = spm_ADEM(DEM_s);

syn = struct();
syn.N = N_syn;
syn.qU_v1 = full(DEM_s.qU.v{1});
syn.qU_v2 = full(DEM_s.qU.v{2});
syn.qU_x1 = full(DEM_s.qU.x{1});
syn.qU_a2 = full(DEM_s.qU.a{2});
syn.pU_v1 = full(DEM_s.pU.v{1});
syn.pU_x1 = full(DEM_s.pU.x{1});
syn.J = full(DEM_s.J);
syn.F = full(DEM_s.F);
save('-v7', fullfile(out_dir, 'synthetic_adem.mat'), '-struct', 'syn');

fprintf('=== Generating psychology_regimes.mat ===\n');
regimes = {'healthy', 'depressed', 'manic'};
psych = struct();
for r = 1:numel(regimes)
    clear global t;
    reg = regimes{r};
    [N_p, beliefPrior, M2V, M1V] = psychology_params(reg);
    t0 = tic;
    DEM_p = dem_psychology_core(N_p, beliefPrior, M2V, M1V);
    elapsed = toc(t0);
    fprintf('  psychology (%s): %.2fs\n', reg, elapsed);
    traces = psychology_extract(DEM_p, N_p);
    s = struct();
    s.N = N_p;
    s.beliefPrior = beliefPrior;
    s.M2V = M2V;
    s.M1V = M1V;
    s.elapsed_sec = elapsed;
    s.qU_v1 = full(DEM_p.qU.v{1});
    s.qU_v2 = full(DEM_p.qU.v{2});
    s.qU_x1 = full(DEM_p.qU.x{1});
    s.qU_a2 = full(DEM_p.qU.a{2});
    s.pU_v1 = full(DEM_p.pU.v{1});
    s.pU_x1 = full(DEM_p.pU.x{1});
    s.J = full(DEM_p.J);
    s.F = full(DEM_p.F);
    s.traces = traces;
    psych.(reg) = s;
end
save('-v7', fullfile(out_dir, 'psychology_regimes.mat'), '-struct', 'psych');

fprintf('=== Generating morphogenesis.mat ===\n');
clear global t;
rng('default');
N_m = 32;
Target = [0 0 2 0 0 0 0 0 0 0 0;
          0 0 0 0 1 0 0 0 0 0 0;
          2 0 0 0 0 0 4 0 4 0 3;
          0 0 0 0 1 0 0 0 0 0 0;
          0 0 2 0 0 0 0 0 0 0 0;
          0 0 0 0 0 0 0 0 0 0 0];
p_mask = zeros(size(Target, 1), size(Target, 2), 4);
p_mask(:, :, 1) = Target > 0;
p_mask(:, :, 2) = (Target == 2) | (Target == 1);
p_mask(:, :, 3) = (Target == 3) | (Target == 1);
p_mask(:, :, 4) = (Target == 4);
[yy, xx] = find(p_mask(:, :, 1));
P_m = struct();
P_m.position = spm_detrend([xx(:), yy(:)])' / 2;
n_cells = size(P_m.position, 2);
m_sig = size(p_mask, 3);
idx_cells = find(p_mask(:, :, 1));
P_m.signal = zeros(m_sig, n_cells);
for i = 1:m_sig
    sig_slice = p_mask(:, :, i);
    P_m.signal(i, :) = sig_slice(idx_cells);
end
P_m.signal = double(P_m.signal);
P_m.sense = morpho_sense_local(P_m.position, P_m.signal);

identityLogits = randn(n_cells, n_cells) / 8;
g0 = morpho_expect_local([], identityLogits, P_m);
action0 = struct('position', g0.position, 'signal', g0.signal);
R_m = spm_cat({kron(eye(n_cells), ones(2, 2)), [];
               [], kron(eye(n_cells), ones(4, 4));
               kron(eye(n_cells), ones(4, 2)), kron(eye(n_cells), ones(4, 4))});

G_m(1).g = @(pos, v, act, P) morpho_observe_local(pos, v, act, P);
G_m(1).v = morpho_observe_local([], [], action0, action0);
G_m(1).V = exp(16);
G_m(1).U = exp(2);
G_m(1).R = R_m;
G_m(1).pE = action0;
G_m(2).a = spm_vec(action0);
G_m(2).v = 0;
G_m(2).V = exp(16);

M_m(1).E.d = 1;
M_m(1).E.n = 2;
M_m(1).E.s = 1;
M_m(1).g = @(pos, v, P) morpho_expect_local([], v, P);
M_m(1).v = g0;
M_m(1).V = exp(3);
M_m(1).pE = P_m;
M_m(2).v = identityLogits;
M_m(2).V = exp(-2);

DEM_m.M = M_m;
DEM_m.G = G_m;
DEM_m.C = zeros(1, N_m);
DEM_m.U = zeros(n_cells * n_cells, N_m);
DEM_m.db = 0;

t0 = tic;
DEM_m = spm_ADEM(DEM_m);
elapsed_m = toc(t0);
fprintf('  morphogenesis (n=%d, N=%d): %.2fs\n', n_cells, N_m, elapsed_m);

morph = struct();
morph.N = N_m;
morph.n_cells = n_cells;
morph.P_position = P_m.position;
morph.P_signal = P_m.signal;
morph.P_sense = P_m.sense;
morph.identityLogits0 = identityLogits;
morph.R = full(R_m);
morph.qU_v1 = full(DEM_m.qU.v{1});
morph.qU_v2 = full(DEM_m.qU.v{2});
morph.qU_a2 = full(DEM_m.qU.a{2});
morph.pU_v1 = full(DEM_m.pU.v{1});
morph.J = full(DEM_m.J);
morph.F = full(DEM_m.F);
morph.elapsed_sec = elapsed_m;
save('-v7', fullfile(out_dir, 'morphogenesis.mat'), '-struct', 'morph');

fprintf('=== Generating tmaze_mdp.mat ===\n');
rng('default');
a_t = 0.98; b_t = 1 - a_t;
A_t{1}(:, :, 1) = [1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1; 0 0 0 0];
A_t{1}(:, :, 2) = [1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 0; 0 0 0 1];
A_t{2}(:, :, 1) = [1 0 0 1; 0 a_t b_t 0; 0 b_t a_t 0];
A_t{2}(:, :, 2) = [1 0 0 1; 0 b_t a_t 0; 0 a_t b_t 0];
B_t{1}(:, :, 1) = [1 0 0 1; 0 1 0 0; 0 0 1 0; 0 0 0 0];
B_t{1}(:, :, 2) = [0 0 0 0; 1 1 0 1; 0 0 1 0; 0 0 0 0];
B_t{1}(:, :, 3) = [0 0 0 0; 0 1 0 0; 1 0 1 1; 0 0 0 0];
B_t{1}(:, :, 4) = [0 0 0 0; 0 1 0 0; 0 0 1 0; 1 0 0 1];
B_t{2} = eye(2);
C_t{1} = [-1 -1 -1; 0 0 0; 0 0 0; 0 0 0; 0 0 0];
c_val = 6;
C_t{2} = [0 0 0; c_val c_val c_val; -c_val -c_val -c_val];
d_t{1} = [128; 1; 1; 1];
d_t{2} = [2; 2];
V_t = zeros(2, 10, 2);
V_t(:, :, 1) = [1 1 1 1 2 3 4 4 4 4;
                1 2 3 4 2 3 1 2 3 4];
V_t(:, :, 2) = 1;

mdp0 = struct();
mdp0.V = V_t;
mdp0.A = A_t;
mdp0.B = B_t;
mdp0.C = C_t;
mdp0.d = d_t;
mdp0.s = [1; 1];
mdp0.tau = 12;

[MDP_seq(1:32)] = deal(mdp0);
[MDP_seq([1, 3]).s] = deal([1; 2]);
t0 = tic;
MDP_out = spm_MDP_VB_X(MDP_seq);
elapsed_mdp = toc(t0);
fprintf('  tmaze (32 trials): %.2fs\n', elapsed_mdp);

n_trials = numel(MDP_out);
tm = struct();
tm.n_trials = n_trials;
tm.A1 = A_t{1}; tm.A2 = A_t{2};
tm.B1 = B_t{1}; tm.B2 = B_t{2};
tm.C1 = C_t{1}; tm.C2 = C_t{2};
tm.d1_init = d_t{1}; tm.d2_init = d_t{2};
tm.V = V_t;
tm.tau = 12;
tm.s = zeros(2, 3, n_trials);
tm.o = zeros(2, 3, n_trials);
tm.u = zeros(2, 2, n_trials);
tm.X1 = zeros(4, 3, n_trials);
tm.X2 = zeros(2, 3, n_trials);
tm.R = zeros(10, 3, n_trials);
tm.P = zeros(4, 1, 2, n_trials);
tm.F = zeros(10, 3, n_trials);
tm.G = zeros(10, 3, n_trials);
tm.H = zeros(1, 3, n_trials);
tm.w = zeros(1, 3, n_trials);
tm.wn = zeros(48, n_trials);
tm.dn = zeros(48, n_trials);
tm.d1 = zeros(4, n_trials);
tm.d2 = zeros(2, n_trials);
tm.Fd = zeros(2, n_trials);
for k = 1:n_trials
    tm.s(:, :, k) = full(MDP_out(k).s);
    tm.o(:, :, k) = full(MDP_out(k).o);
    tm.u(:, :, k) = full(MDP_out(k).u);
    tm.X1(:, :, k) = full(MDP_out(k).X{1});
    tm.X2(:, :, k) = full(MDP_out(k).X{2});
    tm.R(:, :, k) = full(MDP_out(k).R);
    tm.P(:, :, :, k) = full(MDP_out(k).P);
    tm.F(:, :, k) = full(MDP_out(k).F);
    tm.G(:, :, k) = full(MDP_out(k).G);
    tm.H(:, :, k) = full(MDP_out(k).H);
    tm.w(:, :, k) = full(MDP_out(k).w);
    tm.wn(:, k) = full(MDP_out(k).wn);
    tm.dn(:, k) = full(MDP_out(k).dn);
    tm.d1(:, k) = full(MDP_out(k).d{1});
    tm.d2(:, k) = full(MDP_out(k).d{2});
    tm.Fd(:, k) = full(MDP_out(k).Fd(:));
end
save('-v7', fullfile(out_dir, 'tmaze_mdp.mat'), '-struct', 'tm');
fprintf('=== All fixtures generated successfully ===\n');
end

% Local copies of morphogenesis helper functions (matching DEM_morphogenesis.m without graphics/trace)
function sense = morpho_sense_local(position, signal, y)
    if nargin < 3; y = position; end
    n = size(y, 2);
    m = size(signal, 1);
    sense = zeros(m, n);
    for i = 1:n
        for j = 1:size(position, 2)
            d = y(:, i) - position(:, j);
            dist = sqrt(d' * d);
            sense(:, i) = sense(:, i) + exp(-dist) .* signal(:, j);
        end
    end
end

function observed = morpho_observe_local(~, ~, action, P)
    global t
    if isempty(t)
        signalStrength = 0;
    else
        signalStrength = 1 - exp(-t * 2);
    end
    action = spm_unvec(action, P);
    observed = struct();
    observed.position = action.position;
    observed.signal = action.signal;
    observed.sense = signalStrength * morpho_sense_local(action.position, action.signal);
end

function expected = morpho_expect_local(~, identityLogits, P)
    global t
    if isempty(t)
        signalStrength = 0;
    else
        signalStrength = 1 - exp(-t * 2);
    end
    identityBelief = spm_softmax(identityLogits);
    expected = struct();
    expected.position = P.position * identityBelief;
    expected.signal = P.signal * identityBelief;
    expected.sense = signalStrength * P.sense * identityBelief;
end
