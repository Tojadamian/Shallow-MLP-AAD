%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% run_lab02.m
% First MATLAB simulations and tests for Lab 02 (MLP on Sentinel-2 data).
% Automatically uses TrainMLP.m if Deep Learning Toolbox (patternnet) is
% installed; otherwise falls back to base-MATLAB TrainMLP_pure.m.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear; clc; close all;

script_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);
data_dir = fullfile(project_root, 'data');
out_dir = fullfile(project_root, 'outputs');
fig_dir = fullfile(out_dir, 'figures');
if ~exist(data_dir, 'dir'), mkdir(data_dir); end
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

seed = 42;
has_dlt = ~isempty(which('patternnet'));
if has_dlt
    backend = 'TrainMLP (Deep Learning Toolbox)';
else
    backend = 'TrainMLP_pure (base MATLAB, no toolbox)';
end
fprintf('=== Lab 02 MATLAB Prototype ===\n');
fprintf('MATLAB version: %s\nBackend: %s\n\n', version, backend);

%% Test 0: Verify theoretical solutions (Slide 3, Problems 1 & 2)
fprintf('--- Test 0: Theoretical checks ---\n');
inputs = [0 1 0 1; 0 0 1 1];
step_fn = @(v) double(v >= 0);
y_or  = step_fn(-0.5 + [1, 1] * inputs);
y_and = step_fn(-1.5 + [1, 1] * inputs);
y_xor = step_fn(-0.5 + [1, -1] * [y_or; y_and]);
assert(isequal(y_or, [0 1 1 1]) && isequal(y_and, [0 0 0 1]) && isequal(y_xor, [0 1 1 0]));

v0 = 0.4; g = 2.5; eps_fd = 1e-6;
sig  = @(v) 1 ./ (1 + exp(-g * v));
tnh  = @(v) tanh(g * v / 2);
relu = @(v) (g / 2) * (v + abs(v));
err_max = max([ ...
    abs((sig(v0+eps_fd)  - sig(v0-eps_fd))  / (2*eps_fd) - g * sig(v0) * (1 - sig(v0))), ...
    abs((tnh(v0+eps_fd)  - tnh(v0-eps_fd))  / (2*eps_fd) - (g/2) * (1 - tnh(v0)^2)), ...
    abs((relu(v0+eps_fd) - relu(v0-eps_fd)) / (2*eps_fd) - g)]);
assert(err_max < 1e-7, 'Derivative check failed.');
fprintf('Gates OK: OR=[0 1 1 1], AND=[0 0 0 1], XOR=[0 1 1 0]\n');
fprintf('Derivatives max error: %.2e\n\n', err_max);

%% Build shared synthetic Sentinel-2 dataset (10 bands, 200x200)
data = build_dataset('synthetic', data_dir, seed);
X = data.X; y = data.y;
n_pos = sum(y == 1); n_neg = sum(y == 0);
fprintf('Dataset: %d samples (%dx%d), 10 bands, positive = %d (%.2f%%), negative = %d\n\n', ...
    size(X, 2), data.H, data.W, n_pos, 100 * n_pos / length(y), n_neg);

%% Experiment A: Imbalanced dataset (70 / 15 / 15, double training HidSize = 0)
fprintf('--- Experiment A: Imbalanced (70/15/15) ---\n');
if has_dlt
    rng(seed, 'twister');
    [netA, rstA, thA] = TrainMLP(X, y, 70, 15, 15, 0);
    probA_all = netA(X); hidA = netA.layers{1}.dimensions;
else
    [netA, rstA, thA] = TrainMLP_pure(X, y, 70, 15, 15, 0, seed, false);
    probA_all = netA.predict(X); hidA = rstA.hid_size;
end
mA_tr  = evaluate_metrics(y(rstA.trainInd), probA_all(rstA.trainInd), thA);
mA_va  = evaluate_metrics(y(rstA.valInd),   probA_all(rstA.valInd),   thA);
mA_te  = evaluate_metrics(y(rstA.testInd),  probA_all(rstA.testInd),  thA);
mA_all = evaluate_metrics(y, probA_all, thA);

fprintf('HidSize = %d | F1-opt threshold = %.2f\n', hidA, thA);
print_metrics('A Train', mA_tr); print_metrics('A Val  ', mA_va);
print_metrics('A Test ', mA_te); print_metrics('A All  ', mA_all);
fprintf('\n');

%% Experiment B: Undersampling 50/50
fprintf('--- Experiment B: Undersampling 50/50 ---\n');
rng(seed, 'twister');
pos_idx = find(y == 1); neg_idx = find(y == 0);
neg_keep = neg_idx(randperm(length(neg_idx), length(pos_idx)));
bal_idx = [pos_idx, neg_keep]; bal_idx = bal_idx(randperm(length(bal_idx)));
Xb = X(:, bal_idx); yb = y(bal_idx);

if has_dlt
    rng(seed, 'twister');
    [netB, rstB, thB] = TrainMLP(Xb, yb, 70, 15, 15, 0);
    probB_bal = netB(Xb); probB_full = netB(X); hidB = netB.layers{1}.dimensions;
else
    [netB, rstB, thB] = TrainMLP_pure(Xb, yb, 70, 15, 15, 0, seed, false);
    probB_bal = netB.predict(Xb); probB_full = netB.predict(X); hidB = rstB.hid_size;
end
mB_tr   = evaluate_metrics(yb(rstB.trainInd), probB_bal(rstB.trainInd), thB);
mB_va   = evaluate_metrics(yb(rstB.valInd),   probB_bal(rstB.valInd),   thB);
mB_te   = evaluate_metrics(yb(rstB.testInd),  probB_bal(rstB.testInd),  thB);
mB_bal  = evaluate_metrics(yb, probB_bal, thB);
mB_full = evaluate_metrics(y, probB_full, thB);

fprintf('Balanced N = %d | HidSize = %d | F1-opt threshold = %.2f\n', length(yb), hidB, thB);
print_metrics('B Train (50/50) ', mB_tr); print_metrics('B Val   (50/50) ', mB_va);
print_metrics('B Test  (50/50) ', mB_te); print_metrics('B All   (50/50) ', mB_bal);
print_metrics('B Full scene    ', mB_full);
fprintf('\n');

%% Save visual summary and JSON
fig_path = fullfile(fig_dir, 'matlab_lab02_results.png');
save_lab02_figure(data, probA_all, thA, mA_te, mA_all, probB_full, thB, mB_te, mB_full, fig_path);
fprintf('Saved figure: %s\n', fig_path);

summary = struct('matlab_version', version, 'backend', backend, 'seed', seed, ...
    'dataset', struct('H', data.H, 'W', data.W, 'n_samples', size(X, 2), ...
        'n_pos', n_pos, 'n_neg', n_neg, 'pos_rate', n_pos / length(y)), ...
    'exp_A', struct('hid_size', hidA, 'threshold', thA, ...
        'train', strip_roc(mA_tr), 'val', strip_roc(mA_va), 'test', strip_roc(mA_te), 'all', strip_roc(mA_all)), ...
    'exp_B', struct('hid_size', hidB, 'threshold', thB, 'n_balanced', length(yb), ...
        'train', strip_roc(mB_tr), 'val', strip_roc(mB_va), 'test', strip_roc(mB_te), ...
        'all_balanced', strip_roc(mB_bal), 'full_scene', strip_roc(mB_full)));

json_path = fullfile(out_dir, 'matlab_summary.json');
fid = fopen(json_path, 'w');
fprintf(fid, '%s\n', jsonencode(summary));
fclose(fid);
fprintf('Saved summary: %s\n=== MATLAB prototype finished ===\n', json_path);

function print_metrics(label, m)
fprintf('%s: P=%.2f%%, R=%.2f%%, F1=%.2f%%, Acc=%.2f%%, AUC=%.4f | TN=%d FN=%d FP=%d TP=%d\n', ...
    label, 100*m.precision, 100*m.recall, 100*m.f1, 100*m.accuracy, m.roc_auc, m.TN, m.FN, m.FP, m.TP);
end

function out = strip_roc(m)
out = struct('TN', m.TN, 'FN', m.FN, 'FP', m.FP, 'TP', m.TP, 'accuracy', m.accuracy, ...
    'precision', m.precision, 'recall', m.recall, 'f1', m.f1, 'roc_auc', m.roc_auc, ...
    'threshold', m.threshold, 'fpr_at_th', m.fpr_at_th);
end
