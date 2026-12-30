%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% run_lab02.m
% First MATLAB simulations and tests for Lab 02 (MLP on Sentinel-2 data).
% Automatically uses TrainMLP.m if Deep Learning Toolbox (patternnet) is
% installed; otherwise falls back to base-MATLAB TrainMLP_pure.m.
%
% Outputs:
%   - data/synthetic_s2.csv and data/synthetic_s2.mat (shared with Python)
%   - outputs/matlab_summary.json
%   - outputs/figures/matlab_lab02_results.png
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
fprintf('MATLAB version: %s\n', version);
fprintf('Backend: %s\n\n', backend);

%% Test 0: Verify theoretical solutions (Slide 3, Problems 1 & 2)
fprintf('--- Test 0: Theoretical checks ---\n');
inputs = [0 1 0 1; 0 0 1 1];
step_fn = @(v) double(v >= 0);

y_or  = step_fn(-0.5 + [1, 1] * inputs);
y_and = step_fn(-1.5 + [1, 1] * inputs);
h1 = y_or;
h2 = y_and;
y_xor = step_fn(-0.5 + [1, -1] * [h1; h2]);

assert(isequal(y_or,  [0 1 1 1]), 'OR gate check failed.');
assert(isequal(y_and, [0 0 0 1]), 'AND gate check failed.');
assert(isequal(y_xor, [0 1 1 0]), 'XOR gate check failed.');

% Finite-difference check of Problem 1 derivatives at v = 0.4, g = 2.5
v0 = 0.4; g = 2.5; eps_fd = 1e-6;
sig  = @(v) 1 ./ (1 + exp(-g * v));
tnh  = @(v) tanh(g * v / 2);
relu = @(v) (g / 2) * (v + abs(v));

err_sig  = abs((sig(v0+eps_fd)  - sig(v0-eps_fd))  / (2*eps_fd) - g * sig(v0) * (1 - sig(v0)));
err_tnh  = abs((tnh(v0+eps_fd)  - tnh(v0-eps_fd))  / (2*eps_fd) - (g/2) * (1 - tnh(v0)^2));
err_relu = abs((relu(v0+eps_fd) - relu(v0-eps_fd)) / (2*eps_fd) - g);
assert(max([err_sig, err_tnh, err_relu]) < 1e-7, 'Derivative check failed.');
fprintf('Gates OK: OR=[0 1 1 1], AND=[0 0 0 1], XOR=[0 1 1 0]\n');
fprintf('Derivatives max error: %.2e\n\n', max([err_sig, err_tnh, err_relu]));

%% Build shared synthetic Sentinel-2 dataset (10 bands, 200x200)
data = build_dataset('synthetic', data_dir, seed);
X = data.X;
y = data.y;
n_pos = sum(y == 1);
n_neg = sum(y == 0);
fprintf('Dataset: %d samples (%dx%d), 10 bands, positive = %d (%.2f%%), negative = %d\n\n', ...
    size(X, 2), data.H, data.W, n_pos, 100 * n_pos / length(y), n_neg);

%% Experiment A: Imbalanced dataset (70 / 15 / 15, double training HidSize = 0)
fprintf('--- Experiment A: Imbalanced (70/15/15) ---\n');
if has_dlt
    rng(seed, 'twister');
    [netA, rstA, thA] = TrainMLP(X, y, 70, 15, 15, 0);
    probA_all = netA(X);
    hidA = netA.layers{1}.dimensions;
else
    [netA, rstA, thA] = TrainMLP_pure(X, y, 70, 15, 15, 0, seed, false);
    probA_all = netA.predict(X);
    hidA = rstA.hid_size;
end

mA_tr  = evaluate_metrics(y(rstA.trainInd), probA_all(rstA.trainInd), thA);
mA_va  = evaluate_metrics(y(rstA.valInd),   probA_all(rstA.valInd),   thA);
mA_te  = evaluate_metrics(y(rstA.testInd),  probA_all(rstA.testInd),  thA);
mA_all = evaluate_metrics(y, probA_all, thA);

fprintf('HidSize = %d | F1-opt threshold = %.2f\n', hidA, thA);
print_metrics('A Train', mA_tr);
print_metrics('A Val  ', mA_va);
print_metrics('A Test ', mA_te);
print_metrics('A All  ', mA_all);
fprintf('\n');

%% Experiment B: Undersampling 50/50 (remove random background samples)
fprintf('--- Experiment B: Undersampling 50/50 ---\n');
rng(seed, 'twister');
pos_idx = find(y == 1);
neg_idx = find(y == 0);
neg_keep = neg_idx(randperm(length(neg_idx), length(pos_idx)));
bal_idx = [pos_idx, neg_keep];
bal_idx = bal_idx(randperm(length(bal_idx)));

Xb = X(:, bal_idx);
yb = y(bal_idx);

if has_dlt
    rng(seed, 'twister');
    [netB, rstB, thB] = TrainMLP(Xb, yb, 70, 15, 15, 0);
    probB_bal = netB(Xb);
    probB_full = netB(X);
    hidB = netB.layers{1}.dimensions;
else
    [netB, rstB, thB] = TrainMLP_pure(Xb, yb, 70, 15, 15, 0, seed, false);
    probB_bal = netB.predict(Xb);
    probB_full = netB.predict(X);
    hidB = rstB.hid_size;
end

mB_tr   = evaluate_metrics(yb(rstB.trainInd), probB_bal(rstB.trainInd), thB);
mB_va   = evaluate_metrics(yb(rstB.valInd),   probB_bal(rstB.valInd),   thB);
mB_te   = evaluate_metrics(yb(rstB.testInd),  probB_bal(rstB.testInd),  thB);
mB_bal  = evaluate_metrics(yb, probB_bal, thB);
mB_full = evaluate_metrics(y, probB_full, thB);

fprintf('Balanced N = %d | HidSize = %d | F1-opt threshold = %.2f\n', length(yb), hidB, thB);
print_metrics('B Train (50/50) ', mB_tr);
print_metrics('B Val   (50/50) ', mB_va);
print_metrics('B Test  (50/50) ', mB_te);
print_metrics('B All   (50/50) ', mB_bal);
print_metrics('B Full scene    ', mB_full);
fprintf('\n');

%% Save visual summary figure
fig = figure('Visible', 'off', 'Position', [100, 100, 1200, 750]);

% Build RGB false-true composite using B4 (Red), B3 (Green), B2 (Blue)
rgb = cat(3, data.img(:, :, 3), data.img(:, :, 2), data.img(:, :, 1));
rgb = min(max(rgb / 0.45, 0), 1);

mapA = reshape(probA_all, data.H, data.W);
mapB = reshape(probB_full, data.H, data.W);

overlayA = make_cyan_overlay(rgb, mapA > thA);
overlayB = make_cyan_overlay(rgb, mapB > thB);

subplot(2, 3, 1);
image(rgb); axis image off;
title('Synthetic S2 RGB (B4,B3,B2)');

subplot(2, 3, 2);
imagesc(data.mask); colormap(gca, gray); axis image off;
title('Ground-truth Plastic Mask');

subplot(2, 3, 3);
plot(mA_te.fpr, mA_te.tpr, 'b-', 'LineWidth', 1.8); hold on;
plot(mB_te.fpr, mB_te.tpr, 'r--', 'LineWidth', 1.8);
plot([0 1], [0 1], 'k:');
xlabel('False Positive Rate'); ylabel('True Positive Rate');
legend(sprintf('A Test (AUC=%.4f)', mA_te.roc_auc), ...
       sprintf('B Test (AUC=%.4f)', mB_te.roc_auc), 'Location', 'southeast');
title('ROC Curves'); grid on;

subplot(2, 3, 4);
imagesc(mapA, [0 1]); colormap(gca, gray); axis image off;
title(sprintf('Exp A Prob Map (th=%.1f)', thA));

subplot(2, 3, 5);
image(overlayA); axis image off;
title(sprintf('Exp A Overlay (F1=%.2f%%)', 100 * mA_all.f1));

subplot(2, 3, 6);
image(overlayB); axis image off;
title(sprintf('Exp B Full Scene (P=%.1f%%, F1=%.1f%%)', 100 * mB_full.precision, 100 * mB_full.f1));

fig_path = fullfile(fig_dir, 'matlab_lab02_results.png');
saveas(fig, fig_path);
close(fig);
fprintf('Saved figure: %s\n', fig_path);

%% Save JSON summary for direct comparison with Python
summary = struct();
summary.matlab_version = version;
summary.backend = backend;
summary.seed = seed;
summary.dataset = struct('H', data.H, 'W', data.W, 'n_samples', size(X, 2), ...
    'n_pos', n_pos, 'n_neg', n_neg, 'pos_rate', n_pos / length(y));
summary.exp_A = struct( ...
    'hid_size', hidA, 'threshold', thA, ...
    'train', strip_roc(mA_tr), 'val', strip_roc(mA_va), ...
    'test', strip_roc(mA_te), 'all', strip_roc(mA_all));
summary.exp_B = struct( ...
    'hid_size', hidB, 'threshold', thB, 'n_balanced', length(yb), ...
    'train', strip_roc(mB_tr), 'val', strip_roc(mB_va), ...
    'test', strip_roc(mB_te), 'all_balanced', strip_roc(mB_bal), ...
    'full_scene', strip_roc(mB_full));

json_path = fullfile(out_dir, 'matlab_summary.json');
fid = fopen(json_path, 'w');
fprintf(fid, '%s\n', jsonencode(summary));
fclose(fid);
fprintf('Saved summary: %s\n', json_path);
fprintf('=== MATLAB prototype finished ===\n');

function print_metrics(label, m)
fprintf('%s: P=%.2f%%, R=%.2f%%, F1=%.2f%%, Acc=%.2f%%, AUC=%.4f | TN=%d FN=%d FP=%d TP=%d\n', ...
    label, 100*m.precision, 100*m.recall, 100*m.f1, 100*m.accuracy, m.roc_auc, ...
    m.TN, m.FN, m.FP, m.TP);
end

function out = strip_roc(m)
out = struct('TN', m.TN, 'FN', m.FN, 'FP', m.FP, 'TP', m.TP, ...
    'accuracy', m.accuracy, 'precision', m.precision, 'recall', m.recall, ...
    'f1', m.f1, 'roc_auc', m.roc_auc, 'threshold', m.threshold, ...
    'fpr_at_th', m.fpr_at_th);
end

function out = make_cyan_overlay(rgb, det_mask)
out = rgb;
alpha = 0.65;
r = out(:, :, 1); g = out(:, :, 2); b = out(:, :, 3);
r(det_mask) = (1 - alpha) * r(det_mask);
g(det_mask) = (1 - alpha) * g(det_mask) + alpha * 1.0;
b(det_mask) = (1 - alpha) * b(det_mask) + alpha * 1.0;
out = cat(3, r, g, b);
end
