%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% run_almeria.m
% Runs Lab 02 on the real Sentinel-2 L2A Almeria scene (data/almeria/).
% Uses TrainMLP.m if Deep Learning Toolbox is installed; otherwise uses a
% stratified training subsample with base-MATLAB TrainMLP_pure.m for speed,
% and evaluates on held-out test pixels, unseen pixels outside the
% subsample, and all valid scene pixels.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear; clc; close all;

script_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);
almeria_dir = fullfile(project_root, 'data', 'almeria');
out_dir = fullfile(project_root, 'outputs');
fig_dir = fullfile(out_dir, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

tags = {'B02','B03','B04','B05','B06','B07','B08','B8A','B11','B12'};
band_files = cell(1, 10);
for i = 1:10
    d = dir(fullfile(almeria_dir, sprintf('*_%s_(Raw).tiff', tags{i})));
    assert(numel(d) == 1, 'Missing or ambiguous file for band %s', tags{i});
    band_files{i} = fullfile(almeria_dir, d(1).name);
end
mask_file = fullfile(almeria_dir, 'mask.png');
assert(exist(mask_file, 'file') == 2, 'mask.png not found in data/almeria/');

fprintf('=== Lab 02 MATLAB Real Almeria ===\n');
data = build_dataset('real', band_files, mask_file);
H = data.H; W = data.W;
% Exclude nodata border pixels where all three RGB bands (B02, B03, B04) are zero
valid = any(data.X(1:3, :) > 0, 1);
X_all = data.X(:, valid);
y_all = data.y(valid);
fprintf('Loaded %dx%d | Excluded nodata: %d | Valid: %d | Plastic: %d (%.2f%%)\n', ...
    H, W, H * W - length(y_all), length(y_all), sum(y_all == 1), 100 * mean(y_all));

seed = 42;
rng(seed, 'twister');
has_dlt = ~isempty(which('patternnet'));
if has_dlt
    idx_sub = 1:length(y_all);
    X_fit = X_all; y_fit = y_all;
    fprintf('Backend: TrainMLP (Deep Learning Toolbox) on full scene\n');
else
    N_sub = 120000;
    idx_sub = stratified_sample(y_all, N_sub);
    X_fit = X_all(:, idx_sub);
    y_fit = y_all(idx_sub);
    fprintf('Backend: TrainMLP_pure (base MATLAB) trained on %d stratified pixels\n', length(y_fit));
end
% Track pixels outside the training subsample for unseen evaluation
out_mask = true(1, length(y_all));
out_mask(idx_sub) = false;
has_out = any(out_mask);

%% Experiment A: Imbalanced
if has_dlt
    [netA, rstA, thA] = TrainMLP(X_fit, y_fit, 70, 15, 15, 0);
    probA_all = predict_chunked_dlt(netA, X_all, 200000);
    hidA = netA.layers{1}.dimensions;
else
    [netA, rstA, thA] = TrainMLP_pure(X_fit, y_fit, 70, 15, 15, 0, seed, false);
    probA_all = predict_chunked_pure(netA, X_all, 200000);
    hidA = rstA.hid_size;
end
testA_global = idx_sub(rstA.testInd);
mA_te  = evaluate_metrics(y_all(testA_global), probA_all(testA_global), thA);
mA_all = evaluate_metrics(y_all, probA_all, thA);
fprintf('Exp A (Imbal.) HidSize=%d th=%.2f\n', hidA, thA);
print_eval('  A Held-out Test (rstA.testInd)', mA_te);
if has_out
    mA_out = evaluate_metrics(y_all(out_mask), probA_all(out_mask), thA);
    print_eval('  A Unseen outside subsample    ', mA_out);
    expA_out_s = pack_metrics(mA_out);
else
    expA_out_s = [];
end
print_eval('  A Full valid scene (incl. tr) ', mA_all);

%% Experiment B: Undersampling 50/50
rng(seed, 'twister');
pos_i = find(y_fit == 1); neg_i = find(y_fit == 0);
neg_keep = neg_i(randperm(length(neg_i), length(pos_i)));
bal_i = [pos_i, neg_keep]; bal_i = bal_i(randperm(length(bal_i)));
Xb = X_fit(:, bal_i); yb = y_fit(bal_i);

if has_dlt
    [netB, rstB, thB] = TrainMLP(Xb, yb, 70, 15, 15, 0);
    probB_all = predict_chunked_dlt(netB, X_all, 200000);
    probB_bal = predict_chunked_dlt(netB, Xb, 200000);
    hidB = netB.layers{1}.dimensions;
else
    [netB, rstB, thB] = TrainMLP_pure(Xb, yb, 70, 15, 15, 0, seed, false);
    probB_all = predict_chunked_pure(netB, X_all, 200000);
    probB_bal = predict_chunked_pure(netB, Xb, 200000);
    hidB = rstB.hid_size;
end
mB_te   = evaluate_metrics(yb(rstB.testInd), probB_bal(rstB.testInd), thB);
mB_bal  = evaluate_metrics(yb, probB_bal, thB);
mB_full = evaluate_metrics(y_all, probB_all, thB);
fprintf('Exp B (50/50)  HidSize=%d th=%.2f\n', hidB, thB);
print_eval('  B Held-out Test (50/50)       ', mB_te);
print_eval('  B All Balanced  (50/50)       ', mB_bal);
if has_out
    mB_out = evaluate_metrics(y_all(out_mask), probB_all(out_mask), thB);
    print_eval('  B Unseen outside subsample    ', mB_out);
    expB_out_s = pack_metrics(mB_out);
else
    expB_out_s = [];
end
print_eval('  B Full valid scene (incl. tr) ', mB_full);

%% Save JSON summary
summary = struct('H', H, 'W', W, 'n_valid', length(y_all), 'n_pos', sum(y_all == 1), ...
    'n_fit', length(y_fit), 'n_outside_sub', sum(out_mask), ...
    'exp_A', struct('hid_size', hidA, 'threshold', thA, ...
        'test', pack_metrics(mA_te), 'outside_sub', expA_out_s, 'all', pack_metrics(mA_all)), ...
    'exp_B_bal', struct('hid_size', hidB, 'threshold', thB, ...
        'test', pack_metrics(mB_te), 'all', pack_metrics(mB_bal)), ...
    'exp_B_full', struct('outside_sub', expB_out_s, 'all', pack_metrics(mB_full)));
fid = fopen(fullfile(out_dir, 'almeria_matlab_summary.json'), 'w');
fprintf(fid, '%s\n', jsonencode(summary));
fclose(fid);
fprintf('Saved outputs/almeria_matlab_summary.json\n');

function print_eval(tag, m)
fprintf('%s: P=%.2f%% R=%.2f%% F1=%.2f%% Acc=%.2f%% AUC=%.4f (N=%d)\n', ...
    tag, 100*m.precision, 100*m.recall, 100*m.f1, 100*m.accuracy, m.roc_auc, m.n_samples);
end

function s = pack_metrics(m)
s = struct('n_samples', m.n_samples, 'precision', m.precision, 'recall', m.recall, ...
    'f1', m.f1, 'accuracy', m.accuracy, 'roc_auc', m.roc_auc, ...
    'TN', m.TN, 'FN', m.FN, 'FP', m.FP, 'TP', m.TP);
end

function idx = stratified_sample(y, n_total)
% Draw a stratified subset that keeps the original plastic/background ratio
p1 = mean(y == 1); n1 = round(n_total * p1); n0 = n_total - n1;
i1 = find(y == 1); i0 = find(y == 0);
s1 = i1(randperm(length(i1), min(n1, length(i1))));
s0 = i0(randperm(length(i0), min(n0, length(i0))));
idx = [s1, s0]; idx = idx(randperm(length(idx)));
end

function p = predict_chunked_pure(net, X, chunk)
% Predict in slices to keep memory usage bounded on 3.8M-pixel scenes
n = size(X, 2); p = zeros(1, n);
for s = 1:chunk:n, e = min(s + chunk - 1, n); p(s:e) = net.predict(X(:, s:e)); end
end

function p = predict_chunked_dlt(net, X, chunk)
n = size(X, 2); p = zeros(1, n);
for s = 1:chunk:n, e = min(s + chunk - 1, n); p(s:e) = net(X(:, s:e)); end
end
