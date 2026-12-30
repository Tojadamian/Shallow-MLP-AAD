%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% mlp_pure_split_scale.m
% Stratified train/val/test split, constant-feature removal, and [-1, 1]
% min-max scaling for TrainMLP_pure.m (base MATLAB, no toolboxes).
%
% Baseline vs clean scaler scope (MATLAB vs Python):
%   - clean_mode = false (PDF baseline): fits [xmin, xmax] on all samples
%     (train + val + test), matching MATLAB patternnet (mapminmax). By
%     contrast, Python train_mlp.py fits MinMaxScaler on train + val only.
%   - clean_mode = true (leakage-free): fits [xmin, xmax] strictly on the
%     training split (train_idx), matching Python train_mlp_clean.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function prep = mlp_pure_split_scale(X, y, TrainRate, ValRate, TestRate, clean_mode)
% Shuffle negative and positive indices separately to preserve class balance in splits
idx0 = find(y == 0);
idx1 = find(y == 1);
idx0 = idx0(randperm(length(idx0)));
idx1 = idx1(randperm(length(idx1)));

total = double(TrainRate + ValRate + TestRate);
[tr0, va0, te0] = split_indices(idx0, TrainRate / total, ValRate / total);
[tr1, va1, te1] = split_indices(idx1, TrainRate / total, ValRate / total);

train_idx = [tr0, tr1];
val_idx   = [va0, va1];
test_idx  = [te0, te1];
train_idx = train_idx(randperm(length(train_idx)));

% Fit scaler on training split only in clean mode; full matrix in MATLAB PDF baseline
if clean_mode
    fit_idx = train_idx;
else
    fit_idx = 1:size(X, 2);
end
% Drop constant features (range == 0) and build closure mapping each band to [-1, 1]
X_fit = X(:, fit_idx);
xmin = min(X_fit, [], 2);
xmax = max(X_fit, [], 2);
range_x = xmax - xmin;
keep_idx = find(range_x > 0);
xmin = xmin(keep_idx);
xmax = xmax(keep_idx);
range_x = range_x(keep_idx);

scale_fn = @(Xin) 2 .* ((Xin(keep_idx, :) - xmin) ./ range_x) - 1;

prep = struct();
prep.train_idx = train_idx;
prep.val_idx = val_idx;
prep.test_idx = test_idx;
prep.keep_idx = keep_idx;
prep.xmin = xmin;
prep.xmax = xmax;
prep.scale_fn = scale_fn;
end

function [tr, va, te] = split_indices(idx, r_tr, r_va)
n = length(idx);
n_tr = min(round(n * r_tr), n);
n_va = min(round(n * r_va), n - n_tr);
tr = idx(1:n_tr);
va = idx(n_tr + 1 : n_tr + n_va);
te = idx(n_tr + n_va + 1 : end);
end
