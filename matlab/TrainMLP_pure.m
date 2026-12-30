%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% TrainMLP_pure.m
% Base-MATLAB implementation of a 2-layer MLP (no toolboxes required).
% Mirrors Lab02 TrainMLP.m and train_mlp.py:
%   - patterns in columns: predictors (n_features x n_samples)
%   - double training if HidSize < 2 (energy threshold = 0.9)
%   - F1-optimal threshold search on delta:delta:1 (delta = 0.1)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [net, rst, th] = TrainMLP_pure(predictors, outputs, TrainRate, ValRate, TestRate, HidSize, seed, clean_mode)
if nargin < 7 || isempty(seed)
    seed = 42;
end
if nargin < 8 || isempty(clean_mode)
    clean_mode = false;
end

X = double(predictors);
y = double(outputs(:))';

reused = false;
if HidSize < 2
    % Step 1: initial oversized training (10 hidden neurons)
    HidSize0 = 10;
    [net0, rst0] = mlp_pure_core(X, y, HidSize0, TrainRate, ValRate, TestRate, seed, clean_mode);
    if clean_mode
        split_idx = net0.split_idx;
        X_var = X(:, [split_idx.train, split_idx.val]);
    else
        X_var = X;
    end
    % Compute covariance of centered hidden activations and sort squared eigenvalues
    H = net0.hidden_activations(X_var);
    Hc = H - mean(H, 2);
    M = (Hc * Hc') / size(Hc, 2);
    lam2 = sort(abs(eig(M)).^2, 'descend');
    denom = sum(lam2);
    if denom == 0
        HidSize = 2;
    else
        % Keep smallest neuron count (>= 2) explaining > 90% of squared-eigenvalue energy
        Q = cumsum(lam2) / denom;
        above = find(Q > 0.9, 1, 'first');
        if isempty(above)
            idx = length(lam2);
        else
            idx = above;
        end
        HidSize = max(idx, 2);
    end
    if HidSize == HidSize0
        net = net0;
        rst = rst0;
        reused = true;
    end
end

% Step 2: train final network unless the initial 10-neuron network is reused
if ~reused
    [net, rst] = mlp_pure_core(X, y, HidSize, TrainRate, ValRate, TestRate, seed, clean_mode);
end
rst.hid_size = HidSize;

% Step 3: choose threshold maximizing F1
delta = 0.1;
if clean_mode
    prob_th = net.predict(X(:, rst.valInd));
    y_th = y(rst.valInd);
else
    prob_th = net.predict(X);
    y_th = y;
end
th = find_best_f1_threshold(y_th, prob_th, delta);
end
