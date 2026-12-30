%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% TrainMLP_pure.m
% Base-MATLAB implementation of a 2-layer MLP (no toolboxes required).
% Mirrors Lab02 TrainMLP.m and train_mlp.py:
%   - patterns in columns: predictors (n_features x n_samples)
%   - remove constant rows + scale each feature to [-1, 1]
%   - tanh hidden layer + sigmoid output + binary cross-entropy loss
%   - double training if HidSize < 2 (energy threshold = 0.9)
%   - early stopping on validation loss (Adam optimizer)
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

if HidSize < 2
    % Step 1: initial oversized training (10 hidden neurons)
    [net0, ~] = train_single_net(X, y, 10, TrainRate, ValRate, TestRate, seed, clean_mode);
    if clean_mode
        % Clean mode uses only train+val samples for hidden-size selection
        split_idx = net0.split_idx;
        X_var = X(:, [split_idx.train, split_idx.val]);
    else
        % PDF baseline uses all samples
        X_var = X;
    end
    H = net0.hidden_activations(X_var);
    Hc = H - mean(H, 2);
    M = (Hc * Hc') / size(Hc, 2);
    lam2 = sort(abs(eig(M)).^2, 'descend');
    Q = cumsum(lam2) / sum(lam2);
    above = find(Q > 0.9, 1, 'first');
    if isempty(above)
        idx = length(lam2);
    else
        idx = above;
    end
    HidSize = max(idx, 2);
end

% Step 2: train final network with selected hidden layer size
[net, rst] = train_single_net(X, y, HidSize, TrainRate, ValRate, TestRate, seed, clean_mode);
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

function [net, rst] = train_single_net(X, y, hid_size, TrainRate, ValRate, TestRate, seed, clean_mode)
rng(seed, 'twister');
[n_features, n_samples] = size(X); %#ok<ASGLU>

% Stratified random split into train / val / test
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

% Preprocessing: remove constant rows + MinMax scale to [-1, 1]
if clean_mode
    fit_idx = train_idx;
else
    fit_idx = 1:size(X, 2);
end
X_fit = X(:, fit_idx);
xmin = min(X_fit, [], 2);
xmax = max(X_fit, [], 2);
range_x = xmax - xmin;
keep_idx = find(range_x > 0);
xmin = xmin(keep_idx);
xmax = xmax(keep_idx);
range_x = range_x(keep_idx);

scale_fn = @(Xin) 2 .* ((Xin(keep_idx, :) - xmin) ./ range_x) - 1;
X_tr = scale_fn(X(:, train_idx));
y_tr = y(train_idx);
has_val = ~isempty(val_idx);
if has_val
    X_va = scale_fn(X(:, val_idx));
    y_va = y(val_idx);
end

% Xavier initialization
d_in = length(keep_idx);
limit1 = sqrt(6 / (d_in + hid_size));
limit2 = sqrt(6 / (hid_size + 1));
W1 = (2 * rand(hid_size, d_in) - 1) * limit1;
b1 = zeros(hid_size, 1);
W2 = (2 * rand(1, hid_size) - 1) * limit2;
b2 = 0;

% Adam optimizer settings (matches train_mlp.py learning rate and patience)
lr = 0.01;
beta1 = 0.9;
beta2 = 0.999;
eps_adam = 1e-8;
max_epochs = 200;
patience = 20;
batch_size = min(256, size(X_tr, 2));

mW1 = zeros(size(W1)); vW1 = zeros(size(W1));
mb1 = zeros(size(b1)); vb1 = zeros(size(b1));
mW2 = zeros(size(W2)); vW2 = zeros(size(W2));
mb2 = 0; vb2 = 0;
step = 0;

train_loss_hist = nan(1, max_epochs);
val_loss_hist = nan(1, max_epochs);
best_val = inf;
best_state = struct('W1', W1, 'b1', b1, 'W2', W2, 'b2', b2);
best_epoch = 0;
no_improve = 0;

n_tr = size(X_tr, 2);
for epoch = 1:max_epochs
    perm = randperm(n_tr);
    for start_i = 1:batch_size:n_tr
        end_i = min(start_i + batch_size - 1, n_tr);
        b_idx = perm(start_i:end_i);
        xb = X_tr(:, b_idx);
        yb = y_tr(b_idx);
        bsz = length(b_idx);

        % Forward pass
        h = tanh(W1 * xb + b1);
        z2 = max(min(W2 * h + b2, 30), -30);
        p = 1 ./ (1 + exp(-z2));

        % Backward pass (binary cross-entropy with sigmoid output)
        dz2 = (p - yb) / bsz;
        gW2 = dz2 * h';
        gb2 = sum(dz2);
        dz1 = (W2' * dz2) .* (1 - h.^2);
        gW1 = dz1 * xb';
        gb1 = sum(dz1, 2);

        % Adam updates
        step = step + 1;
        b1t = 1 - beta1^step;
        b2t = 1 - beta2^step;

        mW1 = beta1 * mW1 + (1 - beta1) * gW1;
        vW1 = beta2 * vW1 + (1 - beta2) * (gW1.^2);
        W1 = W1 - lr * (mW1 / b1t) ./ (sqrt(vW1 / b2t) + eps_adam);

        mb1 = beta1 * mb1 + (1 - beta1) * gb1;
        vb1 = beta2 * vb1 + (1 - beta2) * (gb1.^2);
        b1 = b1 - lr * (mb1 / b1t) ./ (sqrt(vb1 / b2t) + eps_adam);

        mW2 = beta1 * mW2 + (1 - beta1) * gW2;
        vW2 = beta2 * vW2 + (1 - beta2) * (gW2.^2);
        W2 = W2 - lr * (mW2 / b1t) ./ (sqrt(vW2 / b2t) + eps_adam);

        mb2 = beta1 * mb2 + (1 - beta1) * gb2;
        vb2 = beta2 * vb2 + (1 - beta2) * (gb2^2);
        b2 = b2 - lr * (mb2 / b1t) / (sqrt(vb2 / b2t) + eps_adam);
    end

    % Compute epoch losses
    p_tr = forward_prob(X_tr, W1, b1, W2, b2);
    train_loss_hist(epoch) = bce_loss(y_tr, p_tr);

    if has_val
        p_va = forward_prob(X_va, W1, b1, W2, b2);
        vloss = bce_loss(y_va, p_va);
        val_loss_hist(epoch) = vloss;
        if vloss < best_val - 1e-5
            best_val = vloss;
            best_state = struct('W1', W1, 'b1', b1, 'W2', W2, 'b2', b2);
            best_epoch = epoch;
            no_improve = 0;
        else
            no_improve = no_improve + 1;
            if no_improve >= patience
                break;
            end
        end
    else
        best_state = struct('W1', W1, 'b1', b1, 'W2', W2, 'b2', b2);
        best_epoch = epoch;
    end
end

W1 = best_state.W1;
b1 = best_state.b1;
W2 = best_state.W2;
b2 = best_state.b2;

net = struct();
net.W1 = W1;
net.b1 = b1;
net.W2 = W2;
net.b2 = b2;
net.keep_idx = keep_idx;
net.xmin = xmin;
net.xmax = xmax;
net.hid_size = hid_size;
net.split_idx = struct('train', train_idx, 'val', val_idx, 'test', test_idx);
net.hidden_activations = @(Xin) tanh(W1 * scale_fn(Xin) + b1);
net.predict = @(Xin) forward_prob(scale_fn(Xin), W1, b1, W2, b2);

rst = struct();
rst.trainInd = train_idx;
rst.valInd = val_idx;
rst.testInd = test_idx;
rst.loss_curve = train_loss_hist(1:epoch);
rst.val_loss_curve = val_loss_hist(1:epoch);
rst.n_iter = epoch;
rst.best_epoch = best_epoch;
rst.hid_size = hid_size;
end

function [tr, va, te] = split_indices(idx, r_tr, r_va)
n = length(idx);
n_tr = round(n * r_tr);
n_va = round(n * r_va);
n_tr = min(n_tr, n);
n_va = min(n_va, n - n_tr);
tr = idx(1:n_tr);
va = idx(n_tr + 1 : n_tr + n_va);
te = idx(n_tr + n_va + 1 : end);
end

function p = forward_prob(Xs, W1, b1, W2, b2)
h = tanh(W1 * Xs + b1);
z2 = max(min(W2 * h + b2, 30), -30);
p = 1 ./ (1 + exp(-z2));
end

function L = bce_loss(y, p)
p_clip = min(max(p, 1e-12), 1 - 1e-12);
L = -mean(y .* log(p_clip) + (1 - y) .* log(1 - p_clip));
end

function th = find_best_f1_threshold(y, prob, delta)
ths = delta:delta:1;
f1 = nan(1, length(ths));
for k = 1:length(ths)
    pred = prob > ths(k);
    tp = sum(pred & (y == 1));
    fp = sum(pred & (y == 0));
    fn = sum(~pred & (y == 1));
    if (tp + fp) > 0 && (tp + fn) > 0
        p = tp / (tp + fp);
        r = tp / (tp + fn);
        if (p + r) > 0
            f1(k) = 2 * p * r / (p + r);
        end
    end
end
if all(isnan(f1))
    th = 0.5;
else
    [~, k0] = max(f1);
    th = ths(k0);
end
end
