%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% mlp_pure_core.m
% Trains one 2-layer MLP (tanh hidden + sigmoid output, binary cross-entropy)
% with mini-batch Adam and early stopping (base MATLAB, no toolboxes).
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [net, rst] = mlp_pure_core(X, y, hid_size, TrainRate, ValRate, TestRate, seed, clean_mode)
rng(seed, 'twister');
prep = mlp_pure_split_scale(X, y, TrainRate, ValRate, TestRate, clean_mode);
scale_fn = prep.scale_fn;

X_tr = scale_fn(X(:, prep.train_idx));
y_tr = y(prep.train_idx);
has_val = ~isempty(prep.val_idx);
if has_val
    X_va = scale_fn(X(:, prep.val_idx));
    y_va = y(prep.val_idx);
end

% Xavier initialization
d_in = length(prep.keep_idx);
W1 = (2 * rand(hid_size, d_in) - 1) * sqrt(6 / (d_in + hid_size));
b1 = zeros(hid_size, 1);
W2 = (2 * rand(1, hid_size) - 1) * sqrt(6 / (hid_size + 1));
b2 = 0;

% Adam optimizer settings (matches train_mlp.py learning rate and patience)
lr = 0.01; beta1 = 0.9; beta2 = 0.999; eps_adam = 1e-8;
max_epochs = 200; patience = 20;
batch_size = min(256, size(X_tr, 2));

mW1 = zeros(size(W1)); vW1 = zeros(size(W1));
mb1 = zeros(size(b1)); vb1 = zeros(size(b1));
mW2 = zeros(size(W2)); vW2 = zeros(size(W2));
mb2 = 0; vb2 = 0; step = 0;

train_loss_hist = nan(1, max_epochs);
val_loss_hist = nan(1, max_epochs);
best_val = inf;
best_state = struct('W1', W1, 'b1', b1, 'W2', W2, 'b2', b2);
best_epoch = 0;
no_improve = 0;

% Forward + backward mini-batch Adam loop with validation early stopping
n_tr = size(X_tr, 2);
for epoch = 1:max_epochs
    perm = randperm(n_tr);
    for start_i = 1:batch_size:n_tr
        end_i = min(start_i + batch_size - 1, n_tr);
        b_idx = perm(start_i:end_i);
        xb = X_tr(:, b_idx); yb = y_tr(b_idx); bsz = length(b_idx);

        % Forward pass: tanh hidden layer -> clipped logit -> sigmoid probability
        h = tanh(W1 * xb + b1);
        z2 = max(min(W2 * h + b2, 30), -30);
        p = 1 ./ (1 + exp(-z2));

        % Backpropagation gradients for binary cross-entropy loss
        dz2 = (p - yb) / bsz;
        gW2 = dz2 * h'; gb2 = sum(dz2);
        dz1 = (W2' * dz2) .* (1 - h.^2);
        gW1 = dz1 * xb'; gb1 = sum(dz1, 2);

        % Bias-corrected Adam parameter updates
        step = step + 1;
        b1t = 1 - beta1^step; b2t = 1 - beta2^step;
        [W1, mW1, vW1] = adam_update(W1, gW1, mW1, vW1, lr, beta1, beta2, eps_adam, b1t, b2t);
        [b1, mb1, vb1] = adam_update(b1, gb1, mb1, vb1, lr, beta1, beta2, eps_adam, b1t, b2t);
        [W2, mW2, vW2] = adam_update(W2, gW2, mW2, vW2, lr, beta1, beta2, eps_adam, b1t, b2t);
        [b2, mb2, vb2] = adam_update(b2, gb2, mb2, vb2, lr, beta1, beta2, eps_adam, b1t, b2t);
    end

    % Track epoch losses and stop early when validation BCE stalls for `patience` epochs
    train_loss_hist(epoch) = bce_loss(y_tr, forward_prob(X_tr, W1, b1, W2, b2));
    if has_val
        vloss = bce_loss(y_va, forward_prob(X_va, W1, b1, W2, b2));
        val_loss_hist(epoch) = vloss;
        if vloss < best_val - 1e-5
            best_val = vloss;
            best_state = struct('W1', W1, 'b1', b1, 'W2', W2, 'b2', b2);
            best_epoch = epoch;
            no_improve = 0;
        else
            no_improve = no_improve + 1;
            if no_improve >= patience, break; end
        end
    else
        best_state = struct('W1', W1, 'b1', b1, 'W2', W2, 'b2', b2);
        best_epoch = epoch;
    end
end

% Restore best validation-loss weights found during training
W1 = best_state.W1; b1 = best_state.b1;
W2 = best_state.W2; b2 = best_state.b2;

net = struct('W1', W1, 'b1', b1, 'W2', W2, 'b2', b2, ...
    'keep_idx', prep.keep_idx, 'xmin', prep.xmin, 'xmax', prep.xmax, 'hid_size', hid_size, ...
    'split_idx', struct('train', prep.train_idx, 'val', prep.val_idx, 'test', prep.test_idx), ...
    'hidden_activations', @(Xin) tanh(W1 * scale_fn(Xin) + b1), ...
    'predict', @(Xin) forward_prob(scale_fn(Xin), W1, b1, W2, b2));

rst = struct('trainInd', prep.train_idx, 'valInd', prep.val_idx, 'testInd', prep.test_idx, ...
    'loss_curve', train_loss_hist(1:epoch), 'val_loss_curve', val_loss_hist(1:epoch), ...
    'n_iter', epoch, 'best_epoch', best_epoch, 'hid_size', hid_size);
end

function [param, m, v] = adam_update(param, g, m, v, lr, b1, b2, eps_a, b1t, b2t)
m = b1 * m + (1 - b1) * g;
v = b2 * v + (1 - b2) * (g.^2);
param = param - lr * (m / b1t) ./ (sqrt(v / b2t) + eps_a);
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
