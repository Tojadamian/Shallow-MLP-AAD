%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% evaluate_metrics.m
% Computes binary classification metrics without requiring any toolbox.
% Confusion matrix follows MATLAB plotconfusion layout:
%   rows    = Predicted class (0, 1)
%   columns = Target class (0, 1)
%   cm = [TN, FN; FP, TP]
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function m = evaluate_metrics(y_true, prob, th)
% Binarize probabilities using strict '>' and count confusion matrix cells
y_true = double(y_true(:))';
prob = double(prob(:))';
pred = double(prob > th);

TN = sum((pred == 0) & (y_true == 0));
FN = sum((pred == 0) & (y_true == 1));
FP = sum((pred == 1) & (y_true == 0));
TP = sum((pred == 1) & (y_true == 1));

% Compute standard binary metrics with zero-division guards
N = TN + FN + FP + TP;
accuracy = (TP + TN) / max(N, 1);
if (TP + FP) > 0
    precision = TP / (TP + FP);
else
    precision = 0;
end
if (TP + FN) > 0
    recall = TP / (TP + FN);
else
    recall = 0;
end
if (precision + recall) > 0
    f1 = 2 * precision * recall / (precision + recall);
else
    f1 = 0;
end
if (FP + TN) > 0
    fpr_at_th = FP / (FP + TN);
else
    fpr_at_th = 0;
end

[fpr, tpr, auc] = compute_roc(y_true, prob);

m = struct();
m.TN = TN;
m.FN = FN;
m.FP = FP;
m.TP = TP;
m.cm = [TN, FN; FP, TP];
m.n_samples = N;
m.n_pos = TP + FN;
m.n_neg = TN + FP;
m.threshold = th;
m.accuracy = accuracy;
m.precision = precision;
m.recall = recall;
m.f1 = f1;
m.fpr_at_th = fpr_at_th;
m.roc_auc = auc;
m.fpr = fpr;
m.tpr = tpr;
end

function [fpr, tpr, auc] = compute_roc(y_true, scores)
pos_total = sum(y_true == 1);
neg_total = sum(y_true == 0);
if pos_total == 0 || neg_total == 0
    fpr = [0, 1];
    tpr = [0, 1];
    auc = NaN;
    return;
end
% Sort scores descending so cumulative sums trace TPR and FPR across all cutoffs
[sorted_scores, order] = sort(scores, 'descend');
y_sorted = y_true(order);

% Evaluate at distinct score thresholds
distinct_idx = [find(diff(sorted_scores) ~= 0), length(sorted_scores)];
tps = cumsum(y_sorted == 1);
fps = cumsum(y_sorted == 0);

tpr = [0, tps(distinct_idx) / pos_total];
fpr = [0, fps(distinct_idx) / neg_total];

% Trapezoidal rule for ROC-AUC
auc = sum((fpr(2:end) - fpr(1:end-1)) .* (tpr(2:end) + tpr(1:end-1)) / 2);
end
