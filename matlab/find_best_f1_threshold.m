%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% find_best_f1_threshold.m
% Grid search over delta:delta:1 for the probability threshold maximizing F1.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function th = find_best_f1_threshold(y, prob, delta)
% Evaluate F1 across candidate thresholds delta, 2*delta, ..., 1
ths = delta:delta:1;
f1 = nan(1, length(ths));
for k = 1:length(ths)
    pred = prob > ths(k);
    tp = sum(pred & (y == 1));
    fp = sum(pred & (y == 0));
    fn = sum(~pred & (y == 1));
    % Guard against empty positive predictions or empty targets
    if (tp + fp) > 0 && (tp + fn) > 0
        p = tp / (tp + fp);
        r = tp / (tp + fn);
        if (p + r) > 0
            f1(k) = 2 * p * r / (p + r);
        end
    end
end
% Fall back to 0.5 when F1 is undefined at every threshold
if all(isnan(f1))
    th = 0.5;
else
    [~, k0] = max(f1);
    th = ths(k0);
end
end
