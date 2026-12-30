%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% save_lab02_figure.m
% Saves the 2x3 visual summary figure for run_lab02.m (base MATLAB).
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function save_lab02_figure(data, probA_all, thA, mA_te, mA_all, probB_full, thB, mB_te, mB_full, fig_path)
fig = figure('Visible', 'off', 'Position', [100, 100, 1200, 750]);

% Build normalized RGB composite from B4 (Red), B3 (Green), B2 (Blue)
rgb = cat(3, data.img(:, :, 3), data.img(:, :, 2), data.img(:, :, 1));
rgb = min(max(rgb / 0.45, 0), 1);

% Reshape 1D probability vectors back to 2D images and build cyan overlays
mapA = reshape(probA_all, data.H, data.W);
mapB = reshape(probB_full, data.H, data.W);
overlayA = make_cyan_overlay(rgb, mapA > thA);
overlayB = make_cyan_overlay(rgb, mapB > thB);

% Top row: synthetic RGB, ground-truth mask, and ROC curves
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

% Bottom row: Exp A probability map, Exp A overlay, and Exp B prior-shift overlay
subplot(2, 3, 4);
imagesc(mapA, [0 1]); colormap(gca, gray); axis image off;
title(sprintf('Exp A Prob Map (th=%.1f)', thA));

subplot(2, 3, 5);
image(overlayA); axis image off;
title(sprintf('Exp A Overlay (F1=%.2f%%)', 100 * mA_all.f1));

subplot(2, 3, 6);
image(overlayB); axis image off;
title(sprintf('Exp B Full Scene (P=%.1f%%, F1=%.1f%%)', 100 * mB_full.precision, 100 * mB_full.f1));

saveas(fig, fig_path);
close(fig);
end

function out = make_cyan_overlay(rgb, det_mask)
% Blend detected pixels toward cyan [0, 1, 1] on top of normalized RGB
out = rgb;
alpha = 0.65;
r = out(:, :, 1); g = out(:, :, 2); b = out(:, :, 3);
r(det_mask) = (1 - alpha) * r(det_mask);
g(det_mask) = (1 - alpha) * g(det_mask) + alpha * 1.0;
b(det_mask) = (1 - alpha) * b(det_mask) + alpha * 1.0;
out = cat(3, r, g, b);
end
