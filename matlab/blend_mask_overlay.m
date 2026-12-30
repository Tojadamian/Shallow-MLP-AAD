%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% blend_mask_overlay.m
% Fast uint8 blend of cyan plastic mask and optional red background mask.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function out = blend_mask_overlay(rgb, plastic_mask, bg_mask, alpha_p, alpha_b)
if nargin < 3, bg_mask = []; end
if nargin < 4, alpha_p = 0.45; end
if nargin < 5, alpha_b = 0.45; end

out = rgb;
r = single(out(:, :, 1));
g = single(out(:, :, 2));
b = single(out(:, :, 3));

% Tint plastic pixels cyan [0, 255, 255]
if ~isempty(plastic_mask)
    r(plastic_mask) = (1 - alpha_p) * r(plastic_mask);
    g(plastic_mask) = (1 - alpha_p) * g(plastic_mask) + alpha_p * 255;
    b(plastic_mask) = (1 - alpha_p) * b(plastic_mask) + alpha_p * 255;
end
% Tint background ROI pixels red [255, 0, 0]
if ~isempty(bg_mask)
    r(bg_mask) = (1 - alpha_b) * r(bg_mask) + alpha_b * 255;
    g(bg_mask) = (1 - alpha_b) * g(bg_mask);
    b(bg_mask) = (1 - alpha_b) * b(bg_mask);
end

% Pack channels back to uint8 RGB
out(:, :, 1) = uint8(r);
out(:, :, 2) = uint8(g);
out(:, :, 3) = uint8(b);
end
