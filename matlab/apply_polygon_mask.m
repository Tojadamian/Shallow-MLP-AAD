%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% apply_polygon_mask.m
% Rasterizes a polygon onto a logical mask within its bounding box.
% Optional protect_mask prevents overwriting protected pixels (e.g. plastic).
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function mask = apply_polygon_mask(mask, xv, yv, fill_val, protect_mask)
% Clip polygon bounding box to image limits for fast rasterization
[H, W] = size(mask);
c1 = max(1, floor(min(xv)));
c2 = min(W, ceil(max(xv)));
r1 = max(1, floor(min(yv)));
r2 = min(H, ceil(max(yv)));
if c1 > c2 || r1 > r2
    return;
end
% Test only pixels inside the bounding box
[cc, rr] = meshgrid(c1:c2, r1:r2);
in = inpolygon(cc, rr, xv, yv);
sub = mask(r1:r2, c1:c2);
% Optionally keep protected pixels (e.g. saved plastic labels) untouched
if nargin >= 5 && ~isempty(protect_mask)
    in = in & ~protect_mask(r1:r2, c1:c2);
end
sub(in) = fill_val;
mask(r1:r2, c1:c2) = sub;
end
