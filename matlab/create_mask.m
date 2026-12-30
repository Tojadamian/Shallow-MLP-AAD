%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% create_mask.m
% Interactive base-MATLAB tool to build a manual binary plastic mask on
% data/almeria/ (no toolboxes required).
%
% Commands in the MATLAB Command Window:
%   a  -> add a plastic polygon (click corners, press Enter to finish)
%   h  -> cut a hole / background polygon (e.g. ponds, roads, buildings)
%   u  -> undo the last polygon
%   z  -> zoom/pan mode (use toolbar or scroll, then press Enter)
%   r  -> reset zoom to full image
%   s  -> save mask.png, mask_overlay.png, and mask_polygons.mat, then exit
%   q  -> exit without saving
%
% Saved files (inside data/almeria/):
%   - mask.png           (1530 x 2500 uint8 binary mask: 255=plastic, 0=bg)
%   - mask_overlay.png   (RGB preview with cyan plastic overlay)
%   - mask_polygons.mat  (editable polygon list to resume later)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function create_mask()
script_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);
rgb_path = fullfile(project_root, 'outputs', 'figures', 'almeria_rgb_preview.png');
almeria_dir = fullfile(project_root, 'data', 'almeria');
poly_path = fullfile(almeria_dir, 'mask_polygons.mat');
mask_path = fullfile(almeria_dir, 'mask.png');
overlay_path = fullfile(almeria_dir, 'mask_overlay.png');

if ~exist(rgb_path, 'file')
    error('RGB preview not found: %s', rgb_path);
end

rgb = imread(rgb_path);
[H, W, ~] = size(rgb);

% Resume previous polygons if they exist
if exist(poly_path, 'file')
    loaded = load(poly_path, 'polygons');
    polygons = loaded.polygons;
    fprintf('Loaded %d existing polygons from %s\n', numel(polygons), poly_path);
else
    polygons = {};
end

mask = rebuild_mask(polygons, H, W);

fig = figure('Name', 'Almeria Manual Plastic Mask Tool', ...
    'NumberTitle', 'off', 'Position', [80, 80, 1250, 780]);
h_img = image(make_overlay(rgb, mask));
axis image;
hold on;
title_str = 'Cyan = Plastic | [a] add  [h] hole  [u] undo  [z] zoom  [r] reset  [s] save  [q] quit';
title(title_str, 'FontSize', 12);

fprintf('\n=== Manual Plastic Mask Tool (%dx%d) ===\n', H, W);
fprintf('Tip: Draw big plastic zones with [a], then zoom [z] and cut out ponds/roads with [h].\n');
fprintf('When drawing a polygon: LEFT-CLICK corners, press ENTER to close the polygon.\n\n');

while ishandle(fig)
    fprintf('Current polygons: %d | Plastic pixels: %d (%.2f%%)\n', ...
        numel(polygons), sum(mask(:)), 100 * sum(mask(:)) / (H * W));
    cmd = lower(strtrim(input('Command [a/h/u/z/r/s/q]: ', 's')));

    if strcmp(cmd, 'a') || strcmp(cmd, 'h')
        if ~ishandle(fig), break; end
        figure(fig);
        zoom off; pan off;
        if strcmp(cmd, 'a')
            fprintf('Click PLASTIC polygon corners, then press ENTER...\n');
        else
            fprintf('Click HOLE (non-plastic) polygon corners, then press ENTER...\n');
        end
        [xv, yv] = ginput();
        if length(xv) < 3
            fprintf('Skipped: need at least 3 corners.\n\n');
            continue;
        end
        entry = struct('xv', xv(:), 'yv', yv(:), 'is_hole', strcmp(cmd, 'h'));
        polygons{end + 1} = entry; %#ok<AGROW>
        mask = apply_polygon(mask, entry, H, W);
        refresh_display(h_img, rgb, mask, title_str);
        fprintf('Added polygon (%d vertices).\n\n', length(xv));

    elseif strcmp(cmd, 'u')
        if isempty(polygons)
            fprintf('Nothing to undo.\n\n');
        else
            polygons(end) = [];
            mask = rebuild_mask(polygons, H, W);
            refresh_display(h_img, rgb, mask, title_str);
            fprintf('Removed last polygon.\n\n');
        end

    elseif strcmp(cmd, 'z')
        if ~ishandle(fig), break; end
        figure(fig);
        zoom on;
        fprintf('Zoom/pan mode active. Use mouse wheel or drag box, then press ENTER in Command Window...\n');
        pause;
        zoom off;
        fprintf('Zoom locked.\n\n');

    elseif strcmp(cmd, 'r')
        if ~ishandle(fig), break; end
        figure(fig);
        xlim([0.5, W + 0.5]);
        ylim([0.5, H + 0.5]);
        fprintf('Zoom reset.\n\n');

    elseif strcmp(cmd, 's')
        imwrite(uint8(mask) * 255, mask_path);
        imwrite(make_overlay(rgb, mask), overlay_path);
        save(poly_path, 'polygons');
        fprintf('\nSaved:\n  %s\n  %s\n  %s\n', mask_path, overlay_path, poly_path);
        fprintf('Final plastic pixels: %d / %d (%.2f%%)\n', ...
            sum(mask(:)), H * W, 100 * sum(mask(:)) / (H * W));
        if ishandle(fig), close(fig); end
        break;

    elseif strcmp(cmd, 'q')
        fprintf('Exited without saving.\n');
        if ishandle(fig), close(fig); end
        break;

    else
        fprintf('Unknown command "%s". Use a, h, u, z, r, s, or q.\n\n', cmd);
    end
end
end

function mask = rebuild_mask(polygons, H, W)
mask = false(H, W);
for i = 1:numel(polygons)
    mask = apply_polygon(mask, polygons{i}, H, W);
end
end

function mask = apply_polygon(mask, entry, H, W)
xv = entry.xv;
yv = entry.yv;
c1 = max(1, floor(min(xv)));
c2 = min(W, ceil(max(xv)));
r1 = max(1, floor(min(yv)));
r2 = min(H, ceil(max(yv)));
if c1 > c2 || r1 > r2
    return;
end
[cc, rr] = meshgrid(c1:c2, r1:r2);
in = inpolygon(cc, rr, xv, yv);
sub = mask(r1:r2, c1:c2);
if entry.is_hole
    sub(in) = false;
else
    sub(in) = true;
end
mask(r1:r2, c1:c2) = sub;
end

function out = make_overlay(rgb, mask)
% Fast uint8 cyan blend (alpha = 0.45 so underlying greenhouses stay visible)
out = rgb;
r = single(out(:, :, 1));
g = single(out(:, :, 2));
b = single(out(:, :, 3));
r(mask) = 0.55 * r(mask);
g(mask) = 0.55 * g(mask) + 0.45 * 255;
b(mask) = 0.55 * b(mask) + 0.45 * 255;
out(:, :, 1) = uint8(r);
out(:, :, 2) = uint8(g);
out(:, :, 3) = uint8(b);
end

function refresh_display(h_img, rgb, mask, title_str)
if ishandle(h_img)
    set(h_img, 'CData', make_overlay(rgb, mask));
    title(title_str, 'FontSize', 12);
    drawnow;
end
end
