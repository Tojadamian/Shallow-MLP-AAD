%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% label_background.m
% Interactive base-MATLAB tool to draw background polygons (RED) while
% keeping an existing binary plastic mask from data/almeria/mask.png (CYAN).
% Saves data/almeria/roi_labels.png (0 = unlabeled, 127 = background,
% 255 = plastic).
%
% Commands: [b] add bg, [u] undo, [z] zoom, [r] reset, [s] save, [q] quit.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function label_background()
script_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(script_dir);
rgb_path = fullfile(project_root, 'outputs', 'figures', 'almeria_rgb_preview.png');
almeria_dir = fullfile(project_root, 'data', 'almeria');
plastic_mask_path = fullfile(almeria_dir, 'mask.png');
roi_path = fullfile(almeria_dir, 'roi_labels.png');
roi_overlay_path = fullfile(almeria_dir, 'roi_overlay.png');
bg_poly_path = fullfile(almeria_dir, 'bg_polygons.mat');

if ~exist(rgb_path, 'file')
    error('RGB preview not found: %s', rgb_path);
end
if ~exist(plastic_mask_path, 'file')
    error('Plastic mask not found. First press [s] in create_mask to save %s', plastic_mask_path);
end

rgb = imread(rgb_path);
plastic_mask = imread(plastic_mask_path) > 127;
[H, W, ~] = size(rgb);

% Reload saved background polygons if a previous session exists
if exist(bg_poly_path, 'file')
    loaded = load(bg_poly_path, 'bg_polygons');
    bg_polygons = loaded.bg_polygons;
    fprintf('Loaded %d existing background polygons.\n', numel(bg_polygons));
else
    bg_polygons = {};
end

bg_mask = rebuild_bg(bg_polygons, plastic_mask, H, W);

fig = figure('Name', 'Almeria Background ROI Tool (Fast)', ...
    'NumberTitle', 'off', 'Position', [80, 80, 1250, 780]);
h_img = image(blend_mask_overlay(rgb, plastic_mask, bg_mask, 0.55, 0.45));
axis image;
title_str = 'Cyan = Plastic (saved) | Red = Background | [b] add bg  [u] undo  [z] zoom  [r] reset  [s] save  [q] quit';
title(title_str, 'FontSize', 12);

fprintf('\n=== Fast Background ROI Tool (%dx%d) ===\n', H, W);
fprintf('Your saved plastic mask: %d pixels (kept untouched!).\n', sum(plastic_mask(:)));
fprintf('Draw 5-10 quick LOOSE boxes on: sea, mountains, town roofs, ponds, and salt marsh.\n');
fprintf('(Each box can be just 4 clicks + Enter! Plastic pixels are protected.)\n\n');

% Interactive command loop: draw protected background polygons or save
while ishandle(fig)
    n_pos = sum(plastic_mask(:));
    n_neg = sum(bg_mask(:));
    ratio = n_pos / max(n_pos + n_neg, 1);
    fprintf('BG polygons: %d | Plastic: %d | Background: %d | Labeled plastic share: %.2f%%\n', ...
        numel(bg_polygons), n_pos, n_neg, 100 * ratio);
    cmd = lower(strtrim(input('Command [b/u/z/r/s/q]: ', 's')));

    if strcmp(cmd, 'b')
        if ~ishandle(fig), break; end
        figure(fig); zoom off; pan off;
        fprintf('Click BACKGROUND polygon corners (e.g. 4 corners), then press ENTER...\n');
        [xv, yv] = ginput();
        if length(xv) < 3
            fprintf('Skipped: need at least 3 corners.\n\n');
            continue;
        end
        entry = struct('xv', xv(:), 'yv', yv(:));
        bg_polygons{end + 1} = entry; %#ok<AGROW>
        bg_mask = apply_polygon_mask(bg_mask, entry.xv, entry.yv, true, plastic_mask);
        refresh_roi(h_img, rgb, plastic_mask, bg_mask, title_str);
        fprintf('Added background polygon (%d vertices).\n\n', length(xv));

    elseif strcmp(cmd, 'u')
        if isempty(bg_polygons)
            fprintf('Nothing to undo.\n\n');
        else
            bg_polygons(end) = [];
            bg_mask = rebuild_bg(bg_polygons, plastic_mask, H, W);
            refresh_roi(h_img, rgb, plastic_mask, bg_mask, title_str);
            fprintf('Removed last background polygon.\n\n');
        end

    elseif strcmp(cmd, 'z')
        if ~ishandle(fig), break; end
        figure(fig); zoom on;
        fprintf('Zoom/pan mode active. Press ENTER in Command Window when done...\n');
        pause; zoom off;
        fprintf('Zoom locked.\n\n');

    elseif strcmp(cmd, 'r')
        if ~ishandle(fig), break; end
        figure(fig); xlim([0.5, W + 0.5]); ylim([0.5, H + 0.5]);
        fprintf('Zoom reset.\n\n');

    elseif strcmp(cmd, 's')
        % Encode 3-class ROI map: 0=unlabeled, 127=background, 255=plastic
        labels = zeros(H, W, 'uint8');
        labels(bg_mask) = 127;
        labels(plastic_mask) = 255;
        imwrite(labels, roi_path);
        imwrite(blend_mask_overlay(rgb, plastic_mask, bg_mask, 0.55, 0.45), roi_overlay_path);
        save(bg_poly_path, 'bg_polygons');
        fprintf('\nSaved:\n  %s\n  %s\n  %s\n', roi_path, roi_overlay_path, bg_poly_path);
        fprintf('Final ROI pixels -> Plastic: %d | Background: %d | Plastic share: %.2f%%\n', ...
            sum(plastic_mask(:)), sum(bg_mask(:)), ...
            100 * sum(plastic_mask(:)) / max(sum(plastic_mask(:)) + sum(bg_mask(:)), 1));
        if ishandle(fig), close(fig); end
        break;

    elseif strcmp(cmd, 'q')
        fprintf('Exited without saving.\n');
        if ishandle(fig), close(fig); end
        break;

    else
        fprintf('Unknown command "%s". Use b, u, z, r, s, or q.\n\n', cmd);
    end
end
end

function bg_mask = rebuild_bg(bg_polygons, plastic_mask, H, W)
% Replay background polygons while protecting plastic pixels
bg_mask = false(H, W);
for i = 1:numel(bg_polygons)
    bg_mask = apply_polygon_mask(bg_mask, bg_polygons{i}.xv, bg_polygons{i}.yv, true, plastic_mask);
end
end

function refresh_roi(h_img, rgb, plastic_mask, bg_mask, title_str)
if ishandle(h_img)
    set(h_img, 'CData', blend_mask_overlay(rgb, plastic_mask, bg_mask, 0.55, 0.45));
    title(title_str, 'FontSize', 12);
    drawnow;
end
end
