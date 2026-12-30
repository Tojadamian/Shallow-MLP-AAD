%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% create_mask.m
% Interactive base-MATLAB tool to build a manual binary plastic mask on
% data/almeria/ (no toolboxes required).
%
% Commands: [a] add plastic, [h] cut hole, [u] undo, [z] zoom, [r] reset,
%           [s] save & exit, [q] quit without saving.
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

% Reload saved polygons so labeling can be resumed across sessions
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
h_img = image(blend_mask_overlay(rgb, mask, [], 0.45));
axis image;
hold on;
title_str = 'Cyan = Plastic | [a] add  [h] hole  [u] undo  [z] zoom  [r] reset  [s] save  [q] quit';
title(title_str, 'FontSize', 12);

fprintf('\n=== Manual Plastic Mask Tool (%dx%d) ===\n', H, W);
fprintf('Tip: Draw big plastic zones with [a], then zoom [z] and cut out ponds/roads with [h].\n');
fprintf('When drawing a polygon: LEFT-CLICK corners, press ENTER to close the polygon.\n\n');

% Interactive command loop: add/cut polygons, zoom, undo, or save
while ishandle(fig)
    fprintf('Current polygons: %d | Plastic pixels: %d (%.2f%%)\n', ...
        numel(polygons), sum(mask(:)), 100 * sum(mask(:)) / (H * W));
    cmd = lower(strtrim(input('Command [a/h/u/z/r/s/q]: ', 's')));

    if strcmp(cmd, 'a') || strcmp(cmd, 'h')
        if ~ishandle(fig), break; end
        figure(fig); zoom off; pan off;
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
        mask = apply_polygon_mask(mask, entry.xv, entry.yv, ~entry.is_hole);
        refresh_view(h_img, rgb, mask, title_str);
        fprintf('Added polygon (%d vertices).\n\n', length(xv));

    elseif strcmp(cmd, 'u')
        if isempty(polygons)
            fprintf('Nothing to undo.\n\n');
        else
            polygons(end) = [];
            mask = rebuild_mask(polygons, H, W);
            refresh_view(h_img, rgb, mask, title_str);
            fprintf('Removed last polygon.\n\n');
        end

    elseif strcmp(cmd, 'z')
        if ~ishandle(fig), break; end
        figure(fig); zoom on;
        fprintf('Zoom/pan mode active. Use mouse wheel or drag box, then press ENTER in Command Window...\n');
        pause; zoom off;
        fprintf('Zoom locked.\n\n');

    elseif strcmp(cmd, 'r')
        if ~ishandle(fig), break; end
        figure(fig); xlim([0.5, W + 0.5]); ylim([0.5, H + 0.5]);
        fprintf('Zoom reset.\n\n');

    elseif strcmp(cmd, 's')
        % Save binary mask (0/255), cyan preview, and editable polygon list
        imwrite(uint8(mask) * 255, mask_path);
        imwrite(blend_mask_overlay(rgb, mask, [], 0.45), overlay_path);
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
% Replay all saved polygons in order (needed after undo or reload)
mask = false(H, W);
for i = 1:numel(polygons)
    mask = apply_polygon_mask(mask, polygons{i}.xv, polygons{i}.yv, ~polygons{i}.is_hole);
end
end

function refresh_view(h_img, rgb, mask, title_str)
if ishandle(h_img)
    set(h_img, 'CData', blend_mask_overlay(rgb, mask, [], 0.45));
    title(title_str, 'FontSize', 12);
    drawnow;
end
end
