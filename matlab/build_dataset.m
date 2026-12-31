%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% build_dataset.m
% Builds a 10-band Sentinel-2 input matrix (10 x N) and binary mask (1 x N).
% Drops the three 60 m atmospheric bands: B1, B9, B10.
% Kept 10 bands (ordered by wavelength):
%   B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
%
% Modes:
%   1) build_dataset('synthetic', output_dir, seed)
%      Generates a realistic 200 x 200 scene with 3.96% plastic pixels (1,584 px,
%      similar to the 3.24% ratio in the Almeria image in Lab02 PDF), plus
%      water, land, and bright clouds/sand that partially overlap with plastic.
%      Saves synthetic_s2.csv and synthetic_s2.mat for exact Python parity.
%
%   2) build_dataset('real', band_files_cell, mask_file)
%      Loads 10 band images (resizing them to the blue-band grid) and a
%      binary label mask image.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function data = build_dataset(mode, arg1, arg2)
band_names = {'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'};

if strcmpi(mode, 'synthetic')
    if nargin < 2 || isempty(arg1)
        output_dir = fullfile(fileparts(mfilename('fullpath')), '..', 'data');
    else
        output_dir = arg1;
    end
    if nargin < 3 || isempty(arg2)
        seed = 42;
    else
        seed = arg2;
    end
    data = generate_synthetic_scene(output_dir, band_names, seed);

elseif strcmpi(mode, 'real')
    band_files = arg1;
    mask_file = arg2;
    if length(band_files) ~= 10
        error('Expected exactly 10 band files (B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12).');
    end
    mask_img = double(imread(mask_file));
    if ndims(mask_img) == 3
        mask_img = mask_img(:, :, 1);
    end
    % Support both [0, 1] masks and [0, 255] uint8 PNGs (including anti-aliased edges)
    if max(mask_img(:)) > 1
        mask = double(mask_img > 127);
    else
        mask = double(mask_img > 0.5);
    end
    [H, W] = size(mask);

    img = zeros(H, W, 10);
    for b = 1:10
        band_img = double(imread(band_files{b}));
        if size(band_img, 1) ~= H || size(band_img, 2) ~= W
            band_img = resize_nearest(band_img, H, W);
        end
        img(:, :, b) = band_img;
    end

    X = reshape(img, H * W, 10)';
    y = reshape(mask, H * W, 1)';
    data = struct('X', X, 'y', y, 'img', img, 'mask', mask, ...
        'H', H, 'W', W, 'band_names', {band_names});
else
    error('Unknown mode: %s. Use ''synthetic'' or ''real''.', mode);
end
end

function data = generate_synthetic_scene(output_dir, band_names, seed)
rng(seed, 'twister');
H = 200;
W = 200;
[cc, rr] = meshgrid(1:W, 1:H);

% Spatial layout inspired by Almeria coast:
% - North part: land
% - South part: Mediterranean sea
coast = 82 + 12 * sin(cc / 25) + 6 * cos(cc / 11);
is_land = rr < coast;

% Two plastic greenhouse clusters on land (3.96% total pixels = 1,584 px)
cluster1 = ((rr - 56) / 14).^2 + ((cc - 52) / 22).^2 <= 1;
cluster2 = ((rr - 48) / 11).^2 + ((cc - 134) / 18).^2 <= 1;
is_plastic = is_land & (cluster1 | cluster2);

% Add bright clouds / dry sand / urban roofs that partially resemble plastic
cloud1 = ((rr - 135) / 16).^2 + ((cc - 150) / 19).^2 <= 1;
cloud2 = ((rr - 34) / 11).^2 + ((cc - 16) / 15).^2 <= 1;
urban  = ((rr - 66) / 8).^2  + ((cc - 104) / 10).^2 <= 1;
is_bright_bg = (~is_plastic) & (cloud1 | cloud2 | urban);

% Spectral prototypes for 10 bands:
% [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]
mu_water   = [0.07, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01];
mu_land    = [0.10, 0.14, 0.15, 0.19, 0.25, 0.29, 0.31, 0.30, 0.24, 0.16];
mu_bright  = [0.38, 0.37, 0.36, 0.36, 0.37, 0.38, 0.39, 0.38, 0.34, 0.29];
mu_plastic = [0.42, 0.43, 0.41, 0.39, 0.38, 0.39, 0.40, 0.39, 0.27, 0.20];

% Per-class noise (chosen so bright background and plastic partially overlap)
sd_water   = 0.015;
sd_land    = 0.035;
sd_bright  = 0.055;
sd_plastic = 0.055;

img = zeros(H, W, 10);
for b = 1:10
    band = mu_water(b) + sd_water * randn(H, W);
    band(is_land)      = mu_land(b)    + sd_land    * randn(sum(is_land(:)), 1);
    band(is_bright_bg) = mu_bright(b)  + sd_bright  * randn(sum(is_bright_bg(:)), 1);
    band(is_plastic)   = mu_plastic(b) + sd_plastic * randn(sum(is_plastic(:)), 1);
    img(:, :, b) = min(max(band, 0), 1);
end

mask = double(is_plastic);
X = reshape(img, H * W, 10)';
y = reshape(mask, H * W, 1)';

if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

% Save .mat for MATLAB and .csv for exact Python parity
save(fullfile(output_dir, 'synthetic_s2.mat'), 'X', 'y', 'img', 'mask', 'H', 'W', 'band_names');

csv_path = fullfile(output_dir, 'synthetic_s2.csv');
row_vec = reshape(rr, H * W, 1);
col_vec = reshape(cc, H * W, 1);
T = array2table([X', y', row_vec, col_vec], ...
    'VariableNames', [band_names, {'label', 'row', 'col'}]);
writetable(T, csv_path);

data = struct('X', X, 'y', y, 'img', img, 'mask', mask, ...
    'H', H, 'W', W, 'band_names', {band_names});
end

function out = resize_nearest(inp, H_out, W_out)
% Base-MATLAB nearest-neighbor resize (does not require Image Processing Toolbox)
[H_in, W_in] = size(inp);
ri = min(max(round(linspace(1, H_in, H_out)), 1), H_in);
ci = min(max(round(linspace(1, W_in, W_out)), 1), W_in);
out = inp(ri, ci);
end
