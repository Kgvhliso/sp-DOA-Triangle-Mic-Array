%% doa_triangle.m
% Direction of arrival (DOA) estimation with a 3-microphone equilateral
% triangle array, using GCC-PHAT time delays.
%
% Data: AIRA corpus, "Anechoic Chamber 3" (one source, registered at 45 deg,
% 1 m from the array centre, 10 repetitions). The audio is not included in
% this repository. See README.md for where to download it.
%
% Needs MATLAB R2016b or newer (local functions in scripts, polaraxes).

clear; clc; close all;

%% Settings
dataDir     = 'path/to/your/configuration/folder';  % folder that contains Evaluation_1 ... Evaluation_10
trueBearing = 45;      % deg, registered direction (0 = up, clockwise positive)
L           = 0.18;    % microphone spacing (m)
c           = 343;     % speed of sound (m/s)

frameSec = 0.5;        % frame length (s)
overlap  = 0.5;        % overlap between frames (fraction)
fLow     = 100;        % GCC-PHAT band (Hz)
fHigh    = 6000;
consTol  = 20e-6;      % drop frames whose three delays disagree by more than this (s)

%% Array geometry (centre of the triangle at the origin, x right, y up)
% Mic 1 top right, mic 2 top left, mic 3 bottom (as in the AIRA document, Fig. 1)
r = L / sqrt(3);
M = [ L/2,  r/2;
     -L/2,  r/2;
        0, -r  ];
A = [M(2,:) - M(1,:);
     M(3,:) - M(1,:);
     M(3,:) - M(2,:)];          % vectors between microphone pairs
dtMax = L / c;                  % largest delay that is physically possible

%% Run every repetition
ev  = dir(fullfile(dataDir, 'Evaluation*'));
ev  = ev([ev.isdir]);
nEv = numel(ev);
assert(nEv > 0, 'No Evaluation folders found in %s', dataDir);

bearing = nan(nEv, 1);
normU   = nan(nEv, 1);
dtAll   = nan(nEv, 3);          % [dtBA dtCA dtCB] in microseconds

for e = 1:nEv
    folder = fullfile(dataDir, ev(e).name);
    files  = {fullfile(folder, 'wav_mic1.wav'), ...
              fullfile(folder, 'wav_mic2.wav'), ...
              fullfile(folder, 'wav_mic3.wav')};

    dt = median_tdoa(files, dtMax, frameSec, overlap, fLow, fHigh, consTol);   % seconds

    % Far-field model: (p_j - p_i) . u = -c * (t_j - t_i), solved by least squares
    u = A \ (-c * dt(:));
    bearing(e) = atan2d(u(1), u(2));      % 0 deg = +y, clockwise positive
    normU(e)   = norm(u);
    dtAll(e,:) = dt * 1e6;

    fprintf('%-14s dtBA %7.2f  dtCA %7.2f  dtCB %7.2f us  ->  bearing %6.2f deg\n', ...
        ev(e).name, dtAll(e,1), dtAll(e,2), dtAll(e,3), bearing(e));
end

%% Summary
meanB = mean(bearing);
fprintf('\n--- DOA RESULT (%d repetitions) ---\n', nEv);
fprintf('Estimated bearing: mean %.2f deg, std %.3f deg (min %.2f, max %.2f)\n', ...
    meanB, std(bearing), min(bearing), max(bearing));
fprintf('Registered bearing: %.1f deg  ->  error %.2f deg\n', trueBearing, meanB - trueBearing);

fprintf('\n--- SANITY CHECKS ---\n');
fprintf('Largest measured delay: %.1f us (physical limit for L = %.2f m: %.1f us)\n', ...
    max(abs(dtAll(:))), L, dtMax * 1e6);
fprintf('|u| = %.3f (should be <= 1 for a consistent far-field fit)\n', mean(normU));
if max(abs(dtAll(:))) > dtMax * 1e6
    fprintf('WARNING: a measured delay is larger than physically possible. See README, Limitations.\n');
end

%% Plot: estimated vs registered bearing
figure;
pax = polaraxes;
hold(pax, 'on');
pax.ThetaZeroLocation = 'top';
pax.ThetaDir = 'clockwise';
pax.RLim = [0 1];
polarplot(pax, bearing * pi/180, ones(nEv, 1), 'bo', 'MarkerFaceColor', 'b');
polarplot(pax, trueBearing * pi/180 * [1 1], [0 1], 'k-', 'LineWidth', 2);
legend(pax, 'Estimated (each repetition)', 'Registered bearing', 'Location', 'southoutside');
title(pax, 'Direction of arrival: estimated vs registered');
saveas(gcf, 'doa_polar.png');

%% Local functions (must stay at the end of the script)
function dt = median_tdoa(files, dtMax, frameSec, overlap, fLow, fHigh, consTol)
    % Median delays [dtBA dtCA dtCB] (s) over loud, self-consistent frames.
    x = cell(3,1);  Fs = zeros(3,1);
    for k = 1:3
        [s, Fs(k)] = audioread(files{k});
        x{k} = s(:,1) - mean(s(:,1));
    end
    assert(all(Fs == Fs(1)), 'Sampling frequencies must match.');
    Fs = Fs(1);
    N  = min(cellfun(@numel, x));

    maxLag   = ceil(2 * dtMax * Fs);     % wider than the physical limit so bad values show up
    frameLen = round(frameSec * Fs);
    hop      = round(frameLen * (1 - overlap));
    starts   = 1:hop:(N - frameLen + 1);
    nF       = numel(starts);

    dtF = nan(nF, 3);
    lvl = zeros(nF, 1);
    for f = 1:nF
        idx = starts(f) : starts(f) + frameLen - 1;
        s1 = x{1}(idx);  s2 = x{2}(idx);  s3 = x{3}(idx);
        lvl(f) = mean([sqrt(mean(s1.^2)), sqrt(mean(s2.^2)), sqrt(mean(s3.^2))]);
        dtF(f,1) = gcc_phat(s2, s1, Fs, maxLag, fLow, fHigh);   % t2 - t1
        dtF(f,2) = gcc_phat(s3, s1, Fs, maxLag, fLow, fHigh);   % t3 - t1
        dtF(f,3) = gcc_phat(s3, s2, Fs, maxLag, fLow, fHigh);   % t3 - t2
    end

    % t3-t1 must equal (t3-t2) + (t2-t1); keep frames where it does
    keep = (lvl >= median(lvl)) & (abs(dtF(:,2) - dtF(:,1) - dtF(:,3)) < consTol);
    if sum(keep) < 5
        keep = lvl >= median(lvl);       % fall back to the louder half
    end
    dt = median(dtF(keep,:), 1);
end

function [dt, peak] = gcc_phat(xi, xj, Fs, maxLag, fLow, fHigh)
    % dt > 0 means xi arrives later than xj
    n    = numel(xi);
    nfft = 2^nextpow2(2*n);

    Xi = fft(xi(:), nfft);
    Xj = fft(xj(:), nfft);

    G = Xi .* conj(Xj);
    G = G ./ (abs(G) + eps);                 % PHAT weighting: keep phase only

    f = (0:nfft-1)' * Fs / nfft;
    f = min(f, Fs - f);                      % fold negative-frequency half
    G(f < fLow | f > fHigh) = 0;             % band limit

    cc   = real(ifft(G));
    cc   = [cc(end-maxLag+1:end); cc(1:maxLag+1)];   % lags -maxLag .. +maxLag
    lags = (-maxLag:maxLag)';

    [peak, idx] = max(cc);
    lagS = lags(idx);
    if idx > 1 && idx < numel(cc)            % parabolic sub-sample refinement
        y1 = cc(idx-1); y2 = cc(idx); y3 = cc(idx+1);
        d = y1 - 2*y2 + y3;
        if d ~= 0
            lagS = lagS + 0.5*(y1 - y3)/d;
        end
    end
    dt = lagS / Fs;
end
