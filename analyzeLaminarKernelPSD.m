% PSD of the kernel part of the laminar data
%   q_CFD = q_BI + q_kernel,  q_BI = h_Gauss * u
%
% Figure 1: PSD of q from the data, of the Bayesian model prediction q_BI
%           and of the kernel part q_kernel = q - q_BI
% Figure 2: AC and PSD of q_kernel with the fitted high-pass x low-pass kernel

%% Load data
ptd = 'data/Laminar/';
T_c = 4.5e-3;

rawQ = readmatrix(sprintf('%sheatRelease.csv',ptd));
rawU = readmatrix(sprintf('%svelocityRef1.csv',ptd));
t_full = rawU(:,1);
u_full = (rawU(:,2) - mean(rawU(:,2)))/mean(rawU(:,2));
q_full = (rawQ(:,2) - mean(rawQ(:,2)))/mean(rawQ(:,2));

fs = 1/mean(diff(t_full));

%% Settings
config = loadDefaultConfig();
config.preproc.DSmode = 'rate';
config.preproc.DSvalue = 3e-4;
config.inference.dataVariance = [];   % [] = infer Ce by maximizing the marginal likelihood, or fix it, e.g. 1e-5

nWelch = 2^15;       % Welch segment length -> df = fs/nWelch ~ 30 Hz

%% Gaussian pulse model (cached, see analyzeLaminarSpectra)
if isempty(config.inference.dataVariance)
    ceTag = '_CeInferred';
else
    ceTag = '';
end
cacheFile = sprintf('local/laminarPosterior_%s%g%s.mat', config.preproc.DSmode, config.preproc.DSvalue, ceTag);
load(cacheFile, 'posterior');
nPulse = numel(posterior.a)/3;

%% Step 1: q_BI and q_kernel in the time domain
[~, ~, ~, t_max] = generatePrior(nPulse, T_c, config);
t_h = (0:ceil(t_max*T_c*fs))'/fs;
hBI = calculateImpulseResponse(posterior.b, t_h./T_c, T_c);
qBI = fftfilt(hBI/fs, u_full);          % q_BI = h_Gauss * u

valid = numel(t_h):numel(u_full);       % skip the start-up of the convolution
q  = q_full(valid);
qBI = qBI(valid);
qK = q - qBI;                           % q_kernel

%% PSDs (Welch, 4-term Blackman-Harris, 66.1% overlap, 95% CI)
win = blackmanharris(nWelch);
nOverlap = round(0.661*nWelch);
[Pqq, f, PqqCI] = pwelch(q,   win, nOverlap, nWelch, fs, 'ConfidenceLevel', 0.95);
[Pbb, ~, PbbCI] = pwelch(qBI, win, nOverlap, nWelch, fs, 'ConfidenceLevel', 0.95);
[Pkk, ~, PkkCI] = pwelch(qK,  win, nOverlap, nWelch, fs, 'ConfidenceLevel', 0.95);

% cutoff frequency of the forcing signal (99.9% of its energy)
Puu = pwelch(u_full, win, nOverlap, nWelch, fs);
f_cut = f(find(cumsum(Puu)/sum(Puu) >= 0.999, 1, 'first'));

%% Step 2: kernel fitted to q_kernel (simple filters, no turbulence kernel)
% The laminar data have no combustion noise, q_kernel is model error. Its PSD is
% described by white noise through a high-pass and a low-pass:
%   P(f) = A * |H_HP(f)|^2 * |H_LP(f)|^2
%   high-pass, 1st order: |H_HP|^2 = (f/f_HP)^2 / (1 + (f/f_HP)^2)    (cf. Zimmermann Eq. 19)
%   low-pass,  2nd order: |H_LP|^2 = 1 / (1 + (f/f_LP)^2)^2           (slope f^-4 as q_kernel)
% Parameters: the two cutoff frequencies f_HP, f_LP, plus the amplitude A as for
% every kernel (sigma^2 = integral of P).
% Fitted with the Whittle likelihood (Zimmermann Eq. 20) up to the cutoff
% frequency of the forcing f_cut (above, q_kernel drops with u).
fitBins = f > 0 & f <= f_cut;
opts = optimset('Display', 'off', 'MaxFunEvals', 4e4, 'MaxIter', 4e4, 'TolX', 1e-8, 'TolFun', 1e-8);
whittle = @(th) sum(log(kernelPSD(f(fitBins), th)) + Pkk(fitBins)./kernelPSD(f(fitBins), th));
starts = log([repmat(median(Pkk(f > 0 & f < 300)), 1, 3); 10 50 200; 400 400 400]);   % [A; f_HP; f_LP]
best = inf;
for j = 1:size(starts, 2)               % a few starts for the high-pass
    [th, val] = fminsearch(whittle, starts(:,j), opts);
    if val < best, best = val; thK = th; end
end

% autocorrelation of q_kernel and of the kernels (inverse Fourier transform of the PSD)
lagMax = 3;                             % in units of T_c
nLag = round(lagMax*T_c*fs);
[acK, lags] = xcorr(qK, nLag, 'coeff');
acK = acK(lags >= 0);
tLag = (0:nLag)'/fs;
tAC = linspace(0, lagMax*T_c, 300)';
fInt = (0:1:5e4)';                      % frequency grid for the inverse transform
Pint = kernelPSD(fInt, thK);
acModel = cos(2*pi*tAC*fInt') * Pint / sum(Pint);
sigma2K = sum(Pint)*(fInt(2) - fInt(1));   % variance of the kernel

%% Plots
red   = [0.85 0.10 0.10];
blue  = [0.10 0.10 0.85];
grey  = [0.75 0.75 0.75];
fLim = [20 1e4];
ok = f > 0;

figure(1); clf
patchCI(f(ok), PqqCI(ok,:), grey); hold on
patchCI(f(ok), PbbCI(ok,:), red);
patchCI(f(ok), PkkCI(ok,:), blue);
p1 = loglog(f(ok), Pqq(ok), 'k', 'lineWidth', 1);
p2 = loglog(f(ok), Pbb(ok), 'color', red,  'lineWidth', 1.2);
p3 = loglog(f(ok), Pkk(ok), 'color', blue, 'lineWidth', 1.2);
set(gca, 'xScale', 'log', 'yScale', 'log');
xlabel('f [Hz]'); ylabel('PSD [Hz^{-1}]'); xlim(fLim); ylim([1e-18 1e-4]); grid on
legend([p1 p2 p3], 'q_{CFD} (data)', sprintf('q_{BI} (%d Gaussian pulses)', nPulse), ...
    'q_{kernel} = q_{CFD} - q_{BI}', 'location', 'southwest')

% Kernel fit: AC (top) and PSD (bottom)
p = exp(thK);
parText = sprintf('HP x LP: f_{HP} = %.0f Hz, f_{LP} = %.0f Hz, \\sigma^2 = %.1e', p(2), p(3), sigma2K);
figure(2); clf
subplot(2, 1, 1)
plot(tLag/T_c, acK, 'color', blue, 'lineWidth', 1.2); hold on
plot(tAC/T_c, acModel, 'color', red, 'lineWidth', 1.5);
yline(0, 'k:');
xlabel('\tau/T_c [-]'); ylabel('AC [-]'); xlim([0 lagMax]); ylim([-0.6 1]); grid on

subplot(2, 1, 2)
patchCI(f(ok), PkkCI(ok,:), blue); hold on
p1 = loglog(f(ok), Pkk(ok), 'color', blue, 'lineWidth', 1.2);
p2 = loglog(f(ok), kernelPSD(f(ok), thK), 'color', red, 'lineWidth', 1.5);
xline(f_cut, 'k--');
set(gca, 'xScale', 'log', 'yScale', 'log');
xlabel('f [Hz]'); ylabel('PSD [Hz^{-1}]'); xlim(fLim); ylim([1e-14 1e-7]); grid on
legend([p1 p2], 'q_{kernel}', parText, 'location', 'southwest')

function P = kernelPSD(f, th)
    % One-sided PSD [1/Hz] of white noise through a 1st-order high-pass and a
    % 2nd-order low-pass, th = log [A; f_HP; f_LP].
    p = exp(th);
    x = (f/p(2)).^2;
    P = p(1) * x./(1 + x) ./ (1 + (f/p(3)).^2).^2;
end

function patchCI(x, ci, colour)
    % Shaded confidence band between the two columns of ci.
    fill([x; flipud(x)], [ci(:,1); flipud(ci(:,2))], colour, 'faceAlpha', 0.3, 'edgeColor', 'none');
end
