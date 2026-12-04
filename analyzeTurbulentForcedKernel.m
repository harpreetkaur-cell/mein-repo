% Kernel analysis of the residual of the forced turbulent BRS data
% (preparation of the coloured noise model in calculateCost)
% -- low down-sampling: Delta t = 0.1 ms instead of 0.3 ms --
%
% Same analysis and figures as for Delta t = 0.3 ms, but on the finer grid of the
% sampling test (see runInferencelowDS, analyzeSamplingCorrelation):
%   - same number of data points as with Delta t = 0.3 ms on the full record,
%     i.e. only the first part of the record (nRef points with Delta t = 0.1 ms)
%   - the Bayesian inference is run on this first part with Delta t = 0.1 ms
%   - common data range: all model orders (1:5) are ranked on the same valid range,
%     and the residual below uses this same range
%
% The Bayesian inference (white noise, inferred Ce) gives h_Gauss. Its residual
% on the down-sampled grid of the inference (as in calculateCost),
%   r = q - h_Gauss * u,
% contains combustion noise and model error. Here it is checked which kernel
% describes r, so that later Ce*I can be replaced by Ce * K.
%
% Candidate kernels (at most 5 parameters):
%   1: Matern(3/2), l from the unforced data      sigma^2                       (1 parameter)
%      = combustion noise with the shape of the unforced data (noise prior)
%   2: Matern(3/2), l free                        sigma^2, l                    (2 parameters)
%   3: Matern(3/2) x cos                          sigma^2, l, f_c               (3 parameters)
%      one peak (Zimmermann Eq. 17, without high-pass)
%   4: Matern(3/2) with l from the unforced data  sigma_1^2, sigma_2^2, l_2, f_c (4 parameters)
%      + Matern(3/2) x cos
%      combustion noise + a separate peak for the model error
%   5: Zimmermann kernel: Matern(3/2) x cos       sigma^2, l, f_c, f_HP         (4 parameters)
%      with first-order high-pass (Zimmermann et al. 2026, Eq. 17-19):
%      S = S_Matern x cos(f) * f^2/(f^2 + f_HP^2)
%   6: Matern(3/2) + Matern(3/2) x cos            sigma_1^2, l_1, sigma_2^2, l_2, f_c (5 parameters)
%      broadband part with free length scale + a separate peak
%   7: Matern(3/2), l from the unforced data      sigma_1^2, sigma_2^2, l_2, f_c, f_HP (5 parameters)
%      + Zimmermann kernel
%
% Figures 1 and 2 show the Matern kernel (2), the Zimmermann kernel (5) and the
% kernel with the highest evidence among the other candidates.
%
% The down-sampling of the inference (resample in src/prepareSignals) applies an
% anti-aliasing low-pass |H_aa|^2 to the data. It is included in the kernel model
% (no free parameters), as in analyzeTurbulentNoiseKernel.
% Evidence: Laplace approximation over the log kernel parameters with a broad
% Gaussian prior (std 2 in log units). The pulse parameters are kept at the
% posterior of the white-noise inference.
%
% Figure 1: PSD of the residual q_data - q_BI and of the kernels
% Figure 2: AC of the residual q_data - q_BI and of the kernels

%% Load data
ptd = 'data/BRS_EderSilva23/';
T_c = 50e-3/11.3;                      % convective time scale (4.4 ms)

raw = load(sprintf('%sdata_raw_incomp.mat', ptd));
z = raw.data_raw_incomp;
u_full = (z.u - mean(z.u))/mean(z.u);
q_full = (z.y - mean(z.y))/mean(z.y);
fs = 1/z.Ts;
t_full = (0:numel(u_full)-1)'/fs;

%% Settings
config = loadDefaultConfig();
config.preproc.DSmode = 'rate';
config.inference.dataVariance = [];   % inferred Ce
config.model.commonDataRange = true;  % rank all model orders on the same data range
modelOrders = 1:5;

dtRef  = 3e-4;                         % reference sampling interval (full record)
dtFine = 1e-4;                         % sampling interval of this analysis

% same number of data points as with dtRef on the full record -> first part of the record
config.preproc.DSvalue = dtRef;
sigRef = prepareSignals(u_full, q_full, fs, 0, config);
nRef = sigRef.time_domain.coarse.n;               % number of points with dt = 0.3 ms
nRaw = min(numel(u_full), round(nRef*dtFine*fs)); % raw points that give nRef points with dt = 0.1 ms
u_fine = u_full(1:nRaw);
q_fine = q_full(1:nRaw);
t_fine = t_full(1:nRaw);
config.preproc.DSvalue = dtFine;

nWelch   = round(128*dtRef/dtFine);    % Welch segment length: same frequency resolution as for dt = 0.3 ms
lagMax   = 3;                          % maximum lag of the AC in units of T_c
priorStd = 2;                          % prior std of the log kernel parameters
modelNames = {'Matern (l unforced)', 'Matern', 'Matern x cos', 'Matern (l unforced) + Matern x cos', ...
              'Zimmermann (Matern x cos x HP)', 'Matern + Matern x cos', 'Matern (l unforced) + Zimmermann'};

%% White-noise inference on the first part (cached) and noise prior from the unforced data
cacheFile = sprintf('local/turbulentPosterior_rate%g_CeInferred_common_n%d.mat', dtFine, nRef);
if isfile(cacheFile)
    load(cacheFile, 'posterior', 'modelRanking');
else
    [~, posterior, modelRanking] = inferImpulseResponse(u_fine, q_fine, t_fine, T_c, ...
        modelOrders=modelOrders, config=config);
    save(cacheFile, 'posterior', 'modelRanking');
end
nPulse = numel(posterior.a)/3;
noise = load('local/turbulentNoiseKernel.mat');   % see analyzeTurbulentNoiseKernel
lUnf = exp(noise.thK{1}(2));                      % length scale of the combustion noise

%% Residual on the grid of the inference (as in calculateCost, common data range)
t_maxAll = zeros(size(modelOrders));
for j = 1:numel(modelOrders)
    [~, ~, ~, t_maxAll(j)] = generatePrior(modelOrders(j), T_c, config);
end
T_hCommon = max(t_maxAll) * T_c;
signals = prepareSignals(u_fine, q_fine, fs, T_hCommon, config);
sig = signals.time_domain.coarse;
h = calculateImpulseResponse(posterior.b, sig.t_h./T_c, T_c);
p = conv(sig.u, h, 'valid') .* sig.dt;
r = sig.q(sig.valid) - p;
r = r - mean(r);
dt = sig.dt;
n = numel(r);
v = var(r);

% anti-aliasing filter of the down-sampling (resample with P = 100, Q = 100*factor)
P = 100;
[~, bAA] = resample(zeros(1000, 1), P, P*sig.ds_factor);
df = 0.5;
fInt = (df/2:df:3/(2*dt))';                       % up to 3x the Nyquist frequency
pRed = P/gcd(P, P*sig.ds_factor);                 % resample reduces P/Q, the filter runs at pRed*fs
Haa2 = abs(freqz(bAA, 1, fInt, pRed*fs)).^2;
Haa2 = Haa2/Haa2(1);                              % unit gain at f = 0
grid.f = fInt;
grid.weight = Haa2*df;
grid.cosMat = cos(2*pi*fInt*(0:n-1)*dt);
grid.lUnf = lUnf;

%% Kernel fits and evidence
thRef = {log(v), ...
         log([v; lUnf]), ...
         log([v; T_c/4; 300]), ...
         log([0.7*v; 0.3*v; T_c/4; 650]), ...
         log([v; T_c/3; 3/(4*T_c); 0.2/(2*pi*T_c)]), ...       % Zimmermann Table 1 (tau_ref = T_c)
         log([0.7*v; T_c/4; 0.3*v; T_c/4; 650]), ...
         log([0.7*v; 0.3*v; T_c/4; 650; 0.2/(2*pi*T_c)])};
starts = {thRef{1}, ...
          [thRef{2}, log([v; T_c/2])], ...
          [thRef{3}, log([v; T_c/8; 600]), log([v; T_c/2; 150])], ...
          [thRef{4}, log([0.7*v; 0.3*v; T_c/8; 400]), log([0.7*v; 0.3*v; T_c/2; 900])], ...
          [thRef{5}, log([v; T_c/6; 600; 50]), log([v; T_c/4; 300; 150])], ...
          [thRef{6}, log([0.7*v; T_c/8; 0.3*v; T_c/8; 400]), log([0.7*v; T_c/2; 0.3*v; T_c/2; 900])], ...
          [thRef{7}, log([0.7*v; 0.3*v; T_c/8; 400; 50]), log([0.7*v; 0.3*v; T_c/2; 900; 150])]};
opts = optimset('Display', 'off', 'TolX', 1e-6, 'TolFun', 1e-6, 'MaxFunEvals', 1e4, 'MaxIter', 1e4);
nModel = numel(modelNames);
thK = cell(1, nModel);
logEvK = nan(1, nModel);
for model = 1:nModel
    nlp = @(th) -logPosterior(th, model, r, grid, thRef{model}, priorStd);
    best = inf;
    for j = 1:size(starts{model}, 2)
        [th, val] = fminsearch(nlp, starts{model}(:,j), opts);
        if val < best, best = val; thK{model} = th; end
    end
    H = numHessian(nlp, thK{model});
    [R, flag] = chol((H + H')/2);
    if flag == 0
        logEvK(model) = -best + 0.5*numel(thK{model})*log(2*pi) - sum(log(diag(R)));
    end
end

% noise correlation on the grid of the inference, for config.inference.noiseCorr
% (see analyzeTurbulentColouredNoise):
%   noiseCorr      best kernel (combustion noise + model error)
%   noiseCorrComb  combustion noise only (model 1, shape from the unforced data)
[~, kBest] = max(logEvK);
gridAll = grid;
gridAll.cosMat = cos(2*pi*fInt*(0:sig.n-1)*dt);
c = kernelCovDS(thK{kBest}, kBest, gridAll);
noiseCorr = c/c(1);
noiseModel = modelNames{kBest};
c = kernelCovDS(thK{1}, 1, gridAll);
noiseCorrComb = c/c(1);
save(sprintf('local/turbulentForcedNoiseCorr_dt%g_n%d.mat', dtFine, nRef), 'noiseCorr', 'noiseCorrComb', 'noiseModel', 'thK', 'logEvK', 'dt');

%% PSD and AC of the residual and of the kernels
win = blackmanharris(nWelch);
nOverlap = round(0.661*nWelch);
[Prr, f, PrrCI] = pwelch(r, win, nOverlap, nWelch, 1/dt, 'ConfidenceLevel', 0.95);

% kernel PSD on the down-sampled grid, directly in the frequency domain
% (|H_aa|^2 and folding of the alias frequencies; no truncation of the lags,
% which matters for the long tail of the high-pass in the Zimmermann kernel)
PK = zeros(numel(f), nModel);
for model = 1:nModel
    PK(:,model) = kernelPSDds(thK{model}, model, f, grid, dt);
end

nLag = round(lagMax*T_c/dt);
lags = (0:nLag)';
[acr, l] = xcorr(r, nLag, 'coeff');
acr = acr(l >= 0);
acK = zeros(nLag+1, nModel);
for model = 1:nModel
    c = kernelCovDS(thK{model}, model, grid);
    acK(:,model) = c(1:nLag+1)/c(1);
end

%% Plots
grey = [0.75 0.75 0.75];
nameK = cell(1, nModel);
for model = 1:nModel
    pp = exp(thK{model});
    switch model
        case 1, nameK{1} = sprintf('Matern (l unforced = %.2f T_c): \\sigma^2 = %.1e', lUnf/T_c, pp(1));
        case 2, nameK{2} = sprintf('Matern: \\sigma^2 = %.1e, l = %.2f T_c', pp(1), pp(2)/T_c);
        case 3, nameK{3} = sprintf('Matern x cos: \\sigma^2 = %.1e, l = %.2f T_c, f_c = %.0f Hz', pp(1), pp(2)/T_c, pp(3));
        case 4, nameK{4} = sprintf('Matern (l unforced) + Matern x cos: \\sigma_1^2 = %.1e, \\sigma_2^2 = %.1e, l_2 = %.2f T_c, f_c = %.0f Hz', ...
                pp(1), pp(2), pp(3)/T_c, pp(4));
        case 5, nameK{5} = sprintf('Zimmermann (Matern x cos x HP): \\sigma^2 = %.1e, l = %.2f T_c, f_c = %.0f Hz, f_{HP} = %.0f Hz', ...
                pp(1), pp(2)/T_c, pp(3), pp(4));
        case 6, nameK{6} = sprintf('Matern + Matern x cos: \\sigma_1^2 = %.1e, l_1 = %.2f T_c, \\sigma_2^2 = %.1e, l_2 = %.2f T_c, f_c = %.0f Hz', ...
                pp(1), pp(2)/T_c, pp(3), pp(4)/T_c, pp(5));
        case 7, nameK{7} = sprintf('Matern (l unforced) + Zimmermann: \\sigma_1^2 = %.1e, \\sigma_2^2 = %.1e, l_2 = %.2f T_c, f_c = %.0f Hz, f_{HP} = %.0f Hz', ...
                pp(1), pp(2), pp(3)/T_c, pp(4), pp(5));
    end
end

% evidence of all candidates (relative to the best one)
fprintf('\nKernel evidence (log, relative to the best candidate):\n');
for model = 1:nModel
    fprintf('  %-40s %d par.  %9.2f\n', modelNames{model}, numel(thK{model}), logEvK(model) - max(logEvK));
end

% plotted kernels: Matern, Zimmermann and the best of the other candidates
kMat = 2;
kZim = 5;
others = setdiff(1:nModel, [kMat kZim]);
[~, j] = max(logEvK(others));
kFit = others(j);
kPlot = [kMat kZim kFit];
colP  = [0.10 0.10 0.85; 0.85 0.10 0.10; 0.00 0.60 0.20];
nameP = nameK(kPlot);
nameP{3} = ['best fit: ' nameP{3}];
for j = 1:3
    nameP{j} = sprintf('%s  (\\Delta log Ev = %.1f)', nameP{j}, logEvK(kPlot(j)) - max(logEvK));
end
resName = sprintf('q_{data} - q_{BI} (%d pulses)', nPulse);

% PSD
figure(1); clf
ok = f > 0;
fill([f(ok); flipud(f(ok))], [PrrCI(ok,1); flipud(PrrCI(ok,2))], grey, 'faceAlpha', 0.6, 'edgeColor', 'none'); hold on
p0 = loglog(f(ok), Prr(ok), 'k', 'lineWidth', 1.2);
pK = gobjects(1, 3);
for j = 1:3
    pK(j) = loglog(f(ok), PK(ok,kPlot(j)), 'color', colP(j,:), 'lineWidth', 1.5);
end
set(gca, 'xScale', 'log', 'yScale', 'log');
xlabel('f [Hz]'); ylabel('PSD [Hz^{-1}]'); xlim([f(2) 1/(2*dt)]); grid on
legend([p0 pK], [{resName}, nameP], 'location', 'southwest', 'fontSize', 7)
title(sprintf('\\Delta t = %.1f ms, n = %d (first %.3f s)', dtFine*1e3, nRef, nRaw/fs))

% AC
figure(2); clf
p0 = plot(lags*dt/T_c, acr, 'k', 'lineWidth', 1.2); hold on
for j = 1:3
    pK(j) = plot(lags*dt/T_c, acK(:,kPlot(j)), 'color', colP(j,:), 'lineWidth', 1.5);
end
yline(0, 'k:');
xlabel('\tau/T_c [-]'); ylabel('AC [-]'); xlim([0 lagMax]); ylim([-0.4 1]); grid on
legend([p0 pK], [{resName}, modelNames(kPlot(1:2)), {['best fit: ' modelNames{kFit}]}], 'location', 'northeast')
title(sprintf('\\Delta t = %.1f ms, n = %d (first %.3f s)', dtFine*1e3, nRef, nRaw/fs))

function c = kernelCovDS(th, model, grid)
    % Autocovariance of the down-sampled kernel process at the lags of grid.cosMat:
    % c(tau) = int P_kernel(f) |H_aa(f)|^2 cos(2 pi f tau) df
    c = grid.cosMat' * (kernelPSD(grid.f, th, model, grid.lUnf) .* grid.weight);
end

function P = kernelPSD(f, th, model, lUnf)
    % One-sided PSD [1/Hz] of the kernel for the log parameters th.
    p = exp(th);
    switch model
        case 1, P = maternCosPSD(f, p(1), lUnf, 0);
        case 2, P = maternCosPSD(f, p(1), p(2), 0);
        case 3, P = maternCosPSD(f, p(1), p(2), p(3));
        case 4, P = maternCosPSD(f, p(1), lUnf, 0) + maternCosPSD(f, p(2), p(3), p(4));
        case 5, P = maternCosPSD(f, p(1), p(2), p(3)) .* highPass2(f, p(4));
        case 6, P = maternCosPSD(f, p(1), p(2), 0) + maternCosPSD(f, p(3), p(4), p(5));
        case 7, P = maternCosPSD(f, p(1), lUnf, 0) + maternCosPSD(f, p(2), p(3), p(4)) .* highPass2(f, p(5));
    end
end

function P = kernelPSDds(th, model, f, grid, dt)
    % One-sided PSD [1/Hz] of the down-sampled kernel process at f in [0, 1/(2 dt)]:
    % P_kernel(f) |H_aa(f)|^2 plus the aliases f +- k/dt up to the end of grid.f.
    Haa2 = @(x) interp1([0; grid.f], [1; grid.weight/(grid.f(2) - grid.f(1))], x, 'linear', 0);
    Pc = @(x) kernelPSD(x, th, model, grid.lUnf) .* Haa2(x);
    fMax = grid.f(end);
    P = Pc(f);
    for k = 1:ceil(fMax*dt)
        P = P + Pc(k/dt - f) + Pc(k/dt + f);
    end
end

function G = highPass2(f, fHP)
    % |H(j omega)|^2 of the first-order high-pass H(s) = s/(s + omega_HP) (Zimmermann Eq. 18/19)
    G = f.^2 ./ (f.^2 + fHP^2);
end

function P = maternCosPSD(f, s2, l, fc)
    % One-sided PSD [1/Hz] of s2*(1 + sqrt(3)|tau|/l)*exp(-sqrt(3)|tau|/l)*cos(2*pi*fc*tau).
    lam = sqrt(3)/l;
    S = @(w) 4*lam^3 ./ (lam^2 + w.^2).^2;      % Matern(3/2) with unit variance
    w  = 2*pi*f;
    wc = 2*pi*fc;
    P = 2*s2*0.5*(S(w - wc) + S(w + wc));       % x cos(omega_c tau) shifts the spectrum
end

function lp = logPosterior(th, model, r, grid, thRef, priorStd)
    % Gaussian log likelihood of the residual + log prior of the log parameters.
    c = kernelCovDS(th, model, grid);
    [R, flag] = chol(toeplitz(c));
    if flag > 0, lp = -inf; return; end
    z = R' \ r;
    n = numel(r);
    logL = -0.5*(n*log(2*pi) + 2*sum(log(diag(R))) + z'*z);
    d = th(:) - thRef(:);
    logPrior = -0.5*numel(d)*log(2*pi*priorStd^2) - (d'*d)/(2*priorStd^2);
    lp = logL + logPrior;
end

function H = numHessian(fun, x)
    % Central finite-difference Hessian.
    n = numel(x);
    h = 1e-4*max(1, abs(x));
    H = zeros(n);
    f0 = fun(x);
    for i = 1:n
        ei = zeros(n,1); ei(i) = h(i);
        H(i,i) = (fun(x+ei) - 2*f0 + fun(x-ei))/h(i)^2;
        for j = i+1:n
            ej = zeros(n,1); ej(j) = h(j);
            H(i,j) = (fun(x+ei+ej) - fun(x+ei-ej) - fun(x-ei+ej) + fun(x-ei-ej))/(4*h(i)*h(j));
            H(j,i) = H(i,j);
        end
    end
end
