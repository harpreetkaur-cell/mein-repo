% Bayesian FIR noise model G for the combustion noise of the unforced turbulent BRS flame
%   q = H*u + G*e,  e white noise with variance sigma_e^2   (cf. Box-Jenkins, Merk et al.)
% Without forcing H*u = 0, so q = G*e. G is a FIR filter (moving average, MA)
% with N coefficients g_0 = 1, g_1, ..., g_{N-1}:
%   q_k = e_k + g_1 e_{k-1} + ... + g_{N-1} e_{k-N+1}
% The model AC is exactly zero beyond N-1 lags.
%
% Bayesian inference as for the FIR of h (cf. analyzeLaminarFIR):
%   prior       g_1..g_{N-1} ~ N(0, sp^2 I)
%   likelihood  q ~ N(0, sigma_e^2 * Sigma_0(g)),  Sigma_0 Toeplitz with the MA autocovariance
%   evidence    Laplace approximation around the MAP of g, maximized over
%               both hyperparameters sigma_e^2 and sp (type-II maximum likelihood)
%   length N    fixed to N = 5 (best evidence of N = 2..12 in an earlier run)
%
% The data are down-sampled to the sampling time of the inference (dt = 3e-4 s).
% The 5 LES runs are treated as 5 independent records (restarts discarded).
%
% Figure 1: FIR coefficients g_k with 95% credible interval
% Figure 2: PSD of q and of the FIR noise model sigma_e^2 |G|^2
% Figure 3: AC of q and of the FIR noise model

%% Load data (see concatTurbulentUnforced)
rawQ = readmatrix('data/BRS_unforced/heatRelease.csv');
t  = rawQ(:,1);
Q  = rawQ(:,2);
fs = 1/mean(diff(t));
T_c = 4.4e-3;                          % convective time scale of the BRS burner (Yoko)

%% Settings
tRestart = [0 0.055 0.11 0.16 0.21 t(end)];   % restarts of the LES
tSkip    = 2e-3;                       % discarded after each restart
dtDS     = 3e-4;                       % sampling time of the inference
N        = 5;                          % number of FIR coefficients (incl. g_0)
nSamples = 2000;                       % posterior samples for the PSD band
nWelch   = 64;                         % Welch segment length on the down-sampled data
lagMax   = 3;                          % maximum lag of the AC in units of T_c
rng(1);

%% Down-sample each run
nRun = numel(tRestart) - 1;
keep = false(size(t));
for r = 1:nRun
    keep(t > tRestart(r) + tSkip & t <= tRestart(r+1)) = true;
end
q = (Q - mean(Q(keep)))/mean(Q(keep));

factor = round(dtDS*fs);
runs = cell(1, nRun);
for r = 1:nRun
    idx = t > tRestart(r) + tSkip & t <= tRestart(r+1);
    y = resample(q(idx), 1, factor);   % with anti-aliasing filter
    runs{r} = y - mean(y);
end

%% FIR coefficients and hyperparameters by the evidence
opts    = optimset('Display', 'off', 'TolX', 1e-6, 'TolFun', 1e-6, 'MaxFunEvals', 2e4, 'MaxIter', 2e4);
optsHyp = optimset('Display', 'off', 'TolX', 1e-2, 'TolFun', 1e-2);   % outer loop over the hyperparameters

% start values: maximum likelihood MA fit (invertible)
data = iddata(runs{1}, [], dtDS);
for r = 2:nRun, data = merge(data, iddata(runs{r}, [], dtDS)); end
m0 = armax(data, [0 N-1], armaxOptions('InitialCondition', 'zero'));
% warm start: each evaluation of the evidence starts at the last MAP of g
warm = containers.Map({'g'}, {m0.C(2:end)'});
% maximize the evidence over the hyperparameters [sigma_e^2; sp] (log scale)
% (shifted by 1 so that the initial simplex of fminsearch is not degenerate at log(sp) = 0)
lhp0 = log([m0.NoiseVariance; 1]) - 1;
negEv = @(x) -laplaceEvidence(warm, exp(lhp0(1) + x(1)), exp(lhp0(2) + x(2)), runs, opts);
lhp = lhp0 + fminsearch(negEv, [1; 1], optsHyp);
[logEv, P] = laplaceEvidence(warm, exp(lhp(1)), exp(lhp(2)), runs, opts);
P.sp = exp(lhp(2));
g  = [1; P.g];
gStd = [0; sqrt(diag(P.C))];
s2 = P.s2;

% result for the comparison with the kernel noise model (see analyzeTurbulentNoiseKernel)
if ~isfolder('local'); mkdir('local'); end
save('local/turbulentNoiseFIR.mat', 'g', 'gStd', 's2', 'N', 'P', 'logEv', 'dtDS');

%% PSD and AC of the data and of the model
win = blackmanharris(nWelch);
nOverlap = round(0.661*nWelch);
Pqq = 0;
nSeg = 0;
for r = 1:nRun
    [Pr, f] = pwelch(runs{r}, win, nOverlap, nWelch, 1/dtDS);
    K = floor((numel(runs{r}) - nOverlap)/(nWelch - nOverlap));
    Pqq = Pqq + K*Pr;
    nSeg = nSeg + K;
end
Pqq = Pqq/nSeg;
PqqCI = Pqq .* (2*nSeg ./ chi2inv([0.975 0.025], 2*nSeg));

E = exp(-1i*2*pi*f*dtDS*(0:N-1));
Pmod = 2*dtDS*s2*abs(E*g).^2;                       % one-sided PSD of G*e
gs = [ones(1, nSamples); P.g + chol(P.C, 'lower')*randn(N-1, nSamples)];
Ps = 2*dtDS*s2*abs(E*gs).^2;
PmodCI = quantile(Ps, [0.025 0.975], 2);

nLag = round(lagMax*T_c/dtDS);
lags = (0:nLag)';
acq = acAverage(runs, nLag);
c = maCov(g, nLag);
acMod = c/c(1);

%% Plots
red  = [0.85 0.10 0.10];
grey = [0.75 0.75 0.75];
name = sprintf('Bayesian FIR, N = %d', N);

% FIR coefficients with 95% credible interval
figure(1); clf
errorbar((0:N-1)*dtDS/T_c, g, 1.96*gStd, 'o', 'color', red, 'markerFaceColor', red, 'lineWidth', 1.2); hold on
yline(0, 'k:');
xlabel('t/T_c [-]'); ylabel('g_k [-]'); grid on
title(sprintf('\\sigma_e^2 = %.2e, \\sigma_p = %.2f', s2, P.sp))

% PSD
figure(2); clf
ok = f > 0;
fill([f(ok); flipud(f(ok))], [PqqCI(ok,1); flipud(PqqCI(ok,2))], grey, 'faceAlpha', 0.6, 'edgeColor', 'none'); hold on
fill([f(ok); flipud(f(ok))], [PmodCI(ok,1); flipud(PmodCI(ok,2))], red, 'faceAlpha', 0.25, 'edgeColor', 'none');
p1 = loglog(f(ok), Pqq(ok), 'k', 'lineWidth', 1.2);
p2 = loglog(f(ok), Pmod(ok), 'color', red, 'lineWidth', 1.5);
set(gca, 'xScale', 'log', 'yScale', 'log');
xlabel('f [Hz]'); ylabel('PSD [Hz^{-1}]'); xlim([f(2) 1/(2*dtDS)]); grid on
legend([p1 p2], 'q (combustion noise)', name, 'location', 'southwest')

% AC of data and model
figure(3); clf
p1 = plot(lags*dtDS/T_c, acq, 'k', 'lineWidth', 1.2); hold on
p2 = plot(lags*dtDS/T_c, acMod, 'color', red, 'lineWidth', 1.5);
yline(0, 'k:');
xlabel('\tau/T_c [-]'); ylabel('AC of q [-]'); xlim([0 lagMax]); ylim([-0.4 1]); grid on
legend([p1 p2], 'q (combustion noise)', name, 'location', 'northeast')

function [logEv, P] = laplaceEvidence(warm, s2, sp, runs, opts)
    % Laplace approximation of the log evidence of the MA model for the
    % hyperparameters s2 = sigma_e^2 and sp (prior width).
    % warm('g') holds the start of the MAP search and is updated with the MAP.
    nlp = @(gv) -logPosterior(gv, s2, sp, runs);
    gMAP = fminsearch(nlp, warm('g'), opts);
    H = numHessian(nlp, gMAP);
    H = (H + H')/2;
    [R, flag] = chol(H);
    if flag > 0
        logEv = -inf; P = struct('g', gMAP, 'C', eye(numel(gMAP)), 's2', NaN);
        return
    end
    warm('g') = gMAP;
    lp = logPosterior(gMAP, s2, sp, runs);
    nP = numel(gMAP);
    logEv = lp + 0.5*nP*log(2*pi) - sum(log(diag(R)));
    P.g = gMAP;
    P.C = R \ (R' \ eye(nP));
    P.s2 = s2;
end

function lp = logPosterior(gv, s2, sp, runs)
    % log likelihood of all runs for noise variance s2 + log prior of g_1..g_{N-1}
    g = [1; gv(:)];
    n = 0; quad = 0; logdet = 0;
    for r = 1:numel(runs)
        x = runs{r};
        c = maCov(g, numel(x)-1);
        [R, flag] = chol(toeplitz(c));
        if flag > 0, lp = -inf; return; end
        z = R' \ x;
        quad = quad + z'*z;
        logdet = logdet + 2*sum(log(diag(R)));
        n = n + numel(x);
    end
    logL = -0.5*(n*log(2*pi*s2) + logdet + quad/s2);
    logPrior = -0.5*numel(gv)*log(2*pi*sp^2) - (gv(:)'*gv(:))/(2*sp^2);
    lp = logL + logPrior;
end

function c = maCov(g, nLag)
    % Autocovariance of the MA process G*e with unit noise variance, lags 0..nLag.
    N = numel(g);
    c = zeros(nLag+1, 1);
    for k = 0:min(N-1, nLag)
        c(k+1) = g(1:N-k)'*g(1+k:N);
    end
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

function ac = acAverage(runs, nLag)
    % Autocorrelation averaged over the runs, weighted by their length.
    if ~iscell(runs), runs = {runs}; end
    ac = 0;
    n = 0;
    for r = 1:numel(runs)
        x = runs{r} - mean(runs{r});
        [c, l] = xcorr(x, nLag, 'coeff');
        ac = ac + numel(x)*c(l >= 0);
        n = n + numel(x);
    end
    ac = ac/n;
end
