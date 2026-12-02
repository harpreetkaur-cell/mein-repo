% Kernel analysis of the residual of the forced turbulent BRS data
% (preparation of the coloured noise model in calculateCost)
%
% The Bayesian inference (white noise, inferred Ce) gives h_Gauss. Its residual
% on the down-sampled grid of the inference (as in calculateCost),
%   r = q - h_Gauss * u,
% contains combustion noise and model error. Here it is checked which kernel
% describes r, so that later Ce*I can be replaced by sigma^2 * K.
%
% Candidate kernels (few parameters):
%   1: Matern(3/2), l from the unforced data      sigma^2                       (1 parameter)
%      = combustion noise with the shape of the unforced data (noise prior)
%   2: Matern(3/2), l free                        sigma^2, l                    (2 parameters)
%   3: Matern(3/2) x cos                          sigma^2, l, f_c               (3 parameters)
%      one peak (Zimmermann Eq. 17)
%   4: Matern(3/2) with l from the unforced data  sigma_1^2, sigma_2^2, l_2, f_c (4 parameters)
%      + Matern(3/2) x cos
%      combustion noise + a separate peak for the model error
%
% The down-sampling of the inference (resample in src/prepareSignals) applies an
% anti-aliasing low-pass |H_aa|^2 to the data. It is included in the kernel model
% (no free parameters), as in analyzeTurbulentNoiseKernel.
% Evidence: Laplace approximation over the log kernel parameters with a broad
% Gaussian prior (std 2 in log units). The pulse parameters are kept at the
% posterior of the white-noise inference.
%
% Model error: a Bayesian FIR (white noise, length chosen by the evidence) is
% used as reference for the true impulse response. The model error of the
% Gaussian pulses is delta_h = h_FIR - h_BI, its contribution to q is delta_h * u.
% Then r = delta_h * u + (combustion noise). A Matern x cos is fitted to
% delta_h * u; its values serve as model error part of the noise kernel.
% (delta_h also contains the estimation noise of the FIR, so delta_h * u is an
% upper estimate of the model error.)
%
% Figure 1: PSD of the residual r and of the kernels
% Figure 2: AC of the residual r and of the kernels
% Figure 3: impulse response h_FIR, h_BI and the model error delta_h
% Figure 4: PSD of the model error delta_h * u with a Matern x cos fitted to it

%% Load data
ptd = 'data/BRS_EderSilva23/';
T_c = 50e-3/11.3;                      % convective time scale (4.4 ms)

raw = load(sprintf('%sdata_raw_incomp.mat', ptd));
z = raw.data_raw_incomp;
u_full = (z.u - mean(z.u))/mean(z.u);
q_full = (z.y - mean(z.y))/mean(z.y);
fs = 1/z.Ts;

%% Settings
config = loadDefaultConfig();
config.preproc.DSmode = 'rate';
config.preproc.DSvalue = 3e-4;
config.inference.dataVariance = [];   % inferred Ce (cache of the white-noise inference)

nWelch   = 128;                        % Welch segment length on the down-sampled residual
lagMax   = 3;                          % maximum lag of the AC in units of T_c
priorStd = 2;                          % prior std of the log kernel parameters
modelNames = {'Matern (l unforced)', 'Matern', 'Matern x cos', 'Matern (l unforced) + Matern x cos'};

%% White-noise inference (cached) and noise prior from the unforced data
load('local/turbulentPosterior_rate0.0003_CeInferred.mat', 'posterior');
nPulse = numel(posterior.a)/3;
noise = load('local/turbulentNoiseKernel.mat');   % see analyzeTurbulentNoiseKernel
lUnf = exp(noise.thK{1}(2));                      % length scale of the combustion noise

%% Residual on the grid of the inference (as in calculateCost)
[~, ~, ~, t_max] = generatePrior(nPulse, T_c, config);
signals = prepareSignals(u_full, q_full, fs, t_max*T_c, config);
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
         log([0.7*v; 0.3*v; T_c/4; 650])};
starts = {thRef{1}, ...
          [thRef{2}, log([v; T_c/2])], ...
          [thRef{3}, log([v; T_c/8; 600]), log([v; T_c/2; 150])], ...
          [thRef{4}, log([0.7*v; 0.3*v; T_c/8; 400]), log([0.7*v; 0.3*v; T_c/2; 900])]};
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
save('local/turbulentForcedNoiseCorr.mat', 'noiseCorr', 'noiseCorrComb', 'noiseModel', 'thK', 'logEvK', 'dt');

%% PSD and AC of the residual and of the kernels
win = blackmanharris(nWelch);
nOverlap = round(0.661*nWelch);
[Prr, f, PrrCI] = pwelch(r, win, nOverlap, nWelch, 1/dt, 'ConfidenceLevel', 0.95);

kLong = (0:round(20*T_c/dt))';
gridLong = grid;
gridLong.cosMat = cos(2*pi*fInt*kLong'*dt);
PK = zeros(numel(f), nModel);
for model = 1:nModel
    c = kernelCovDS(thK{model}, model, gridLong);
    PK(:,model) = 2*dt*(c(1) + 2*cos(2*pi*f*dt*kLong(2:end)')*c(2:end));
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

%% FIR reference and model error delta_h = h_FIR - h_BI
T_IR = (1:0.25:5)*T_c;                 % candidate FIR lengths
nMax = round(max(T_IR)/dt) + 1;
k = (nMax:sig.n)';
X = zeros(numel(k), nMax);
for i = 1:nMax
    X(:,i) = sig.u(k-i+1) .* dt;
end
y = sig.q(k);
nCoef = round(T_IR/dt) + 1;
optsFIR = optimset('Display', 'off', 'TolX', 1e-8, 'TolFun', 1e-8, 'MaxFunEvals', 4000);
logMLfir = nan(size(T_IR));
thFIR = nan(2, numel(T_IR));
for j = 1:numel(T_IR)
    [thFIR(:,j), nlml] = fminsearch(@(th) firEvidence(th, X(:,1:nCoef(j)), y), ...
        log([max(abs(h)); 0.1*std(y)]), optsFIR);
    logMLfir(j) = -nlml;
end
[~, iBest] = max(logMLfir);
N = nCoef(iBest);
[~, hFIR, Cfir] = firEvidence(thFIR(:,iBest), X(:,1:N), y);

% common support of h_FIR and h_BI, model error delta_h
nh = numel(sig.t_h);
Lc = max(N, nh);
tC = (0:Lc-1)'*dt;
hBIc  = calculateImpulseResponse(posterior.b, tC./T_c, T_c);
hFIRc = [hFIR; zeros(Lc-N, 1)];
dh = hFIRc - hBIc;

% model error delta_h * u (where the convolution is complete)
k0 = max(Lc, nh);
eM = filter(dh*dt, 1, sig.u);
eM = eM(k0:end);
[PeM, ~, PeMCI] = pwelch(eM - mean(eM), win, nOverlap, nWelch, 1/dt, 'ConfidenceLevel', 0.95);

% Matern x cos fitted directly to the model error delta_h * u (Whittle, up to the
% cutoff frequency of u): values for the model error part of the noise kernel
Puu = pwelch(sig.u - mean(sig.u), win, nOverlap, nWelch, 1/dt);
f_cut = f(find(cumsum(Puu)/sum(Puu) >= 0.999, 1));
binsE = f > 0 & f <= f_cut;
nllE = @(th) whittleDS(th, gridLong, kLong, f, dt, PeM, binsE);
best = inf;
for fc0 = [450 600 750]
    for l0 = [0.5 1 2]*1e-3
        [th, val] = fminsearch(nllE, log([var(eM); l0; fc0]), optimset('Display', 'off', 'MaxFunEvals', 4000));
        if val < best, best = val; thE = th; end
    end
end
parE = exp(thE);                       % [sigma_2^2; l_2; f_c] of the model error
c = kernelCovDS(thE, 3, gridLong);
PmodErr = 2*dt*(c(1) + 2*cos(2*pi*f*dt*kLong(2:end)')*c(2:end));

%% Plots
grey = [0.75 0.75 0.75];
colK = [0.45 0.45 0.45; 0.10 0.10 0.85; 0.60 0.00 0.60; 0.85 0.10 0.10];
nameK = cell(1, nModel);
for model = 1:nModel
    pp = exp(thK{model});
    switch model
        case 1, nameK{1} = sprintf('Matern (l unforced = %.2f T_c): \\sigma^2 = %.1e', lUnf/T_c, pp(1));
        case 2, nameK{2} = sprintf('Matern: \\sigma^2 = %.1e, l = %.2f T_c', pp(1), pp(2)/T_c);
        case 3, nameK{3} = sprintf('Matern x cos: \\sigma^2 = %.1e, l = %.2f T_c, f_c = %.0f Hz', pp(1), pp(2)/T_c, pp(3));
        case 4, nameK{4} = sprintf('Matern (l unforced) + Matern x cos: \\sigma_1^2 = %.1e, \\sigma_2^2 = %.1e, l_2 = %.2f T_c, f_c = %.0f Hz', ...
                pp(1), pp(2), pp(3)/T_c, pp(4));
    end
end

% PSD
figure(1); clf
ok = f > 0;
fill([f(ok); flipud(f(ok))], [PrrCI(ok,1); flipud(PrrCI(ok,2))], grey, 'faceAlpha', 0.6, 'edgeColor', 'none'); hold on
p0 = loglog(f(ok), Prr(ok), 'k', 'lineWidth', 1.2);
pK = gobjects(1, nModel);
for model = 1:nModel
    pK(model) = loglog(f(ok), PK(ok,model), 'color', colK(model,:), 'lineWidth', 1.5);
end
set(gca, 'xScale', 'log', 'yScale', 'log');
xlabel('f [Hz]'); ylabel('PSD [Hz^{-1}]'); xlim([f(2) 1/(2*dt)]); grid on
legend([p0 pK], [{sprintf('residual r = q - h_{BI} * u (%d pulses)', nPulse)}, nameK], ...
    'location', 'southwest', 'fontSize', 7)

% AC
figure(2); clf
p0 = plot(lags*dt/T_c, acr, 'k', 'lineWidth', 1.2); hold on
for model = 1:nModel
    pK(model) = plot(lags*dt/T_c, acK(:,model), 'color', colK(model,:), 'lineWidth', 1.5);
end
yline(0, 'k:');
xlabel('\tau/T_c [-]'); ylabel('AC [-]'); xlim([0 lagMax]); ylim([-0.4 1]); grid on
legend([p0 pK], [{'residual r'}, modelNames], 'location', 'northeast')

% Impulse response: FIR, Gaussian pulses and model error
blue = [0.10 0.10 0.85];
red  = [0.85 0.10 0.10];
figure(3); clf
hStd = sqrt(diag(Cfir));
p1 = errorpatch((0:N-1)*dt/T_c, hFIR, 1.96*hStd, 1.96*hStd, 'color', blue); hold on
p2 = plot(tC/T_c, hBIc, 'color', red, 'lineWidth', 1.5);
p3 = plot(tC/T_c, dh, 'k', 'lineWidth', 1.2);
yline(0, 'k:');
xlabel('t/T_c [-]'); ylabel('h [s^{-1}]'); xlim([0 T_IR(iBest)/T_c + 0.5]); grid on
legend([p1 p2 p3], sprintf('h_{FIR} (T_{IR} = %.2f T_c)', T_IR(iBest)/T_c), ...
    sprintf('h_{BI} (%d Gaussian pulses)', nPulse), '\delta h = h_{FIR} - h_{BI}', 'location', 'northeast')

% PSD: model error and fitted Matern x cos
figure(4); clf
fill([f(ok); flipud(f(ok))], [PeMCI(ok,1); flipud(PeMCI(ok,2))], blue, 'faceAlpha', 0.2, 'edgeColor', 'none'); hold on
p1 = loglog(f(ok), PeM(ok), 'color', blue, 'lineWidth', 1.2);
p2 = loglog(f(ok), PmodErr(ok), '-.', 'color', blue, 'lineWidth', 1.5);
xline(f_cut, 'k:');
set(gca, 'xScale', 'log', 'yScale', 'log');
xlabel('f [Hz]'); ylabel('PSD [Hz^{-1}]'); xlim([f(2) 1/(2*dt)]); grid on
legend([p1 p2], '\delta h * u (model error)', ...
    sprintf('Matern x cos fit to \\delta h * u: \\sigma_2^2 = %.1e, l_2 = %.2f T_c, f_c = %.0f Hz', parE(1), parE(2)/T_c, parE(3)), ...
    'location', 'southwest', 'fontSize', 7)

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
    end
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

function v = whittleDS(th, gridLong, kLong, f, dt, Pd, bins)
    % Whittle negative log likelihood of the down-sampled Matern x cos kernel
    % (th = log [sigma^2; l; f_c]) for the Welch PSD Pd.
    c = kernelCovDS(th, 3, gridLong);
    P = 2*dt*(c(1) + 2*cos(2*pi*f*dt*kLong(2:end)')*c(2:end));
    v = sum(log(P(bins)) + Pd(bins)./P(bins));
end

function [nlml, m, C] = firEvidence(theta, X, y)
    % Negative log evidence of Bayesian linear regression y = X*h + e with
    % h ~ N(0, sp^2 I) and e ~ N(0, se^2 I), theta = log([sp; se]).
    sp2 = exp(2*theta(1));
    se2 = exp(2*theta(2));
    [n, N] = size(X);
    A = X'*X/se2 + eye(N)/sp2;
    R = chol(A);
    m = R \ (R' \ (X'*y/se2));
    res = y - X*m;
    nlml = 0.5*(n*log(2*pi*se2) + N*log(sp2) + 2*sum(log(diag(R))) ...
        + res'*res/se2 + m'*m/sp2);
    if nargout > 2
        C = R \ (R' \ eye(N));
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
