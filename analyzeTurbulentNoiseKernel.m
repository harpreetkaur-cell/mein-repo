% Kernel noise model for the combustion noise of the unforced turbulent BRS flame
%
% Without forcing q = epsilon (combustion noise). The covariance of q is given
% directly by a stationary kernel:
%   q ~ N(0, Sigma),  Sigma_ij = k(t_i - t_j)
%
% Candidate kernels (few parameters):
%   1: Matern(3/2)                   sigma^2, l                     (2 parameters)
%      one low-pass with slope f^-4, as the PSD of the noise at high f
%   2: Matern(3/2) + Matern(3/2)     sigma_1^2, l_1, sigma_2^2, l_2  (4 parameters)
%      fast part (steep drop of the AC) + slow part (long tail of the AC)
% Zimmermann's Matern x cos (Eq. 17) is not used: the noise has no peak and its
% AC does not oscillate (a fit gave f_c ~ 70 Hz and a lower evidence). A high-pass (Zimmermann Eq. 19) is not used: the PSD of the noise rises
% towards low f and the AC is positive over ~1 T_c.
%
% Data: 5 runs, down-sampled as the forced data (runInferencelowDS, analyzeTurbulentForcedKernel):
% dt = 1e-4 s, integer factor fix(fs*dt) and safeResample as in src/prepareSignals,
% the first nPoints = 1572 down-sampled points (same number as for the forced data).
% The down-sampling (resample, as in src/prepareSignals) applies an anti-aliasing
% low-pass |H_aa|^2 to the data. It is a known filter without free parameters and
% is included in the kernel model:  k_DS(tau) = int P_kernel(f) |H_aa(f)|^2 cos(2 pi f tau) df
% Evidence: Laplace approximation over the log kernel parameters with a
% broad Gaussian prior (std 2 in log units), so that more parameters are penalized.
%
% Figure 1: PSD of q and of the kernel models
% Figure 2: AC of q and of the kernel models

%% Load data (see concatTurbulentUnforced)
rawQ = readmatrix('data/BRS_unforced/heatRelease.csv');
t  = rawQ(:,1);
Q  = rawQ(:,2);
fs = 1/mean(diff(t));
T_c = 4.4e-3;                          % convective time scale of the BRS burner (Yoko)

%% Settings
tRestart = [0 0.055 0.11 0.16 0.21 t(end)];   % restarts of the LES
tSkip    = 2e-3;                       % discarded after each restart
dtDS     = 1e-4;                       % sampling time of the coloured noise inference (as forced data)
nPoints  = 1572;                       % number of down-sampled points (as forced data)
nWelch   = 192;                        % Welch segment length on the down-sampled data
                                       % (same frequency resolution as 64 at dt = 3e-4 s)
lagMax   = 3;                          % maximum lag of the AC in units of T_c
priorStd = 2;                          % prior std of the log kernel parameters
modelNames = {'Matern', 'Matern + Matern'};

%% Down-sample each run (as the forced data in src/prepareSignals)
nRun = numel(tRestart) - 1;
keep = false(size(t));
for r = 1:nRun
    keep(t > tRestart(r) + tSkip & t <= tRestart(r+1)) = true;
end
q = (Q - mean(Q(keep)))/mean(Q(keep));

factor = fix(fs*dtDS);                 % integer factor as in src/prepareSignals
dtDS = factor/fs;                      % effective sampling time after down-sampling
runs = cell(1, nRun);
nLeft = nPoints;
for r = 1:nRun
    idx = t > tRestart(r) + tSkip & t <= tRestart(r+1);
    y = safeResample(q(idx), factor);  % as in src/prepareSignals
    y = y(1:min(numel(y), nLeft));     % keep the first nPoints points in total
    nLeft = nLeft - numel(y);
    runs{r} = y - mean(y);
end
runs = runs(~cellfun(@isempty, runs));
nRun = numel(runs);

% anti-aliasing filter of the down-sampling (resample with P = 100, Q = 100*factor)
P = 100;
[~, bAA] = resample(zeros(1000, 1), P, P*factor);
pRed = P/gcd(P, P*factor);             % resample reduces P/Q, the filter runs at pRed*fs
v = var(vertcat(runs{:}));

% frequency grid and anti-aliasing filter for the kernel covariance
nMax = max(cellfun(@numel, runs));
df = 0.5;
fInt = (df/2:df:3/(2*dtDS))';                     % up to 3x the Nyquist frequency
Haa2 = abs(freqz(bAA, 1, fInt, pRed*fs)).^2;
grid.weight = Haa2*df;
grid.f = fInt;
grid.cosMat = cos(2*pi*fInt*(0:nMax-1)*dtDS);      % lags of the longest run

%% Kernel fits and evidence
% prior means of the log parameters and start values
thRef = {log([v; T_c/4]), ...
         log([v/2; T_c/10; v/2; T_c])};
starts = {thRef{1}, ...
          [thRef{2}, log([v/2; T_c/20; v/2; 2*T_c]), log([0.8*v; T_c/6; 0.2*v; T_c/2])]};
opts = optimset('Display', 'off', 'TolX', 1e-6, 'TolFun', 1e-6, 'MaxFunEvals', 1e4, 'MaxIter', 1e4);
nModel = numel(modelNames);
thK   = cell(1, nModel);
logEvK = nan(1, nModel);
for model = 1:nModel
    nlp = @(th) -logPosterior(th, model, runs, grid, thRef{model}, priorStd);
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

% kernel parameters for the noise prior of the forced data (analyzeTurbulentForcedKernel)
save('local/turbulentNoiseKernel.mat', 'thK', 'logEvK', 'modelNames', 'dtDS', 'nPoints');

%% PSD and AC of the data and of the models
win = blackmanharris(nWelch);
nOverlap = round(0.661*nWelch);
Pqq = 0;
nSeg = 0;
for r = 1:nRun
    if numel(runs{r}) < nWelch, continue; end   % run too short for one Welch segment
                                                % (still used in the kernel likelihood)
    [Pr, f] = pwelch(runs{r}, win, nOverlap, nWelch, 1/dtDS);
    K = floor((numel(runs{r}) - nOverlap)/(nWelch - nOverlap));
    Pqq = Pqq + K*Pr;
    nSeg = nSeg + K;
end
Pqq = Pqq/nSeg;
PqqCI = Pqq .* (2*nSeg ./ chi2inv([0.975 0.025], 2*nSeg));

% model PSD of the sampled process from its autocovariance
kLong = (0:round(20*T_c/dtDS))';
gridLong = grid;
gridLong.cosMat = cos(2*pi*fInt*kLong'*dtDS);
PK = zeros(numel(f), nModel);
for model = 1:nModel
    c = kernelCovDS(thK{model}, model, gridLong);
    PK(:,model) = 2*dtDS*(c(1) + 2*cos(2*pi*f*dtDS*kLong(2:end)')*c(2:end));
end

nLag = round(lagMax*T_c/dtDS);
lags = (0:nLag)';
acq = acAverage(runs, nLag);
acK = zeros(nLag+1, nModel);
for model = 1:nModel
    c = kernelCovDS(thK{model}, model, grid);
    acK(:,model) = c(1:nLag+1)/c(1);
end

%% Plots
grey   = [0.75 0.75 0.75];
colK   = [0.10 0.10 0.85; 0.00 0.60 0.00];
nameK = cell(1, nModel);
for model = 1:nModel
    p = exp(thK{model});
    switch model
        case 1, nameK{1} = sprintf('Matern: \\sigma^2 = %.1e, l = %.2f T_c', p(1), p(2)/T_c);
        case 2, nameK{2} = sprintf('Matern + Matern: \\sigma_1^2 = %.1e, l_1 = %.2f T_c, \\sigma_2^2 = %.1e, l_2 = %.2f T_c', ...
                p(1), p(2)/T_c, p(3), p(4)/T_c);
    end
end

% PSD
figure(1); clf
ok = f > 0;
fill([f(ok); flipud(f(ok))], [PqqCI(ok,1); flipud(PqqCI(ok,2))], grey, 'faceAlpha', 0.6, 'edgeColor', 'none'); hold on
p0 = loglog(f(ok), Pqq(ok), 'k', 'lineWidth', 1.2);
pK = gobjects(1, nModel);
for model = 1:nModel
    pK(model) = loglog(f(ok), PK(ok,model), 'color', colK(model,:), 'lineWidth', 1.5);
end
set(gca, 'xScale', 'log', 'yScale', 'log');
xlabel('f [Hz]'); ylabel('PSD [Hz^{-1}]'); xlim([f(2) 1/(2*dtDS)]); grid on
legend([p0 pK], [{'q (combustion noise)'}, nameK], 'location', 'southwest', 'fontSize', 7)

% AC
figure(2); clf
p0 = plot(lags*dtDS/T_c, acq, 'k', 'lineWidth', 1.2); hold on
for model = 1:nModel
    pK(model) = plot(lags*dtDS/T_c, acK(:,model), 'color', colK(model,:), 'lineWidth', 1.5);
end
yline(0, 'k:');
xlabel('\tau/T_c [-]'); ylabel('AC [-]'); xlim([0 lagMax]); ylim([-0.4 1]); grid on
legend([p0 pK], [{'q (combustion noise)'}, modelNames], 'location', 'northeast')

function c = kernelCovDS(th, model, grid)
    % Autocovariance of the down-sampled kernel process at the lags of grid.cosMat:
    % c(tau) = int P_kernel(f) |H_aa(f)|^2 cos(2 pi f tau) df
    c = grid.cosMat' * (kernelPSD(grid.f, th, model) .* grid.weight);
end

function P = kernelPSD(f, th, model)
    % One-sided PSD [1/Hz] of the kernel for the log parameters th.
    p = exp(th);
    switch model
        case 1, P = maternPSD(f, p(1), p(2));
        case 2, P = maternPSD(f, p(1), p(2)) + maternPSD(f, p(3), p(4));
    end
end

function P = maternPSD(f, s2, l)
    % One-sided PSD [1/Hz] of the Matern(3/2) kernel s2*(1 + sqrt(3)|tau|/l)*exp(-sqrt(3)|tau|/l).
    lam = sqrt(3)/l;
    w = 2*pi*f;
    P = 2*s2*4*lam^3 ./ (lam^2 + w.^2).^2;
end

function lp = logPosterior(th, model, runs, grid, thRef, priorStd)
    % Gaussian log likelihood of all runs + log prior of the log parameters.
    c = kernelCovDS(th, model, grid);
    [R, flag] = chol(toeplitz(c));          % leading blocks of R belong to shorter runs
    if flag > 0, lp = -inf; return; end
    logL = 0;
    for r = 1:numel(runs)
        x = runs{r};
        n = numel(x);
        z = R(1:n, 1:n)' \ x;
        logL = logL - 0.5*(n*log(2*pi) + 2*sum(log(diag(R(1:n, 1:n)))) + z'*z);
    end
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

function ac = acAverage(runs, nLag)
    % Autocorrelation averaged over the runs, weighted by their length.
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

function x_rs = safeResample(x, rs_factor)
    % Resample with symmetric edge padding to reduce boundary artifacts
    % (copy of safeResample in src/prepareSignals).
    P = 100;
    Q = P*rs_factor;
    x = x(:);
    N = length(x);
    l = floor(N*P/Q)+1;
    idx = l:ceil(N*P/Q)+l-1;
    xx = [repmat(x(1,:),N,1); x ; repmat(x(end,:),N,1)];
    x_rs = resample(xx,P,Q);
    x_rs = x_rs(idx);
end
