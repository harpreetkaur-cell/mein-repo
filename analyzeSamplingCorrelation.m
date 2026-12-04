% Correlation of the residual q_data - q_BI for different sampling intervals
%
% Before the sampling test (same number of data points, finer sampling) it is
% checked how strongly neighbouring time points of the residual are correlated.
% The impulse response of the white-noise inference (dt = 0.3 ms, cached) is a
% continuous function of time, so q_BI = h * u can be evaluated on both grids
% without a new inference. Both grids use the same time window of the record
% (the first tWindow seconds), so that only the sampling differs. By default
% tWindow is the record length of the sampling test (same number of points as
% dt = 0.3 ms on the full record, but with dt = 0.1 ms).
%
% If the residual were white noise, its autocorrelation (AC) would lie within
% the 95% band of white noise for all lags > 0. The more points lie outside,
% the more the coloured noise model is needed.
%
% Figure 1: AC of q_data - q_BI over the lag in ms (first 3 ms), for dt = 0.3 ms and 0.1 ms
% Figure 2: the same AC over the lag in data points, i.e. how strongly neighbouring
%           data points of the inference are correlated
%
% Before running, ensure that the src, utils and data folders are added to
% your path.

%% Load data
ptd  = 'data/BRS_EderSilva23/';

% System properties:
L_ref = 50e-3; % Flame length
V_ref = 11.3; % Bulk flow velocity
T_c  = L_ref/V_ref; % Reference time scale for non-dimensionalization

load(sprintf('%sdata_raw_incomp.mat',ptd));
u_full = data_raw_incomp.u;
q_full = data_raw_incomp.y;
dt = data_raw_incomp.Ts;
u_full = (u_full - mean(u_full))/mean(u_full);
q_full = (q_full - mean(q_full))/mean(q_full);

%% Settings
dtTest = [3e-4, 1e-4];                  % sampling intervals [s]
tauMax = Inf;                           % maximum lag [s] (Inf: all lags of the valid region)

%% Pulses of the white-noise inference (dt = 0.3 ms, cached)
load('local/turbulentPosterior_rate0.0003_CeInferred.mat', 'posterior');
nPulse = numel(posterior.a)/3;
config = loadDefaultConfig();
config.preproc.DSmode = 'rate';
[~, ~, ~, t_max] = generatePrior(nPulse, T_c, config);

% common time window: record length of the sampling test, i.e. the number of
% down-sampled points for dt = 0.3 ms on the full record, sampled with dt = 0.1 ms
% (set tWindow = numel(u_full)*dt to use the full record instead)
config.preproc.DSvalue = 3e-4;
sigRef = prepareSignals(u_full, q_full, 1/dt, 0, config);
nRef = sigRef.time_domain.coarse.n;
tWindow = nRef * 1e-4;
nRaw = min(numel(u_full), round(tWindow/dt));

%% Residual and its autocorrelation on each grid (same time window)
acRes  = cell(1, numel(dtTest));
tauRes = cell(1, numel(dtTest));
band   = zeros(1, numel(dtTest));
for c = 1:numel(dtTest)
    config.preproc.DSvalue = dtTest(c);
    signals = prepareSignals(u_full(1:nRaw), q_full(1:nRaw), 1/dt, t_max*T_c, config);
    sig = signals.time_domain.coarse;

    % residual q_data - q_BI on the valid region
    h = calculateImpulseResponse(posterior.b, sig.t_h./T_c, T_c);
    r = sig.q(sig.valid) - conv(sig.u, h, 'valid') .* sig.dt;

    % autocorrelation and 95% band of white noise
    nLag = min(round(tauMax/sig.dt), numel(r) - 1);
    [ac, lags] = xcorr(r - mean(r), nLag, 'coeff');
    acRes{c}  = ac(lags >= 0);
    tauRes{c} = lags(lags >= 0)' * sig.dt;
    band(c)   = 1.96/sqrt(numel(r));
end

%% Plots
col = getColours(1:2);
names = {sprintf('\\Delta t = 0.3 ms (first %.3f s)', tWindow), sprintf('\\Delta t = 0.1 ms (first %.3f s)', tWindow)};

% AC over the lag in ms (first 3 ms)
tauPts = 3e-3;
figure(1); clf
p = gobjects(1, numel(dtTest));
for c = 1:numel(dtTest)
    sel = tauRes{c} <= tauPts + 1e-12;
    p(c) = plot(tauRes{c}(sel)*1e3, acRes{c}(sel), 'o-', 'color', col(c,:), 'markerSize', 3, 'lineWidth', 1); hold on
    yline( band(c), ':', 'color', col(c,:));
    yline(-band(c), ':', 'color', col(c,:));
end
yline(0, 'k-');
xlabel('\tau [ms]'); ylabel('AC of q_{data} - q_{BI} [-]'); xlim([0 tauPts*1e3]); grid on; box on
legend(p, names, 'box', 'off');

% AC over the lag in data points (first 3 ms)
figure(2); clf
for c = 1:numel(dtTest)
    sel = tauRes{c} <= tauPts + 1e-12;
    k = (0:nnz(sel)-1)';
    p(c) = plot(k, acRes{c}(sel), 'o-', 'color', col(c,:), 'markerSize', 3, 'lineWidth', 1); hold on
    yline( band(c), ':', 'color', col(c,:));
    yline(-band(c), ':', 'color', col(c,:));
end
yline(0, 'k-');
xlabel('lag [data points]'); ylabel('AC of q_{data} - q_{BI} [-]'); xlim([0 round(tauPts/min(dtTest))]); grid on; box on
legend(p, names, 'box', 'off');
