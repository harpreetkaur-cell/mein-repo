% Bayesian inference of flame impulse responses with a coloured noise model
% -- low down-sampling: Delta t = 0.1 ms --
%
% Applies the Bayesian method of Yoko & Polifke to the LES data of the BRS
% burner (Eder et al. 2023), once with white noise (original framework) and
% once with coloured noise:
%   white noise:    q = h*u + e,  e ~ N(0, Ce*I)
%   coloured noise: q = h*u + e,  e ~ N(0, Ce*K),  K_ij = k(t_i - t_j),  k(0) = 1
%   k(tau) = Matern(tau; l)  (Matern 3/2)
% Ce is the total noise variance, K a correlation matrix. The length scale l is
% inferred for each model order together with the pulses and Ce (Gaussian prior
% in config.noise.mu/sig).
%
% Sampling as in the sampling test (runInferencelowDS, analyzeTurbulentForcedKernel):
%   - same number of data points as with Delta t = 0.3 ms on the full record,
%     i.e. only the first part of the record, sampled with Delta t = 0.1 ms
%   - all model orders are ranked on the same data (config.model.commonDataRange)
%
% Before running, ensure that the src, utils and data folders are added to
% your path.

%% !! Run this first !!
% Set paths, system properties and load the full dataset
ptd  = 'data/BRS_EderSilva23/';

% System properties:
L_ref = 50e-3; % Flame length
V_ref = 11.3; % Bulk flow velocity
T_c  = L_ref/V_ref; % Reference time scale for non-dimensionalization

% Load data
load(sprintf('%sdata_raw_incomp.mat',ptd));

u_full = data_raw_incomp.u;
q_full = data_raw_incomp.y;
dt = data_raw_incomp.Ts;
t_full = (0:length(u_full)-1)*dt;

u_full = (u_full - mean(u_full))/mean(u_full);
q_full = (q_full - mean(q_full))/mean(q_full);

%% Bayesian inference with white and coloured noise

% General settings
config = loadDefaultConfig();
config.preproc.DSmode = 'rate';
config.model.commonDataRange = true; % Rank all model orders on the same data

% Same number of data points as with dt = 0.3 ms on the full record
dtRef  = 3e-4;
dtFine = 1e-4;
config.preproc.DSvalue = dtRef;
sigRef = prepareSignals(u_full, q_full, 1/dt, 0, config);
nRef = sigRef.time_domain.coarse.n;                 % number of points with dt = 0.3 ms
nRaw = min(numel(u_full), round(nRef*dtFine/dt));   % raw points that give nRef points with dt = 0.1 ms
u_fine = u_full(1:nRaw);
q_fine = q_full(1:nRaw);
t_fine = t_full(1:nRaw);
config.preproc.DSvalue = dtFine;

% Frequencies for the FTF
f = linspace(0,1000);
omega = 2*pi*f;

% -------------------------------------------------------------------------
% Run Bayesian inference with white noise
% -------------------------------------------------------------------------

% Update settings
config.noise.kernel = 'white';

% Run Bayesian inference
[h, posterior, modelRanking] = inferImpulseResponse(u_fine, q_fine, t_fine, T_c, modelOrders=1:5, config=config);

% Unpack posterior struct
a = posterior.a;
Ca = posterior.Ca;

% convert h.time to ms time and reduce its amplitude
hms = h; hms.time = hms.time*1e3;
hms.val = hms.val/1e3;
hms.var = hms.var/1e6;

% Calculate FTF
FTF = calculateFTF(a,omega,Ca);

% Pack results for plotting later
white.hms = hms;
white.FTF = FTF;
white.a = a;
white.Ca = Ca;
white.Ce = posterior.Ce;
white.modelRanking = modelRanking;

% -------------------------------------------------------------------------
% Run Bayesian inference with coloured noise (Matern)
% -------------------------------------------------------------------------

% Update settings
config.noise.kernel = 'matern';

% Run Bayesian inference
[h, posterior, modelRanking] = inferImpulseResponse(u_fine, q_fine, t_fine, T_c, modelOrders=1:5, config=config);

% Unpack posterior struct
a = posterior.a;
Ca = posterior.Ca;

% convert h.time to ms time and reduce its amplitude
hms = h; hms.time = hms.time*1e3;
hms.val = hms.val/1e3;
hms.var = hms.var/1e6;

% Calculate FTF
FTF = calculateFTF(a,omega,Ca);

% Pack results for plotting later
matern.hms = hms;
matern.FTF = FTF;
matern.a = a;
matern.Ca = Ca;
matern.Ce = posterior.Ce;
matern.l = posterior.noiseKp;              % inferred length scale of the selected model order [s]
matern.modelRanking = modelRanking;        % modelRanking.noiseKp: l for each model order

% Save both results (inference takes a while); -append keeps the Zimmermann
% result of mainZimmermannlowDS in the same file
resFile = sprintf('local/colouredNoise_dt%g_n%d.mat', dtFine, nRef);
if isfile(resFile)
    save(resFile, 'white', 'matern', 'f', 'config', '-append');
else
    save(resFile, 'white', 'matern', 'f', 'config');
end