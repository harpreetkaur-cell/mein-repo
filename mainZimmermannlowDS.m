% Bayesian inference of flame impulse responses with the coloured noise model
% of Zimmermann et al. 2026 -- low down-sampling: Delta t = 0.1 ms --
%
% Same setup as mainColouredNoiselowDS (white noise and Matern kernel), but with
% the Zimmermann kernel (Eq. 17-19):
%   q = h*u + e,  e ~ N(0, Ce*K),  K_ij = k(t_i - t_j),  k(0) = 1
%   k(tau) ~ Matern(tau; l)*cos(2*pi*fc*tau), with first-order high-pass
%   f^2/(f^2 + fHP^2) in the PSD (Matern 3/2)
% Ce is inferred as usual, the kernel parameters [l fc fHP] are inferred for
% each model order together with the pulses and Ce (priors in
% config.noise.mu/sig/ub.zimmermann).
%
% Sampling as in the sampling test (runInferencelowDS, analyzeTurbulentForcedKernel):
%   - same number of data points as with Delta t = 0.3 ms on the full record,
%     i.e. only the first part of the record, sampled with Delta t = 0.1 ms
%   - all model orders are ranked on the same data (config.model.commonDataRange)
%
% The result is added to the result file of mainColouredNoiselowDS.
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

%% Bayesian inference with coloured noise (Zimmermann kernel)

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

% Update settings
config.noise.kernel = 'zimmermann';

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
zimmermann.hms = hms;
zimmermann.FTF = FTF;
zimmermann.a = a;
zimmermann.Ca = Ca;
zimmermann.Ce = posterior.Ce;
zimmermann.kp = posterior.noiseKp;         % inferred [l fc fHP] of the selected model order [s, Hz, Hz]
zimmermann.modelRanking = modelRanking;    % modelRanking.noiseKp: [l fc fHP] for each model order

% Save the result (inference takes a while); -append keeps white and matern
% of mainColouredNoiselowDS in the same file
resFile = sprintf('local/colouredNoise_dt%g_n%d.mat', dtFine, nRef);
if isfile(resFile)
    save(resFile, 'zimmermann', '-append');
else
    save(resFile, 'zimmermann', 'f');
end
