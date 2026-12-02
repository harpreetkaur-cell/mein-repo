% Bayesian inference of flame impulse responses with a coloured noise model.
%
% Applies the Bayesian method of Yoko & Polifke to the LES data of the BRS
% burner (Eder et al. 2023), once with white noise (original framework) and
% once with coloured noise:
%   white noise:    q = h*u + e,  e ~ N(0, Ce*I)
%   coloured noise: q = h*u + e,  e ~ N(0, Ce*K),  K_ij = k(t_i - t_j)
%   k(tau) = s1*Matern(tau; l1) + s2*Matern(tau; l2)*cos(2*pi*fc*tau)
% The kernel parameters are set in config.noise.mu (s1, l1 from the unforced
% data, s2, l2, fc from the model error h_FIR - h_BI). Ce is then a correction
% factor of the kernel. All model orders are ranked on the same data
% (config.model.commonDataRange).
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
config.preproc.DSvalue = 3e-4;
config.model.commonDataRange = false; % Rank all model orders on the same data

% Frequencies for the FTF
f = linspace(0,1000);
omega = 2*pi*f;

% -------------------------------------------------------------------------
% Run Bayesian inference with white noise
% -------------------------------------------------------------------------

% Update settings
config.noise.kernel = 'white';

% Run Bayesian inference
[h, posterior, modelRanking] = inferImpulseResponse(u_full, q_full, t_full, T_c, modelOrders=1:5, config=config);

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
% Run Bayesian inference with coloured noise
% -------------------------------------------------------------------------

% Update settings
config.noise.kernel = 'maternCos';

% Run Bayesian inference
[h, posterior, modelRanking] = inferImpulseResponse(u_full, q_full, t_full, T_c, modelOrders=1:5, config=config);

% Unpack posterior struct
a = posterior.a;
Ca = posterior.Ca;

% convert h.time to ms time and reduce its amplitude
hms = h; hms.time = hms.time*1e3;
hms.val = hms.val/1e3;
hms.var = hms.var/1e6;

% Calculate FTF
FTF = calculateFTF(a,omega,Ca);

