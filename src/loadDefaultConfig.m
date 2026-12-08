function config = loadDefaultConfig()
% Build the default configuration struct for inference and diagnostics.
% Centralizes preprocessing, optimizer, model, inference, and plotting
% settings used across the codebase.
%
% Inputs:
%   None.
%
% Outputs:
%   config - Struct containing default settings for all pipeline stages.

config = struct();

% Preprocessing settings
config.preproc.DSmode = 'factor'; % 'frequency' | 'rate' | 'factor'
config.preproc.DSvalue = 1;

% Prior settings    n    gam   beta
config.prior.mu  = [0.0, 0.0, -1.8];
config.prior.sig = [1.0, 0.5,  0.5];

% Noise model
% 'white'      K = I 
% 'matern'     covariance Ce*K
config.noise.kernel = 'white';

% Gaussian prior of the kernel parameters
% (inferred together with the pulses and Ce for each model order)
% l: mean from the Matern fit to the unforced data (dt = 0.1 ms, analyzeTurbulentNoiseKernel),
%    std = 0.2 * mean
config.noise.mu.matern  = 0.7469e-3;
config.noise.sig.matern = 0.2 * config.noise.mu.matern;

% 'zimmermann' covariance Ce*K, k(tau) ~ Matern(tau; l)*cos(2*pi*fc*tau) with first-order
%              high-pass f^2/(f^2 + fHP^2) in the PSD (Zimmermann et al. 2026, Eq. 17-19)
% l:     Gaussian prior, mean from the Matern fit to the unforced data (dt = 0.1 ms,
%        analyzeTurbulentNoiseKernel), std = 0.2 * mean
% fc:    Gaussian prior, mean from the fit to q_data - q_BI (dt = 0.1 ms), std = 0.2 * mean
% fHP:   uniform prior U(0, 0.6/(2*pi*T_c)) = U(0, 21.6 Hz) (Zimmermann Table 1), mu = start value
%                            l [s]           fc [Hz]   fHP [Hz]
config.noise.mu.zimmermann  = [0.7469e-3,      239,      4.6];
config.noise.sig.zimmermann = [0.2*0.7469e-3,  0.2*239,  Inf];   % Inf: no Gaussian prior (uniform)
config.noise.ub.zimmermann  = [Inf,           Inf,      21.6];  % upper bound of the uniform prior

% 'maternMaternCos' covariance Ce*K, k(tau) ~ Matern(tau; l1) + rho*Matern(tau; l2)*cos(2*pi*fc*tau)
%                   (Matern 3/2, rho = s2/s1: strength of the peak relative to the broadband part)
% Gaussian prior, mean from the fit to q_data - q_BI (dt = 0.1 ms, analyzeTurbulentForcedKernel),
% std = 0.2 * mean (rho: 0.5 * mean, depends most on the model order)
%                                 l1 [s]         rho        l2 [s]         fc [Hz]
config.noise.mu.maternMaternCos  = [0.97e-3,      0.32,      0.53e-3,       593];
config.noise.sig.maternMaternCos = [0.2*0.97e-3,  0.5*0.32,  0.2*0.53e-3,   0.2*593];

% Optimizer settings
config.optimizer.restartScaling = 10;     % numRestarts = restartScaling * numParams
config.optimizer.iterationScaling = 100;  % maxIter = iterationScaling * numParams
config.optimizer.optimalityTolerance = 1e-5;
config.optimizer.stepSizeTolerance = 1e-10;
config.optimizer.functionChangeTolerance = 1e-10;
config.optimizer.finalHessianMethod = 'FD'; % 'GN' | 'BFGS' | 'FD'
config.optimizer.solnSelection = 'logProb'; % 'logML' | 'logProb'
config.optimizer.useParallel = true;

% Model settings
config.model.T_h = [];   % Total length of the impulse response. Blank calculates 95% bound from prior and model size
config.model.LFL = [];   % Low frequency limit ([] if free)
config.model.LFL_sigma = 0.01; % Uncertainty in the low frequency limit
config.model.commonDataRange = false; % true: all model orders are ranked on the same valid data range

% Inference settings
config.inference.dataVariance = [];     % Empty to infer noise by maximizing marginal likelihood
% -- MCMC settings
config.inference.runMCMC = false;
config.inference.plotMCMC = false;
config.inference.MCMCiter = 100000;     % Number of MCMC iterations
config.inference.MCMCburninFrac = 0.25; % Fraction of initial iterations to discard for burn-in
config.inference.MCMCthin = 5;          % Only accept every few samples to reduce chain correlation

% Diagnostics
config.diagnostics.plotCandidateImpulse = false; % Plot impulse response for each candidate model on same axes
config.diagnostics.plotCandidateHRRFit = false;  % Plot data and model HRR on same axes
end

