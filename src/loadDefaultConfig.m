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

% Prior noise variance kernel parameter settings
% 'white'     K = I (original framework)
% 'maternCos' covariance Ce*K, K_ij = k(t_i - t_j) with k(0) = 1 and
%  k(tau) = [Matern(tau; l1) + rho*Matern(tau; l2)*cos(2*pi*fc*tau)] / (1 + rho), (Matern 3/2)
config.noise.kernel = 'white';

config.noise.orderKp = 3;   % model order used to infer the kernel parameters (then fixed for all model orders)

% Prior settings           l1    rho = s2/s1       l2       fc
config.noise.mu  = log([0.662e-3,  0.085,       0.710e-3,  396]);
config.noise.sig =     [0.2,       0.7,         0.5,       0.3];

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
config.model.commonDataRange = false; % true: all model orders are ranked on the same valid data rangeS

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

