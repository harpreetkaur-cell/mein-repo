function [L, K] = buildNoiseCholesky(sig, fsFine, config, kp)
% Cholesky factor L (K = L*L') of the noise correlation matrix K on the valid
% part of the coarse grid, K_ij = k(t_i - t_j) with k(0) = 1 (noise covariance Ce*K).
% Kernels (config.noise.kernel):
%   'matern'  k(tau) = Matern(tau; l)  (Matern 3/2),  kp = log(l)
% Since the signals are down-sampled with an anti-aliasing filter (resample in
% prepareSignals), k is evaluated from its PSD times the filter response |H_aa|^2.
%
% Inputs:
%   sig    - signals.time_domain.coarse from prepareSignals.
%   fsFine - Original sampling frequency in Hz.
%   config - Configuration struct (uses config.noise).
%   kp     - Optional kernel parameters (log space); default: prior mean.
%
% Outputs:
%   L      - Lower Cholesky factor of K [Nd x Nd], K = L*L'.
%   K      - Noise correlation matrix [Nd x Nd] (diagonal 1, without Ce).

if nargin < 4
    kp = log(config.noise.mu.(config.noise.kernel));
end
p  = exp(kp);
Nd = numel(sig.valid);
dt = sig.dt;

% Frequency grid and anti-aliasing filter of resample (as in prepareSignals)
df = 0.5;
f  = (df/2:df:3/(2*dt))';
if sig.ds_factor > 1
    [~, b] = resample(zeros(100,1), 1, sig.ds_factor);
    H2 = abs(freqz(b, 1, f, fsFine)).^2;
    H2 = H2/H2(1);
else
    H2 = ones(size(f));
end

% PSD of the kernel
switch config.noise.kernel
    case 'matern'
        P = maternPSD(f, p(1));
end

% Back to time domain at the lags of the grid
tau = (0:Nd-1) * dt;
c   = cos(2*pi*f*tau)' * (P .* H2 * df);
c   = c / c(1);       % k(0) = 1: K is a correlation matrix, Ce the total noise variance

% K_ij = k(|i-j| dt) is a Toeplitz matrix
K = toeplitz(c);
L = chol(K, 'lower');
end

function P = maternPSD(f, l)
% One-sided PSD [1/Hz] of (1 + sqrt(3)|tau|/l)*exp(-sqrt(3)|tau|/l) (Matern 3/2, unit variance).
lam = sqrt(3)/l;
w   = 2*pi*f;
P   = 2 * 4*lam^3 ./ (lam^2 + w.^2).^2;
end