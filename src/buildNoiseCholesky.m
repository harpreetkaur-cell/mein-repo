function [L, K] = buildNoiseCholesky(sig, fsFine, config, kp)
% Cholesky factor L (K = L*L') of the noise correlation matrix K on the valid
% part of the coarse grid, K_ij = k(t_i - t_j) with k(0) = 1 (noise covariance Ce*K).
% Kernels (config.noise.kernel):
%   'matern'      k(tau) = Matern(tau; l)  (Matern 3/2),  kp = log(l)
%   'zimmermann'  k(tau) ~ Matern(tau; l)*cos(2*pi*fc*tau) with first-order high-pass
%                 f^2/(f^2 + fHP^2) in the PSD (Zimmermann et al. 2026, Eq. 17-19),
%                 kp = log([l fc fHP])
%   'maternMaternCos'  k(tau) ~ Matern(tau; l1) + rho*Matern(tau; l2)*cos(2*pi*fc*tau),
%                 kp = log([l1 rho l2 fc])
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

% Frequency grid, anti-aliasing filter and cosine matrix depend only on the
% grid (dt, Nd, ds_factor), not on the kernel parameters: computed once and
% kept between calls (persistent), recomputed only when the grid changes
persistent cache
key = [dt, Nd, sig.ds_factor, fsFine];
if isempty(cache) || ~isequal(cache.key, key)
    df = 0.5;
    f  = (df/2:df:3/(2*dt))';
    % Anti-aliasing filter of resample (as in prepareSignals)
    if sig.ds_factor > 1
        [~, b] = resample(zeros(100,1), 1, sig.ds_factor);
        H2 = abs(freqz(b, 1, f, fsFine)).^2;
        H2 = H2/H2(1);
    else
        H2 = ones(size(f));
    end
    tau = (0:Nd-1) * dt;
    cache.key  = key;
    cache.f    = f;
    cache.w    = H2 * df;                 % filter response times integration weight
    cache.cosT = cos(2*pi*f*tau)';        % [Nd x Nf], PSD -> AC
end
f = cache.f;

% PSD of the kernel (the only part that depends on the kernel parameters)
switch config.noise.kernel
    case 'matern'
        P = maternPSD(f, p(1), 0);
    case 'zimmermann'
        P = maternPSD(f, p(1), p(2)) .* f.^2 ./ (f.^2 + p(3)^2);
    case 'maternMaternCos'
        P = maternPSD(f, p(1), 0) + p(2) * maternPSD(f, p(3), p(4));
end

% Back to time domain at the lags of the grid (Wiener-Khinchin)
c = cache.cosT * (P .* cache.w);
c = c / c(1);         % k(0) = 1: K is a correlation matrix, Ce the total noise variance

% K_ij = k(|i-j| dt) is a Toeplitz matrix
K = toeplitz(c);
L = chol(K, 'lower');
end

function P = maternPSD(f, l, fc)
% One-sided PSD [1/Hz] of (1 + sqrt(3)|tau|/l)*exp(-sqrt(3)|tau|/l)*cos(2*pi*fc*tau)
% (Matern 3/2 with unit variance; the cosine shifts the spectrum to +-fc).
lam = sqrt(3)/l;
S   = @(w) 4*lam^3 ./ (lam^2 + w.^2).^2;
w   = 2*pi*f;
wc  = 2*pi*fc;
P   = S(w - wc) + S(w + wc);
end
