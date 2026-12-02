function [L, K] = buildNoiseCholesky(sig, fsFine, config, th)
% Cholesky factor L (K = L*L') of the noise covariance matrix K on the valid
% part of the coarse grid. The entries of K follow from the kernel
%   k(tau) = s1*Matern(tau; l1) + s2*Matern(tau; l2)*cos(2*pi*fc*tau)   (Matern 3/2)
% as K_ij = k(t_i - t_j). Since the signals are down-sampled with an
% anti-aliasing filter (resample in prepareSignals), k is evaluated from its
% PSD times the filter response |H_aa|^2 (Wiener-Khinchin).
%
% Inputs:
%   sig    - signals.time_domain.coarse from prepareSignals.
%   fsFine - Original sampling frequency in Hz.
%   config - Configuration struct (uses config.noise).
%   th     - Optional kernel parameters (log space) [s1 l1 s2 l2 fc];
%            default: prior mean config.noise.mu.
%
% Outputs:
%   L      - Lower Cholesky factor of K [Nd x Nd], K = L*L'.
%   K      - Noise covariance matrix [Nd x Nd] (without Ce).

    if nargin < 4
        th = config.noise.mu;
    end
    p  = exp(th);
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

    % Kernel at the lags of the grid: k(tau) = int P(f) |H_aa(f)|^2 cos(2 pi f tau) df
    P   = maternCosPSD(f, p(1), p(2), 0) + maternCosPSD(f, p(3), p(4), p(5));
    tau = (0:Nd-1) * dt;
    c   = cos(2*pi*f*tau)' * (P .* H2 * df);

    % K_ij = k(|i-j| dt) is a Toeplitz matrix
    K = toeplitz(c);
    L = chol(K, 'lower');
end

function P = maternCosPSD(f, s2, l, fc)
    % One-sided PSD [1/Hz] of s2*(1 + sqrt(3)|tau|/l)*exp(-sqrt(3)|tau|/l)*cos(2*pi*fc*tau).
    lam = sqrt(3)/l;
    S = @(w) 4*lam^3 ./ (lam^2 + w.^2).^2;      % Matern(3/2) with unit variance
    w  = 2*pi*f;
    wc = 2*pi*fc;
    P = s2 * (S(w - wc) + S(w + wc));
end
