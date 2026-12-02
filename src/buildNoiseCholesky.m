function [L, K] = buildNoiseCholesky(sig, fsFine, config, kp)
% Cholesky factor L (K = L*L') of the noise correlation matrix K on the valid
% part of the coarse grid. The entries of K follow from the kernel
%   k(tau) = [Matern(tau; l1) + rho*Matern(tau; l2)*cos(2*pi*fc*tau)] / (1 + rho)   (Matern 3/2)
% as K_ij = k(t_i - t_j), with k(0) = 1 (noise covariance Ce*K). Since the signals are down-sampled with an
% anti-aliasing filter (resample in prepareSignals), k is evaluated from its
% PSD times the filter response |H_aa|^2 (Wiener-Khinchin).
%
% Inputs:
%   sig    - signals.time_domain.coarse from prepareSignals.
%   fsFine - Original sampling frequency in Hz.
%   config - Configuration struct (uses config.noise).
%   kp     - Optional kernel parameters (log space) [l1 rho l2 fc];
%            default: prior mean config.noise.mu.
%
% Outputs:
%   L      - Lower Cholesky factor of K [Nd x Nd], K = L*L'.
%   K      - Noise correlation matrix [Nd x Nd] (diagonal 1, without Ce).

    if nargin < 4
        kp = config.noise.mu;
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

    % Kernel at the lags of the grid
    P   = maternCosPSD(f, 1, p(1), 0) + maternCosPSD(f, p(2), p(3), p(4));
    tau = (0:Nd-1) * dt;
    % Back to time-domain
    c   = cos(2*pi*f*tau)' * (P .* H2 * df);
    c   = c / c(1);       % k(0) = 1: K is a correlation matrix, Ce the total noise variance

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
