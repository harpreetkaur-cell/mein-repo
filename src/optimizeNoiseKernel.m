function kp = optimizeNoiseKernel(signals, b, Ce, kp0, T_c, config, fsFine)
% Kernel parameters kp (log space, see buildNoiseCholesky) that maximize the
% likelihood of the residual for fixed pulses b and fixed Ce, plus the log prior.
% The prior is Gaussian in the parameters themselves (config.noise.mu/sig);
% the optimization runs in log space only to keep them positive.

sig = signals.time_domain.coarse;
h = calculateImpulseResponse(b, sig.t_h ./ T_c, T_c);
r = conv(sig.u, h, 'valid') .* sig.dt - sig.q(sig.valid);

nlp  = @(x) negLogPost(x, r, Ce, sig, fsFine, config);
opts = optimset('Display', 'off', 'TolX', 1e-3, 'TolFun', 1e-3, 'MaxFunEvals', 600);
kp   = fminsearch(nlp, kp0(:), opts)';
end

function J = negLogPost(kp, r, Ce, sig, fsFine, config)
% uniform prior: outside its upper bound the posterior is zero
if isfield(config.noise, 'ub') && isfield(config.noise.ub, config.noise.kernel) ...
        && any(exp(kp(:)') > config.noise.ub.(config.noise.kernel))
    J = inf;
    return
end
try
    L = buildNoiseCholesky(sig, fsFine, config, kp(:)');
catch
    J = inf;                          % K not positive definite
    return
end
rw = L \ r;
mu = config.noise.mu.(config.noise.kernel);
sg = config.noise.sig.(config.noise.kernel);
d  = (exp(kp(:)') - mu) ./ sg;       % Gaussian prior (sig = Inf: uniform, no contribution)
J  = 0.5*(rw'*rw)/Ce + 0.5*numel(r)*log(2*pi*Ce) + sum(log(diag(L))) + 0.5*(d*d');
end
