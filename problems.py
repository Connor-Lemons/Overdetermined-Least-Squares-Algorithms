"""
problems.py -- application test problems: least-squares regression / data fitting.

Fit samples y_i = f(t_i) + noise at m points t_i with n basis functions:
    A[i, j] = phi_j(t_i),   b[i] = y_i,   min ||b - A c||.

Physical knobs -> numerical properties:
    basis    'cheb'   Chebyshev polynomials on [-1,1]       -> well conditioned
             'mono'   monomials t^j on [0,1]                -> kappa grows ~exponentially in n
             'kernel' Gaussian RBFs, n centers, width ell   -> kappa grows with ell
    noise    measurement noise sigma                        -> residual size ||r*||
    dist     'uniform' sampling, or 'clustered' (most samples near 0,
             very few near the ends of the interval)        -> coherence (a few high-leverage rows)
"""
import numpy as np


def f_true(t):
    """Smooth target function (Runge-type: needs many basis functions to resolve)."""
    return 1.0 / (1.0 + 16.0 * t ** 2) + 0.3 * np.sin(3 * t)


def sample_points(m, dist, rng):
    if dist == "uniform":
        return rng.uniform(-1, 1, m)
    if dist == "clustered":
        return np.clip(rng.normal(0.0, 0.2, m), -1, 1)     # ~1e-6 of samples beyond |t|>0.95
    raise ValueError(dist)


def design_matrix(t, n, basis, ell=None):
    m = len(t)
    A = np.empty((m, n), order="F")
    if basis == "cheb":
        A[:, 0] = 1.0
        if n > 1:
            A[:, 1] = t
        for j in range(2, n):
            A[:, j] = 2 * t * A[:, j - 1] - A[:, j - 2]
    elif basis == "mono":
        s = (t + 1) / 2                                     # [0, 1]
        A[:, 0] = 1.0
        for j in range(1, n):
            A[:, j] = A[:, j - 1] * s
    elif basis == "kernel":
        c = np.linspace(-1, 1, n)
        ell = ell if ell is not None else 2.0 / n
        for j in range(n):
            A[:, j] = np.exp(-((t - c[j]) ** 2) / (2 * ell ** 2))
    else:
        raise ValueError(basis)
    return A


def regression_problem(m, n, basis="cheb", noise=1e-3, dist="uniform", ell=None, seed=0):
    """Returns A (m x n, column-major), b, meta dict."""
    rng = np.random.default_rng(seed)
    t = sample_points(m, dist, rng)
    A = design_matrix(t, n, basis, ell)
    b = f_true(t) + noise * rng.standard_normal(m)
    meta = dict(m=m, n=n, basis=basis, noise=noise, dist=dist, ell=ell, seed=seed)
    return A, b, meta


def diagnostics(A, b):
    """kappa(A), relative residual ||r*||/||b||, coherence mu = (m/n) * max leverage in [1, m/n]."""
    m, n = A.shape
    Q, R = np.linalg.qr(A)
    s = np.linalg.svd(R, compute_uv=False)
    lev = np.sum(Q ** 2, axis=1)
    r = b - Q @ (Q.T @ b)
    return dict(kappa=s[0] / s[-1], rel_resid=np.linalg.norm(r) / np.linalg.norm(b),
                coherence=lev.max() * m / n)


# Named problem families used throughout the analysis.  kappa / ||r||/||b|| / coherence
# measured at m=20000 (coherence = (m/n) max leverage; 1 = perfectly spread, m/n = maximal).
FAMILIES = {
    # well conditioned (kappa ~ 8 at n=50), moderate residual
    "cheb":             dict(basis="cheb", noise=1e-3, dist="uniform", n=50),
    # ill conditioned (kappa ~ 5e7), tiny residual (7.5e-6)
    "kernel-lownoise":  dict(basis="kernel", noise=1e-10, dist="uniform", ell=4 / 50, n=50),
    # ill conditioned (kappa ~ 5e7), large residual (2e-2)
    "kernel-highnoise": dict(basis="kernel", noise=1e-2, dist="uniform", ell=4 / 50, n=50),
    # very ill conditioned (kappa ~ 1e11), large residual (3e-2): hardest stable case
    "mono":             dict(basis="mono", noise=1e-2, dist="uniform", n=16),
    # coherent (max leverage ~ 1), kappa ~ 3e6
    "cheb-clustered":   dict(basis="cheb", noise=1e-3, dist="clustered", n=20),
    # numerically rank deficient (kappa ~ 3e16) and coherent
    "cheb-clustered-rd": dict(basis="cheb", noise=1e-3, dist="clustered", n=50),
}


def family_problem(name, m, n=None, seed=0):
    cfg = dict(FAMILIES[name])
    n = n if n is not None else cfg.pop("n")
    cfg.pop("n", None)
    if cfg.get("ell") is not None and cfg["basis"] == "kernel":
        cfg["ell"] = cfg["ell"] * 50 / n          # keep ell * n fixed -> same conditioning regime
    return regression_problem(m, n, seed=seed, **cfg)
